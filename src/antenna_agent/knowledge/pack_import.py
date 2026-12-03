"""Import workspace manifests through the knowledge registry and publish gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.hashing import sha256_file
from antenna_agent.knowledge.manage import ingest_source, resolve_source_file
from antenna_agent.knowledge.policy import (
    ACCESS_CASE, ACCESS_PENDING, ACCESS_PRIVATE, ACCESS_PUBLIC, load_workspace_shared_policy,
)
from antenna_agent.knowledge.registry import get_source, register_source
from antenna_agent.knowledge.schema import normalize_source_id, validate_role
from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace
from antenna_agent.security.approval import ApprovalDenied

_REQUIRED = {"source_id", "scope", "knowledge_role", "title", "version", "path_rel", "access"}
_OPTIONAL = {
    "case_id", "library_id", "aedt_version", "pyaedt_version", "notes", "status", "pending_reason",
    # Optional compliance/domain metadata (schema.SOURCE_METADATA_FIELDS).
    "license", "license_verified", "doi", "year", "topics", "source_url",
}
# Metadata fields with non-string JSON types; everything else must be a
# non-empty string when present.
_METADATA_TYPES = {"license_verified": bool, "year": int, "topics": list}


def _validate_metadata_field(field: str, value: Any) -> None:
    expected = _METADATA_TYPES[field]
    if expected is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{field} must be a boolean")
        return
    if expected is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{field} must be an integer year")
        if not 1900 <= value <= 2100:
            raise ValueError(f"{field} out of plausible range: {value}")
        return
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list of strings")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} entries must be non-empty strings")


def _validate_entry(entry: Any, workspace: Path) -> tuple[dict[str, Any], Path]:
    if not isinstance(entry, dict):
        raise ValueError("entry must be an object")
    scope = entry.get("scope")
    required = _REQUIRED | ({"case_id"} if scope == "case" else {"library_id"} if scope == "shared" else set())
    if missing := sorted(required - entry.keys()):
        raise ValueError(f"missing fields: {missing}")
    if unknown := sorted(entry.keys() - _REQUIRED - _OPTIONAL):
        raise ValueError(f"unsupported fields: {unknown}")
    for field, value in entry.items():
        if value is None and field not in required:
            continue
        if field in _METADATA_TYPES:
            _validate_metadata_field(field, value)
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
    if scope not in {"case", "shared"}:
        raise ValueError("scope must be case or shared")
    if (scope == "case" and entry.get("library_id")) or (scope == "shared" and entry.get("case_id")):
        raise ValueError("case_id and library_id must match the declared scope")

    payload = dict(entry)
    sid = normalize_source_id(entry["source_id"])
    if sid in {".", ".."} or any(ch in sid for ch in ':*?"<>|'):
        raise ValueError("source_id must be usable as a workspace file name")
    payload["source_id"] = sid
    validate_role(entry["knowledge_role"])
    status = entry.get("status") or "registered"
    if status not in {"registered", "pending"}:
        raise ValueError("initial status must be registered or pending")
    access = entry["access"]
    allowed_access = {ACCESS_PUBLIC, ACCESS_CASE if scope == "case" else ACCESS_PRIVATE}
    if status == "pending":
        allowed_access.add(ACCESS_PENDING)
    if access not in allowed_access:
        raise ValueError(f"access {access!r} is incompatible with {scope} scope and {status} status")
    if scope == "shared":
        library_id = entry["library_id"].lower()
        if library_id not in load_workspace_shared_policy(workspace):
            raise PathSafetyError(f"shared library not on workspace whitelist: {library_id}")
        payload["library_id"] = library_id
    payload["path_rel"] = require_workspace_relative(entry["path_rel"])
    path = resolve_source_file(workspace, payload["path_rel"])
    return payload, path


def _import_entry(
    workspace: Path,
    entry: Any,
    *,
    dry_run: bool,
    ingest_options: dict[str, Any],
    publish_vector: bool,
    activate: bool,
) -> dict[str, Any]:
    payload, source_path = _validate_entry(entry, workspace)
    sid = payload["source_id"]
    existing = get_source(workspace, sid)
    pending = payload.get("status") == "pending"
    if existing:
        fields = ("scope", "case_id", "library_id", "knowledge_role", "access")
        fields += tuple(key for key in ("aedt_version", "pyaedt_version") if key in payload)
        conflicts = [key for key in fields if existing.get(key) != payload.get(key)]
        if resolve_under_workspace(workspace, existing.get("path_rel") or "") != source_path:
            conflicts.append("path_rel")
        if conflicts:
            raise ValueError(f"manifest conflicts with registered source on: {', '.join(conflicts)}")
        if (existing.get("status") == "pending") != pending:
            raise ValueError("manifest pending status conflicts with registered source")
        if existing.get("status") in {"disabled", "archived"}:
            raise ValueError(f"source status {existing['status']} prevents import")
    if dry_run:
        return {
            "ok": True, "dry_run": True, "source_id": sid, "would_register": existing is None,
            "would_ingest": not pending, "source_hash": sha256_file(source_path),
        }
    if existing is None:
        register_source(workspace, payload)
    if pending:
        return {"ok": True, "source_id": sid, "status": "pending", "retrievable": False}
    out = ingest_source(
        workspace, sid, activate=activate, ingest_options=ingest_options,
        source_version=payload["version"],
    )
    if out.get("ok") and publish_vector:
        from antenna_agent.knowledge.vector_index import (
            KNOWLEDGE_PERSIST_REL, VECTOR_SPLIT_CONTRACT, knowledge_case_id, load_source_vector_pointer,
            publish_source_revision_index,
        )
        from antenna_agent.rag.index import load_case_index_pointer

        try:
            pointer = load_source_vector_pointer(workspace, sid)
            active = {}
            if (pointer and pointer.get("revision_id") == out["revision_id"]
                    and pointer.get("split_contract") == VECTOR_SPLIT_CONTRACT):
                try:
                    active = load_case_index_pointer(
                        workspace=workspace, case_id=knowledge_case_id(sid), persist_rel=KNOWLEDGE_PERSIST_REL,
                    )
                except FileNotFoundError:
                    pass
            if active and all(active.get(key) == pointer.get(key) for key in ("collection", "identity_key")):
                vector = {**pointer, "ok": True, "skipped_unchanged": True}
            else:
                vector = publish_source_revision_index(workspace, sid, out["revision_id"])
        except ApprovalDenied as exc:
            vector = {**exc.payload, "ok": False}
        except (OSError, ValueError, RuntimeError) as exc:
            vector = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        out = {**out, "ok": bool(vector.get("ok")), "committed": True, "vector_index": vector}
    if (
        out.get("ok") and out.get("content_unchanged") and (existing or {}).get("status") == "active"
        and (not publish_vector or out["vector_index"].get("skipped_unchanged"))
    ):
        out["skipped_unchanged"] = True
    return out


def import_knowledge_pack(
    workspace: Path,
    manifest_rel: str,
    *,
    dry_run: bool = False,
    chunk_strategy: str | None = None,
    parser: str | None = None,
    publish_vector: bool = False,
    activate: bool = True,
) -> dict[str, Any]:
    manifest_path = resolve_under_workspace(workspace, manifest_rel)
    if not manifest_path.is_file():
        raise ValueError(f"manifest is not a workspace file: {manifest_rel}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("manifest must be an object containing sources[]")
    entries = data.get("sources", data.get("entries"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain a non-empty sources[] list")

    results: list[dict[str, Any]] = []
    ingest_options = {"chunk_strategy": chunk_strategy, "parser": parser}
    for position, entry in enumerate(entries, start=1):
        source_id = entry.get("source_id") if isinstance(entry, dict) else None
        try:
            result = _import_entry(
                workspace, entry, dry_run=dry_run, ingest_options=ingest_options,
                publish_vector=publish_vector, activate=activate,
            )
        except ApprovalDenied as exc:
            result = {**exc.payload, "ok": False}
        except (OSError, ValueError, RuntimeError) as exc:
            result = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
        results.append({"source_id": source_id, **result, "entry": position})
    succeeded = sum(bool(result.get("ok")) for result in results)
    return {
        "ok": succeeded == len(entries),
        "manifest_rel": require_workspace_relative(manifest_rel),
        "dry_run": dry_run,
        "count": len(entries),
        "succeeded": succeeded,
        "results": results,
    }
