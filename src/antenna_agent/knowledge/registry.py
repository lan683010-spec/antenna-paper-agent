"""Locked knowledge source registry (case/shared) with atomic pointer publish."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from antenna_agent.knowledge.policy import load_workspace_shared_policy
from antenna_agent.knowledge.schema import (
    can_transition,
    empty_source,
    normalize_source_id,
    validate_role,
    validate_state,
)
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import ExclusiveFileLock, replace_owned_pointer_file

REGISTRY_REL = "reports/development/knowledge/registry.json"
LOCK_REL = "reports/development/knowledge/registry.lock"
POINTER_OWNER = "antenna_agent.knowledge_registry"


def registry_path(workspace: Path) -> Path:
    return resolve_under_workspace(workspace, REGISTRY_REL)


def lock_path(workspace: Path) -> Path:
    return resolve_under_workspace(workspace, LOCK_REL)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blank_registry() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "owner": POINTER_OWNER,
        "updated_at_utc": _now(),
        # Informational mirror only — never an authorization source.
        "allowed_shared_libraries_mirror": [],
        "sources": {},
        "index_snapshots": {},
        "stats": {},
    }


def load_registry(workspace: Path) -> dict[str, Any]:
    path = registry_path(workspace)
    if not path.is_file():
        return _blank_registry()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PathSafetyError("knowledge registry must be an object")
    if data.get("owner") not in (None, POINTER_OWNER):
        raise PathSafetyError("refusing foreign knowledge registry owner")
    data.setdefault("sources", {})
    data.setdefault("index_snapshots", {})
    # Migrate old key name if present.
    if "allowed_shared_libraries" in data and "allowed_shared_libraries_mirror" not in data:
        data["allowed_shared_libraries_mirror"] = list(data.get("allowed_shared_libraries") or [])
    data.setdefault("allowed_shared_libraries_mirror", [])
    return data


def save_registry(
    workspace: Path,
    registry: dict[str, Any],
    *,
    approval_hook: Callable[..., dict[str, Any]] | None = None,
) -> Path:
    """Atomically replace registry pointer; never unlink-then-write."""
    path = registry_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)

    from antenna_agent.hashing import sha256_file, sha256_json
    from antenna_agent.security.approval import assert_approval

    kwargs: dict[str, Any] = {
        "workspace": workspace,
        "target": REGISTRY_REL.replace("\\", "/"),
    }
    if path.is_file():
        kwargs["target_hash"] = f"sha256:{sha256_file(path)}"
    kwargs["content_hash"] = f"sha256:{sha256_json(registry, compact=False)}"
    if approval_hook is not None:
        from antenna_agent.security.approval import ApprovalDenied

        issued = approval_hook("mutate_registry", **kwargs)
        if not issued.get("ok"):
            raise ApprovalDenied(issued)
    assert_approval("mutate_registry", **kwargs)
    registry = dict(registry)
    registry["updated_at_utc"] = _now()
    registry["owner"] = POINTER_OWNER
    registry["schema_version"] = 2
    replace_owned_pointer_file(
        path,
        registry,
        owner_key=POINTER_OWNER,
        expect_identity=None,
    )
    return path


def load_allowed_libraries(workspace: Path, config_rel: str | None = None) -> list[str]:
    """Workspace policy whitelist only. Does not walk source-tree ancestors."""
    del config_rel  # kept for call-site compatibility; policy module owns paths
    return sorted(load_workspace_shared_policy(workspace))


def with_registry_lock(workspace: Path):
    path = lock_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    return ExclusiveFileLock(path)


def register_source(
    workspace: Path,
    payload: dict[str, Any],
    *,
    approval_hook: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        source_id = normalize_source_id(str(payload["source_id"]))
        if source_id in reg["sources"]:
            raise PathSafetyError(f"source already registered: {source_id}")
        scope = str(payload.get("scope") or "shared")
        library_id = payload.get("library_id")
        if scope == "shared":
            allowed = load_workspace_shared_policy(workspace)
            reg["allowed_shared_libraries_mirror"] = sorted(allowed)
            if library_id and str(library_id).lower() not in allowed:
                raise PathSafetyError(
                    f"shared library not on workspace whitelist: {library_id}; "
                    "registry cannot enlarge access"
                )
        row = empty_source(
            source_id=source_id,
            scope=scope,
            knowledge_role=str(payload["knowledge_role"]),
            title=str(payload.get("title") or source_id),
            version=str(payload.get("version") or "unknown"),
            case_id=payload.get("case_id"),
            library_id=str(library_id).lower() if library_id else None,
            path_rel=payload.get("path_rel"),
            source_hash=payload.get("source_hash"),
            access=str(payload.get("access") or "public_sample"),
            aedt_version=payload.get("aedt_version"),
            pyaedt_version=payload.get("pyaedt_version"),
            status=str(payload.get("status") or "registered"),
            notes=payload.get("notes"),
            pending_reason=payload.get("pending_reason"),
            license=payload.get("license"),
            license_verified=payload.get("license_verified"),
            doi=payload.get("doi"),
            year=payload.get("year"),
            topics=payload.get("topics"),
            source_url=payload.get("source_url"),
        )
        row["history"].append({"at": _now(), "event": "registered", "status": row["status"]})
        row["current_revision"] = None
        reg["sources"][source_id] = row
        save_registry(workspace, reg, approval_hook=approval_hook)
        return row


def get_source(workspace: Path, source_id: str) -> dict[str, Any] | None:
    reg = load_registry(workspace)
    return reg.get("sources", {}).get(normalize_source_id(source_id))


def list_sources(
    workspace: Path,
    *,
    scope: str | None = None,
    role: str | None = None,
    status: str | None = None,
    case_id: str | None = None,
    library_id: str | None = None,
) -> list[dict[str, Any]]:
    reg = load_registry(workspace)
    rows = list(reg.get("sources", {}).values())
    if scope:
        rows = [r for r in rows if r.get("scope") == scope]
    if role:
        validate_role(role)
        rows = [r for r in rows if r.get("knowledge_role") == role]
    if status:
        validate_state(status)
        rows = [r for r in rows if r.get("status") == status]
    if case_id:
        rows = [r for r in rows if r.get("case_id") == case_id]
    if library_id:
        rows = [r for r in rows if r.get("library_id") == library_id.lower()]
    return sorted(rows, key=lambda r: r.get("source_id") or "")


def transition_source(
    workspace: Path,
    source_id: str,
    new_status: str,
    *,
    event: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        sid = normalize_source_id(source_id)
        row = reg["sources"].get(sid)
        if not row:
            raise PathSafetyError(f"unknown source: {sid}")
        new_status = validate_state(new_status)
        old = row["status"]
        if old != new_status and not can_transition(old, new_status):
            raise PathSafetyError(f"illegal transition {old} -> {new_status}")
        row["status"] = new_status
        if new_status in {"disabled", "archived", "stale", "pending"}:
            row["retrievable"] = False
        if new_status == "active":
            row["retrievable"] = True
        if extra:
            for key, value in extra.items():
                if key in {"source_id", "scope", "case_id", "library_id"}:
                    raise PathSafetyError(f"cannot modify identity field via transition: {key}")
                row[key] = value
        row.setdefault("history", []).append(
            {"at": _now(), "event": event, "status": new_status, "extra": extra or {}}
        )
        reg["sources"][sid] = row
        save_registry(workspace, reg)
        return row


def activate_committed_revision(
    workspace: Path,
    source_id: str,
    *,
    expected_revision: str,
    event: str = "activated",
    allow_from_disabled: bool = False,
    approval_hook: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Activate under one registry lock with revision/status CAS.

    In-flight ingest auto-activation must keep ``allow_from_disabled=False`` so a
    concurrent disable cannot be overturned by disabled→active. Explicit operator
    reactivation may pass ``allow_from_disabled=True``.
    """
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        sid = normalize_source_id(source_id)
        row = reg["sources"].get(sid)
        if not row:
            raise PathSafetyError(f"unknown source: {sid}")
        status = row.get("status")
        if status in {"disabled", "archived", "pending"}:
            if not (allow_from_disabled and status == "disabled"):
                return {
                    "ok": False,
                    "reason": f"cannot_activate_from_{status}",
                    "status": status,
                    "source": row,
                    "expected_revision": expected_revision,
                }
        if row.get("current_revision") != expected_revision:
            return {
                "ok": False,
                "reason": "revision_mismatch_at_activation",
                "status": status,
                "current_revision": row.get("current_revision"),
                "expected_revision": expected_revision,
                "source": row,
            }
        if status == "active" and row.get("retrievable"):
            return {"ok": True, "already_active": True, "source": row}
        new_status = validate_state("active")
        old = row["status"]
        if old != new_status and not can_transition(old, new_status):
            return {
                "ok": False,
                "reason": f"illegal_transition_{old}_to_active",
                "status": old,
                "source": row,
            }
        # Refuse auto-activation that would revive a just-disabled row via schema
        # edge disabled→active when allow_from_disabled is false (already handled).
        row = dict(row)
        row["status"] = new_status
        row["retrievable"] = True
        row.setdefault("history", []).append(
            {
                "at": _now(),
                "event": event,
                "status": new_status,
                "extra": {"expected_revision": expected_revision},
            }
        )
        reg["sources"][sid] = row
        save_registry(workspace, reg, approval_hook=approval_hook)
        return {"ok": True, "source": row, "already_active": False}


def update_source_fields(
    workspace: Path,
    source_id: str,
    fields: dict[str, Any],
    *,
    event: str = "updated",
) -> dict[str, Any]:
    """Display-only metadata updates. Semantic/retrieval fields use revise_semantic_metadata."""
    forbidden = {
        "source_id",
        "scope",
        "case_id",
        "library_id",
        "status",
        "retrievable",
        "current_revision",
        "source_hash",
        "index_identity",
        "chunk_count",
        "semantic_digest",
        # Retrieval semantics — must go through revise_semantic_metadata so old
        # revisions exit the current view instead of content_unchanged reuse.
        "knowledge_role",
        "aedt_version",
        "pyaedt_version",
        "access",
        "content_format",
        "parse_contract",
        "encoding_identity",
        "ingest_options",
        "bind_source_version",
    }
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        sid = normalize_source_id(source_id)
        row = reg["sources"].get(sid)
        if not row:
            raise PathSafetyError(f"unknown source: {sid}")
        for key, value in fields.items():
            if key in forbidden:
                raise PathSafetyError(
                    f"cannot modify lifecycle/semantic field via update_source_fields: {key}; "
                    "use revise_semantic_metadata or transition_source/ingest"
                )
            row[key] = value
        row.setdefault("history", []).append(
            {"at": _now(), "event": event, "status": row.get("status"), "fields": sorted(fields)}
        )
        reg["sources"][sid] = row
        save_registry(workspace, reg)
        return row
