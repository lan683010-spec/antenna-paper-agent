"""Workspace-bound case source registration (PDF/text). Originals stay read-only."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.hashing import sha256_file
from antenna_agent.report_io import (
    ExclusiveFileLock,
    refuse_registered_inputs,
    replace_owned_pointer_file,
    write_new_bytes,
    write_new_json_file,
)

MANIFEST_OWNER = "antenna_agent.case_source_manifest"


@dataclass(frozen=True)
class CaseSourceRecord:
    case_id: str
    doc_id: str
    workspace_rel: str
    sha256: str
    media_type: str
    source_url: str | None = None
    acquired_at_utc: str | None = None
    license_note: str | None = None
    public: bool = False
    origin_path_note: str | None = None  # never required for core; local-only hint


def case_source_manifest_rel(case_id: str) -> str:
    return f"cases/{case_id}/sources/manifest.json"


def load_case_source_manifest(workspace: Path, case_id: str) -> dict[str, Any] | None:
    path = resolve_under_workspace(workspace, case_source_manifest_rel(case_id))
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("owner") != MANIFEST_OWNER:
        raise PathSafetyError(f"foreign or invalid case source manifest: {path}")
    if data.get("case_id") != case_id:
        raise PathSafetyError("case_id mismatch in source manifest")
    return data


def save_case_source_manifest(workspace: Path, manifest: dict[str, Any]) -> Path:
    case_id = str(manifest["case_id"])
    rel = case_source_manifest_rel(case_id)
    path = resolve_under_workspace(workspace, rel)
    with ExclusiveFileLock(path.with_suffix(".json.lock")):
        _write_manifest(path, manifest)
    return path


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    case_id = str(manifest["case_id"])
    payload = dict(manifest)
    payload["owner"] = MANIFEST_OWNER
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    if path.exists():
        replace_owned_pointer_file(
            path,
            payload,
            owner_key=MANIFEST_OWNER,
            expect_identity={"case_id": case_id},
        )
    else:
        write_new_json_file(path, payload)


def require_registered_source(
    workspace: Path,
    *,
    case_id: str,
    doc_id: str,
    workspace_rel: str | None = None,
) -> dict[str, Any]:
    """Locate a registered source and verify the on-disk hash still matches."""
    manifest = load_case_source_manifest(workspace, case_id)
    if manifest is None:
        raise PathSafetyError(f"case source manifest missing for case_id={case_id}")
    sources = list(manifest.get("sources") or [])
    matches = [s for s in sources if s.get("doc_id") == doc_id]
    if not matches:
        raise PathSafetyError(f"doc_id {doc_id!r} not registered for case {case_id}")
    record = matches[0]
    rel = str(record.get("workspace_rel") or "")
    if workspace_rel is not None and rel.replace("\\", "/") != workspace_rel.replace("\\", "/"):
        raise PathSafetyError(
            f"registered path mismatch for {doc_id}: manifest={rel} requested={workspace_rel}"
        )
    path = resolve_under_workspace(workspace, rel)
    if not path.is_file():
        raise FileNotFoundError(f"registered source file missing: {rel}")
    digest = sha256_file(path)
    expected = str(record.get("sha256") or "")
    if digest.lower() != expected.lower():
        raise PathSafetyError(
            f"registered source hash changed for {doc_id}: got {digest} expected {expected}"
        )
    return {
        "status": "ok",
        "case_id": case_id,
        "doc_id": doc_id,
        "workspace_rel": rel.replace("\\", "/"),
        "sha256": digest,
        "media_type": record.get("media_type"),
        "record": record,
        "manifest": manifest,
    }


def register_case_source(
    workspace: Path,
    *,
    case_id: str,
    doc_id: str,
    workspace_rel: str,
    media_type: str,
    source_url: str | None = None,
    acquired_at_utc: str | None = None,
    license_note: str | None = None,
    public: bool = False,
    origin_path_note: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    path = resolve_under_workspace(workspace, workspace_rel)
    if not path.is_file():
        raise FileNotFoundError(f"registered source missing: {workspace_rel}")
    digest = sha256_file(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise PathSafetyError(
            f"source sha256 mismatch for {workspace_rel}: "
            f"got {digest} expected {expected_sha256}"
        )
    record = CaseSourceRecord(
        case_id=case_id,
        doc_id=doc_id,
        workspace_rel=workspace_rel.replace("\\", "/"),
        sha256=digest,
        media_type=media_type,
        source_url=source_url,
        acquired_at_utc=acquired_at_utc or datetime.now(timezone.utc).isoformat(),
        license_note=license_note,
        public=public,
        origin_path_note=origin_path_note,
    )
    manifest_path = resolve_under_workspace(workspace, case_source_manifest_rel(case_id))
    with ExclusiveFileLock(manifest_path.with_suffix(".json.lock")):
        existing = load_case_source_manifest(workspace, case_id) or {
            "owner": MANIFEST_OWNER,
            "case_id": case_id,
            "schema_version": 1,
            "sources": [],
            "note": "Workspace copies only; original papers remain outside the package.",
        }
        sources = [s for s in (existing.get("sources") or []) if s.get("doc_id") != doc_id]
        sources.append(asdict(record))
        existing["sources"] = sources
        _write_manifest(manifest_path, existing)
    return {"status": "ok", "record": asdict(record), "manifest_rel": case_source_manifest_rel(case_id)}


def import_registered_source(
    workspace: Path,
    *,
    case_id: str,
    doc_id: str,
    external_path: str | Path,
    dest_rel: str,
    expected_sha256: str,
    media_type: str = "application/pdf",
    source_url: str | None = None,
    license_note: str | None = None,
    public: bool = False,
) -> dict[str, Any]:
    """Copy an already-registered external file into the workspace (hash-checked).

    Does not download. Refuses when destination exists with a different hash.
    """
    src = Path(external_path)
    if not src.is_file():
        raise FileNotFoundError(f"external source missing: {src}")
    digest = sha256_file(src)
    if digest.lower() != expected_sha256.lower():
        raise PathSafetyError(
            f"external sha256 mismatch: got {digest} expected {expected_sha256}"
        )
    dest = resolve_under_workspace(workspace, dest_rel)
    refuse_registered_inputs(dest, src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = sha256_file(dest)
        if existing.lower() != digest.lower():
            raise PathSafetyError(
                f"destination already exists with different hash: {dest_rel}"
            )
        # Same content — do not re-copy.
    else:
        # Exclusive create: no exists-check-then-copy2 race that can overwrite.
        payload = src.read_bytes()
        try:
            write_new_bytes(dest, payload)
        except PathSafetyError:
            # Concurrent creator won; accept only if content matches.
            if not dest.is_file() or sha256_file(dest).lower() != digest.lower():
                raise
        if sha256_file(dest).lower() != digest.lower():
            raise PathSafetyError("copy verification failed after import")
    return register_case_source(
        workspace,
        case_id=case_id,
        doc_id=doc_id,
        workspace_rel=dest_rel,
        media_type=media_type,
        source_url=source_url,
        license_note=license_note,
        public=public,
        origin_path_note="imported_from_registered_external_path",
        expected_sha256=expected_sha256,
    )
