"""Independent AEDT work-copy preparation; originals stay read-only."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from antenna_agent.hashing import sha256_file_optional, sha256_json
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace


from antenna_agent.report_io import ExclusiveFileLock, refuse_registered_inputs, replace_owned_pointer_file

_OWNER = "antenna_agent.work_copy"
_MANIFEST = "reports/development/hfss_work_copies.json"


def _records(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("owner") != _OWNER or not isinstance(data.get("copies"), dict):
        raise PathSafetyError("invalid work-copy ownership manifest")
    return data["copies"]


def _copy_identity(workspace: Path, work_copy: Path) -> tuple[Path, str, list[int]]:
    root = workspace.resolve()
    candidate = root / work_copy
    work = resolve_under_workspace(root, candidate.relative_to(root))
    if work.suffix.lower() != ".aedt" or not work.is_file() or candidate.is_symlink():
        raise PathSafetyError("work copy must be an existing regular .aedt file")
    stat = work.stat()
    if stat.st_nlink != 1:
        raise PathSafetyError("work copy must have a single filesystem link")
    return work, work.relative_to(root).as_posix(), [stat.st_dev, stat.st_ino]


def record_owned_work_copy(workspace: Path, work_copy: Path, *, source_project: Path | None = None) -> None:
    """Called only after exclusive creation or a successful application-owned build."""
    path = resolve_under_workspace(workspace, _MANIFEST)
    with ExclusiveFileLock(path.with_suffix(".lock")):
        work, rel, identity = _copy_identity(workspace, work_copy)
        copies = _records(path)
        sources = [Path(row["source_path"]) for row in copies.values() if row.get("source_path")]
        if source_project is not None:
            sources.append(source_project)
        refuse_registered_inputs(work, *sources)
        copies[rel] = {
            "owner": _OWNER, "path": rel, "file_id": identity,
            "source_path": str(source_project.resolve()) if source_project else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        replace_owned_pointer_file(path, {"owner": _OWNER, "copies": copies}, owner_key=_OWNER)


def verify_owned_work_copy(workspace: Path, work_copy: Path, *, source_project: Path | None = None) -> Path:
    work, rel, identity = _copy_identity(workspace, work_copy)
    copies = _records(resolve_under_workspace(workspace, _MANIFEST))
    sources = [Path(row["source_path"]) for row in copies.values() if row.get("source_path")]
    if source_project is not None:
        sources.append(workspace / source_project)
    refuse_registered_inputs(work, *sources)
    row = copies.get(rel) or {}
    if row.get("owner") != _OWNER or row.get("path") != rel or row.get("file_id") != identity:
        raise PathSafetyError(f"work copy has no matching ownership record: {rel}")
    return work


def copy_content_hash(source_sha256: str, dest_rel: str) -> str:
    return sha256_json({"source_sha256": source_sha256, "dest_rel": dest_rel})


def sha256_file(path: Path) -> str | None:
    return sha256_file_optional(path)


def verify_paths_distinct(source: Path, copy: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"source project missing: {source}")
    if not copy.exists():
        return
    try:
        if source.resolve().samefile(copy.resolve()):
            raise PathSafetyError("work copy must not be the original project path")
    except FileNotFoundError:
        return
    # Reject symlink aliasing of the original.
    if copy.is_symlink():
        raise PathSafetyError("work copy must not be a symlink")


def prepare_work_copy(
    *,
    source: Path,
    workspace: Path,
    dest_rel: str,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Copy source AEDT into an application-owned workspace path."""
    if source.suffix.lower() != ".aedt":
        raise PathSafetyError("source must be an .aedt file")
    if Path(str(source) + ".lock").exists():
        raise PathSafetyError(
            "source project appears locked; refuse copy while unknown session may hold it"
        )
    src_hash = sha256_file(source)
    if src_hash is None:
        raise FileNotFoundError(f"cannot hash source: {source}")
    if expected_source_sha256 and src_hash.lower() != expected_source_sha256.lower():
        raise PathSafetyError(
            f"source sha256 mismatch: got {src_hash} expected {expected_source_sha256}"
        )
    dest = resolve_under_workspace(workspace, dest_rel)
    dest_rel = dest.relative_to(workspace.resolve()).as_posix()
    if dest.suffix.lower() != ".aedt":
        raise PathSafetyError("work copy must be an .aedt file")
    verify_paths_distinct(source, dest)
    if dest.exists():
        if Path(str(dest) + ".lock").exists():
            raise PathSafetyError("existing work copy is locked; refuse overwrite")
        existing = sha256_file(dest)
        if existing == src_hash:
            verify_owned_work_copy(workspace, dest, source_project=source)
            return {
                "status": "ok",
                "created": False,
                "source": str(source),
                "work_copy": str(dest),
                "work_copy_rel": dest_rel.replace("\\", "/"),
                "source_sha256": src_hash,
                "work_copy_sha256": existing,
            }
        raise PathSafetyError(
            f"work copy exists with different hash: {dest_rel}; refuse silent overwrite"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    from antenna_agent.security.approval import assert_approval
    from antenna_agent.report_io import refuse_registered_inputs, write_new_bytes

    assert_approval(
        "create_work_copy",
        workspace=workspace,
        target=dest_rel, content_hash=copy_content_hash(src_hash, dest_rel),
    )

    refuse_registered_inputs(dest, source)
    payload = source.read_bytes()
    from antenna_agent.hashing import sha256_bytes

    if sha256_bytes(payload) != src_hash:
        raise PathSafetyError("source changed after approval")
    write_new_bytes(dest, payload)
    copy_hash = sha256_file(dest)
    if copy_hash != src_hash:
        raise PathSafetyError("work copy hash mismatch after copy")
    record_owned_work_copy(workspace, dest, source_project=source)
    return {
        "status": "ok",
        "created": True,
        "source": str(source),
        "work_copy": str(dest),
        "work_copy_rel": dest_rel.replace("\\", "/"),
        "source_sha256": src_hash,
        "work_copy_sha256": copy_hash,
        "hfss_opened": False,
        "hfss_solved": False,
        "note": "Copy only; not a new reproduction project and not a solve authorization.",
    }
