"""Owned HFSS job ledger for bridge worker (process-local file store)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from antenna_agent.hashing import sha256_text
from antenna_agent.paths import PathSafetyError
from antenna_agent.report_io import ExclusiveFileLock
from typing import Any


def _store_dir() -> Path:
    raw = os.environ.get("ANTENNA_AGENT_HFSS_JOB_DIR")
    if raw:
        path = Path(raw)
    else:
        path = Path(tempfile.gettempdir()) / "antenna_agent_hfss_jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_path(job_id: str) -> Path:
    root = _store_dir()
    # Read existing ledgers in place only if the original (unshortened) key matches.
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in job_id)[:180]
    legacy = root / f"{safe}.json"
    if legacy.is_file():
        row = json.loads(legacy.read_text(encoding="utf-8"))
        if row.get("store_key") == job_id:
            return legacy
    return root / f"job-{sha256_text(job_id)}.json"


@contextmanager
def _job_lock(path):
    lock = ExclusiveFileLock(path.with_suffix(".lock"))
    deadline = time.monotonic() + 10
    while True:
        try:
            lock.acquire()
            break
        except PathSafetyError as exc:
            if not isinstance(exc.__cause__, FileExistsError) or time.monotonic() >= deadline:
                raise
        except PermissionError:
            # On Windows a lock being unlinked can briefly be delete-pending.
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
        time.sleep(0.02)
    try:
        yield
    finally:
        lock.release()


def _write_job(path, job_id, record):
    payload = dict(record, store_key=job_id, updated_at=time.time())
    if not payload.get("external_job_id"):
        payload["external_job_id"] = job_id
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_job(job_id: str, record: dict[str, Any]) -> None:
    """Merge changed fields under the same lock as reservation and publication."""
    path = job_path(job_id)
    with _job_lock(path):
        previous = _read_job(path, job_id) or {}
        for key in ("request_identity", "action_id", "record_kind"):
            if key in previous and key in record and previous[key] != record[key]:
                raise ValueError(f"job identity mismatch for {job_id}: {key}")
        _write_job(path, job_id, {**previous, **record})


def try_create_job(job_id: str, record: dict[str, Any]) -> bool:
    path = job_path(job_id)
    with _job_lock(path):
        if path.exists():
            return False
        _write_job(path, job_id, {"created_at": time.time(), **record})
        return True


def _read_job(path, job_id):
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(row, dict) or row.get("store_key") != job_id:
        raise ValueError(f"job store key mismatch: {job_id}")
    return row


def load_job(job_id: str | None) -> dict[str, Any] | None:
    return _read_job(job_path(job_id), job_id) if job_id else None


def delete_job(job_id: str) -> bool:
    path = job_path(job_id)
    with _job_lock(path):
        if not path.exists():
            return False
        path.unlink()
        return True


def find_owned_solve(
    *, work_copy: Path, design_name: str, setup_name: str, backend_mode: str,
) -> dict[str, Any] | None:
    """Find the latest owned solve for this exact work copy, design and setup."""
    expected = (str(work_copy), design_name, setup_name, backend_mode)
    matches = []
    for path in _store_dir().glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict) or row.get("record_kind") != "solve_job":
            continue
        identity = tuple(row.get(key) for key in ("work_copy", "design_name", "setup_name", "backend_mode"))
        if identity == expected and row.get("owned") is True and row.get("external_job_id"):
            matches.append(row)
    return max(matches, key=lambda row: row.get("updated_at") or 0, default=None)
