"""Owned HFSS job ledger for bridge worker (process-local file store)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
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
    # Windows forbids ':' and other reserved characters in file names.
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in job_id)[:180]
    return _store_dir() / f"{safe}.json"


def save_job(job_id: str, record: dict[str, Any]) -> None:
    """Persist a ledger record.

    ``job_id`` is the store key only. A real SDK ``external_job_id`` already on
    the record is preserved — never overwritten by the index key.
    """
    payload = dict(record)
    payload["store_key"] = job_id
    if payload.get("external_job_id") in (None, ""):
        # Index-only rows (e.g. reservations) may use the store key as id.
        payload["external_job_id"] = job_id
    payload.setdefault("updated_at", time.time())
    path = job_path(job_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def try_create_job(job_id: str, record: dict[str, Any]) -> bool:
    """Atomic create-if-absent reservation. Returns False if key already exists."""
    path = job_path(job_id)
    if path.is_file():
        return False
    payload = dict(record)
    payload["store_key"] = job_id
    if payload.get("external_job_id") in (None, ""):
        payload["external_job_id"] = job_id
    payload.setdefault("created_at", time.time())
    payload.setdefault("updated_at", time.time())
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(path), flags)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def load_job(job_id: str | None) -> dict[str, Any] | None:
    if not job_id:
        return None
    path = job_path(str(job_id))
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def delete_job(job_id: str) -> bool:
    path = job_path(job_id)
    if not path.is_file():
        return False
    path.unlink()
    return True
