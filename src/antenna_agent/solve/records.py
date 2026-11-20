"""Durable RunRecord storage under reports/development (not model checkpoints)."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import ExclusiveFileLock, replace_owned_pointer_file, write_new_json_file

RUN_OWNER = "antenna_agent.solve_run_record"
RUN_DIR_REL = "reports/development/solve_runs"

# Explicit lifecycle; submitting timeout / crash => unknown, never silent success.
RUN_STATES = frozenset(
    {
        "prepared",
        "submitting",
        "running",
        "succeeded",
        "failed",
        "unknown",
        "cancelled",
        "cancel_requested",
    }
)


def run_record_rel(case_id: str, run_id: str) -> str:
    return f"{RUN_DIR_REL}/{case_id}/{run_id}.json"


def run_lock_path(workspace: Path, case_id: str, run_id: str) -> Path:
    rel = run_record_rel(case_id, run_id)
    path = resolve_under_workspace(workspace, rel)
    return path.with_suffix(path.suffix + ".lock")


@contextmanager
def run_transaction(workspace: Path, case_id: str, run_id: str) -> Iterator[ExclusiveFileLock]:
    """Hold exclusive lock across read → decide → reserve → persist for one run."""
    lock = ExclusiveFileLock(run_lock_path(workspace, case_id, run_id))
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


def new_run_record(
    *,
    case_id: str,
    run_id: str,
    thread_id: str | None,
    spec: dict[str, Any],
    action_id: str,
) -> dict[str, Any]:
    return {
        "owner": RUN_OWNER,
        "schema_version": 1,
        "case_id": case_id,
        "run_id": run_id,
        "thread_id": thread_id,
        "action_id": action_id,
        "spec_hash": spec.get("spec_hash"),
        "spec": spec,
        "state": "prepared",
        "cancel_requested": False,
        "actually_cancelled": False,
        "created_at": time.time(),
        "updated_at": time.time(),
        "submit_attempts": 0,
        "side_effects": {
            "analyze_submitted": False,
            "export_written": False,
            "external_job_id": None,
            "submit_boundary_crossed": False,
        },
        "status_detail": None,
        "errors": [],
        "export_rel": None,
        "data_hash": None,
        "convergence": None,
        "mode_executed": None,
        "note": (
            "External solve facts live here, not in model checkpoints. "
            "unknown means reconcile before any retry submit."
        ),
    }


def _write_unlocked(workspace: Path, record: dict[str, Any]) -> str:
    case_id = str(record["case_id"])
    run_id = str(record["run_id"])
    if record.get("owner") != RUN_OWNER:
        raise PathSafetyError("refuse to save foreign solve run record")
    if record.get("state") not in RUN_STATES:
        raise ValueError(f"invalid run state: {record.get('state')!r}")
    rel = run_record_rel(case_id, run_id)
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record["updated_at"] = time.time()
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("owner") != RUN_OWNER:
            raise PathSafetyError(f"foreign run record at {rel}")
        if existing.get("case_id") != case_id or existing.get("run_id") != run_id:
            raise PathSafetyError("run record identity mismatch on save")
        replace_owned_pointer_file(
            path,
            record,
            owner_key=RUN_OWNER,
            expect_identity={"case_id": case_id, "run_id": run_id},
        )
    else:
        write_new_json_file(path, record)
    return rel.replace("\\", "/")


def save_run_record(
    workspace: Path,
    record: dict[str, Any],
    *,
    already_locked: bool = False,
) -> str:
    case_id = str(record["case_id"])
    run_id = str(record["run_id"])
    if already_locked:
        return _write_unlocked(workspace, record)
    with run_transaction(workspace, case_id, run_id):
        return _write_unlocked(workspace, record)


def load_run_record(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
) -> dict[str, Any] | None:
    rel = run_record_rel(case_id, run_id)
    path = resolve_under_workspace(workspace, rel)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("owner") != RUN_OWNER:
        raise PathSafetyError(f"foreign or invalid solve run record: {rel}")
    if data.get("case_id") != case_id or data.get("run_id") != run_id:
        raise PathSafetyError("solve run record identity mismatch")
    return data
