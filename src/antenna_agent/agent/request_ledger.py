"""Durable HTTP request attempt ledger (no secrets; not exactly-once network)."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.rag.resource_id import stable_token
from antenna_agent.report_io import ExclusiveFileLock, write_new_json_file, replace_owned_pointer_file

LEDGER_OWNER = "antenna_agent.request_ledger"


def default_ledger_rel(thread_id: str) -> str:
    token = stable_token(thread_id, prefix_len=24, hash_len=16)
    return f"reports/development/agent_request_ledgers/{token}.json"


def _empty_ledger(thread_id: str) -> dict[str, Any]:
    return {
        "owner": LEDGER_OWNER,
        "thread_id": thread_id,
        "http_attempts": 0,
        "model_rounds": 0,
        "operations": [],
        "usage_unknown_history": False,
        "pending_operation_ids": [],
        "note": (
            "Ledger records prepare/attempted/completed/unknown states. "
            "It does not guarantee exactly-once network delivery."
        ),
    }


def load_ledger(workspace: Path, thread_id: str) -> dict[str, Any] | None:
    rel = default_ledger_rel(thread_id)
    path = resolve_under_workspace(workspace, rel)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("owner") != LEDGER_OWNER:
        raise PathSafetyError(f"foreign or invalid request ledger: {path}")
    if data.get("thread_id") != thread_id:
        raise PathSafetyError("ledger thread_id mismatch")
    return data


def load_or_create_ledger(workspace: Path, thread_id: str) -> dict[str, Any]:
    existing = load_ledger(workspace, thread_id)
    if existing is not None:
        return existing
    payload = _empty_ledger(thread_id)
    path = resolve_under_workspace(workspace, default_ledger_rel(thread_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(path, payload)
    return payload


def save_ledger(workspace: Path, ledger: dict[str, Any]) -> Path:
    """Atomically persist ledger (replace-owned or create). Flushes to disk."""
    thread_id = str(ledger["thread_id"])
    rel = default_ledger_rel(thread_id)
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        replace_owned_pointer_file(
            path,
            ledger,
            owner_key=LEDGER_OWNER,
            expect_identity={"thread_id": thread_id},
        )
    else:
        write_new_json_file(path, ledger)
    # Best-effort durability for crash/os._exit scenarios after this return.
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    return path


def pending_operations(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        op
        for op in (ledger.get("operations") or [])
        if op.get("state") in {"prepared", "attempted"}
    ]


def reconcile_http_attempts(
    *,
    checkpoint_http: int | None,
    ledger: dict[str, Any] | None,
) -> dict[str, Any]:
    """Ledger is authoritative for HTTP attempts / unknown history when present."""
    cp = int(checkpoint_http or 0)
    if ledger is None:
        return {
            "http_attempts": cp,
            "usage_unknown_history": False,
            "pending": [],
            "source": "checkpoint_only",
            "note": "no ledger on disk",
        }
    ledger_http = int(ledger.get("http_attempts") or 0)
    pending = pending_operations(ledger)
    # Never let an older checkpoint erase a newer durable ledger count.
    http = max(cp, ledger_http)
    return {
        "http_attempts": http,
        "usage_unknown_history": bool(ledger.get("usage_unknown_history")),
        "pending": pending,
        "source": "ledger_authoritative",
        "ledger_http_attempts": ledger_http,
        "checkpoint_http_attempts": cp,
    }


class RequestLedgerSession:
    """Thread-scoped ledger writer; persists after every state transition."""

    def __init__(self, workspace: Path, thread_id: str) -> None:
        self.workspace = workspace
        self.thread_id = thread_id
        self._lock = ExclusiveFileLock(
            resolve_under_workspace(workspace, default_ledger_rel(thread_id) + ".lock")
        )
        self.ledger: dict[str, Any] | None = None
        self._lock_held = False

    def __enter__(self) -> RequestLedgerSession:
        self._lock.acquire()
        self._lock_held = True
        self.ledger = load_or_create_ledger(self.workspace, self.thread_id)
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self.ledger is not None:
                self._persist()
        finally:
            if self._lock_held:
                self._lock.release()
                self._lock_held = False

    def _persist(self) -> None:
        assert self.ledger is not None
        save_ledger(self.workspace, self.ledger)

    def begin_operation(self, *, kind: str, summary: dict[str, Any] | None = None) -> str:
        assert self.ledger is not None
        op_id = f"op_{uuid.uuid4().hex[:16]}"
        self.ledger["operations"].append(
            {
                "operation_id": op_id,
                "kind": kind,
                "state": "prepared",
                "summary": summary or {},
                "started_at": time.time(),
                "finished_at": None,
                "http_attempts_delta": 0,
                "reserved_attempts": 0,
            }
        )
        pending = list(self.ledger.get("pending_operation_ids") or [])
        pending.append(op_id)
        self.ledger["pending_operation_ids"] = pending
        self._persist()
        return op_id

    def reserve_attempt(self, operation_id: str, *, count: int = 1) -> None:
        """Persist budget reservation BEFORE the HTTP send (crash-visible)."""
        assert self.ledger is not None
        if count < 1:
            return
        op = self._find(operation_id)
        op["state"] = "attempted"
        op["reserved_attempts"] = int(op.get("reserved_attempts") or 0) + count
        op["http_attempts_delta"] = int(op.get("http_attempts_delta") or 0) + count
        self.ledger["http_attempts"] = int(self.ledger.get("http_attempts") or 0) + count
        self._persist()

    def mark_attempted(self, operation_id: str, *, http_attempts_delta: int = 1) -> None:
        """Record additional attempts beyond those already reserved."""
        assert self.ledger is not None
        op = self._find(operation_id)
        op["state"] = "attempted"
        reserved = int(op.get("reserved_attempts") or 0)
        # If caller reports total attempts for the call, only add the unreserved remainder.
        if http_attempts_delta > reserved:
            extra = http_attempts_delta - reserved
            op["http_attempts_delta"] = int(op.get("http_attempts_delta") or 0) + extra
            self.ledger["http_attempts"] = int(self.ledger.get("http_attempts") or 0) + extra
            op["reserved_attempts"] = http_attempts_delta
        elif http_attempts_delta > 0 and reserved == 0:
            op["http_attempts_delta"] = int(op.get("http_attempts_delta") or 0) + http_attempts_delta
            self.ledger["http_attempts"] = int(self.ledger.get("http_attempts") or 0) + http_attempts_delta
            op["reserved_attempts"] = http_attempts_delta
        self._persist()

    def mark_completed(self, operation_id: str, *, result_summary: dict[str, Any] | None = None) -> None:
        assert self.ledger is not None
        op = self._find(operation_id)
        op["state"] = "completed"
        op["finished_at"] = time.time()
        if result_summary:
            op["result_summary"] = result_summary
        self._clear_pending(operation_id)
        self._persist()

    def mark_unknown(self, operation_id: str, *, reason: str) -> None:
        assert self.ledger is not None
        op = self._find(operation_id)
        op["state"] = "unknown"
        op["finished_at"] = time.time()
        op["unknown_reason"] = reason
        self.ledger["usage_unknown_history"] = True
        self._clear_pending(operation_id)
        self._persist()

    def bump_model_rounds(self, delta: int = 1) -> None:
        assert self.ledger is not None
        self.ledger["model_rounds"] = int(self.ledger.get("model_rounds") or 0) + delta
        self._persist()

    def http_attempts(self) -> int:
        assert self.ledger is not None
        return int(self.ledger.get("http_attempts") or 0)

    def _clear_pending(self, operation_id: str) -> None:
        assert self.ledger is not None
        pending = [
            x for x in (self.ledger.get("pending_operation_ids") or []) if x != operation_id
        ]
        self.ledger["pending_operation_ids"] = pending

    def _find(self, operation_id: str) -> dict[str, Any]:
        assert self.ledger is not None
        for op in self.ledger["operations"]:
            if op.get("operation_id") == operation_id:
                return op
        raise KeyError(operation_id)
