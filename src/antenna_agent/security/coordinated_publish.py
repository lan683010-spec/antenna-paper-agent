"""Dual pointer publish: preflight approvals before any active pointer change."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from antenna_agent.hashing import sha256_file
from antenna_agent.paths import resolve_under_workspace
from antenna_agent.rag.documents import current_pointer_relative
from antenna_agent.rag.index import case_index_pointer_rel, load_case_index_pointer
from antenna_agent.rag.resource_id import chunk_pointer_rel
from antenna_agent.security.approval import normalize_target, require_approval


@dataclass
class CoordinatedPublishSession:
    case_id: str
    persist_rel: str
    rollback_active: bool = False
    preflight_checked: frozenset[tuple[str, str]] = field(default_factory=frozenset)

_COORD_SESSION: contextvars.ContextVar[CoordinatedPublishSession | None] = contextvars.ContextVar(
    "coord_publish_session", default=None
)


def coordinated_rollback_active(op: str, target: str) -> bool:
    sess = _COORD_SESSION.get()
    if sess is None or not sess.rollback_active:
        return False
    pair = (op, normalize_target(target))
    return pair in sess.preflight_checked


@contextmanager
def coordinated_publish_session(
    *,
    case_id: str,
    persist_rel: str,
) -> Iterator[CoordinatedPublishSession]:
    sess = CoordinatedPublishSession(case_id=case_id, persist_rel=persist_rel)
    token = _COORD_SESSION.set(sess)
    try:
        yield sess
    finally:
        _COORD_SESSION.reset(token)


def mark_coordinated_rollback() -> None:
    sess = _COORD_SESSION.get()
    if sess is not None:
        sess.rollback_active = True


def _file_hash(path: Path) -> str:
    return f"sha256:{sha256_file(path)}"


def preflight_dual_pointer_publish(
    workspace: Path,
    *,
    case_id: str,
    persist_rel: str,
    chunk_content_hash: str,
    vector_content_hash: str,
) -> dict[str, Any]:
    """Validate all pointer replace approvals with consume=False before any switch."""
    chunk_rel = chunk_pointer_rel(case_id)
    chunk_path = resolve_under_workspace(workspace, chunk_rel)
    vector_rel = case_index_pointer_rel(case_id, persist_rel)
    vector_path = resolve_under_workspace(workspace, vector_rel)

    checks: list[tuple[str, str, str | None, str | None]] = []

    if chunk_path.is_file():
        checks.append(
            (
                "replace_chunk_pointer",
                chunk_rel.replace("\\", "/"),
                _file_hash(chunk_path),
                chunk_content_hash,
            )
        )
    try:
        prior = load_case_index_pointer(
            workspace=workspace, case_id=case_id, persist_rel=persist_rel
        )
    except FileNotFoundError:
        prior = None
    if prior is not None and vector_path.is_file():
        checks.append(
            (
                "replace_index_pointer",
                vector_rel.replace("\\", "/"),
                _file_hash(vector_path),
                vector_content_hash,
            )
        )

    validated: set[tuple[str, str]] = set()
    for op, target, target_hash, content_hash in checks:
        out = require_approval(
            op,
            workspace=workspace,
            target=target,
            target_hash=target_hash,
            content_hash=content_hash,
            consume=False,
        )
        if not out.get("ok"):
            out["publish_preflight"] = True
            return out
        validated.add((op, normalize_target(target)))

    sess = _COORD_SESSION.get()
    if sess is not None:
        sess.preflight_checked = frozenset(validated)
    return {"ok": True, "checks": len(checks), "validated": list(validated)}