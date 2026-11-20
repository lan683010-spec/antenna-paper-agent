"""Publish consistency guards: block silent mixed chunk/vector revisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.rag.resource_id import chunk_case_dir_rel, chunk_pointer_rel
from antenna_agent.report_io import write_new_json_file

PUBLISH_BLOCK_OWNER = "antenna_agent.publish_consistency"


def publish_block_rel(case_id: str) -> str:
    return f"{chunk_case_dir_rel(case_id)}/publish_consistency.json"


def write_publish_block(
    *,
    workspace: Path,
    case_id: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist an explicit read/publish block for a case."""
    rel = publish_block_rel(case_id)
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "owner": PUBLISH_BLOCK_OWNER,
        "case_id": case_id,
        "blocked": True,
        "reason": reason,
        "details": details or {},
    }
    if path.exists():
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        write_new_json_file(path, payload)
    return payload


def clear_publish_block(*, workspace: Path, case_id: str) -> None:
    path = resolve_under_workspace(workspace, publish_block_rel(case_id))
    if path.is_file():
        path.unlink()


def read_publish_block(*, workspace: Path, case_id: str) -> dict[str, Any] | None:
    path = resolve_under_workspace(workspace, publish_block_rel(case_id))
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {
            "owner": PUBLISH_BLOCK_OWNER,
            "case_id": case_id,
            "blocked": True,
            "reason": "publish_consistency_file_unreadable",
        }
    if not isinstance(data, dict):
        return {
            "owner": PUBLISH_BLOCK_OWNER,
            "case_id": case_id,
            "blocked": True,
            "reason": "publish_consistency_file_invalid",
        }
    return data


def _chunk_processing_version(workspace: Path, case_id: str) -> str | None:
    pointer = resolve_under_workspace(workspace, chunk_pointer_rel(case_id))
    if not pointer.is_file():
        return None
    try:
        meta = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict) or meta.get("case_id") != case_id:
        return None
    value = meta.get("processing_version")
    return str(value) if value else None


def _vector_processing_version(
    workspace: Path, case_id: str, persist_rel: str
) -> str | None:
    from antenna_agent.rag.index import load_case_index_pointer

    try:
        meta = load_case_index_pointer(
            workspace=workspace, case_id=case_id, persist_rel=persist_rel
        )
    except Exception:  # noqa: BLE001
        return None
    key = meta.get("identity_key")
    if not isinstance(key, str) or not key:
        return None
    # identity_key is JSON; extract processing_version without inventing alignment.
    try:
        payload = json.loads(key)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("processing_version")
    return str(value) if value else None


def check_publish_consistency(
    *,
    workspace: Path,
    case_id: str,
    persist_rel: str | None = None,
    require_vector: bool = False,
) -> dict[str, Any]:
    """Return ok/blocked status for reading an indexed case.

    A persisted publish block always wins. When a vector pointer exists, its
    processing_version must match the active chunk pointer.
    """
    block = read_publish_block(workspace=workspace, case_id=case_id)
    if block and block.get("blocked"):
        return {
            "ok": False,
            "blocked": True,
            "reason": block.get("reason") or "publish_blocked",
            "block": block,
        }

    chunk_version = _chunk_processing_version(workspace, case_id)
    if persist_rel is None:
        return {
            "ok": True,
            "blocked": False,
            "chunk_processing_version": chunk_version,
            "vector_processing_version": None,
        }

    vector_version = _vector_processing_version(workspace, case_id, persist_rel)
    if vector_version is None:
        if require_vector:
            return {
                "ok": False,
                "blocked": True,
                "reason": "vector_pointer_missing",
                "chunk_processing_version": chunk_version,
                "vector_processing_version": None,
            }
        return {
            "ok": True,
            "blocked": False,
            "chunk_processing_version": chunk_version,
            "vector_processing_version": None,
        }

    if chunk_version is None:
        return {
            "ok": False,
            "blocked": True,
            "reason": "chunk_pointer_missing_while_vector_active",
            "chunk_processing_version": None,
            "vector_processing_version": vector_version,
        }

    if chunk_version != vector_version:
        return {
            "ok": False,
            "blocked": True,
            "reason": "mixed_chunk_vector_processing_version",
            "chunk_processing_version": chunk_version,
            "vector_processing_version": vector_version,
        }

    return {
        "ok": True,
        "blocked": False,
        "chunk_processing_version": chunk_version,
        "vector_processing_version": vector_version,
    }
