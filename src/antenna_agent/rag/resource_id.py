"""Stable resource identity keys that resist sanitize/truncate collisions.

Hash inputs are always the original strings (case_id, persist_rel), never the
human-readable sanitized prefix alone.
"""

from __future__ import annotations

import re

from antenna_agent.hashing import sha256_text
from pathlib import Path


def sha256_hex(text: str) -> str:
    return sha256_text(text)


def stable_token(raw: str, *, prefix_len: int = 24, hash_len: int = 16) -> str:
    """Readable short prefix + hash of the original raw value."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("identity raw value must be a non-empty string")
    digest = sha256_hex(raw)[:hash_len]
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_")
    if not prefix:
        prefix = "id"
    prefix = prefix[:prefix_len]
    return f"{prefix}__{digest}"


def normalize_persist_rel(persist_rel: str) -> str:
    """Canonical relative storage key (posix, no leading ./)."""
    if not isinstance(persist_rel, str) or not persist_rel.strip():
        raise ValueError("persist_rel must be a non-empty string")
    cleaned = persist_rel.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.strip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ValueError(f"invalid persist_rel: {persist_rel!r}")
    return cleaned


def storage_namespace_token(persist_rel: str) -> str:
    return sha256_hex(normalize_persist_rel(persist_rel))[:12]


def case_token(case_id: str) -> str:
    return stable_token(case_id)


def chunk_case_dir_rel(case_id: str) -> str:
    return f"reports/development/chunks/{case_token(case_id)}"


def chunk_pointer_rel(case_id: str) -> str:
    return f"{chunk_case_dir_rel(case_id)}/current.json"


def index_pointer_rel(case_id: str, persist_rel: str) -> str:
    ns = storage_namespace_token(persist_rel)
    return f"indexes/pointers/{ns}/current_{case_token(case_id)}.json"


def index_lock_rel(case_id: str, persist_rel: str) -> str:
    ns = storage_namespace_token(persist_rel)
    return f"indexes/pointers/{ns}/lock_{case_token(case_id)}.lock"


def collection_name(*, case_id: str, identity_key: str, build_id: str) -> str:
    """Chroma collection name with full-case hash (not truncated-only)."""
    case_digest = sha256_hex(case_id)[:12]
    ident_digest = sha256_hex(identity_key)[:12]
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", case_id).strip("_")[:16] or "case"
    build_short = re.sub(r"[^A-Za-z0-9]+", "", build_id)[:10]
    return f"aa_{prefix}_{case_digest}_{ident_digest}_{build_short}"
