"""Unified SHA-256 and canonical JSON helpers (stdlib only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

_DEFAULT_CHUNK = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str, *, chunk_size: int = _DEFAULT_CHUNK) -> str:
    """Stream SHA-256 in positive-size chunks; raise for unreadable files."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file_optional(path: Path | str, *, chunk_size: int = _DEFAULT_CHUNK) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    return sha256_file(p, chunk_size=chunk_size)


def canonical_json(
    payload: Any,
    *,
    ensure_ascii: bool = False,
    compact: bool = True,
    default: Callable[..., Any] | None = None,
) -> str:
    kwargs: dict[str, Any] = {"sort_keys": True, "ensure_ascii": ensure_ascii}
    kwargs["separators"] = (",", ":") if compact else (", ", ": ")
    if default is not None:
        kwargs["default"] = default
    return json.dumps(payload, **kwargs)


def sha256_json(
    payload: Any,
    *,
    ensure_ascii: bool = False,
    compact: bool = True,
    default: Callable[..., Any] | None = None,
) -> str:
    return sha256_text(
        canonical_json(
            payload,
            ensure_ascii=ensure_ascii,
            compact=compact,
            default=default,
        )
    )
