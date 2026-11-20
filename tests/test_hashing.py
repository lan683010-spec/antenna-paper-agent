"""V1/V2/V3 byte-stable hashing and file helpers."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import pytest

from antenna_agent.hashing import (
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_file_optional,
    sha256_json,
    sha256_text,
)
from antenna_agent.hfss.copy_guard import sha256_file as copy_guard_sha256_file


def test_v1_compact_utf8_matches_legacy():
    payload = {"标签": "天線", "n": 1}
    legacy = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert canonical_json(payload) == legacy
    assert sha256_json(payload) == hashlib.sha256(legacy.encode()).hexdigest()


def test_v2_spaced_utf8_matches_legacy():
    payload = {"几何": {"长": 1.0}, "enabled": True}
    legacy = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    assert canonical_json(payload, compact=False) == legacy
    assert sha256_json(payload, compact=False) == hashlib.sha256(legacy.encode()).hexdigest()


def test_v3_compact_ascii_default_str():
    payload = {"几何": {"路径": Path("设计.json"), "长度": Decimal("1.20")}, "备注": "📐"}
    legacy = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    assert canonical_json(payload, ensure_ascii=True, default=str) == legacy
    assert sha256_json(payload, ensure_ascii=True, default=str) == hashlib.sha256(legacy.encode()).hexdigest()


def test_large_file_chunked_matches_read_bytes(tmp_path: Path):
    p = tmp_path / "big.bin"
    p.write_bytes(b"abcd" * (512 * 1024))
    assert sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_sha256_file_refuses_nonpositive_chunks(tmp_path: Path, chunk_size: int):
    path = tmp_path / "nonempty.bin"
    path.write_bytes(b"data")
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        sha256_file(path, chunk_size=chunk_size)


def test_sha256_file_missing_and_directory_semantics(tmp_path: Path):
    from antenna_agent.inventory import sha256_file as inventory_sha256_file
    from antenna_agent.rag.documents import sha256_file as rag_sha256_file

    missing = tmp_path / "missing.bin"
    for optional in (sha256_file_optional, copy_guard_sha256_file):
        assert optional(missing) is None
        assert optional(tmp_path) is None
    for required in (sha256_file, inventory_sha256_file, rag_sha256_file):
        with pytest.raises(FileNotFoundError):
            required(missing)
        with pytest.raises(OSError):
            required(tmp_path)


def test_sha256_text_bytes():
    assert sha256_text("hi") == sha256_bytes(b"hi")
