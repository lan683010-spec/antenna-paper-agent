"""Conditional docling path: identity, pages, crash retry, table rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


def test_processing_version_keeps_pypdf_legacy_and_isolates_docling():
    from antenna_agent.rag.documents import PROCESSING_VERSION
    from antenna_agent.rag.processing_identity import (
        CHUNK_STRATEGY_LEGACY,
        CHUNK_STRATEGY_TABLE_ROWS,
        resolve_processing_version,
    )

    pypdf_v = resolve_processing_version(
        backend="pypdf", chunk_strategy=CHUNK_STRATEGY_LEGACY
    )
    assert pypdf_v == PROCESSING_VERSION

    d1 = resolve_processing_version(
        backend="docling",
        backend_version="2.150.1",
        chunk_strategy=CHUNK_STRATEGY_TABLE_ROWS,
        parse_options={"page_policy": "physical_prov_v1"},
    )
    d2 = resolve_processing_version(
        backend="docling",
        backend_version="2.150.1",
        chunk_strategy=CHUNK_STRATEGY_TABLE_ROWS,
        parse_options={"page_policy": "physical_prov_v1"},
    )
    assert d1 == d2
    assert d1 != PROCESSING_VERSION
    assert "docling" in d1
    assert "|" not in d1  # must stay a single evidence_id segment


def test_table_row_chunking_repeats_header_and_flags_oversized_row():
    from antenna_agent.rag.table_chunking import chunk_table_segment

    header = (
        "| Parameter | Values (mm) |\n"
        "|-----------|-------------|"
    )
    # Build many rows so the whole table exceeds 400 chars.
    rows = [f"| Width_{i} | {10 + i}.{i % 10}0 |" for i in range(40)]
    table = header + "\n" + "\n".join(rows)
    assert len(table) > 400
    pieces = chunk_table_segment(table, chunk_size_chars=400)
    assert len(pieces) >= 2
    for text, gaps in pieces:
        assert text.startswith("| Parameter | Values (mm) |")
        assert "|-----------|-------------|" in text
        assert "table_row_exceeds_chunk_size" not in gaps

    huge_row = "| " + ("x" * 500) + " | 1 |"
    oversized = header + "\n" + huge_row
    one = chunk_table_segment(oversized, chunk_size_chars=400)
    assert len(one) == 1
    assert "table_row_exceeds_chunk_size" in one[0][1]
    assert one[0][0].startswith("| Parameter | Values (mm) |")


def test_chunk_pages_table_strategy_keeps_header_with_rows():
    from antenna_agent.rag.documents import chunk_pages
    from antenna_agent.rag.processing_identity import CHUNK_STRATEGY_TABLE_ROWS

    rows = "\n".join(f"| p{i} | {i}.00 |" for i in range(30))
    page_text = (
        "Table-X Design Parameter for Proposed Antenna.\n\n"
        "| Parameter | Values (mm) |\n"
        "|-----------|-------------|\n"
        f"{rows}\n\n"
        "Following prose stays outside the table."
    )
    pages = [
        {
            "case_id": "C02",
            "doc_id": "paper",
            "source_hash": "abc" * 20,
            "page": 4,
            "text": page_text,
            "extraction_method": "docling",
            "gaps": [],
        }
    ]
    chunks = chunk_pages(
        pages,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        processing_version="test+docling+tablerows",
        chunk_strategy=CHUNK_STRATEGY_TABLE_ROWS,
    )
    table_chunks = [c for c in chunks if "| Parameter | Values (mm) |" in c.text]
    assert table_chunks
    assert all("|-----------|-------------|" in c.text for c in table_chunks)
    assert all(c.processing_version == "test+docling+tablerows" for c in chunks)


def test_worker_page_helpers_missing_and_multi(monkeypatch):
    from antenna_agent.rag import _docling_worker as worker

    class Prov:
        def __init__(self, page_no):
            self.page_no = page_no

    class Item:
        def __init__(self, text, pages):
            self.text = text
            self.prov = [Prov(p) for p in pages]

    assert worker._item_pages(Item("a", [])) == []
    assert worker._item_pages(Item("a", [2, 2, 3])) == [2, 3]


def test_classify_native_crash_and_no_retry_for_config_error():
    from antenna_agent.rag.parsers import classify_worker_failure

    assert classify_worker_failure(returncode=3221225477, produced_output=False) == "native_crash"
    assert classify_worker_failure(returncode=0xC0000005, produced_output=True) == "native_crash"
    assert classify_worker_failure(returncode=1, produced_output=True) == "worker_error"
    assert classify_worker_failure(returncode=0, produced_output=True) == "exit_ok_with_file"
    assert classify_worker_failure(returncode=0, produced_output=False) == "missing_output"


def test_docling_native_crash_retries_once_then_succeeds(make_workspace, tmp_path, monkeypatch):
    from antenna_agent.rag import parsers as parsers_mod

    ws = make_workspace(name="docling_retry_ok", seed_examples=False)
    pdf = ws / "cases" / "X" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 minimal")
    monkeypatch.setattr(parsers_mod, "docling_python", lambda: sys.executable)
    monkeypatch.setattr(
        parsers_mod,
        "backend_status",
        lambda: {"docling": {"usable": True, "python": sys.executable, "installed": True, "note": "test"}},
    )

    calls = {"n": 0}
    def fake_runner(**kwargs):
        calls["n"] += 1
        out_path: Path = kwargs["out_path"]
        if calls["n"] == 1:
            return {
                "returncode": 3221225477,
                "category": "native_crash",
                "elapsed_ms": 10,
                "stdout": "",
                "stderr": "access violation",
                "produced_output": False,
                "error": None,
            }
        payload = {
            "ok": True,
            "docling_version": "2.150.1",
            "gaps": [],
            "pages": [
                {
                    "page": 1,
                    "page_span": [1],
                    "page_verified": True,
                    "text": "hello table",
                    "gaps": [],
                }
            ],
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return {
            "returncode": 0,
            "category": "completed_with_payload",
            "elapsed_ms": 12,
            "stdout": "",
            "stderr": "",
            "produced_output": True,
            "error": None,
        }

    pages = parsers_mod._load_with_docling(
        ws,
        "cases/X/paper.pdf",
        case_id="X",
        doc_id="d",
        _worker_runner=fake_runner,
    )
    assert calls["n"] == 2
    assert pages[0]["text"] == "hello table"
    assert pages[0]["extraction_method"] == "docling"
    assert len(pages[0]["parser_attempts"]) == 2


def test_docling_native_crash_twice_fails_without_pypdf_fallback(make_workspace, monkeypatch):
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.parsers import ParserUnavailable

    ws = make_workspace(name="docling_retry_fail", seed_examples=False)
    pdf = ws / "cases" / "X" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 minimal")
    monkeypatch.setattr(parsers_mod, "docling_python", lambda: sys.executable)
    monkeypatch.setattr(
        parsers_mod,
        "backend_status",
        lambda: {"docling": {"usable": True, "python": sys.executable, "installed": True, "note": "test"}},
    )

    calls = {"n": 0}
    def always_crash(**kwargs):
        calls["n"] += 1
        return {
            "returncode": 3221225477,
            "category": "native_crash",
            "elapsed_ms": 5,
            "stdout": "",
            "stderr": "boom",
            "produced_output": False,
            "error": None,
        }

    with pytest.raises(ParserUnavailable) as excinfo:
        parsers_mod._load_with_docling(
            ws,
            "cases/X/paper.pdf",
            case_id="X",
            doc_id="d",
            _worker_runner=always_crash,
        )
    assert calls["n"] == 2
    assert "native_crash" in str(excinfo.value)
    assert "pypdf" not in str(excinfo.value).lower() or "unaffected" in str(excinfo.value).lower()


def test_docling_config_error_is_not_retried(make_workspace, monkeypatch):
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.parsers import ParserUnavailable

    ws = make_workspace(name="docling_no_retry_cfg", seed_examples=False)
    pdf = ws / "cases" / "X" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 minimal")
    monkeypatch.setattr(parsers_mod, "docling_python", lambda: sys.executable)
    monkeypatch.setattr(
        parsers_mod,
        "backend_status",
        lambda: {"docling": {"usable": True, "python": sys.executable, "installed": True, "note": "test"}},
    )
    calls = {"n": 0}
    def cfg_error(**kwargs):
        calls["n"] += 1
        return {
            "returncode": 2,
            "category": "worker_error",
            "elapsed_ms": 3,
            "stdout": "",
            "stderr": "bad config",
            "produced_output": False,
            "error": None,
        }

    with pytest.raises(ParserUnavailable):
        parsers_mod._load_with_docling(
            ws,
            "cases/X/paper.pdf",
            case_id="X",
            doc_id="d",
            _worker_runner=cfg_error,
        )
    assert calls["n"] == 1


def test_inspect_docling_images_unsupported(monkeypatch, make_workspace):
    from antenna_agent.rag import parsers as parsers_mod

    ws = make_workspace(name="inspect_images", seed_examples=False)
    pdf = ws / "cases" / "X" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 minimal")

    def fake_load(*args, **kwargs):
        return [
            {
                "page": 1,
                "text": "abc",
                "extraction_method": "docling",
                "gaps": [],
                "page_verified": True,
                "page_span": [1],
            }
        ]

    monkeypatch.setattr(parsers_mod, "load_document_pages", fake_load)
    report = parsers_mod.inspect_document(ws, "cases/X/paper.pdf", parser="docling")
    assert report["ok"] is True
    assert report["pages_with_images"] is None
    assert report["images_status"] == "unsupported"


def test_index_docs_docling_identity_differs_from_pypdf(make_workspace, monkeypatch):
    from antenna_agent.cli import main
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.documents import PROCESSING_VERSION

    ws = make_workspace(name="idx_identity", seed_examples=False)
    pdf = ws / "cases" / "C02" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 minimal")

    def fake_docling(workspace, relative_path, *, case_id, doc_id, parser="auto"):
        if parser == "docling":
            return [
                {
                    "case_id": case_id,
                    "doc_id": doc_id,
                    "source_hash": "f" * 64,
                    "page": 1,
                    "text": (
                        "| Parameter | Values (mm) |\n"
                        "|-----------|-------------|\n"
                        "| Width of patch (w) | 11.60 |\n"
                        "body text about antenna"
                    ),
                    "extraction_method": "docling",
                    "gaps": [],
                    "docling_version": "2.150.1",
                    "page_verified": True,
                    "page_span": [1],
                }
            ]
        from antenna_agent.rag.documents import load_text_pages

        # unused
        raise AssertionError(parser)

    monkeypatch.setattr(parsers_mod, "load_document_pages", fake_docling)
    # Also patch where cli imports from
    import antenna_agent.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_cmd_index", cli_mod._cmd_index)
    # Patch the symbol used inside _cmd_index via its import path by stubbing module attr
    monkeypatch.setattr(
        "antenna_agent.rag.parsers.load_document_pages",
        fake_docling,
    )

    code = main(
        [
            "index-docs",
            "--workspace",
            str(ws),
            "--case-id",
            "C02",
            "--source",
            "cases/C02/paper.pdf",
            "--doc-id",
            "C02_paper",
            "--parser",
            "docling",
        ]
    )
    assert code == 0
    pointer = json.loads(
        (ws / "reports/development/chunks" / "C02__371e0b6ba48a5ff4" / "current.json").read_text(
            encoding="utf-8"
        )
        if (ws / "reports/development/chunks" / "C02__371e0b6ba48a5ff4" / "current.json").is_file()
        else "{}"
    )
    # Locate any current pointer under chunks
    pointers = list((ws / "reports/development/chunks").glob("*/current.json"))
    assert pointers
    pointer = json.loads(pointers[0].read_text(encoding="utf-8"))
    manifest = json.loads((ws / pointer["manifest_rel"]).read_text(encoding="utf-8"))
    assert manifest["processing_version"] != PROCESSING_VERSION
    assert "docling" in manifest["processing_version"]
    assert all(c["processing_version"] == manifest["processing_version"] for c in manifest["chunks"])
    assert all(
        c["evidence_id"].split("|")[5] == manifest["processing_version"]
        for c in manifest["chunks"]
    )


def test_unverified_page_zero_is_not_pretended_verified():
    from antenna_agent.rag.documents import chunk_pages
    from antenna_agent.rag.processing_identity import CHUNK_STRATEGY_TABLE_ROWS

    pages = [
        {
            "case_id": "C02",
            "doc_id": "paper",
            "source_hash": "a" * 64,
            "page": 0,
            "text": "orphan text without provenance",
            "extraction_method": "docling",
            "gaps": ["page_provenance_missing"],
            "page_verified": False,
        }
    ]
    chunks = chunk_pages(
        pages,
        processing_version="test+unverified",
        chunk_strategy=CHUNK_STRATEGY_TABLE_ROWS,
    )
    assert chunks
    assert chunks[0].page == 0
    assert "physical_page_unverified" in chunks[0].gaps
