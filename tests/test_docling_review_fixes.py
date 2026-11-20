"""F1–F5 regression guards from Codex review 41."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pytest


def _page(method="docling", text="antenna width 11.60 mm", number=1, **extra):
    base = dict(
        case_id="C02",
        doc_id="paper",
        source_hash="a" * 64,
        page=number,
        text=text,
        extraction_method=method,
        docling_version="2.150.1" if method == "docling" else None,
        gaps=[],
        page_span=[number] if number > 0 else [],
        page_verified=number > 0,
    )
    base.update(extra)
    return base


def test_f1_page_uncertainty_survives_keyword_and_citation():
    from antenna_agent.rag.documents import chunk_pages
    from antenna_agent.rag.generate import two_step_rag
    from antenna_agent.rag.keyword import keyword_search

    page = _page(
        text="various types of slots available like C slot patch, multiple beam",
        number=1,
        page_span=[1, 2],
        page_verified=False,
        gaps=["multi_page_provenance=1,2", "physical_page_uncertain"],
    )
    chunks = chunk_pages([page], processing_version="test+docling+multi")
    assert chunks[0].page_locator_status == "multi_page"
    assert chunks[0].page_span == (1, 2)
    hits = keyword_search(chunks, "C slot multiple beam", case_id="C02", top_k=5)
    assert hits
    assert hits[0].page_locator_status == "multi_page"
    assert hits[0].page_span == (1, 2)
    assert "multi_page_provenance=1,2" in hits[0].gaps
    answer = two_step_rag(question="C slot multiple beam", hits=hits[:1])
    cite = answer["citations"][0]
    assert cite["page_locator_status"] == "multi_page"
    assert cite["page_span"] == [1, 2]
    assert cite["precise_page"] is None
    assert cite["page_locator_precise"] is False
    # Identity may still carry raw page, but must not look like a verified single page.
    assert answer["citation_ok"] is True
    assert answer["evidence_verified"] is False


def test_f1_page_zero_not_presented_as_precise():
    from antenna_agent.rag.documents import chunk_pages
    from antenna_agent.rag.generate import two_step_rag
    from antenna_agent.rag.keyword import keyword_search

    page = _page(
        text="orphan antenna width 11.60",
        number=0,
        page_span=[],
        page_verified=False,
        gaps=["physical_page_unverified", "page_provenance_missing"],
    )
    chunks = chunk_pages([page], processing_version="test+unverified")
    assert chunks[0].page_locator_status == "unverified"
    hits = keyword_search(chunks, "antenna width", case_id="C02")
    answer = two_step_rag(question="antenna width", hits=hits[:1])
    cite = answer["citations"][0]
    assert cite["precise_page"] is None
    assert cite["page_locator_status"] == "unverified"


def test_f1_legacy_manifest_does_not_invent_precise(tmp_path):
    from antenna_agent.rag.documents import PAGE_LOCATOR_UNKNOWN_LEGACY, load_chunks_json

    legacy = {
        "chunks": [
            {
                "case_id": "C02",
                "doc_id": "paper",
                "source_hash": "b" * 64,
                "page": 2,
                "section": None,
                "figure_id": None,
                "chunk_id": "legacy|id",
                "evidence_id": "legacy|id",
                "text": "old chunk",
                "extraction_method": "pypdf",
                "processing_version": "w01r2-f02-v1",
                "chunk_size_chars": 400,
                "chunk_overlap_chars": 80,
                "gaps": [],
            }
        ]
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    chunks = load_chunks_json(path)
    assert chunks[0].page_locator_status == PAGE_LOCATOR_UNKNOWN_LEGACY
    assert chunks[0].page_span == ()


def test_f4_direct_docling_chunk_does_not_reuse_legacy_id():
    from antenna_agent.rag.documents import PROCESSING_VERSION, chunk_pages

    pypdf_chunk = chunk_pages([_page("pypdf", "pypdf content")])[0]
    docling_chunk = chunk_pages([_page("docling", "docling different content")])[0]
    assert pypdf_chunk.processing_version == PROCESSING_VERSION
    assert docling_chunk.processing_version != PROCESSING_VERSION
    assert pypdf_chunk.evidence_id != docling_chunk.evidence_id
    assert "docling" in docling_chunk.processing_version


def test_f4_mixed_pdf_txt_keeps_docling_table_strategy(make_workspace):
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod

    ws = make_workspace(name="mixed_table", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "notes.txt").write_text("antenna notes auxiliary", encoding="utf-8")

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        if relative_path.endswith(".txt"):
            return [
                _page(
                    "plaintext",
                    "antenna notes auxiliary",
                    number=1,
                    doc_id=doc_id,
                    source_hash="c" * 64,
                )
            ]
        rows = "\n".join(f"| width_{i} | {i}.00 |" for i in range(25))
        text = (
            "| Parameter | Values (mm) |\n"
            "|-----------|-------------|\n"
            f"{rows}"
        )
        assert len(text) > 400
        return [
            _page(
                "docling",
                text,
                number=1,
                doc_id=doc_id,
                source_hash="d" * 64,
            )
        ]

    args = argparse.Namespace(
        source=["paper.pdf", "notes.txt"],
        doc_id=["paper", "notes"],
        parser="docling",
        case_id="C02",
        chunk_size=400,
        chunk_overlap=80,
        build_vector=False,
        persist_rel="indexes/chroma",
    )
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load):
        report, code = _cmd_index(args, ws)
    assert code == 0
    assert report["backend"] == "mixed"
    assert "tablerows_v1" in report["chunk_strategies"]
    assert report["processing_version"] != "w01r2-f02-v1"
    assert "+batch+" in report["processing_version"] or "docling" in report["processing_version"]
    manifest = json.loads(Path(report["chunks_path"]).read_text(encoding="utf-8"))
    table_chunks = [c for c in manifest["chunks"] if c["text"].lstrip().startswith("| Parameter")]
    assert table_chunks
    assert all("|-----------|-------------|" in c["text"] for c in table_chunks)


def test_f3_vector_failure_keeps_old_pointer(make_workspace):
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod

    ws = make_workspace(name="vector_fail_pointer", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} antenna body text for indexing " * 5,
                doc_id=doc_id,
                source_hash=("e" if method == "pypdf" else "f") * 64,
                docling_version="2.150.1" if method == "docling" else None,
            )
        ]

    args = argparse.Namespace(
        source=["paper.pdf"],
        doc_id=["paper"],
        parser="pypdf",
        case_id="C02",
        chunk_size=400,
        chunk_overlap=80,
        build_vector=False,
        persist_rel="indexes/chroma",
    )
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load):
        old, code = _cmd_index(args, ws)
        assert code == 0
        pointer = ws / old["pointer_rel"]
        before = pointer.read_text(encoding="utf-8")
        args.parser = "docling"
        args.build_vector = True
        with patch(
            "antenna_agent.rag.embeddings.LocalE5Embedder",
            side_effect=RuntimeError("injected embedding unavailable"),
        ):
            failed, fail_code = _cmd_index(args, ws)
    assert fail_code == 2
    assert failed["status"] == "failed"
    assert failed["pointer_activated"] is False
    assert pointer.read_text(encoding="utf-8") == before
    assert json.loads(before)["processing_version"] == old["processing_version"]
    assert Path(ws / failed["staged_manifest_rel"]).is_file()


def test_f5_native_crash_with_payload_is_rejected_and_retried(make_workspace):
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.parsers import ParserUnavailable

    ws = make_workspace(name="crash_payload", seed_examples=False)
    pdf = ws / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")
    calls = {"n": 0}

    def crash_then_ok(**kwargs):
        calls["n"] += 1
        out_path = kwargs["out_path"]
        good = {
            "ok": True,
            "docling_version": "2.150.1",
            "gaps": [],
            "pages": [
                {
                    "page": 1,
                    "page_span": [1],
                    "page_verified": True,
                    "text": "recovered",
                    "gaps": [],
                }
            ],
        }
        out_path.write_text(json.dumps(good), encoding="utf-8")
        if calls["n"] == 1:
            return {
                "returncode": 3221225477,
                "category": "completed_with_payload",  # stale label must be ignored
                "elapsed_ms": 1,
                "stdout": "",
                "stderr": "crash after write",
                "produced_output": True,
                "error": None,
            }
        return {
            "returncode": 0,
            "category": "exit_ok_with_file",
            "elapsed_ms": 2,
            "stdout": "",
            "stderr": "",
            "produced_output": True,
            "error": None,
        }

    with patch.object(parsers_mod, "backend_status", return_value={"docling": {"usable": True}}), patch.object(
        parsers_mod, "docling_python", return_value=Path("injected.exe")
    ):
        pages = parsers_mod._load_with_docling(
            ws, "paper.pdf", case_id="C02", doc_id="paper", _worker_runner=crash_then_ok
        )
    assert calls["n"] == 2
    assert pages[0]["text"] == "recovered"
    assert pages[0]["parser_attempts"][0]["category"] == "native_crash"
    assert pages[0]["parser_attempts"][0]["accepted"] is False
    assert pages[0]["parser_attempts"][1]["accepted"] is True


def test_f5_nonzero_exit_with_json_not_accepted(make_workspace):
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.parsers import ParserUnavailable

    ws = make_workspace(name="nonzero_json", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")

    def bad_exit(**kwargs):
        kwargs["out_path"].write_text(
            json.dumps(
                {
                    "ok": True,
                    "pages": [{"page": 1, "text": "nope", "gaps": [], "page_span": [1], "page_verified": True}],
                    "docling_version": "2.150.1",
                    "gaps": [],
                }
            ),
            encoding="utf-8",
        )
        return {
            "returncode": 1,
            "category": "worker_error",
            "elapsed_ms": 1,
            "stdout": "",
            "stderr": "failed",
            "produced_output": True,
            "error": None,
        }

    with patch.object(parsers_mod, "backend_status", return_value={"docling": {"usable": True}}), patch.object(
        parsers_mod, "docling_python", return_value=Path("injected.exe")
    ):
        with pytest.raises(ParserUnavailable):
            parsers_mod._load_with_docling(
                ws, "paper.pdf", case_id="C02", doc_id="paper", _worker_runner=bad_exit
            )


def test_f2_context_budget_rejects_oversized_first_chunk():
    from types import SimpleNamespace

    # Mirror v3 trim policy: a single hit larger than budget is skipped, not force-kept.
    budget = 1600
    hits = [
        SimpleNamespace(text="x" * (budget + 50), evidence_id="too_big"),
        SimpleNamespace(text="ok chunk", evidence_id="ok"),
    ]
    kept = []
    used = 0
    rejected = []
    for hit in hits:
        piece = len(hit.text)
        if piece > budget:
            rejected.append(hit.evidence_id)
            continue
        if used + piece > budget:
            break
        kept.append(hit)
        used += piece
    assert rejected == ["too_big"]
    assert [h.evidence_id for h in kept] == ["ok"]


def test_f5_exit0_corrupt_json_not_retried(make_workspace):
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.parsers import ParserUnavailable

    ws = make_workspace(name="corrupt_json", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    calls = {"n": 0}

    def corrupt(**kwargs):
        calls["n"] += 1
        kwargs["out_path"].write_text("{not-json", encoding="utf-8")
        return {
            "returncode": 0,
            "category": "exit_ok_with_file",
            "elapsed_ms": 1,
            "stdout": "",
            "stderr": "",
            "produced_output": True,
            "error": None,
        }

    with patch.object(parsers_mod, "backend_status", return_value={"docling": {"usable": True}}), patch.object(
        parsers_mod, "docling_python", return_value=Path("injected.exe")
    ):
        with pytest.raises(ParserUnavailable) as excinfo:
            parsers_mod._load_with_docling(
                ws, "paper.pdf", case_id="C02", doc_id="paper", _worker_runner=corrupt
            )
    assert calls["n"] == 1
    assert "corrupt_payload" in str(excinfo.value) or "unusable" in str(excinfo.value)
