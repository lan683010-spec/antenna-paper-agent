"""Extraction backend registry: defaults unchanged, refusals explicit."""

from __future__ import annotations

import json

import pytest


def _docling_usable() -> bool:
    from antenna_agent.rag.parsers import backend_status

    return bool(backend_status().get("docling", {}).get("usable"))


def test_backend_status_declares_three_probes():
    from antenna_agent.rag.parsers import backend_status

    status = backend_status()
    assert set(status) == {"pypdf", "docling", "mineru"}
    assert status["pypdf"]["implemented"] is True
    assert status["pypdf"]["usable"] is True
    # docling has an adapter now; usability depends on the isolated env.
    assert status["docling"]["implemented"] is True
    # mineru is declared only and must never look usable.
    assert status["mineru"]["implemented"] is False
    assert status["mineru"]["usable"] is False


def test_auto_resolves_by_suffix():
    from antenna_agent.rag.parsers import resolve_backend

    assert resolve_backend("auto", suffix=".pdf") == "pypdf"
    assert resolve_backend("auto", suffix=".txt") == "plaintext"
    assert resolve_backend("auto", suffix=".md") == "plaintext"
    # A pdf backend on plaintext falls back to the honest loader.
    assert resolve_backend("pypdf", suffix=".txt") == "plaintext"
    assert resolve_backend("docling", suffix=".txt") == "plaintext"


def test_unknown_parser_is_rejected():
    from antenna_agent.rag.parsers import resolve_backend

    with pytest.raises(ValueError):
        resolve_backend("magic", suffix=".pdf")


def test_unimplemented_backend_refuses_without_fallback(make_workspace):
    from antenna_agent.rag.parsers import ParserUnavailable, load_document_pages

    ws = make_workspace(name="parsers_refuse", seed_examples=False)
    pdf = ws / "cases" / "X" / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 placeholder")

    with pytest.raises(ParserUnavailable) as excinfo:
        load_document_pages(
            ws, "cases/X/paper.pdf", case_id="X", doc_id="d", parser="mineru"
        )
    assert "not available" in str(excinfo.value)


def test_inspect_document_counts_plaintext(make_workspace):
    from antenna_agent.rag.parsers import inspect_document

    ws = make_workspace(name="parsers_inspect", seed_examples=False)
    paper = ws / "cases" / "X" / "paper_en.txt"
    paper.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("a" * 10 + "\n---PAGE---\n" + "b" * 5, encoding="utf-8")

    report = inspect_document(ws, "cases/X/paper_en.txt")
    assert report["ok"] is True
    assert report["backend"] == "plaintext"
    assert report["pages"] == 2
    assert report["chars_total"] == 15
    assert report["empty_pages"] == []


def test_inspect_document_missing_source(make_workspace):
    from antenna_agent.rag.parsers import inspect_document

    ws = make_workspace(name="parsers_missing", seed_examples=False)
    report = inspect_document(ws, "cases/X/nope.txt")
    assert report["ok"] is False


def test_index_docs_reports_parser_and_methods(make_workspace):
    from antenna_agent.cli import main

    ws = make_workspace(name="parsers_index")
    pdf = ws / "config" / "examples" / "cases" / "case_alpha" / "synthetic_alpha.pdf"
    if not pdf.is_file():
        pytest.skip("synthetic_alpha.pdf fixture not present")

    code = main(
        [
            "index-docs",
            "--workspace",
            str(ws),
            "--case-id",
            "case_alpha",
            "--source",
            "config/examples/cases/case_alpha/synthetic_alpha.pdf",
            "--doc-id",
            "alpha_paper",
            "--parser",
            "pypdf",
        ]
    )
    assert code == 0
    pointer = ws / "reports/development/chunks"
    manifests = list(pointer.glob("*/current.json"))
    assert manifests, "index-docs should write a chunk pointer"
    rel = json.loads(manifests[0].read_text(encoding="utf-8"))["manifest_rel"]
    data = json.loads((ws / rel).read_text(encoding="utf-8"))
    assert data["chunks"]
    assert {c["extraction_method"] for c in data["chunks"]} == {"pypdf"}


@pytest.mark.skipif(not _docling_usable(), reason="docling isolated env not available")
def test_docling_extracts_pdf_pages(make_workspace):
    from antenna_agent.rag.parsers import load_document_pages

    ws = make_workspace(name="parsers_docling")
    pdf = ws / "config" / "examples" / "cases" / "case_alpha" / "synthetic_alpha.pdf"
    if not pdf.is_file():
        pytest.skip("synthetic_alpha.pdf fixture not present")

    pages = load_document_pages(
        ws,
        "config/examples/cases/case_alpha/synthetic_alpha.pdf",
        case_id="case_alpha",
        doc_id="alpha_paper",
        parser="docling",
    )
    assert pages
    assert {p["extraction_method"] for p in pages} == {"docling"}
    assert all(p["page"] >= 1 for p in pages)
    assert all(isinstance(p["text"], str) for p in pages)
    assert all(p["source_hash"] for p in pages)
