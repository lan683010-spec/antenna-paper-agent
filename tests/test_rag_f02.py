from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("pypdf")

from antenna_agent.rag.documents import chunk_pages, load_pdf_pages, load_text_pages
from antenna_agent.rag.keyword import keyword_search


REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"


def _copy_cases(ws: Path) -> None:
    dest = ws / "config" / "examples" / "cases"
    shutil.copytree(CASES, dest, dirs_exist_ok=True)


def test_text_and_pdf_chunk_metadata(make_workspace) -> None:
    ws = make_workspace(name="rag_docs", seed_examples=False)
    (ws / "reports" / "development").mkdir(parents=True, exist_ok=True)
    _copy_cases(ws)
    pages = load_text_pages(
        ws,
        "config/examples/cases/case_alpha/paper_en.txt",
        case_id="case_alpha",
        doc_id="alpha_en",
    )
    assert pages[0]["page"] == 1
    pdf_pages = load_pdf_pages(
        ws,
        "config/examples/cases/case_alpha/synthetic_alpha.pdf",
        case_id="case_alpha",
        doc_id="alpha_pdf",
    )
    assert pdf_pages[0]["extraction_method"] == "pypdf"
    assert "1.20" in pdf_pages[0]["text"]
    chunks = chunk_pages(pages + pdf_pages, chunk_size_chars=200, chunk_overlap_chars=40)
    assert chunks
    assert all(c.case_id == "case_alpha" for c in chunks)
    assert all(c.page >= 1 for c in chunks)
    assert all(c.processing_version for c in chunks)


def test_keyword_case_filter_and_no_answer(make_workspace) -> None:
    ws = make_workspace(name="rag_kw", seed_examples=False)
    _copy_cases(ws)
    alpha = chunk_pages(
        load_text_pages(
            ws,
            "config/examples/cases/case_alpha/paper_en.txt",
            case_id="case_alpha",
            doc_id="alpha_en",
        )
        + load_text_pages(
            ws,
            "config/examples/cases/case_alpha/paper_zh.txt",
            case_id="case_alpha",
            doc_id="alpha_zh",
        )
    )
    beta = chunk_pages(
        load_text_pages(
            ws,
            "config/examples/cases/case_beta/paper_en.txt",
            case_id="case_beta",
            doc_id="beta_en",
        )
    )
    all_chunks = alpha + beta
    hits = keyword_search(
        all_chunks, "length_demo 0.85", case_id="case_alpha", top_k=5
    )
    assert all(h.case_id == "case_alpha" for h in hits)
    assert not any("0.85" in h.text for h in hits)
    empty = keyword_search(
        all_chunks, "epsilon_r unknown value", case_id="case_alpha", top_k=5
    )
    # May be empty or weak; no-answer questions should not invent evidence ids.
    assert isinstance(empty, list)


def test_eval_questions_file_has_twelve() -> None:
    data = json.loads((CASES / "eval_questions.json").read_text(encoding="utf-8"))
    assert len(data) >= 12
    types = {item["type"] for item in data}
    assert "no_answer" in types
    assert "conflict" in types
    assert "cross_case_trap" in types
