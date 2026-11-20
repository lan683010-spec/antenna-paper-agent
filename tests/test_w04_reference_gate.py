"""W04-A: same-page same-value different-symbol chunks must not bind."""

from __future__ import annotations

from types import SimpleNamespace

from antenna_agent.papers.evidence import (
    assignment_span_in_text,
    build_parameter_evidence_table,
    chunk_supports_row_occurrence,
)


def _pages(text: str):
    return [
        {
            "text": text,
            "page": 1,
            "case_id": "demo",
            "doc_id": "paper",
            "source_hash": "current_full_hash",
            "extraction_method": "synthetic",
            "gaps": [],
        }
    ]


def test_same_page_same_value_wrong_symbol_rejected():
    text = "d1 = 0.35 mm and d2 = 0.35 mm"
    wrong = SimpleNamespace(
        text="d2 = 0.35 mm",
        evidence_id="WRONG_SYMBOL_SAME_PAGE",
        case_id="demo",
        doc_id="paper",
        source_hash="current_full_hash",
        page=1,
    )
    row = build_parameter_evidence_table(
        _pages(text), case_id="demo", symbols=["d1"], chunks=[wrong]
    )["rows"][0]
    assert row["symbol"] == "d1"
    assert row["value"] == "0.35"
    assert "WRONG_SYMBOL_SAME_PAGE" not in row["evidence_ids"]
    for ref in row.get("evidence_refs") or []:
        assert ref.get("bound_symbol") == "d1"
        if ref.get("kind") == "chunk":
            assert "d2" not in str(ref.get("matched_assignment") or "")


def test_same_page_correct_symbol_accepted():
    text = "d1 = 0.35 mm and d2 = 0.35 mm"
    good = SimpleNamespace(
        text="d1 = 0.35 mm",
        evidence_id="RIGHT_SYMBOL_SPAN",
        case_id="demo",
        doc_id="paper",
        source_hash="current_full_hash",
        page=1,
    )
    row = build_parameter_evidence_table(
        _pages(text), case_id="demo", symbols=["d1"], chunks=[good]
    )["rows"][0]
    assert "RIGHT_SYMBOL_SPAN" in row["evidence_ids"]
    chunk_refs = [r for r in row["evidence_refs"] if r["evidence_id"] == "RIGHT_SYMBOL_SPAN"]
    assert chunk_refs and chunk_refs[0]["location_verified"] is True
    assert chunk_refs[0]["supports_value"] is True


def test_discussion_without_assignment_rejected():
    chunk = SimpleNamespace(
        text="parameter d1 is discussed without a numeric assignment here",
        evidence_id="MENTION_ONLY_CHUNK",
        case_id="demo",
        doc_id="paper",
        source_hash="current_full_hash",
        page=1,
    )
    assert (
        chunk_supports_row_occurrence(
            chunk,
            case_id="demo",
            doc_id="paper",
            source_hash="current_full_hash",
            page=1,
            raw_expression="0.35 mm",
            symbol="d1",
        )
        is False
    )


def test_assignment_span_distinguishes_symbols():
    text = "d1 = 0.35 mm and d2 = 0.35 mm"
    assert assignment_span_in_text(
        text, symbol="d1", raw_expression="0.35 mm"
    ) is not None
    d2_only = "d2 = 0.35 mm"
    assert (
        assignment_span_in_text(d2_only, symbol="d1", raw_expression="0.35 mm") is None
    )
