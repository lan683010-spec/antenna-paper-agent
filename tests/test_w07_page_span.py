"""W07-A1: page-span localization must read real pages, not hash alone."""

from __future__ import annotations

from pathlib import Path

from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
from antenna_agent.modeling.evidence_plan import build_dependency_snapshot
from antenna_agent.papers.evidence import make_page_evidence_id, verify_page_span_localization
from antenna_agent.papers.registry import register_case_source
from antenna_agent.rag.documents import sha256_file


REPO = Path(__file__).resolve().parents[1]


def _register_one_page(ws, *, case_id="SpanCase", text="arm_length = 30 mm. One page only."):
    rel = f"config/examples/cases/{case_id}/paper.txt"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    register_case_source(
        ws,
        case_id=case_id,
        doc_id="paper",
        workspace_rel=rel,
        media_type="text/plain",
    )
    digest = sha256_file(path)
    return rel, digest, text


def test_missing_page_and_oob_span_rejected(make_workspace):
    ws = make_workspace(name="w07_span", seed_examples=False)
    rel, digest, text = _register_one_page(ws)
    bad_page = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=999,
        char_start=0,
        char_end=8,
        source_hash=digest,
        processing_version="0.7.0b4",
    )
    oob = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=99999,
        char_end=100005,
        source_hash=digest,
        processing_version="0.7.0b4",
    )
    inverted = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=10,
        char_end=3,
        source_hash=digest,
        processing_version="0.7.0b4",
    )
    for eid in (bad_page, oob, inverted):
        snap = build_dependency_snapshot(
            fields=[
                {
                    "field_id": "arm_length",
                    "evidence_ids": [eid],
                    "adopted_value": 30,
                    "basis_role": "paper_fact",
                }
            ]
        )
        resolved = resolve_live_dependency_blocks(ws, snap, case_id="SpanCase")
        assert resolved.get("ok") is False, eid
        assert resolved.get("dependencies_valid") is False

    ok_id = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=0,
        char_end=min(12, len(text)),
        source_hash=digest,
        processing_version="0.7.0b4",
    )
    loc = verify_page_span_localization(
        ws,
        workspace_rel=rel,
        media_type="text/plain",
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=0,
        char_end=min(12, len(text)),
        expected_source_hash=digest,
    )
    assert loc["ok"] is True
    snap_ok = build_dependency_snapshot(
        fields=[
            {
                "field_id": "arm_length",
                "evidence_ids": [ok_id],
                "adopted_value": 30,
                "basis_role": "paper_fact",
            }
        ]
    )
    resolved_ok = resolve_live_dependency_blocks(ws, snap_ok, case_id="SpanCase")
    assert resolved_ok.get("ok") is True
    assert resolved_ok["live_blocks"][0].get("localization_verified") is True
