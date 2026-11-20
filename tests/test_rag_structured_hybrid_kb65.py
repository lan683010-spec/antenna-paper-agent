"""Doc 65: structured chunking, BM25 keywords, hybrid RRF, knowledge pack import."""

from __future__ import annotations

from pathlib import Path

import pytest

from antenna_agent.knowledge.formulas import array_grating_lobe_max_spacing, microstrip_patch_estimate
from antenna_agent.knowledge.pack_import import import_knowledge_pack
from antenna_agent.knowledge.route import infer_question_roles
from antenna_agent.knowledge.vector_index import _split_oversized_knowledge_text
from antenna_agent.rag.documents import PROCESSING_VERSION, chunk_pages, load_text_pages
from antenna_agent.rag.keyword import keyword_search, query_terms, tokenize
from antenna_agent.rag.processing_identity import (
    CHUNK_STRATEGY_LEGACY,
    CHUNK_STRATEGY_STRUCTURED_V1,
    resolve_processing_version,
)


def test_legacy_default_processing_version_unchanged() -> None:
    assert (
        resolve_processing_version(backend="pypdf", chunk_strategy=CHUNK_STRATEGY_LEGACY)
        == PROCESSING_VERSION
    )
    assert (
        resolve_processing_version(
            backend="pypdf", chunk_strategy=CHUNK_STRATEGY_STRUCTURED_V1
        )
        != PROCESSING_VERSION
    )


def test_structured_v1_keeps_heading_with_body(make_workspace) -> None:
    ws = make_workspace(name="struct65", seed_examples=False)
    text = ws / "cases" / "struct_sample.md"
    text.parent.mkdir(parents=True, exist_ok=True)
    body = (
        "## Bandwidth\n\n"
        "Return loss below -10 dB from 2.40 to 2.50 GHz.\n\n"
        "| f | s11 |\n"
        "| --- | --- |\n"
        "| 2.45 | -12 |\n"
    )
    text.write_text(body, encoding="utf-8")
    pages = load_text_pages(
        ws,
        "cases/struct_sample.md",
        case_id="StructCase",
        doc_id="struct_doc",
    )
    legacy = chunk_pages(pages, chunk_strategy=CHUNK_STRATEGY_LEGACY)
    structured = chunk_pages(
        pages, chunk_strategy=CHUNK_STRATEGY_STRUCTURED_V1
    )
    assert legacy and structured
    assert any("2.45" in c.text for c in structured)
    assert any(
        (c.section and "Bandwidth" in c.section) or "Bandwidth" in c.text
        for c in structured
    )
    joined = " ".join(c.text for c in structured)
    assert "2.40" in joined and "| 2.45 |" in joined


def test_keyword_antenna_symbols_and_decimals() -> None:
    assert "2.45" in tokenize("resonate at 2.45 GHz")
    assert "l" in query_terms("patch length L and width W")
    assert "a" not in query_terms("a patch")
    from antenna_agent.rag.documents import ChunkRecord

    chunks = [
        ChunkRecord(
            case_id="T",
            doc_id="d",
            source_hash="h" * 64,
            page=1,
            section=None,
            figure_id=None,
            chunk_id="c1",
            evidence_id="e1",
            text="Patch length L is 12 mm and W is 10 mm at 2.45 GHz",
            extraction_method="plaintext",
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    ]
    hits = keyword_search(chunks, "L W 2.45", case_id="T", top_k=3)
    assert hits and hits[0].score > 0


def test_hybrid_fails_without_vector_index(make_workspace) -> None:
    from antenna_agent.rag.documents import ChunkRecord
    from antenna_agent.rag.hybrid import HybridSearchError, hybrid_search

    ws = make_workspace(name="hybrid65", seed_examples=False)
    chunks = [
        ChunkRecord(
            case_id="H",
            doc_id="d",
            source_hash="a" * 64,
            page=1,
            section=None,
            figure_id=None,
            chunk_id="c1",
            evidence_id="e1",
            text="microstrip patch",
            extraction_method="plaintext",
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    ]
    with pytest.raises(HybridSearchError):
        hybrid_search(chunks, "patch", workspace=ws, case_id="H", top_k=2)


def test_knowledge_split_not_silent_truncate() -> None:
    long = "Z" * 5000
    parts = _split_oversized_knowledge_text(long, base_chunk_id="kb::0")
    assert len(parts) > 1
    assert all("split_oversized_knowledge_chunk" in p[2] for p in parts[1:])
    assert "".join(p[0] for p in parts).startswith("Z")


def test_route_no_c01_hardcoded_symbols() -> None:
    roles = infer_question_roles("paper Table I target size for patch")
    assert "target_paper" in roles
    roles2 = infer_question_roles("microstrip patch axial ratio at 10 GHz")
    assert "theory" in roles2


def test_new_formulas_paper_explicit_false() -> None:
    m = microstrip_patch_estimate(
        frequency=2.4, er=4.4, substrate_height_mm=1.6
    )
    g = array_grating_lobe_max_spacing(frequency=10, max_scan_deg=30)
    assert m["ok"] and m["paper_explicit"] is False
    assert g["ok"] and g["paper_explicit"] is False
    assert m["result"]["W_mm"] > 0


def test_import_pack_dry_run(make_workspace) -> None:
    import shutil

    ws = make_workspace(name="pack65", seed_examples=False)
    from antenna_agent.knowledge.bootstrap import ensure_example_files

    ensure_example_files(ws)
    repo = Path(__file__).resolve().parents[1]
    manifest_src = repo / "config/examples/knowledge/pack_manifest.template.json"
    dest_dir = ws / "config/examples/knowledge"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(manifest_src, dest_dir / "pack_manifest.template.json")
    shared_src = repo / "config/examples/knowledge/shared"
    shared_dest = ws / "config/examples/knowledge/shared"
    shared_dest.mkdir(parents=True, exist_ok=True)
    for name in shared_src.glob("*"):
        if name.is_file():
            shutil.copy(name, shared_dest / name.name)
    manifest = "config/examples/knowledge/pack_manifest.template.json"
    out = import_knowledge_pack(ws, manifest, dry_run=True)
    assert out["ok"]
    assert out["dry_run"] is True
    assert out["succeeded"] == out["count"]