"""Independent regression tests for the RAG and knowledge pack review."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from antenna_agent.cli import main
from antenna_agent.hashing import sha256_text
from antenna_agent.knowledge.bootstrap import EXTENDED_REFERENCE_SOURCES, SEED_SOURCES, seed_minimal_pack
from antenna_agent.knowledge.formulas import run_formula
from antenna_agent.knowledge.manage import check_freshness, ingest_source, load_published_revision
from antenna_agent.knowledge.pack_import import import_knowledge_pack
from antenna_agent.knowledge.registry import get_source, registry_path
from antenna_agent.knowledge.route import infer_question_roles
from antenna_agent.knowledge.vector_index import (
    _split_oversized_knowledge_text,
    search_filtered_knowledge,
)
from antenna_agent.rag.documents import ChunkRecord, PROCESSING_VERSION, chunk_pages
from antenna_agent.rag.hybrid import HybridSearchError, hybrid_search
from antenna_agent.rag.keyword import RetrievalHit, keyword_search, query_terms
from antenna_agent.security.approval import ensure_approval_trust, set_approval_mode


class TailEmbedder:
    class Info:
        model_id = "fake/review-e5"
        revision = "review67"
        dimension = 2
        normalize = True
        query_prefix = "query: "
        passage_prefix = "passage: "

    info = Info()

    def __init__(self, **kwargs):
        pass

    def embed_passages(self, texts):
        return [[1.0, 0.0] if "unique-tail-marker" in text else [0.0, 1.0] for text in texts]

    def embed_queries(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _page(text, **extra):
    return {
        "case_id": "Review", "doc_id": "Paper", "source_hash": "a" * 64,
        "extraction_method": "plaintext", "page": 1, "text": text, **extra,
    }


def _pack_entry(source_id="review.manual", **fields):
    return {
        "source_id": source_id, "scope": "case", "case_id": "Review",
        "title": "Manual", "version": "v1", "knowledge_role": "theory",
        "path_rel": "manual.md", "access": "case_private", **fields,
    }


def test_structured_original_spans_and_section_through_table():
    heading = "Section 2 Patch design"
    intro = f" {heading}  \r\n\r\n  Original prose with   deliberate spaces.\r\n\r\n"
    math = "$$\r\nL = c / f\r\n$$\r\n\r\nwhere $c$ is wave speed.\r\n\r\n"
    caption = "Table II Dimensions\r\n"
    header = "Parameter | Length (mm)\r\n--- | ---\r\n"
    rows = ["arm_1 | 12.45\r\n", "arm_2 | 14.50\r\n"]
    tail = "\r\nFig. 2 Radiation pattern\r\n\r\n  Closing text.\r\n"
    original = intro + math + caption + header + "".join(rows) + tail
    chunks = chunk_pages(
        [_page(original)], chunk_strategy="structured_v1",
        chunk_size_chars=65, chunk_overlap_chars=0,
    )
    legacy = chunk_pages([_page(original)])
    assert {c.processing_version for c in legacy} == {PROCESSING_VERSION}
    assert all("structured_v1" in c.processing_version for c in chunks)
    assert not {c.evidence_id for c in chunks} & {c.evidence_id for c in legacy}
    assert all(c.section == heading for c in chunks)
    assert all(c.text in original for c in chunks if not c.text.startswith(header))
    assert math in [c.text for c in chunks]
    tables = [c.text for c in chunks if c.text.startswith(header)]
    assert tables == [header + row for row in rows]
    recovered = "".join(c.text for c in chunks).replace(rows[0] + header, rows[0])
    assert recovered == original
    fig = next(c for c in chunks if "Radiation pattern" in c.text)
    assert fig.figure_id == "Fig. 2 Radiation pattern"
    assert all(c.figure_id is None for c in chunks if c != fig)


def test_structured_long_prose_is_lossless_without_overlap():
    text = "   Original scan angle.  " * 16 + "  closing text.   "
    chunks = chunk_pages(
        [_page(text)], chunk_strategy="structured_v1", chunk_size_chars=48, chunk_overlap_chars=0,
    )
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(len(chunk.text) <= 48 and "structured_prose_split" in chunk.gaps for chunk in chunks)


def test_structured_revision_avoids_cursor_manifest_identity():
    old_material = {
        "base": PROCESSING_VERSION, "backend": "plaintext", "backend_version": "",
        "chunk_strategy": "structured_v1", "options": {},
    }
    old_digest = sha256_text(repr(sorted(old_material.items())))[:10]
    old_version = f"{PROCESSING_VERSION}+plaintext+unknown+structured_v1+{old_digest}"
    chunks = chunk_pages(
        [_page("## Section\n\nOriginal text.")], chunk_strategy="structured_v1",
        processing_version=old_version,
    )
    assert chunks[0].processing_version != old_version
    assert "+structured_v1+" in chunks[0].processing_version


def test_structured_docling_section_follows_items_without_changing_locator():
    page = _page(
        "", extraction_method="docling", docling_version="test-version",
        items=[
            {"text": "## Measurements", "page_span": [1], "page_verified": True},
            {"text": "| Quantity | Unit |\n| --- | --- |\n| f | GHz |", "page_span": [1, 2]},
        ],
    )
    chunks = chunk_pages([page], chunk_strategy="structured_v1")
    assert [c.section for c in chunks] == ["## Measurements"] * 2
    assert chunks[1].page_span == (1, 2)
    assert chunks[1].text == page["items"][1]["text"]


def test_keyword_terms_and_exact_antenna_matches():
    terms = query_terms("L/W/h, 2.45, ε, 1.6E-3, arm_1_length, S31, a/I")
    assert terms == ["l", "w", "h", "2.45", "ε", "1.6e-3", "arm_1_length", "s31"]
    records = chunk_pages([_page("L/W/h at 2.45 GHz."), _page("a I at 245 GHz.", page=2)])
    assert [hit.matched_terms for hit in keyword_search(records, "L W h 2.45", case_id="Review")] == [
        ("l", "w", "h", "2.45")
    ]
    assert not keyword_search(records, "a I", case_id="Review")


def test_rrf_scores_case_and_source_isolation(monkeypatch, tmp_path):
    records = [
        ChunkRecord(
            case_id="Review", doc_id="Paper", source_hash="a" * 64, page=1,
            section=None, figure_id=None, chunk_id=cid, evidence_id=cid,
            text=text, extraction_method="plaintext", processing_version=PROCESSING_VERSION,
            chunk_size_chars=400, chunk_overlap_chars=80,
        )
        for cid, text in [("a", "patch patch patch"), ("b", "patch feed"), ("v", "coax")]
    ]
    foreign = replace(records[1], case_id="Other")
    excluded = replace(records[1], source_hash="b" * 64)
    para = dict(case_id="Review", doc_id="Paper", source_hash="a" * 64, page=1, score=0.9, matched_terms=())
    b = RetrievalHit(chunk_id="b", evidence_id="b", text="patch feed", **para)
    v = RetrievalHit(chunk_id="v", evidence_id="v", text="coax", **para)
    vector = [replace(b, case_id="Other"), replace(b, source_hash="b" * 64), v, b, b]
    monkeypatch.setattr("antenna_agent.rag.embeddings.LocalE5Embedder", TailEmbedder)
    monkeypatch.setattr("antenna_agent.rag.index.vector_search", lambda **kw: vector)
    options = dict(workspace=tmp_path, case_id="Review", collection="review", allowed_source_hashes={"a" * 64})
    hits = hybrid_search([foreign, excluded, *records], "patch", top_k=3, **options)
    assert [hit.chunk_id for hit in hits] == ["b", "a", "v"]
    assert [hit.score for hit in hits] == pytest.approx([2 / 62, 1 / 61, 1 / 61])
    vector[:] = [replace(b, case_id="Other")]
    with pytest.raises(HybridSearchError, match="no hits"):
        hybrid_search(records, "patch", **options)


def test_hybrid_cli_retrieve_and_answer_use_both_legs(make_workspace, monkeypatch, capsys):
    pytest.importorskip("chromadb")
    ws = make_workspace(seed_examples=False)
    (ws / "paper.md").write_text("A patch antenna at 2.45 GHz.", encoding="utf-8")
    monkeypatch.setattr("antenna_agent.rag.embeddings.LocalE5Embedder", TailEmbedder)
    common = ["--workspace", str(ws), "--case-id", "Review"]
    assert main([
        "index-docs", *common, "--source", "paper.md",
        "--chunk-strategy", "structured_v1", "--build-vector",
    ]) == 0
    collection = json.loads(capsys.readouterr().out)["vector_index"]["collection"]
    for command in ("retrieve", "rag-answer"):
        assert main([command, *common, "--method", "hybrid", "--query", "patch", "--collection", collection]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["method"] == "hybrid" and report["collection"] == collection
        if command == "retrieve":
            assert report["hits"][0]["score"] == pytest.approx(2 / 61)
            assert report["hits"][0]["method"] == "hybrid"
        else:
            assert report["citation_ok"]
        assert main([command, *common, "--method", "hybrid", "--query", "patch", "--collection", "missing"]) == 2
        assert json.loads(capsys.readouterr().out)["error_type"] == "vector_search_failed"


def test_vector_long_knowledge_tail_returns_parent_citation(make_workspace, write_json, monkeypatch):
    pytest.importorskip("chromadb")
    ws = make_workspace(seed_examples=False)
    write_json(ws, "manual.md", "## Chapter\n" + "测" * 3150 + " unique-tail-marker\n")
    write_json(ws, "pack.json", {"sources": [_pack_entry()]})
    class BudgetEmbedder(TailEmbedder):
        def passage_fits(self, text):
            return len(text) <= 400

        def embed_passages(self, texts):
            assert all(self.passage_fits(text) for text in texts)
            return super().embed_passages(texts)

    monkeypatch.setattr("antenna_agent.knowledge.vector_index.LocalE5Embedder", BudgetEmbedder)
    imported = import_knowledge_pack(ws, "pack.json", publish_vector=True)
    assert imported["ok"], imported
    repeated = import_knowledge_pack(ws, "pack.json", publish_vector=True)
    assert repeated["results"][0]["skipped_unchanged"]
    pub = load_published_revision(ws, "review.manual")
    original = pub["chunks"][0]
    ranked, meta = search_filtered_knowledge(ws, "unique-tail-marker", [original], embedder=BudgetEmbedder())
    assert meta["vector_ok"] and ranked[0]["text"].endswith("unique-tail-marker")
    assert ranked[0]["evidence_id"] == original["evidence_id"]
    assert ranked[0]["source_hash"] == original["source_hash"]
    assert ranked[0]["section"] == "## Chapter"
    assert "split_oversized_knowledge_chunk" in ranked[0]["gaps"]
    assert ranked[0]["chunk_id"] == original["chunk_id"]
    pieces = _split_oversized_knowledge_text(original["text"], base_chunk_id="x")
    assert pieces[-1][0].endswith("unique-tail-marker")
    assert all(len(piece) <= 1600 for piece, _, _ in pieces)


def test_formula_values_units_and_domain():
    patch = run_formula("microstrip_patch_estimate", frequency=2450, frequency_unit="MHz", er=4.4,
                        substrate_height_mm=1.6, length_unit="cm")
    assert patch["ok"] and patch["paper_explicit"] is False
    expected = {"W": 37.23426118, "eps_eff": 4.08085735, "L_eff": 30.28648738,
                "delta_L": 0.73859856, "L": 28.80929026}
    for symbol, value in expected.items():
        expected_value = value if symbol == "eps_eff" else value / 10
        assert patch["symbols"][symbol]["value"] == pytest.approx(expected_value, rel=1e-7)
    assert patch["result"]["W_mm"] == pytest.approx(expected["W"])
    for angle, spacing in [(0, 29.9792458), (30, 19.9861638666667), (90, 14.9896229)]:
        array = run_formula("array_grating_lobe_max_spacing", frequency=10, max_scan_deg=angle)
        assert array["paper_explicit"] is False
        assert array["result"]["value"] == pytest.approx(spacing)
    for angle in (-90, 91, float("nan")):
        assert not run_formula("array_grating_lobe_max_spacing", frequency=10, max_scan_deg=angle)["ok"]
    for er in (float("nan"), float("inf")):
        assert not run_formula("microstrip_patch_estimate", frequency=2.45, er=er)["ok"]


def test_role_inference_domain_examples():
    for question in ("微带贴片怎么估算", "轴比与增益", "极化和阻抗带宽", "栅瓣间距", "IEEE Std 145 gain"):
        assert infer_question_roles(question) == ["theory"]
    for question in ("波端口怎么设置", "扫频与网格", "wave port and sweep"):
        assert "solver_manual" in infer_question_roles(question)
    assert "target_paper" in infer_question_roles("Table II")
    assert "target_paper" not in infer_question_roles("d1 d2 xf")


def test_pack_dry_run_and_partial_failure_cli(make_workspace, write_json, capsys):
    ws = make_workspace(seed_examples=False)
    write_json(ws, "manual.md", "## Chapter\n\nNew antenna knowledge.")
    missing = _pack_entry("missing")
    del missing["title"]
    entries = [
        _pack_entry("escape", path_rel="../secret.txt"),
        missing,
        _pack_entry("empty", access=""),
        _pack_entry("undeclared", scope="shared", case_id=None, library_id="unknown", access="public_sample"),
        _pack_entry("lifecycle", status="active"),
        _pack_entry(),
    ]
    write_json(ws, "pack.json", {"sources": entries})
    args = ["kb", "import-pack", "--workspace", str(ws), "--manifest", "pack.json"]
    assert main([*args, "--dry-run"]) == 1
    dry = json.loads(capsys.readouterr().out)
    assert dry["succeeded"] == 1 and not registry_path(ws).exists()
    assert main([*args, "--chunk-strategy", "structured_v1", "--no-activate"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["succeeded"] == 1
    for row, message in zip(report["results"], ("traversal", "missing fields", "non-empty", "whitelist", "status")):
        assert not row["ok"] and message in row["errors"][0]
        assert get_source(ws, row["source_id"]) is None
    good = report["results"][-1]
    assert good["ok"] and not good["retrievable"] and good["status"] == "indexed"
    assert main(["kb", "import-pack", "--workspace", str(ws), "--manifest", "../pack.json"]) == 2
    assert "traversal" in json.loads(capsys.readouterr().out)["errors"][0]


def test_pack_idempotency_chunk_strategy_version_and_identity(make_workspace, write_json):
    ws = make_workspace(seed_examples=False)
    write_json(ws, "manual.md", "## Chapter\n\nOriginal section content.")
    write_json(ws, "pack.json", {"sources": [_pack_entry()]})
    legacy = import_knowledge_pack(ws, "pack.json")["results"][0]
    structured = import_knowledge_pack(ws, "pack.json", chunk_strategy="structured_v1")["results"][0]
    repeated = import_knowledge_pack(ws, "pack.json", chunk_strategy="structured_v1")["results"][0]
    assert legacy["revision_id"] != structured["revision_id"] == repeated["revision_id"]
    assert legacy["source_hash"] == structured["source_hash"] and repeated["skipped_unchanged"]
    rebuild = ingest_source(ws, "review.manual")
    assert rebuild["content_unchanged"] and rebuild["revision_id"] == structured["revision_id"]
    assert check_freshness(ws, get_source(ws, "review.manual"))["fresh"]
    pub = load_published_revision(ws, "review.manual")
    assert "structured_v1" in pub["chunks"][0]["parse_processing_version"]

    write_json(ws, "other.md", "Unregistered path.")
    write_json(ws, "pack.json", {"sources": [_pack_entry(path_rel="other.md")]})
    conflict = import_knowledge_pack(ws, "pack.json")["results"][0]
    assert not conflict["ok"] and "path_rel" in conflict["errors"][0]
    write_json(ws, "manual.md", "## Chapter\n\nUpdated content.")
    write_json(ws, "pack.json", {"sources": [_pack_entry(version="v2")]})
    updated = import_knowledge_pack(ws, "pack.json")["results"][0]
    assert updated["ok"] and updated["revision_id"] != structured["revision_id"]
    assert get_source(ws, "review.manual")["version"] == "v2"
    assert load_published_revision(ws, "review.manual")["chunks"][0]["version"] == "v2"


def test_kb_parser_only_is_honored_on_existing_pdf(make_workspace, write_json, monkeypatch):
    ws = make_workspace(seed_examples=False)
    write_json(ws, "manual.pdf", b"%PDF-test")
    write_json(ws, "pack.json", {"sources": [_pack_entry(path_rel="manual.pdf")]})
    seen = []

    def load_pages(workspace, relative_path, *, case_id, doc_id, parser):
        seen.append(parser)
        return [_page("## Setup\n\nPDF text.", case_id=case_id, doc_id=doc_id,
                      extraction_method=parser, docling_version="test-version")]

    monkeypatch.setattr("antenna_agent.rag.parsers.load_document_pages", load_pages)
    pypdf = import_knowledge_pack(ws, "pack.json", parser="pypdf")["results"][0]
    docling = import_knowledge_pack(ws, "pack.json", parser="docling")["results"][0]
    assert pypdf["ok"] and docling["ok"] and pypdf["revision_id"] != docling["revision_id"]
    assert seen == ["pypdf", "docling"]
    assert load_published_revision(ws, "review.manual")["chunks"][0]["extraction_method"] == "docling"


def test_pack_register_ingest_and_vector_approval_denials(make_workspace, write_json, monkeypatch):
    ws = make_workspace(seed_examples=False, approval_mode="balanced")
    write_json(ws, "manual.md", "## Chapter\n\nAntenna knowledge.")
    write_json(ws, "pack.json", {"sources": [_pack_entry()]})
    assert import_knowledge_pack(ws, "pack.json", dry_run=True)["ok"]
    refused = import_knowledge_pack(ws, "pack.json")["results"][0]
    assert refused["error_type"] == "approval_required" and refused["op"] == "mutate_registry"
    assert not registry_path(ws).exists()

    # Preload an active revision using a separate test workspace, then enable its real gates.
    active = make_workspace(name="active", seed_examples=False)
    write_json(active, "manual.md", "## Chapter\n\nAntenna knowledge.")
    write_json(active, "pack.json", {"sources": [_pack_entry()]})
    assert import_knowledge_pack(active, "pack.json")["ok"]
    set_approval_mode(active, "balanced")
    ensure_approval_trust(active)
    monkeypatch.setattr("antenna_agent.knowledge.vector_index.LocalE5Embedder", TailEmbedder)
    old_registry = registry_path(active).read_bytes()
    vector = import_knowledge_pack(active, "pack.json", publish_vector=True)["results"][0]
    assert not vector["ok"] and vector["committed"]
    assert vector["vector_index"]["op"] == "publish_knowledge_vector"
    assert vector["vector_index"]["error_type"] == "approval_required"
    assert not (active / "indexes" / "knowledge_chroma").exists()
    write_json(active, "manual.md", "Updated knowledge.")
    ingest = import_knowledge_pack(active, "pack.json")["results"][0]
    assert not ingest["ok"] and ingest["op"] == "mutate_registry"
    assert registry_path(active).read_bytes() == old_registry


def test_extended_seed_and_pending_card_in_fresh_workspace(make_workspace):
    ws = make_workspace(seed_examples=False)
    seeded = seed_minimal_pack(ws, include_extended=True)
    assert seeded["ok"] and len(seeded["registered"]) == len(SEED_SOURCES) + len(EXTENDED_REFERENCE_SOURCES)
    assert "experience.card.template" in seeded["pending"]
    imported = import_knowledge_pack(ws, "config/examples/knowledge/pack_manifest.template.json")
    assert imported["ok"] and imported["succeeded"] == 5
    held = get_source(ws, "example.experience.template")
    assert held["status"] == "pending" and not held["retrievable"]
