from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("sentence_transformers")

from antenna_agent.rag.documents import PROCESSING_VERSION, chunk_pages, load_text_pages
from antenna_agent.rag.embeddings import LocalE5Embedder
from antenna_agent.rag.eval import recall_at_k, timed_search
from antenna_agent.rag.generate import MockGenerator, two_step_rag, verify_citations
from antenna_agent.rag.index import (
    IndexIdentity,
    build_or_replace_index,
    delete_case_collections,
    vector_search,
)
from antenna_agent.rag.keyword import keyword_search

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"


def _copy_cases(ws: Path) -> None:
    shutil.copytree(CASES, ws / "config" / "examples" / "cases", dirs_exist_ok=True)


def _load_both(ws: Path):
    alpha = chunk_pages(
        load_text_pages(
            ws,
            "config/examples/cases/case_alpha/paper_en.txt",
            case_id="case_alpha",
            doc_id="alpha_en",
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
    return alpha, beta


@pytest.mark.embedding
def test_vector_index_persistence_and_case_isolation(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="vec_ws", seed_examples=False)
    (ws / "indexes").mkdir(parents=True, exist_ok=True)
    _copy_cases(ws)
    alpha, beta = _load_both(ws)
    # Reuse project pinned snapshot cache; do not create an empty cache that forces re-download.
    cache = Path(__file__).resolve().parents[1] / ".cache" / "hf_models"
    embedder = LocalE5Embedder(cache_folder=cache, local_files_only=True)
    assert embedder.info.dimension == 384

    id_alpha = IndexIdentity(
        case_id="case_alpha",
        source_hashes=tuple(sorted({c.source_hash for c in alpha})),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id=embedder.info.model_id,
        embedding_revision=embedder.info.revision,
        embedding_dimension=embedder.info.dimension,
        processing_version=PROCESSING_VERSION,
    )
    built = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=id_alpha,
        chunks=alpha + beta,
        embedder=embedder,
    )
    assert built["count"] == len({c.chunk_id for c in alpha})

    # Reopen by new embedder/client and search.
    embedder2 = LocalE5Embedder(cache_folder=cache)
    hits = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=built["collection"],
        case_id="case_alpha",
        query="length_demo value in millimeters",
        embedder=embedder2,
        top_k=3,
    )
    assert hits
    assert all(h.case_id == "case_alpha" for h in hits)
    assert not any("0.85" in h.text for h in hits)

    # Deleting alpha collections must not require beta to exist.
    id_beta = IndexIdentity(
        case_id="case_beta",
        source_hashes=tuple(sorted({c.source_hash for c in beta})),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id=embedder.info.model_id,
        embedding_revision=embedder.info.revision,
        embedding_dimension=embedder.info.dimension,
        processing_version=PROCESSING_VERSION,
    )
    built_b = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=id_beta,
        chunks=beta,
        embedder=embedder,
    )
    removed = delete_case_collections(
        workspace=ws, persist_rel="indexes/chroma", case_id="case_alpha"
    )
    assert built["collection"] in removed
    # beta still searchable
    hits_b = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=built_b["collection"],
        case_id="case_beta",
        query="length_demo",
        embedder=embedder,
        top_k=3,
    )
    assert hits_b
    assert all(h.case_id == "case_beta" for h in hits_b)


def test_citation_verification_rejects_foreign_ids() -> None:
    blocks = [
        {
            "evidence_id": "a:1",
            "chunk_id": "a:1",
            "page": 1,
            "text": "x",
            "case_id": "case_alpha",
            "doc_id": "d",
            "source_hash": "h",
            "processing_version": PROCESSING_VERSION,
            "score": 1.0,
        }
    ]
    ok = verify_citations(
        [{"evidence_id": "a:1", "page": 1}],
        blocks,
    )
    bad = verify_citations(
        [{"evidence_id": "foreign", "page": 9}],
        blocks,
    )
    forged_page = verify_citations(
        [{"evidence_id": "a:1", "page": 999}],
        blocks,
    )
    assert ok["ok"] is True
    assert ok["accepted"][0]["page"] == 1
    assert bad["ok"] is False
    assert forged_page["ok"] is False


def test_two_step_rag_mock_marks_api_false(make_workspace) -> None:
    ws = make_workspace(name="rag_mock", seed_examples=False)
    _copy_cases(ws)
    alpha, _ = _load_both(ws)
    hits = keyword_search(alpha, "length_demo", case_id="case_alpha", top_k=2)
    result = two_step_rag(
        question="What is length_demo?",
        hits=hits,
        generator=MockGenerator(),
    )
    assert result["model_api_executed"] is False
    assert result["citation_ok"] is True
    assert result["solve_authorized"] is False


def test_recall_no_answer_has_null_score() -> None:
    stats = recall_at_k([], None, k=5)
    assert stats["no_answer_item"] is True
    assert stats["recall_at_k"] is None
