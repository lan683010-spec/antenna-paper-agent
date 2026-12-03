"""W05-R3: HTML body units, Chroma publish, strict E5 unseen Chinese."""

from __future__ import annotations

import pytest

from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import ingest_source, load_published_revision
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.route import route_query
from antenna_agent.knowledge.vector_index import publish_source_revision_index, search_filtered_knowledge


@pytest.mark.embedding
def test_strict_unseen_chinese_e5_hit(make_workspace):
    ws = make_workspace(name="w05r3_e5", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    try:
        from antenna_agent.rag.embeddings import LocalE5Embedder

        embedder = LocalE5Embedder(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"E5 cache unavailable: {exc}")
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(
        ws,
        "真空中电磁波的空间周期大约怎么算",
        policy=policy,
        embedder=embedder,
    )
    assert routed["ranking"]["vector_attempted"] is True
    assert routed["ranking"]["vector_ok"] is True
    assert routed["ranking"]["method"] in {"e5", "chroma", "keyword_after_weak_e5"}
    assert routed["hits"], "semantic path must return hits for this probe"
    assert routed["hits"][0]["source_id"] == "theory.free_space_wavelength"
    assert routed["hits"][0].get("revision_id")


@pytest.mark.embedding
def test_chroma_publish_and_filtered_search(make_workspace):
    ws = make_workspace(name="w05r3_chroma", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    try:
        from antenna_agent.rag.embeddings import LocalE5Embedder

        embedder = LocalE5Embedder(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"E5 cache unavailable: {exc}")
    pub = load_published_revision(ws, "theory.free_space_wavelength")
    assert pub is not None
    note = publish_source_revision_index(
        ws, "theory.free_space_wavelength", pub["revision_id"], embedder=embedder
    )
    assert note.get("ok") is True, note
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    # Ensure route can use chroma for this source after publish.
    routed = route_query(
        ws,
        "free space wavelength formula",
        policy=policy,
        roles=["theory"],
        embedder=embedder,
    )
    assert routed["hits"]
    assert any(h["source_id"] == "theory.free_space_wavelength" for h in routed["hits"])
    # Direct filtered search API.
    from antenna_agent.knowledge.manage import load_visible_corpus

    corpus, _ = load_visible_corpus(ws, policy)
    filtered = [c for c in corpus if c.get("knowledge_role") == "theory"]
    ranked, meta = search_filtered_knowledge(
        ws, "wavelength lambda", filtered, embedder=embedder, top_k=3
    )
    assert meta["vector_ok"] is True
    assert ranked


def test_local_e5_model_is_cached_by_model_id_and_cache_dir(monkeypatch, tmp_path):
    from antenna_agent.rag import embeddings

    class FakeSentenceTransformer:
        calls = []

        def __init__(self, model_id, **kwargs):
            self.model_id = model_id
            self.kwargs = kwargs
            self.calls.append((model_id, kwargs))

        def get_sentence_embedding_dimension(self):
            return embeddings.DEFAULT_DIMENSION

    monkeypatch.setattr(embeddings, "require_sentence_transformers", lambda: FakeSentenceTransformer)
    embeddings._EMBEDDING_MODEL_CACHE.clear()
    try:
        first = embeddings.LocalE5Embedder(cache_folder=tmp_path / "one", local_files_only=True)
        second = embeddings.LocalE5Embedder(cache_folder=tmp_path / "one", local_files_only=True)
        other_cache = embeddings.LocalE5Embedder(cache_folder=tmp_path / "two", local_files_only=True)
        assert len(FakeSentenceTransformer.calls) == 2
        assert first._model is second._model
        assert first._model is not other_cache._model
        assert all(call[1]["local_files_only"] is True for call in FakeSentenceTransformer.calls)
    finally:
        embeddings._EMBEDDING_MODEL_CACHE.clear()


def test_official_api_question_hits_lumped_port_body(make_workspace):
    ws = make_workspace(name="w05r3_api", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(
        ws,
        "Hfss lumped_port API parameters",
        policy=policy,
        roles=["api_reference"],
    )
    assert any(h["source_id"] == "official.pyaedt.lumped_port" for h in routed["hits"])
    hit = next(h for h in routed["hits"] if h["source_id"] == "official.pyaedt.lumped_port")
    text = (hit.get("text") or hit.get("excerpt") or "").lower()
    assert "lumped_port" in text or "port" in text
    assert not text.lstrip().startswith("<!doctype")
