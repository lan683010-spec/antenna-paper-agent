"""RRF hybrid retrieval: keyword + vector; no silent vector fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from antenna_agent.rag.documents import ChunkRecord
from antenna_agent.rag.keyword import RetrievalHit, keyword_search


class HybridSearchError(RuntimeError):
    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


def hybrid_search(
    chunks: Iterable[ChunkRecord],
    query: str,
    *,
    workspace: Path,
    case_id: str,
    top_k: int = 5,
    persist_rel: str = "indexes/chroma",
    collection: str | None = None,
    allowed_source_hashes: set[str] | None = None,
    rrf_k: int = 60,
) -> list[RetrievalHit]:
    """Fuse keyword and vector ranks with RRF. Vector path must succeed or raise."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    kw = keyword_search(
        chunks,
        query,
        case_id=case_id,
        top_k=max(top_k * 4, 20),
        allowed_source_hashes=allowed_source_hashes,
    )
    from antenna_agent.rag.embeddings import LocalE5Embedder
    from antenna_agent.rag.index import load_case_index_pointer, vector_search

    expected_key = None
    if not collection:
        try:
            meta = load_case_index_pointer(
                workspace=workspace,
                case_id=case_id,
                persist_rel=persist_rel,
            )
            collection = str(meta["collection"])
            expected_key = meta.get("identity_key")
        except (OSError, ValueError, KeyError) as exc:
            raise HybridSearchError(
                "vector_index_unavailable",
                f"hybrid requires vector index: {exc}",
            ) from exc
    try:
        embedder = LocalE5Embedder(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise HybridSearchError(
            "embedder_unavailable",
            f"hybrid vector leg embedder unavailable: {type(exc).__name__}: {exc}",
        ) from exc
    try:
        vec = vector_search(
            workspace=workspace,
            persist_rel=persist_rel,
            collection_name=collection,
            case_id=case_id,
            query=query,
            embedder=embedder,
            top_k=max(top_k * 4, 20),
            allowed_source_hashes=allowed_source_hashes,
            expected_identity_key=expected_key,
        )
    except Exception as exc:  # noqa: BLE001 — explicit failure surface
        raise HybridSearchError(
            "vector_search_failed",
            f"hybrid vector leg failed (no keyword fallback): {type(exc).__name__}: {exc}",
        ) from exc
    vec = [
        hit for hit in vec
        if hit.case_id == case_id and (
            allowed_source_hashes is None or hit.source_hash in allowed_source_hashes
        )
    ]
    if not vec:
        raise HybridSearchError(
            "vector_search_empty",
            "hybrid vector leg returned no hits (not degraded to keyword)",
        )

    scores: dict[str, float] = {}
    by_id: dict[str, RetrievalHit] = {}
    for leg in (kw, vec):
        unique: dict[str, RetrievalHit] = {}
        for hit in leg:
            unique.setdefault(hit.chunk_id, hit)
        for rank, hit in enumerate(unique.values(), start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            by_id.setdefault(hit.chunk_id, hit)

    ordered = sorted(scores.items(), key=lambda p: (-p[1], p[0]))
    out: list[RetrievalHit] = []
    for chunk_id, fused in ordered[:top_k]:
        base = by_id[chunk_id]
        out.append(
            RetrievalHit(
                chunk_id=base.chunk_id,
                case_id=base.case_id,
                doc_id=base.doc_id,
                page=base.page,
                source_hash=base.source_hash,
                score=float(fused),
                matched_terms=base.matched_terms,
                text=base.text,
                evidence_id=base.evidence_id,
                processing_version=base.processing_version,
                gaps=base.gaps,
                page_span=base.page_span,
                page_locator_status=base.page_locator_status,
            )
        )
    return out
