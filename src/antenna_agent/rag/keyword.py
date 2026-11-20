"""Deterministic keyword retrieval with antenna-aware tokenization and BM25."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from antenna_agent.rag.documents import (
    PAGE_LOCATOR_UNKNOWN_LEGACY,
    ChunkRecord,
)

# Order matters: longer numeric / symbol tokens before bare letters.
_GREEK_SYMBOLS = "ελμπθφωςϵϕρσδγηαβκτνξψζχ"
_TOKEN_RE = re.compile(
    r"(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?|"
    rf"[a-z{_GREEK_SYMBOLS}][a-z0-9_{_GREEK_SYMBOLS}]*|"
    r"[\u4e00-\u9fff]+",
    re.ASCII,
)

_ANTENNA_SINGLE_LETTERS = frozenset("lwhgtdsrfc")

def tokenize(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN_RE.finditer(text.lower())]


def query_terms(query: str) -> list[str]:
    return list(dict.fromkeys(
        term for term in tokenize(query)
        if len(term) > 1 or term in _ANTENNA_SINGLE_LETTERS
        or term in _GREEK_SYMBOLS or term.isdecimal()
    ))


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    case_id: str
    doc_id: str
    page: int
    source_hash: str
    score: float
    matched_terms: tuple[str, ...]
    text: str
    evidence_id: str
    processing_version: str = ""
    gaps: tuple[str, ...] = ()
    page_span: tuple[int, ...] = ()
    page_locator_status: str = PAGE_LOCATOR_UNKNOWN_LEGACY

    def to_dict(self, *, method: str = "keyword") -> dict[str, Any]:
        precise = self.page_locator_status == "precise"
        return {
            "chunk_id": self.chunk_id,
            "case_id": self.case_id,
            "doc_id": self.doc_id,
            "page": self.page,
            "page_span": list(self.page_span),
            "page_locator_status": self.page_locator_status,
            "precise_page": self.page if precise and self.page > 0 else None,
            "source_hash": self.source_hash,
            "score": self.score,
            "matched_terms": list(self.matched_terms),
            "text": self.text,
            "evidence_id": self.evidence_id,
            "processing_version": self.processing_version,
            "gaps": list(self.gaps),
            "method": method,
        }


def filter_chunks(
    chunks: Iterable[ChunkRecord],
    *,
    case_id: str,
    allowed_source_hashes: set[str] | None = None,
) -> list[ChunkRecord]:
    out: list[ChunkRecord] = []
    for chunk in chunks:
        if chunk.case_id != case_id:
            continue
        if allowed_source_hashes is not None and chunk.source_hash not in allowed_source_hashes:
            continue
        out.append(chunk)
    return out


def _bm25_scores(
    corpus_tokens: list[list[str]],
    terms: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n = len(corpus_tokens)
    if n == 0 or not terms:
        return [0.0] * n
    avgdl = sum(len(doc) for doc in corpus_tokens) / n
    df: Counter[str] = Counter()
    for doc in corpus_tokens:
        for term in set(doc):
            df[term] += 1
    scores: list[float] = []
    for doc in corpus_tokens:
        score = 0.0
        dl = len(doc) or 1
        tf = Counter(doc)
        for term in terms:
            if term not in tf:
                continue
            freq = tf[term]
            idf = math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = freq + k1 * (1 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1)) / denom
        scores.append(score)
    return scores


def keyword_search(
    chunks: Iterable[ChunkRecord],
    query: str,
    *,
    case_id: str,
    top_k: int = 5,
    allowed_source_hashes: set[str] | None = None,
) -> list[RetrievalHit]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not str(query).strip():
        raise ValueError("query must be non-empty")
    terms = query_terms(query)
    scoped = filter_chunks(
        chunks, case_id=case_id, allowed_source_hashes=allowed_source_hashes
    )
    if not terms or not scoped:
        return []

    corpus_tokens = [tokenize(c.text) for c in scoped]
    raw_scores = _bm25_scores(corpus_tokens, terms)
    hits: list[RetrievalHit] = []
    for chunk, hay, score in zip(scoped, corpus_tokens, raw_scores):
        if score <= 0:
            continue
        hay_set = set(hay)
        matched = tuple(t for t in terms if t in hay_set)
        if not matched:
            continue
        hits.append(
            RetrievalHit(
                chunk_id=chunk.chunk_id,
                case_id=chunk.case_id,
                doc_id=chunk.doc_id,
                page=chunk.page,
                source_hash=chunk.source_hash,
                score=float(score),
                matched_terms=matched,
                text=chunk.text,
                evidence_id=chunk.evidence_id,
                processing_version=chunk.processing_version,
                gaps=tuple(chunk.gaps),
                page_span=tuple(chunk.page_span),
                page_locator_status=chunk.page_locator_status,
            )
        )
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    return hits[:top_k]
