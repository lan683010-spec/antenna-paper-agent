"""Simple retrieval evaluation helpers for the W01 development set."""

from __future__ import annotations

import time
from typing import Any, Callable

from antenna_agent.rag.keyword import RetrievalHit


def recall_at_k(
    hits: list[RetrievalHit],
    relevant_chunk_ids: list[str] | None,
    *,
    k: int,
) -> dict[str, Any]:
    """Recall@k with explicit no-answer handling.

    If ``relevant_chunk_ids`` is None, the item has no answer denominator.
    Empty list is also treated as no-answer (distinct from annotation_missing,
    which must be recorded by the caller when the gold field is absent).
    """
    if relevant_chunk_ids is None:
        return {
            "recall_at_k": None,
            "denominator": None,
            "numerator": None,
            "no_answer_item": True,
            "retrieved_ids": [h.chunk_id for h in hits[:k]],
            "note": "no gold evidence; similarity is not a confidence/physics claim",
        }
    gold = set(relevant_chunk_ids)
    if not gold:
        return {
            "recall_at_k": None,
            "denominator": 0,
            "numerator": 0,
            "no_answer_item": True,
            "retrieved_ids": [h.chunk_id for h in hits[:k]],
            "note": "empty gold set treated as no-answer item",
        }
    got = {h.chunk_id for h in hits[:k]}
    hit_n = len(gold & got)
    return {
        "recall_at_k": hit_n / len(gold),
        "denominator": len(gold),
        "numerator": hit_n,
        "no_answer_item": False,
        "retrieved_ids": [h.chunk_id for h in hits[:k]],
    }


def abstention_metrics(
    *,
    item_type: str,
    answer_status: str,
    answer: Any,
) -> dict[str, Any]:
    """Score no-answer refusal vs incorrect answering (contract level)."""
    expects_abstain = item_type in {"no_answer", "cross_case_trap"}
    abstained = answer_status in {"abstained", "needs_evidence", "not_executed"} or answer in (
        None,
        "",
    )
    if expects_abstain:
        return {
            "expects_abstain": True,
            "abstained": abstained,
            "incorrect_answer": (not abstained),
            "numerator": 1 if abstained else 0,
            "denominator": 1,
        }
    return {
        "expects_abstain": False,
        "abstained": abstained,
        "incorrect_answer": False,
        "numerator": None,
        "denominator": None,
        "note": "not a no-answer item",
    }


def citation_location_accuracy(
    citations: list[dict[str, Any]],
    hits: list[RetrievalHit],
) -> dict[str, Any]:
    by_id = {h.evidence_id: h for h in hits}
    if not citations:
        return {"numerator": 0, "denominator": 0, "accuracy": None}
    ok = 0
    for cite in citations:
        hit = by_id.get(cite.get("evidence_id"))
        if hit is None:
            continue
        if (
            cite.get("page") == hit.page
            and cite.get("case_id") == hit.case_id
            and cite.get("doc_id") == hit.doc_id
        ):
            ok += 1
    return {
        "numerator": ok,
        "denominator": len(citations),
        "accuracy": ok / len(citations),
    }


def conflict_preserved(
    *,
    item_type: str,
    answer_status: str,
    answer: Any,
) -> dict[str, Any]:
    if item_type != "conflict":
        return {"applicable": False, "preserved": None, "numerator": None, "denominator": None}
    text = str(answer or "")
    preserved = answer_status == "conflict_reported" or (
        "0.85" in text and "0.90" in text
    ) or ("冲突" in text) or ("Conflict" in text)
    return {
        "applicable": True,
        "preserved": preserved,
        "numerator": 1 if preserved else 0,
        "denominator": 1,
    }


def timed_search(fn: Callable[[], list[RetrievalHit]]) -> tuple[list[RetrievalHit], float]:
    start = time.perf_counter()
    hits = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return hits, elapsed_ms


def context_char_size(hits: list[RetrievalHit]) -> int:
    return sum(len(h.text) for h in hits)
