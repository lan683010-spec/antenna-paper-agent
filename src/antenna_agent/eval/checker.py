"""Deterministic hard checkers, LLM-as-a-Judge wrappers, and calibration.

Everything here is offline-testable:

- Hard checkers (RAG metrics, parameter-table accuracy, citation integrity)
  are pure functions of their inputs.
- ``pointwise_rubric_score`` accepts an injectable ``judge_fn``; without one
  it falls back to a deterministic heuristic scorer that is always tagged
  ``scorer="deterministic_rubric_fallback"`` so it can never masquerade as a
  live LLM judgment.
- ``pairwise_ab_judge`` requires an injected ``judge_fn`` and always runs both
  (A, B) and (B, A) orders to detect position bias.
- ``calibrate_judge`` reports the standard binary FP/FN rates plus the two
  application-level readings (over-reject vs leak) and exact Cohen's Kappa.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Callable
from urllib import request as urllib_request

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[一-鿿]{2,}")

_RUBRIC_DIMENSIONS = ("completeness", "technical_accuracy", "engineering_tradeoff")

_TRADEOFF_KEYWORDS = (
    "折中",
    "权衡",
    "取舍",
    "trade-off",
    "tradeoff",
    "trade off",
    "versus",
    " vs ",
    "相比",
    "代价",
    "限制",
    "limitation",
    "drawback",
    "disadvantage",
    "缺点",
    "不足",
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Hard checker 1: RAG retrieval metrics
# ---------------------------------------------------------------------------


def _is_relevant(retrieved_id: Any, expected_prefixes: list[str]) -> bool:
    if not isinstance(retrieved_id, str) or not retrieved_id:
        return False
    return any(
        retrieved_id == prefix or retrieved_id.startswith(prefix)
        for prefix in expected_prefixes
        if prefix
    )


def _percentile_nearest_rank(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    rank = math.ceil(pct / 100.0 * len(sorted_values))
    rank = min(max(rank, 1), len(sorted_values))
    return sorted_values[rank - 1]


def compute_rag_metrics(results: list[dict]) -> dict:
    """Compute retrieval quality metrics over per-query result dicts.

    Each item provides ``retrieved_ids`` (ranked list of source ids),
    ``expected_prefixes`` (a retrieved id is relevant when it equals or starts
    with any prefix) and ``latency_ms``.

    ``ndcg_at_3`` uses binary gains; the ideal ranking is approximated by the
    relevant items present in the retrieved list itself (standard fallback
    when the full corpus relevance set is unknown).
    """
    items = list(results or [])
    n = len(items)
    if n == 0:
        return {
            "n_queries": 0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "mrr": 0.0,
            "ndcg_at_3": 0.0,
            "avg_latency_ms": None,
            "p95_latency_ms": None,
        }

    recall_1 = 0
    recall_3 = 0
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []
    for item in items:
        retrieved = list(item.get("retrieved_ids") or [])
        prefixes = item.get("expected_prefixes") or []
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        rel_flags = [_is_relevant(rid, list(prefixes)) for rid in retrieved]
        first_rank = next((i + 1 for i, flag in enumerate(rel_flags) if flag), None)
        if first_rank == 1:
            recall_1 += 1
        if first_rank is not None and first_rank <= 3:
            recall_3 += 1
            rr_sum += 1.0 / first_rank
        # Binary-gain ndcg@3; ideal = relevant retrieved ids ranked at the top.
        dcg = sum(
            1.0 / math.log2(i + 2) for i, flag in enumerate(rel_flags[:3]) if flag
        )
        n_rel = sum(1 for flag in rel_flags if flag)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(3, n_rel)))
        if idcg > 0:
            ndcg_sum += dcg / idcg
        latency = item.get("latency_ms")
        if isinstance(latency, (int, float)) and not isinstance(latency, bool):
            latencies.append(float(latency))

    latencies.sort()
    return {
        "n_queries": n,
        "recall_at_1": round(recall_1 / n, 4),
        "recall_at_3": round(recall_3 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "ndcg_at_3": round(ndcg_sum / n, 4),
        "avg_latency_ms": (
            round(sum(latencies) / len(latencies), 3) if latencies else None
        ),
        "p95_latency_ms": (
            round(_percentile_nearest_rank(latencies, 95), 3) if latencies else None
        ),
    }


# ---------------------------------------------------------------------------
# Hard checker 2: parameter table accuracy
# ---------------------------------------------------------------------------


def check_parameter_table_accuracy(
    pred: dict[str, float],
    ground_truth: dict[str, float],
    *,
    tol_mm: float = 1e-3,
) -> dict:
    """Compare a predicted parameter table against ground truth.

    A key matches when ``abs(pred - gt) <= tol_mm``. Keys missing from ``pred``
    count as mismatches; extra predicted keys are reported but do not lower
    the match rate over ground-truth keys.
    """
    pred = dict(pred or {})
    ground_truth = dict(ground_truth or {})
    gt_keys = set(ground_truth)
    pred_keys = set(pred)
    common = sorted(gt_keys & pred_keys)
    missing_keys = sorted(gt_keys - pred_keys)
    extra_keys = sorted(pred_keys - gt_keys)

    diffs: dict[str, float] = {}
    coerced_errors: list[str] = []
    for key in common:
        try:
            diffs[key] = abs(float(pred[key]) - float(ground_truth[key]))
        except (TypeError, ValueError):
            diffs[key] = float("inf")
            coerced_errors.append(key)
    n_match = sum(1 for key in common if diffs[key] <= tol_mm)
    n_gt = len(gt_keys)
    if n_gt:
        match_rate = n_match / n_gt
    else:
        match_rate = 1.0 if not pred_keys else 0.0
    mae = (sum(diffs.values()) / len(diffs)) if diffs else None
    max_abs_error = max(diffs.values()) if diffs else None
    return {
        "ok": not missing_keys and n_match == n_gt and not coerced_errors,
        "tol_mm": tol_mm,
        "n_ground_truth": n_gt,
        "n_pred": len(pred_keys),
        "n_compared": len(common),
        "n_match": n_match,
        "exact_match_rate": round(match_rate, 4),
        "mae": mae,
        "max_abs_error": max_abs_error,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "mismatched_keys": sorted(k for k in common if diffs[k] > tol_mm),
        "coerced_errors": coerced_errors,
        "diffs": diffs,
    }


# ---------------------------------------------------------------------------
# Hard checker 3: citation integrity
# ---------------------------------------------------------------------------


def check_citation_integrity(
    answer: str,
    citations: list[dict],
    valid_evidence_ids: set[str],
) -> dict:
    """Check citations for emptiness, forged/unknown ids, and precision.

    ``citation precision`` = valid citations / all citations. With no citations
    at all, precision is vacuously 1.0 for an empty answer and 0.0 for a
    non-empty one (an uncited answer earns no citation credit).
    """
    answer_text = str(answer or "").strip()
    has_answer = bool(answer_text)
    citations = list(citations or [])
    valid_ids = set(valid_evidence_ids or set())

    forged_ids: list[str] = []
    n_malformed = 0
    n_valid = 0
    for cite in citations:
        if not isinstance(cite, dict) or not cite.get("evidence_id"):
            n_malformed += 1
            continue
        eid = cite["evidence_id"]
        if eid in valid_ids:
            n_valid += 1
        else:
            forged_ids.append(str(eid))
    n_citations = len(citations)
    empty_citation_violation = has_answer and n_citations == 0
    if n_citations:
        precision = n_valid / n_citations
    else:
        precision = 0.0 if has_answer else 1.0
    return {
        "ok": not empty_citation_violation and not forged_ids and n_malformed == 0,
        "answer_has_text": has_answer,
        "n_citations": n_citations,
        "n_valid": n_valid,
        "n_forged": len(forged_ids),
        "forged_ids": forged_ids,
        "n_malformed": n_malformed,
        "empty_citation_violation": empty_citation_violation,
        "vacuous_empty": not has_answer and n_citations == 0,
        "precision": round(precision, 4),
    }


# ---------------------------------------------------------------------------
# LLM-as-a-Judge: pointwise rubric with deterministic fallback
# ---------------------------------------------------------------------------


_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _rubric_tokens(text: str) -> set[str]:
    lower = str(text or "").lower()
    tokens = set(re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}", lower)) | set(_NUM_RE.findall(lower))
    for run in _CJK_RUN_RE.findall(lower):
        if len(run) == 2:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _deterministic_rubric(question: str, answer: str, reference: str) -> dict[str, float]:
    answer = str(answer or "")
    reference = str(reference or "")
    ans_lower = answer.lower()
    if not answer.strip():
        return {dim: 1.0 for dim in _RUBRIC_DIMENSIONS}

    ref_tokens = _rubric_tokens(reference)
    ans_tokens = _rubric_tokens(answer)
    coverage = (len(ref_tokens & ans_tokens) / len(ref_tokens)) if ref_tokens else 0.5
    completeness = 1.0 + 4.0 * coverage

    ref_nums = {float(x) for x in _NUM_RE.findall(reference)}
    ans_nums = {float(x) for x in _NUM_RE.findall(answer)}
    if ref_nums:
        matched = len(ref_nums & ans_nums) / len(ref_nums)
    else:
        matched = 0.6
    fabricated = (
        len(ans_nums - ref_nums) / len(ans_nums) if ans_nums else 0.0
    )
    technical_accuracy = 1.0 + 4.0 * matched - 3.0 * fabricated
    ref_lower = reference.lower()
    ref_units = {unit for unit in ("ghz", "mhz", "mm", "cm", "dbi", "db") if unit in ref_lower}
    ans_units = {unit for unit in ("ghz", "mhz", "mm", "cm", "dbi", "db") if unit in ans_lower}
    if ref_units and ans_units and ref_units.isdisjoint(ans_units):
        technical_accuracy = 1.0

    if any(kw in str(question or "").lower() for kw in _TRADEOFF_KEYWORDS):
        hits = sum(1 for kw in _TRADEOFF_KEYWORDS if kw in ans_lower)
        engineering_tradeoff = 1.0 + min(4.0, float(hits))
    else:
        engineering_tradeoff = 3.0

    return {
        "completeness": round(_clamp(completeness, 1.0, 5.0), 2),
        "technical_accuracy": round(_clamp(technical_accuracy, 1.0, 5.0), 2),
        "engineering_tradeoff": round(_clamp(engineering_tradeoff, 1.0, 5.0), 2),
    }


def pointwise_rubric_score(
    question: str,
    answer: str,
    reference: str,
    *,
    judge_fn: Callable[..., dict] | None = None,
) -> dict:
    """Score an answer on a 1-5 rubric across three dimensions.

    With ``judge_fn`` injected, its scores are used (``scorer="llm_judge"``).
    Without it, a deterministic heuristic scorer runs and the result is
    explicitly tagged ``scorer="deterministic_rubric_fallback"`` — it must
    never be presented as a live LLM judgment. Empty answers are rejected
    before either scorer runs.
    """
    if not str(answer or "").strip():
        scores = {dim: 1.0 for dim in _RUBRIC_DIMENSIONS}
        return {
            "scores": scores,
            "overall": 1.0,
            "scorer": "empty_answer_guard",
            "scale": [1, 5],
        }
    if judge_fn is not None:
        try:
            raw = judge_fn(question=question, answer=answer, reference=reference)
            payload = raw.get("scores", raw) if isinstance(raw, dict) else {}
            scores = {
                dim: _clamp(float(payload[dim]), 1.0, 5.0)
                for dim in _RUBRIC_DIMENSIONS
            }
            return {
                "scores": {k: round(v, 2) for k, v in scores.items()},
                "overall": round(sum(scores.values()) / len(scores), 3),
                "scorer": "llm_judge",
                "scale": [1, 5],
                "judge_raw": raw if isinstance(raw, dict) else {"raw": str(raw)},
            }
        except Exception as exc:  # noqa: BLE001 - fall back, never crash the eval
            fallback = _deterministic_rubric(question, answer, reference)
            return {
                "scores": fallback,
                "overall": round(sum(fallback.values()) / len(fallback), 3),
                "scorer": "deterministic_rubric_fallback",
                "scale": [1, 5],
                "note": f"judge_fn failed ({type(exc).__name__}: {exc}); used fallback",
            }

    scores = _deterministic_rubric(question, answer, reference)
    return {
        "scores": scores,
        "overall": round(sum(scores.values()) / len(scores), 3),
        "scorer": "deterministic_rubric_fallback",
        "scale": [1, 5],
    }


def _extract_json_object(raw: Any) -> dict:
    if isinstance(raw, dict) and "choices" in raw:
        raw = raw["choices"][0]["message"]["content"]
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start = text.find("{")
    if start < 0:
        raise ValueError("judge response contains no JSON object")
    payload, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(payload, dict):
        raise ValueError("judge response must be a JSON object")
    return payload


def make_openai_compatible_judge_fn(
    *,
    client_fn: Callable[..., Any] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str = "deepseek-chat",
    timeout_sec: float = 30.0,
) -> Callable[..., dict]:
    """Build an offline-testable OpenAI-compatible judge without exposing credentials."""
    endpoint = (base_url or "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    secret = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY")

    def judge_fn(**kwargs: Any) -> dict:
        if "answer_a" in kwargs:
            prompt = (
                "Compare two antenna-engineering answers. Return only JSON "
                '{"winner":"A"|"B"|"tie"}. Judge factual accuracy first.\n'
                f"Question: {kwargs.get('question', '')}\nA: {kwargs.get('answer_a', '')}\n"
                f"B: {kwargs.get('answer_b', '')}"
            )
        else:
            prompt = (
                "Score the antenna-engineering answer from 1 to 5. Return only JSON with "
                "numeric completeness, technical_accuracy, engineering_tradeoff fields.\n"
                f"Question: {kwargs.get('question', '')}\nAnswer: {kwargs.get('answer', '')}\n"
                f"Reference: {kwargs.get('reference', '')}"
            )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a strict antenna engineering judge."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        if client_fn is not None:
            raw = client_fn(
                base_url=endpoint[: -len("/chat/completions")],
                api_key=secret,
                timeout_sec=float(timeout_sec),
                **payload,
            )
        else:
            if not secret:
                raise ValueError("an API key or injected client_fn is required")
            req = urllib_request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {secret}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=float(timeout_sec)) as response:
                raw = json.loads(response.read().decode("utf-8"))
        return _extract_json_object(raw)

    return judge_fn


# ---------------------------------------------------------------------------
# LLM-as-a-Judge: pairwise A/B with position-bias detection
# ---------------------------------------------------------------------------


def _normalize_winner(raw: Any) -> str:
    winner = str((raw or {}).get("winner") if isinstance(raw, dict) else raw).strip()
    if winner not in {"A", "B", "tie"}:
        raise ValueError(f"judge_fn must return winner in {{'A','B','tie'}}, got {winner!r}")
    return winner


def pairwise_ab_judge(
    question: str,
    answer_a: str,
    answer_b: str,
    *,
    judge_fn: Callable[..., dict],
) -> dict:
    """Run both (A, B) and (B, A) orders; a flipped winner becomes a tie.

    ``judge_fn(question=..., answer_a=..., answer_b=...)`` must return a dict
    with ``winner`` in ``{"A", "B", "tie"}`` where "A" refers to the
    ``answer_a`` argument of that call. If the normalized winner flips when
    the order is swapped, the result is ``winner="tie"`` with
    ``position_bias_detected=True``.
    """
    if judge_fn is None:
        raise ValueError("pairwise_ab_judge requires an injected judge_fn")
    raw_ab = judge_fn(question=question, answer_a=answer_a, answer_b=answer_b)
    winner_ab = _normalize_winner(raw_ab)
    raw_ba = judge_fn(question=question, answer_a=answer_b, answer_b=answer_a)
    winner_ba_positional = _normalize_winner(raw_ba)
    # In the swapped call, position "A" held answer_b and position "B" held answer_a.
    winner_ba = {"A": "B", "B": "A", "tie": "tie"}[winner_ba_positional]
    position_bias = winner_ab != winner_ba
    winner = "tie" if position_bias else winner_ab
    return {
        "winner": winner,
        "position_bias_detected": position_bias,
        "order_ab_winner": winner_ab,
        "order_ba_winner_normalized": winner_ba,
        "raw": [raw_ab, raw_ba],
    }


# ---------------------------------------------------------------------------
# Judge calibration against human labels
# ---------------------------------------------------------------------------


def _binary_labels(labels: list[int], *, name: str) -> list[int]:
    out: list[int] = []
    for value in labels:
        if isinstance(value, bool):
            out.append(int(value))
        elif isinstance(value, int) and value in (0, 1):
            out.append(value)
        else:
            raise ValueError(f"{name} labels must be binary 0/1, got {value!r}")
    return out


def calibrate_judge(human_labels: list[int], judge_labels: list[int]) -> dict:
    """Confusion matrix + rates + exact Cohen's Kappa for judge vs human.

    Labels are binary: 1 = pass, 0 = fail. Rates follow the standard binary
    definitions (positive class = pass):

    - ``false_positive_rate`` = fp / (fp + tn): among human-FAIL items, the
      fraction the judge passed. This is the **leak rate** (judge marks a
      human-fail as pass); also reported as ``leak_rate``.
    - ``false_negative_rate`` = fn / (fn + tp): among human-PASS items, the
      fraction the judge rejected. This is the **over-reject rate** (误杀率,
      judge rejects a human-pass); also reported as ``over_reject_rate``.

    A rate whose denominator is zero is reported as ``None`` (undefined), not
    0. Cohen's Kappa uses ``kappa = (po - pe) / (1 - pe)``; in the degenerate
    single-class case (pe == 1) it falls back to 1.0 on perfect agreement and
    0.0 otherwise, never raising ZeroDivisionError.
    """
    human = _binary_labels(list(human_labels or []), name="human")
    judge = _binary_labels(list(judge_labels or []), name="judge")
    if len(human) != len(judge):
        raise ValueError(
            f"label length mismatch: human={len(human)} judge={len(judge)}"
        )
    n = len(human)
    if n == 0:
        raise ValueError("calibrate_judge requires at least one label pair")

    tp = sum(1 for h, j in zip(human, judge) if h == 1 and j == 1)
    fp = sum(1 for h, j in zip(human, judge) if h == 0 and j == 1)
    tn = sum(1 for h, j in zip(human, judge) if h == 0 and j == 0)
    fn = sum(1 for h, j in zip(human, judge) if h == 1 and j == 0)

    accuracy = (tp + tn) / n
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (fn + tp) if (fn + tp) else None

    po = accuracy
    p_human_pos = (tp + fn) / n
    p_judge_pos = (tp + fp) / n
    pe = p_human_pos * p_judge_pos + (1 - p_human_pos) * (1 - p_judge_pos)
    if pe < 1.0:
        kappa = (po - pe) / (1 - pe)
    else:
        kappa = 1.0 if po == 1.0 else 0.0

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "false_positive_rate": (round(fpr, 4) if fpr is not None else None),
        "false_negative_rate": (round(fnr, 4) if fnr is not None else None),
        "leak_rate": (round(fpr, 4) if fpr is not None else None),
        "over_reject_rate": (round(fnr, 4) if fnr is not None else None),
        "po": round(po, 4),
        "pe": round(pe, 4),
        "kappa": round(kappa, 4),
        "definitions": {
            "positive_class": "pass (1)",
            "false_positive_rate": "fp/(fp+tn): human-fail passed by judge (= leak_rate)",
            "false_negative_rate": "fn/(fn+tp): human-pass rejected by judge (= over_reject_rate, 误杀率)",
            "kappa": "Cohen's kappa = (po - pe) / (1 - pe); pe==1 degenerate -> 1.0 if perfect agreement else 0.0",
        },
    }


# ---------------------------------------------------------------------------
# Hybrid combiner
# ---------------------------------------------------------------------------


def hybrid_score(
    hard_score: float,
    judge_score_0_to_1: float,
    *,
    hard_weight: float = 0.70,
) -> dict:
    """Combine a deterministic hard score with a normalized judge score.

    Both inputs are clamped to [0, 1] (clamping is reported, never silent).
    ``combined = hard_weight * hard + (1 - hard_weight) * judge``.
    """
    if not 0.0 <= hard_weight <= 1.0:
        raise ValueError(f"hard_weight must be in [0, 1], got {hard_weight}")
    hard_raw = float(hard_score)
    judge_raw = float(judge_score_0_to_1)
    hard = _clamp(hard_raw, 0.0, 1.0)
    judge = _clamp(judge_raw, 0.0, 1.0)
    combined = hard_weight * hard + (1.0 - hard_weight) * judge
    return {
        "combined": round(combined, 4),
        "hard_score": round(hard, 4),
        "judge_score": round(judge, 4),
        "hard_weight": hard_weight,
        "judge_weight": round(1.0 - hard_weight, 4),
        "clamped": hard != hard_raw or judge != judge_raw,
    }
