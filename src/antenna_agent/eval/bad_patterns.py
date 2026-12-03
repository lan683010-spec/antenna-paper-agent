"""Agent Bad-Pattern audit: classify run failures and aggregate case evidence.

The six canonical patterns (BP-01..BP-06) are detected from plain ``dict``
run reports (the schema produced by ``antenna_agent.agent.run.run_agent`` and
by ``cases/*/reports/stage_result.json``). Detection is deterministic and
offline: no model calls, no network, no HFSS.

Severity is advisory; the pattern id and the machine-readable ``evidence``
payload are the contract.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BP01 = "BP-01"
BP02 = "BP-02"
BP03 = "BP-03"
BP04 = "BP-04"
BP05 = "BP-05"
BP06 = "BP-06"

BAD_PATTERNS: dict[str, dict[str, str]] = {
    BP01: {
        "name": "retrieval_miss_or_evidence_void",
        "description": (
            "Retrieval returned zero hits, or parameter evidence rows are mostly "
            "missing/unknown (> 60%)."
        ),
        "severity": "medium",
    },
    BP02: {
        "name": "numerical_band_hallucination_or_empty_citation",
        "description": (
            "ok answer with empty evidence_ids, or a claimed frequency/band that "
            "does not overlap the expected paper band."
        ),
        "severity": "high",
    },
    BP03: {
        "name": "tool_loop_no_progress_token_waste",
        "description": (
            "stop_reason == 'no_progress', or >= 6 tool calls on a failed run."
        ),
        "severity": "medium",
    },
    BP04: {
        "name": "context_compaction_parameter_loss",
        "description": (
            "Compaction dropped key numbers / units / evidence_ids "
            "(see check_compaction_fidelity)."
        ),
        "severity": "high",
    },
    BP05: {
        "name": "modeling_geometry_boundary_port_or_unit_approx_violation",
        "description": (
            "paper_match reports unit_approx, S11_min worse than -10 dB, or HFSS "
            "geometry/boundary/port validation errors."
        ),
        "severity": "high",
    },
    BP06: {
        "name": "external_dependency_rate_limit_auth_failover",
        "description": (
            "LLMRateLimitError / timeout / auth errors, non-empty downgrade_events, "
            "or stderr noise (e.g. 'Loading weights:') recorded in errors."
        ),
        "severity": "medium",
    },
}

_MISSING_ROW_STATES = {"missing", "unknown"}
_OK_STATUSES = {"completed", "ok", "success", "finished", "done"}
_REAL_API_MODES = {"real", "live", "deepseek", "api", "online", "real_api"}

_RANGE_GHZ_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:[-–~—]|to)\s*(-?\d+(?:\.\d+)?)\s*GHz", re.IGNORECASE
)
_SINGLE_GHZ_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*GHz", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_ALPHA_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[一-鿿]{2,}")
# A dash between two digits is a range separator ("24-38 GHz"), not a minus
# sign; normalize it to a space before extracting signed numeric tokens.
_RANGE_DASH_RE = re.compile(r"(?<=\d)\s*[-–~—]\s*(?=\d)")
_DASH_TRANSLATION = str.maketrans({"–": "-", "—": "-", "−": "-"})
_NUM_TOL = 1e-6


def _normalize_dashes(text: str) -> str:
    """Map en/em/minus-sign dashes to ASCII '-' so dash rules apply uniformly."""
    return text.translate(_DASH_TRANSLATION)


def _numeric_tokens(text: str) -> list[float]:
    """Extract float tokens; digit-dash-digit runs split into both endpoints."""
    normalized = _RANGE_DASH_RE.sub(" ", _normalize_dashes(text))
    values: list[float] = []
    for token in _NUM_RE.findall(normalized):
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values

_BP06_ERROR_MARKERS = (
    "llmratelimiterror",
    "ratelimit",
    "rate limit",
    "rate_limit",
    "http 429",
    "status 429",
    "llmtimeouterror",
    "timeout",
    "timed out",
    "llmautherror",
    "unauthorized",
    "401",
    "loading weights:",
    "remotedisconnected",
    "transport failure",
    "connection reset",
)


def _finding(
    pattern_id: str,
    *,
    case_id: str,
    detail: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    meta = BAD_PATTERNS[pattern_id]
    return {
        "pattern_id": pattern_id,
        "pattern_name": meta["name"],
        "severity": meta["severity"],
        "case_id": case_id,
        "detail": detail,
        "evidence": evidence,
    }


def _run_ok(run: dict[str, Any]) -> bool:
    if "ok" in run:
        return bool(run.get("ok"))
    status = str(run.get("status") or "").lower()
    if status:
        return status in _OK_STATUSES and not run.get("errors")
    return False


def _run_total_tokens(run: dict[str, Any]) -> int:
    usage = run.get("token_usage")
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, (int, float)) and not isinstance(total, bool):
            return int(total)
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        if prompt or completion:
            return int(prompt) + int(completion)
    total = 0
    for key in ("prompt_tokens", "completion_tokens"):
        value = run.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total += int(value)
    return total


def _flatten_errors(errors: Any) -> str:
    parts: list[str] = []
    if isinstance(errors, (list, tuple)):
        for item in errors:
            if isinstance(item, dict):
                parts.append(json.dumps(item, ensure_ascii=False, default=str))
            else:
                parts.append(str(item))
    elif errors:
        parts.append(str(errors))
    return "\n".join(parts)


def _parameter_rows_missing_ratio(run: dict[str, Any]) -> tuple[float | None, int]:
    rows = (
        run.get("parameter_rows")
        or run.get("evidence_rows")
        or run.get("parameter_evidence")
        or []
    )
    if isinstance(rows, list) and rows:
        bad = 0
        total = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            state = str(
                row.get("status") or row.get("state") or row.get("verdict") or ""
            ).lower()
            if not state:
                continue
            total += 1
            if state in _MISSING_ROW_STATES:
                bad += 1
        if total:
            return bad / total, total
    ratio = run.get("evidence_missing_ratio")
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        return float(ratio), -1
    return None, 0


def _claimed_bands(run: dict[str, Any]) -> list[tuple[float, float]]:
    """Return claimed (lo, hi) GHz intervals from explicit fields or answer text."""
    bands: list[tuple[float, float]] = []
    explicit = run.get("claimed_band_ghz") or run.get("band_ghz")
    if isinstance(explicit, (list, tuple)) and len(explicit) == 2:
        try:
            lo, hi = float(explicit[0]), float(explicit[1])
            bands.append((min(lo, hi), max(lo, hi)))
        except (TypeError, ValueError):
            pass
    elif isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
        bands.append((float(explicit), float(explicit)))
    answer = str(run.get("answer") or "")
    for match in _RANGE_GHZ_RE.finditer(answer):
        lo, hi = float(match.group(1)), float(match.group(2))
        bands.append((min(lo, hi), max(lo, hi)))
    if not bands:
        for match in _SINGLE_GHZ_RE.finditer(answer):
            value = float(match.group(1))
            bands.append((value, value))
    return bands


def _band_overlaps(
    claimed: tuple[float, float], expected: tuple[float, float]
) -> bool:
    return claimed[0] <= expected[1] and expected[0] <= claimed[1]


def classify_run_bad_patterns(
    run: dict[str, Any],
    *,
    case_id: str,
    expected_band_ghz: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Classify one agent run report against the six canonical bad patterns."""
    findings: list[dict[str, Any]] = []
    if not isinstance(run, dict):
        return findings

    # --- BP-01: retrieval miss / evidence void -----------------------------
    n_hits = run.get("n_hits")
    if n_hits is None and isinstance(run.get("retrieve_summary"), dict):
        rs = run["retrieve_summary"]
        n_hits = rs.get("n_hits", rs.get("hits", rs.get("total_hits")))
    if isinstance(n_hits, list):
        n_hits = len(n_hits)
    if isinstance(n_hits, (int, float)) and not isinstance(n_hits, bool) and n_hits == 0:
        findings.append(
            _finding(
                BP01,
                case_id=case_id,
                detail="retrieval returned zero hits (n_hits==0)",
                evidence={"n_hits": 0},
            )
        )
    ratio, row_count = _parameter_rows_missing_ratio(run)
    if ratio is not None and ratio > 0.60:
        findings.append(
            _finding(
                BP01,
                case_id=case_id,
                detail=(
                    f"parameter evidence rows mostly missing/unknown "
                    f"({ratio:.0%} > 60%)"
                ),
                evidence={
                    "missing_unknown_ratio": round(ratio, 4),
                    "rows_considered": row_count,
                },
            )
        )

    ok = _run_ok(run)
    answer = str(run.get("answer") or "").strip()
    evidence_ids = run.get("evidence_ids") or []

    # --- BP-02: hallucination / empty citation ------------------------------
    if ok and answer and not evidence_ids:
        findings.append(
            _finding(
                BP02,
                case_id=case_id,
                detail="ok=True with non-empty answer but empty evidence_ids",
                evidence={"answer_chars": len(answer), "evidence_ids": []},
            )
        )
    if expected_band_ghz is not None:
        expected = (
            min(expected_band_ghz),
            max(expected_band_ghz),
        )
        claimed = _claimed_bands(run)
        if claimed and not any(_band_overlaps(c, expected) for c in claimed):
            findings.append(
                _finding(
                    BP02,
                    case_id=case_id,
                    detail=(
                        f"claimed band/frequency {claimed} does not overlap "
                        f"expected paper band {expected} GHz"
                    ),
                    evidence={
                        "claimed_bands_ghz": [list(c) for c in claimed],
                        "expected_band_ghz": list(expected),
                    },
                )
            )

    # --- BP-03: tool loop / no_progress ------------------------------------
    stop_reason = run.get("stop_reason")
    tool_calls = run.get("tool_calls")
    if isinstance(tool_calls, list):
        tool_calls = len(tool_calls)
    if stop_reason == "no_progress":
        findings.append(
            _finding(
                BP03,
                case_id=case_id,
                detail="stop_reason == 'no_progress'",
                evidence={"stop_reason": stop_reason, "tool_calls": tool_calls},
            )
        )
    if (
        isinstance(tool_calls, (int, float))
        and not isinstance(tool_calls, bool)
        and tool_calls >= 6
        and not ok
    ):
        findings.append(
            _finding(
                BP03,
                case_id=case_id,
                detail=f"tool_calls={int(tool_calls)} >= 6 on a failed run",
                evidence={"tool_calls": int(tool_calls), "ok": ok},
            )
        )

    # --- BP-04: compaction fidelity (pre-computed by caller) ----------------
    fidelity = run.get("compaction_fidelity")
    if isinstance(fidelity, dict) and fidelity.get("ok") is False:
        findings.append(
            _finding(
                BP04,
                case_id=case_id,
                detail="context compaction lost key facts",
                evidence={
                    "missing": fidelity.get("missing") or [],
                    "fidelity": fidelity.get("fidelity"),
                },
            )
        )

    # --- BP-05: modeling / unit-approx / HFSS validation --------------------
    paper_match = run.get("paper_match")
    if isinstance(paper_match, str) and "unit_approx" in paper_match.lower():
        findings.append(
            _finding(
                BP05,
                case_id=case_id,
                detail="paper_match indicates unit_approx mismatch",
                evidence={"paper_match": paper_match},
            )
        )
    elif isinstance(paper_match, dict):
        unit_approx = (
            paper_match.get("unit_approx")
            or paper_match.get("status") == "unit_approx"
            or paper_match.get("match") == "unit_approx"
            or paper_match.get("match_kind") == "unit_approx"
            or paper_match.get("kind") == "unit_approx"
        )
        if unit_approx:
            findings.append(
                _finding(
                    BP05,
                    case_id=case_id,
                    detail="paper_match indicates unit_approx mismatch",
                    evidence={"paper_match": paper_match},
                )
            )
        s11 = None
        for key in ("s11_min_db", "S11_min_db", "s11_min", "S11_min"):
            value = paper_match.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                s11 = float(value)
                break
        if s11 is not None and s11 > -10.0:
            findings.append(
                _finding(
                    BP05,
                    case_id=case_id,
                    detail=f"S11_min={s11} dB worse than -10 dB threshold",
                    evidence={"s11_min_db": s11, "threshold_db": -10.0},
                )
            )
    hfss = run.get("hfss") or {}
    if isinstance(hfss, dict):
        hfss_errors = (
            hfss.get("validation_errors")
            or hfss.get("geometry_violations")
            or hfss.get("boundary_errors")
            or hfss.get("port_errors")
            or hfss.get("errors")
        )
        if hfss.get("ok") is False or hfss_errors:
            findings.append(
                _finding(
                    BP05,
                    case_id=case_id,
                    detail="HFSS validation/geometry/boundary/port errors",
                    evidence={"hfss": hfss if len(str(hfss)) < 2000 else {"ok": hfss.get("ok"), "errors": hfss_errors}},
                )
            )

    # --- BP-06: external dependency / rate limit / failover -----------------
    error_text = _flatten_errors(run.get("errors")).lower()
    exception_text = str(run.get("exception") or "").lower()
    haystack = f"{error_text}\n{exception_text}"
    hits = sorted({m for m in _BP06_ERROR_MARKERS if m in haystack})
    if hits:
        findings.append(
            _finding(
                BP06,
                case_id=case_id,
                detail=f"external dependency error markers: {', '.join(hits)}",
                evidence={"markers": hits},
            )
        )
    downgrade_events = run.get("downgrade_events")
    if downgrade_events is None and isinstance(run.get("api_failover"), dict):
        downgrade_events = run["api_failover"].get("downgrade_events")
    if downgrade_events:
        findings.append(
            _finding(
                BP06,
                case_id=case_id,
                detail=f"downgrade_events non-empty ({len(downgrade_events)} events)",
                evidence={"downgrade_events": list(downgrade_events)[:10]},
            )
        )
    return findings


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fact_present(item: Any, text: str, norm_text: str) -> bool:
    if item is None:
        return False
    if isinstance(item, bool):
        return str(item) in text
    if isinstance(item, (int, float)):
        target = float(item)
        return any(abs(found - target) <= _NUM_TOL for found in _numeric_tokens(text))
    needle = _normalize_ws(str(item))
    if not needle:
        return False
    if needle in norm_text:
        return True
    # Fuzzy fallback: every numeric token and every alpha token of the fact
    # must survive somewhere in the text (handles en-dash / unit spacing).
    numbers = _numeric_tokens(needle)
    words = _ALPHA_RE.findall(needle)
    if not numbers and not words:
        return False
    text_numbers = _numeric_tokens(text)
    norm_lower = norm_text.lower()
    return all(
        any(abs(found - want) <= _NUM_TOL for found in text_numbers)
        for want in numbers
    ) and all(w.lower() in norm_lower for w in words)


def check_compaction_fidelity(
    before_facts: dict[str, Any], after_text: str
) -> dict[str, Any]:
    """Verify key numbers / units / evidence_ids survive context compaction.

    ``before_facts`` maps a fact name to a value (number, string, or a list of
    values, e.g. evidence_ids). A value survives when it is still recoverable
    from ``after_text``: numeric tokens compare by float value within 1e-6
    (so ``-23.40`` matches ``-23.4``, and a digit-dash-digit run is a range,
    so ``24-38`` / ``24–38`` both yield endpoints ``24`` and ``38``); strings
    tolerate whitespace and dash-style differences.
    """
    text = str(after_text or "")
    norm_text = _normalize_ws(text)
    missing: list[str] = []
    details: list[dict[str, Any]] = []
    checked = 0
    survived = 0
    for key, value in (before_facts or {}).items():
        items = list(value) if isinstance(value, (list, tuple, set)) else [value]
        for item in items:
            checked += 1
            present = _fact_present(item, text, norm_text)
            if present:
                survived += 1
            else:
                missing.append(f"{key}:{item}")
            details.append({"key": key, "value": item, "present": present})
    fidelity = (survived / checked) if checked else 1.0
    return {
        "ok": not missing,
        "checked": checked,
        "survived": survived,
        "missing": missing,
        "fidelity": round(fidelity, 4),
        "details": details,
    }


def _classify_api_kind(stage_result: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    mode = str(stage_result.get("llm_mode") or "").strip().lower()
    if mode in _REAL_API_MODES:
        return "real_api"
    if mode:
        if any(tok in mode for tok in ("模拟", "simulat", "mock", "scripted", "cursor")):
            return "simulated"
        if mode.startswith(("live", "real", "deepseek", "gemini", "zhipu", "api")):
            return "real_api"
        return "simulated"
    if any(run.get("model_api_executed") for run in runs if isinstance(run, dict)):
        return "real_api"
    return "unknown"


def _stage_run_context(stage_result: dict[str, Any]) -> dict[str, Any]:
    """Normalize stage-level summaries into per-run classification inputs."""
    ctx: dict[str, Any] = {}
    retrieve = stage_result.get("retrieve_summary")
    if isinstance(retrieve, dict):
        n_hits = retrieve.get("n_hits", retrieve.get("hits", retrieve.get("total_hits")))
        if isinstance(n_hits, list):
            n_hits = len(n_hits)
        if n_hits is not None:
            ctx["n_hits"] = n_hits

    evidence_summary = stage_result.get("evidence_summary")
    rows = None
    if isinstance(evidence_summary, dict):
        rows = evidence_summary.get("rows") or evidence_summary.get("parameter_rows")
        if rows is None:
            total = evidence_summary.get("total")
            missing = evidence_summary.get("missing")
            unknown = evidence_summary.get("unknown")
            if isinstance(total, (int, float)) and total:
                bad = (missing or 0) + (unknown or 0)
                ctx["evidence_missing_ratio"] = bad / total
    if rows is None:
        evidence = stage_result.get("evidence")
        if isinstance(evidence, list):
            rows = evidence
        elif isinstance(evidence, dict):
            rows = evidence.get("rows") or evidence.get("parameters")
    if isinstance(rows, list) and rows:
        ctx["parameter_rows"] = rows

    failover = stage_result.get("api_failover")
    if isinstance(failover, dict):
        events = failover.get("downgrade_events")
        if events is None and failover.get("ok") is False:
            events = [{"api_failover": failover.get("error") or "failover"}]
        if events:
            ctx["downgrade_events"] = events
    elif isinstance(failover, list) and failover:
        ctx["downgrade_events"] = failover

    paper_match = stage_result.get("paper_match")
    if (isinstance(paper_match, dict) and paper_match) or (
        isinstance(paper_match, str) and paper_match.strip()
    ):
        ctx["paper_match"] = paper_match
    hfss = stage_result.get("hfss")
    if isinstance(hfss, dict) and hfss:
        ctx["hfss"] = hfss
    return ctx


def _expected_band(stage_result: dict[str, Any]) -> tuple[float, float] | None:
    paper_match = stage_result.get("paper_match")
    candidates: list[Any] = []
    if isinstance(paper_match, dict):
        candidates.append(paper_match.get("expected_band_ghz"))
        candidates.append(paper_match.get("reference_target_band_ghz"))
    candidates.append(stage_result.get("expected_band_ghz"))
    for cand in candidates:
        if isinstance(cand, (list, tuple)) and len(cand) == 2:
            try:
                lo, hi = float(cand[0]), float(cand[1])
            except (TypeError, ValueError):
                continue
            return (min(lo, hi), max(lo, hi))
    return None


def analyze_case_stage_result(stage_result: dict[str, Any], *, case_id: str) -> dict[str, Any]:
    """Audit one ``cases/*/reports/stage_result.json`` document.

    Expected keys: ``llm_mode``, ``evidence``, ``evidence_summary``,
    ``retrieve_summary``, ``api_failover``, ``agent_summary`` (with a ``runs``
    list), ``hfss``, ``paper_match``. All keys are optional; missing summaries
    simply narrow the detectable patterns. Real-API and simulated runs are
    never conflated: the case lands in exactly one ``api_kind`` bucket.
    """
    if not isinstance(stage_result, dict):
        return {
            "case_id": case_id,
            "ok": False,
            "error": "stage_result is not a dict",
            "api_kind": "unknown",
            "runs": [],
            "pattern_counts": {bp: 0 for bp in BAD_PATTERNS},
            "total_tokens": 0,
            "wasted_tokens": 0,
            "wasted_token_ratio": None,
        }

    agent_summary = stage_result.get("agent_summary")
    runs = []
    if isinstance(agent_summary, dict):
        raw_runs = agent_summary.get("runs")
        if isinstance(raw_runs, list):
            runs = [r for r in raw_runs if isinstance(r, dict)]
    summary_model = agent_summary.get("model") if isinstance(agent_summary, dict) else None

    stage_ctx = _stage_run_context(stage_result)
    expected_band = _expected_band(stage_result)

    run_entries: list[dict[str, Any]] = []
    pattern_counts = {bp: 0 for bp in BAD_PATTERNS}
    total_tokens = 0
    wasted_tokens = 0
    for index, run in enumerate(runs):
        merged = dict(stage_ctx)
        merged.update(run)
        findings = classify_run_bad_patterns(
            merged, case_id=case_id, expected_band_ghz=expected_band
        )
        for finding in findings:
            pattern_counts[finding["pattern_id"]] += 1
        tokens = _run_total_tokens(run)
        total_tokens += tokens
        ok = _run_ok(run)
        stop_reason = run.get("stop_reason")
        run_err_text = _flatten_errors(run.get("errors")).lower()
        run_rate_limited = any(
            m in run_err_text for m in ("llmratelimiterror", "rate limit", "rate_limit", "429", "timeout")
        )
        wasted = (
            (not ok)
            or stop_reason in {"no_progress", "max_graph_steps", "LLMRateLimitError"}
            or run_rate_limited
        )
        if wasted:
            wasted_tokens += tokens
        run_entries.append(
            {
                "run_id": run.get("run_id") or run.get("thread_id") or f"run_{index}",
                "q": run.get("q") or run.get("question"),
                "model": run.get("model") or summary_model,
                "ok": ok,
                "stop_reason": stop_reason,
                "tool_calls": run.get("tool_calls")
                if not isinstance(run.get("tool_calls"), list)
                else len(run.get("tool_calls") or []),
                "tokens": tokens,
                "wasted": wasted,
                "patterns": findings,
            }
        )

    case_ok = stage_result.get("ok")
    if case_ok is None:
        case_ok = bool(runs) and all(entry["ok"] for entry in run_entries)
    return {
        "case_id": case_id,
        "llm_mode": stage_result.get("llm_mode"),
        "api_kind": _classify_api_kind(stage_result, runs),
        "ok": bool(case_ok),
        "n_runs": len(run_entries),
        "runs": run_entries,
        "pattern_counts": pattern_counts,
        "total_tokens": total_tokens,
        "wasted_tokens": wasted_tokens,
        "wasted_token_ratio": (
            round(wasted_tokens / total_tokens, 4) if total_tokens else None
        ),
    }


def analyze_cases_directory(cases_dir: Path) -> dict[str, Any]:
    """Aggregate bad-pattern audit across ``cases_dir/*/reports/stage_result.json``."""
    cases_dir = Path(cases_dir)
    per_case: list[dict[str, Any]] = []
    load_errors: list[dict[str, str]] = []
    files = sorted(cases_dir.glob("*/reports/stage_result.json")) if cases_dir.is_dir() else []
    for path in files:
        case_id = path.parent.parent.name
        try:
            stage_result = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(stage_result, dict):
                raise ValueError("stage_result must be an object")
            per_case.append(analyze_case_stage_result(stage_result, case_id=case_id))
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            load_errors.append({"case_id": case_id, "error": f"{type(exc).__name__}: {exc}"})

    if not cases_dir.is_dir():
        coverage = "missing_dir"
    elif not files:
        coverage = "empty"
    elif not per_case:
        coverage = "all_unreadable"
    elif load_errors:
        coverage = "partial"
    else:
        coverage = "complete"
    pattern_frequency = {bp: 0 for bp in BAD_PATTERNS}
    pattern_findings = {bp: 0 for bp in BAD_PATTERNS}
    real_api_case_ids: list[str] = []
    simulated_case_ids: list[str] = []
    unknown_mode_case_ids: list[str] = []
    total_tokens = 0
    wasted_tokens = 0
    failures: list[dict[str, Any]] = []
    for case in per_case:
        if case["api_kind"] == "real_api":
            real_api_case_ids.append(case["case_id"])
        elif case["api_kind"] == "simulated":
            simulated_case_ids.append(case["case_id"])
        else:
            unknown_mode_case_ids.append(case["case_id"])
        total_tokens += case["total_tokens"]
        wasted_tokens += case["wasted_tokens"]
        for bp, count in case["pattern_counts"].items():
            pattern_findings[bp] += count
            if count:
                pattern_frequency[bp] += 1
        for run in case["runs"]:
            if run["wasted"] or run["patterns"]:
                failures.append(
                    {
                        "case_id": case["case_id"],
                        "q": run["q"],
                        "model": run["model"],
                        "stop_reason": run["stop_reason"],
                        "tokens": run["tokens"],
                        "evidence": [
                            {
                                "pattern_id": f["pattern_id"],
                                "detail": f["detail"],
                            }
                            for f in run["patterns"]
                        ],
                    }
                )
    failures.sort(key=lambda f: (-f["tokens"], -len(f["evidence"])))

    return {
        "ok": coverage in {"complete", "empty"},
        "coverage_status": coverage,
        "unreadable_cases": len(load_errors),
        "cases_dir": str(cases_dir),
        "cases_found": len(per_case),
        "load_errors": load_errors,
        "total_cases": len(per_case),
        "real_api_cases": len(real_api_case_ids),
        "simulated_cases": len(simulated_case_ids),
        "unknown_mode_cases": len(unknown_mode_case_ids),
        "real_api_case_ids": real_api_case_ids,
        "simulated_case_ids": simulated_case_ids,
        "unknown_mode_case_ids": unknown_mode_case_ids,
        "per_case": per_case,
        "pattern_frequency": pattern_frequency,
        "pattern_findings": pattern_findings,
        "total_tokens": total_tokens,
        "wasted_tokens": wasted_tokens,
        "wasted_token_ratio": (
            round(wasted_tokens / total_tokens, 4) if total_tokens else None
        ),
        "top_failures": failures[:5],
    }
