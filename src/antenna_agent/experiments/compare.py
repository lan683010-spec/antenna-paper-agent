"""Compare candidate metrics to a frozen TargetSpec under matching conditions."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_json
from typing import Any


def build_target_spec(
    *,
    case_id: str,
    metric: str,
    frequency: float | None = None,
    frequency_unit: str = "GHz",
    port: str | None = None,
    port_i: str | None = None,
    port_j: str | None = None,
    reference_impedance_ohm: float | None = 50.0,
    threshold_db: float | None = None,
    target_value_db: float | None = None,
    tolerance_db: float | None = None,
    excitations: list[list[float]] | None = None,
    higher_is_better: bool | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    if higher_is_better is None:
        higher_is_better = False
    return {
        "schema_version": 1,
        "owner": "antenna_agent.target_spec",
        "case_id": case_id,
        "metric": metric,
        "frequency": frequency,
        "frequency_unit": frequency_unit,
        "port": port,
        "port_i": port_i,
        "port_j": port_j,
        "reference_impedance_ohm": reference_impedance_ohm,
        "threshold_db": threshold_db,
        "target_value_db": target_value_db,
        "tolerance_db": tolerance_db,
        "excitations": excitations,
        "higher_is_better": higher_is_better,
        "notes": notes or [],
    }


_CONDITION_KEYS = (
    "metric",
    "frequency",
    "frequency_unit",
    "port",
    "port_i",
    "port_j",
    "reference_impedance_ohm",
)


def condition_group_id(
    *,
    case_id: str,
    metric: str,
    frequency: float | None = None,
    frequency_unit: str | None = "GHz",
    port: str | None = None,
    port_i: str | None = None,
    port_j: str | None = None,
    reference_impedance_ohm: float | None = None,
    excitations: Any = None,
    board: str = "synthetic",
) -> str:
    """Stable id for one comparable condition group (case + metric + conditions + board)."""
    body = {
        "case_id": case_id,
        "metric": metric,
        "frequency": frequency,
        "frequency_unit": frequency_unit,
        "port": port,
        "port_i": port_i,
        "port_j": port_j,
        "reference_impedance_ohm": reference_impedance_ohm,
        "excitations": excitations,
        "board": board,
    }
    return "cg_" + sha256_json(body)[:20]


def _conditions_match(target: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """Missing required conditions are gaps — never treat unknown as a match."""
    gaps: list[str] = []
    for key in _CONDITION_KEYS:
        tv, cv = target.get(key), candidate.get(key)
        target_set = tv not in (None, "")
        cand_set = cv not in (None, "")
        if target_set and not cand_set:
            gaps.append(f"condition missing on candidate: {key} (target={tv!r})")
            continue
        if cand_set and not target_set:
            gaps.append(f"condition missing on target: {key} (candidate={cv!r})")
            continue
        if not target_set and not cand_set:
            # Both absent: only ok for keys not required by metric shape.
            if key in {"metric", "frequency_unit"}:
                gaps.append(f"required condition {key} missing on both sides")
            continue
        if key == "frequency":
            if abs(float(tv) - float(cv)) > 1e-9:
                gaps.append(f"frequency mismatch: {tv} vs {cv}")
        elif key == "reference_impedance_ohm":
            if float(tv) != float(cv):
                gaps.append(f"reference_impedance mismatch: {tv} vs {cv}")
        elif tv != cv:
            gaps.append(f"condition mismatch {key}: target={tv!r} candidate={cv!r}")

    # Excitations: if either side declares them, both must match.
    te, ce = target.get("excitations"), candidate.get("excitations")
    if te is not None or ce is not None:
        if te is None or ce is None:
            gaps.append("excitations missing on one side; unknown is not a match")
        elif te != ce:
            gaps.append("excitations mismatch")
    return gaps


def eligibility_from_evidence(
    *,
    run_state: str | None,
    source_mode: str | None,
    data_hash: str | None,
    convergence: dict[str, Any] | None = None,
    solve_completed: bool | None = None,
    caller_verified: bool = False,
    ledger_verified: bool = False,
    export_hash_ok: bool | None = None,
    case_id: str | None = None,
    ledger_case_id: str | None = None,
) -> dict[str, Any]:
    """Derive ranking board from trusted ledger evidence — not caller strings alone.

    ``source_mode='live'`` + ``verified=true`` + arbitrary ``data_hash`` without
    ``ledger_verified`` never creates ``verified_real``.
    """
    gaps: list[str] = []
    if run_state != "succeeded":
        gaps.append(f"run_state {run_state!r} not eligible")
    if not data_hash:
        gaps.append("data_hash missing from ledger/export evidence")
    if source_mode in {None, ""}:
        gaps.append("source_mode missing")
    conv = convergence or {}
    if solve_completed is not True and source_mode in {"live", "replay"}:
        gaps.append("solve_completed is not True")
    if conv.get("numerically_converged") is not True and source_mode in {"live", "replay"}:
        gaps.append("numerically_converged is not True (unknown≠pass)")
    if export_hash_ok is False:
        gaps.append("export body hash verification failed")
    if ledger_case_id is not None and case_id is not None and ledger_case_id != case_id:
        gaps.append(f"cross-case ledger refused: {ledger_case_id!r} != {case_id!r}")

    synthetic = source_mode in {"scripted", "mock", "touchstone"}
    # Real board requires program-resolved ledger evidence, not parameter self-claims.
    real_ok = (
        ledger_verified
        and source_mode in {"live", "replay"}
        and bool(data_hash)
        and run_state == "succeeded"
        and solve_completed is True
        and conv.get("numerically_converged") is True
        and export_hash_ok is not False
        and (ledger_case_id is None or ledger_case_id == case_id)
    )
    synthetic_ok = (
        run_state in (None, "succeeded")
        and source_mode in {"scripted", "mock", "touchstone"}
        and data_hash is not None
    )
    if caller_verified and not real_ok:
        gaps.append("caller verified=true insufficient without ledger_verified evidence")
    if source_mode in {"live", "replay"} and not ledger_verified:
        gaps.append("live/replay claim without ledger_verified → analysis only")

    if real_ok:
        board = "verified_real"
    elif synthetic_ok:
        board = "synthetic"
    else:
        board = "ineligible"
    return {
        "eligible": real_ok or synthetic_ok,
        "board": board,
        "real_board_eligible": real_ok,
        "synthetic_board_eligible": synthetic_ok,
        "gaps": gaps,
        "ledger_verified": ledger_verified,
        "note": (
            "caller verified / source_mode strings are not sufficient for verified_real; "
            "trusted service must set ledger_verified after resolving RunRecord+export"
        ),
    }


def compare_to_target(
    *,
    target: dict[str, Any],
    candidate_metric: dict[str, Any],
    candidate_id: str,
    baseline_metric: dict[str, Any] | None = None,
    source_mode: str | None = None,
    run_state: str | None = None,
    data_hash: str | None = None,
    verified: bool = False,
    convergence: dict[str, Any] | None = None,
    solve_completed: bool | None = None,
    ledger_verified: bool = False,
    export_hash_ok: bool | None = None,
    ledger_case_id: str | None = None,
) -> dict[str, Any]:
    """Compare under matching conditions. Unknowns stay unknown (never fill 0)."""
    result: dict[str, Any] = {
        "ok": False,
        "candidate_id": candidate_id,
        "case_id": target.get("case_id"),
        "metric": target.get("metric"),
        "comparable": False,
        "rankable": False,
        "gaps": [],
        "source_mode": source_mode,
        "run_state": run_state,
        "data_hash": data_hash,
        "verified_claim": verified,
        "paper_error_proven": False,
        "note": (
            "Optimization gain does not prove the paper value was wrong. "
            "Scripted/mock data is not a live pass. "
            "Eligibility comes from ledger evidence, not caller verified alone."
        ),
    }
    if run_state in {"failed", "unknown", "cancelled", "cancel_requested"}:
        result["gaps"].append(f"run_state {run_state!r} not eligible as verified best")
    if not candidate_metric.get("ok"):
        result["gaps"].append("candidate metric not ok")
        result["candidate_errors"] = candidate_metric.get("errors")
        return result
    if candidate_metric.get("value_db") is None and candidate_metric.get("metric") != "bandwidth_intervals_db":
        result["gaps"].append("candidate value_db missing; not filled with 0")
        return result

    gaps = _conditions_match(target, candidate_metric)
    if gaps:
        result["gaps"].extend(gaps)
        result["comparable"] = False
        result["condition_group_id"] = None
        return result

    if baseline_metric is not None:
        base_gaps = _conditions_match(target, baseline_metric)
        if base_gaps:
            result["gaps"].extend([f"baseline:{g}" for g in base_gaps])
            result["comparable"] = False
            return result

    result["comparable"] = True
    cand_val = candidate_metric.get("value_db")
    result["candidate_value_db"] = cand_val
    target_val = target.get("target_value_db")
    tol = target.get("tolerance_db")
    if target_val is None:
        result["gaps"].append("target_value_db unknown; cannot claim pass/fail")
        result["meets_target"] = None
    elif cand_val is None:
        result["meets_target"] = None
        result["gaps"].append("no scalar value_db to compare")
    else:
        if target.get("higher_is_better"):
            delta = float(cand_val) - float(target_val)
        else:
            delta = float(target_val) - float(cand_val)
        result["delta_toward_better"] = delta
        if tol is None:
            result["meets_target"] = None
            result["gaps"].append("tolerance_db unknown; comparison recorded without pass bit")
        else:
            result["meets_target"] = delta >= -float(tol)

    if (
        baseline_metric
        and baseline_metric.get("ok")
        and baseline_metric.get("value_db") is not None
        and cand_val is not None
    ):
        bval = float(baseline_metric["value_db"])
        if target.get("higher_is_better"):
            result["improvement_vs_baseline_db"] = float(cand_val) - bval
        else:
            result["improvement_vs_baseline_db"] = bval - float(cand_val)
    else:
        result["improvement_vs_baseline_db"] = None

    elig = eligibility_from_evidence(
        run_state=run_state,
        source_mode=source_mode,
        data_hash=data_hash,
        convergence=convergence,
        solve_completed=solve_completed,
        caller_verified=verified,
        ledger_verified=ledger_verified,
        export_hash_ok=export_hash_ok,
        case_id=str(target.get("case_id") or "") or None,
        ledger_case_id=ledger_case_id,
    )
    result["eligibility"] = elig
    result["board"] = elig["board"]
    result["condition_group_id"] = condition_group_id(
        case_id=str(target.get("case_id") or ""),
        metric=str(target.get("metric") or ""),
        frequency=target.get("frequency"),
        frequency_unit=target.get("frequency_unit"),
        port=target.get("port"),
        port_i=target.get("port_i"),
        port_j=target.get("port_j"),
        reference_impedance_ohm=target.get("reference_impedance_ohm"),
        excitations=target.get("excitations"),
        board=str(elig["board"]),
    )
    result["rankable"] = bool(
        result["comparable"]
        and cand_val is not None
        and elig["eligible"]
        and elig["board"] in {"synthetic", "verified_real"}
    )
    if source_mode in {"scripted", "mock", "touchstone"}:
        result["synthetic_only"] = True
    # Keep legacy key but it is a claim, not proof.
    result["verified"] = bool(elig["real_board_eligible"])
    result["ok"] = result["comparable"] and not [
        g for g in result["gaps"] if "mismatch" in g or "missing" in g
    ]
    return result


def compare_multi_metrics(
    items: list[dict[str, Any]] | None = None,
    *,
    targets: list[dict[str, Any]] | None = None,
    candidates_by_metric: dict[str, dict[str, Any]] | None = None,
    **shared: Any,
) -> dict[str, Any]:
    """Compare several metrics together. Boards stay isolated; paper error stays unproven."""
    packed = list(items or [])
    if targets is not None:
        by_metric = candidates_by_metric or {}
        for target in targets:
            name = str(target.get("metric") or "")
            metric = dict(by_metric.get(name) or {})
            packed.append(
                {
                    "target": target,
                    "candidate_metric": metric,
                    "candidate_id": str(metric.get("candidate_id") or name or "candidate"),
                    "baseline_metric": metric.get("baseline_metric"),
                }
            )
    rows: list[dict[str, Any]] = []
    for item in packed:
        metric = dict(item.get("candidate_metric") or {})
        if metric.get("value_db") is None and metric.get("value") is not None:
            metric["value_db"] = metric["value"]
        rows.append(
            compare_to_target(
                target=item.get("target") or {},
                candidate_metric=metric,
                candidate_id=str(item.get("candidate_id") or "candidate"),
                baseline_metric=item.get("baseline_metric"),
                **shared,
            )
        )
    decided = [row for row in rows if row.get("meets_target") is not None]
    met = [row for row in decided if row.get("meets_target") is True]
    missing = [
        {
            "metric": row.get("metric"),
            "candidate_id": row.get("candidate_id"),
            "comparable": row.get("comparable"),
            "gaps": row.get("gaps"),
            "board": row.get("board"),
        }
        for row in rows
        if not row.get("comparable") or row.get("meets_target") is None
    ]
    return {
        "ok": True,
        "results": rows,
        "n": len(rows),
        "n_met": len(met),
        "pass_rate": None if not decided else len(met) / len(decided),
        "all_targets_met": bool(rows) and all(row.get("meets_target") is True for row in rows),
        "missing_or_incomparable": missing,
        "boards": sorted({str(row.get("board")) for row in rows}),
        "paper_error_proven": False,
    }
