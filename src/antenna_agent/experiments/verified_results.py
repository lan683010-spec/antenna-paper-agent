"""Trusted run_id → RunRecord → export → metrics → compare (no caller self-fill)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.experiments.compare import build_target_spec, compare_to_target
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.experiments.report import write_experiment_outputs
from antenna_agent.metrics.indicators import coupling_db, reflection_db
from antenna_agent.metrics.sparam import validate_sparam_dataset
from antenna_agent.paths import resolve_under_workspace
from antenna_agent.solve.executor import canonical_export_body_hash
from antenna_agent.solve.records import load_run_record


def resolve_verified_export(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
) -> dict[str, Any]:
    """Resolve ledger + export body. Sets ledger_verified only when checks pass."""
    record = load_run_record(workspace, case_id=case_id, run_id=run_id)
    if record is None:
        return {
            "ok": False,
            "ledger_verified": False,
            "error": f"run record missing for {case_id}/{run_id}",
        }
    if record.get("case_id") != case_id or record.get("run_id") != run_id:
        return {
            "ok": False,
            "ledger_verified": False,
            "error": "run record identity mismatch",
        }
    export_rel = record.get("export_rel")
    if not export_rel:
        return {
            "ok": False,
            "ledger_verified": False,
            "run_record": record,
            "error": "export_rel missing on run record",
            "convergence_unknown": True,
        }
    try:
        path = resolve_under_workspace(workspace, str(export_rel))
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "ledger_verified": False,
            "run_record": record,
            "error": f"export read failed: {type(exc).__name__}: {exc}",
        }
    recomputed = canonical_export_body_hash(data)
    claimed = data.get("data_hash")
    hash_ok = claimed == recomputed and claimed == record.get("data_hash")
    check = validate_sparam_dataset(data)
    conv = record.get("convergence") if isinstance(record.get("convergence"), dict) else {}
    mode = record.get("mode_executed") or data.get("source_mode")
    solve_completed = bool(data.get("solve_completed")) and record.get("state") == "succeeded"
    ledger_verified = bool(
        hash_ok
        and check.get("ok")
        and data.get("case_id") == case_id
        and data.get("run_id") == run_id
        and data.get("owner") == "antenna_agent.sparam_export"
        and record.get("state") == "succeeded"
    )
    return {
        "ok": ledger_verified,
        "ledger_verified": ledger_verified,
        "export_hash_ok": hash_ok,
        "run_record": record,
        "export": data,
        "export_rel": str(export_rel).replace("\\", "/"),
        "source_mode": mode,
        "run_state": record.get("state"),
        "data_hash": claimed if hash_ok else None,
        "convergence": conv,
        "solve_completed": solve_completed,
        "numerically_converged": conv.get("numerically_converged"),
        "validation": check,
        "errors": []
        if ledger_verified
        else [
            e
            for e in [
                None if hash_ok else "export/ledger data_hash mismatch",
                None if check.get("ok") else f"sparam invalid: {check.get('errors')}",
                None
                if record.get("state") == "succeeded"
                else f"run_state={record.get('state')!r}",
            ]
            if e
        ],
    }


def farfield_export_rel(case_id: str, run_id: str) -> str:
    return f"reports/development/solve_runs/{case_id}/{run_id}_farfield.json"


def resolve_verified_farfield(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    farfield_rel: str | None = None,
) -> dict[str, Any]:
    """Resolve RunRecord + farfield_v1 export. ``ledger_verified`` only when all checks pass."""
    from antenna_agent.metrics.pattern import (
        FARFIELD_LIVE_SOURCE_MODES,
        extract_farfield_payload,
        farfield_data_hash,
        validate_farfield_dataset,
    )

    record = load_run_record(workspace, case_id=case_id, run_id=run_id)
    if record is None:
        return {"ok": False, "ledger_verified": False,
                "error": f"run record missing for {case_id}/{run_id}"}
    if record.get("case_id") != case_id or record.get("run_id") != run_id:
        return {"ok": False, "ledger_verified": False, "error": "run record identity mismatch"}
    rel = str(farfield_rel or record.get("farfield_rel") or farfield_export_rel(case_id, run_id))
    try:
        path = resolve_under_workspace(workspace, rel)
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "ledger_verified": False, "run_record": record,
                "error": f"farfield export read failed: {type(exc).__name__}: {exc}"}
    data = extract_farfield_payload(raw)
    check = validate_farfield_dataset(data)
    errors: list[str] = []
    if not check["ok"]:
        errors.append(f"farfield invalid: {check['errors']}")
        data = data if isinstance(data, dict) else {}
    claimed = data.get("data_hash")
    hash_ok = bool(claimed) and claimed == farfield_data_hash(data)
    if not claimed:
        errors.append("farfield data_hash missing")
    elif not hash_ok:
        errors.append("farfield data_hash mismatch (tampered or unstamped)")
    if data.get("case_id") != case_id or data.get("run_id") != run_id:
        errors.append("farfield export identity (case_id/run_id) mismatch")
    if record.get("state") != "succeeded":
        errors.append(f"run_state={record.get('state')!r}")
    bound_hash = record.get("farfield_data_hash")
    if data.get("owner") != "antenna_agent.farfield_export":
        errors.append("farfield export owner mismatch")
    if not bound_hash and not check.get("synthetic"):
        errors.append("farfield_data_hash missing on run record")
    if bound_hash is not None and claimed != bound_hash:
        errors.append("farfield export/ledger data_hash mismatch")
    synthetic = bool(check.get("synthetic"))
    mode = str(data.get("source_mode") or "") or None
    if synthetic and mode not in {"scripted", "mock"}:
        mode = "scripted"
    if mode in FARFIELD_LIVE_SOURCE_MODES and record.get("mode_executed") not in FARFIELD_LIVE_SOURCE_MODES:
        errors.append("live/replay farfield requires a live/replay run record")
    conv = record.get("convergence") if isinstance(record.get("convergence"), dict) else {}
    ledger_verified = not errors and bool(bound_hash) and bound_hash == claimed
    return {
        "ok": not errors,
        "ledger_verified": ledger_verified,
        "export_hash_ok": hash_ok,
        "run_record": record,
        "export": data,
        "farfield_rel": rel.replace("\\", "/"),
        "source_mode": mode,
        "synthetic": synthetic,
        "run_state": record.get("state"),
        "data_hash": claimed if hash_ok else None,
        "convergence": conv,
        "solve_completed": record.get("state") == "succeeded",
        "numerically_converged": conv.get("numerically_converged"),
        "validation": check,
        "errors": errors,
    }


def compare_run_to_target(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    metric: str = "reflection_db",
    port: str | None = None,
    port_j: str | None = None,
    frequency: float | None = None,
    target_value_db: float | None = None,
    tolerance_db: float | None = None,
    candidate_id: str | None = None,
    write_report: bool = True,
    farfield_rel: str | None = None,
) -> dict[str, Any]:
    """Official service path: never accepts caller ledger_verified=True alone."""
    from antenna_agent.metrics.pattern import FARFIELD_SCALAR_METRICS, farfield_scalar_metric

    higher_is_better = False
    if metric in FARFIELD_SCALAR_METRICS:
        resolved = resolve_verified_farfield(
            workspace, case_id=case_id, run_id=run_id, farfield_rel=farfield_rel
        )
        if not resolved.get("ok"):
            return {"ok": False, "error": resolved.get("error") or resolved.get("errors"),
                    "resolved": resolved}
        data = resolved["export"]
        mres = farfield_scalar_metric(data, metric=metric, case_id=case_id)
        higher_is_better = bool(FARFIELD_SCALAR_METRICS[metric]["higher_is_better"])
        frequency = mres.get("frequency") if frequency is None else float(frequency)
        target = build_target_spec(
            case_id=case_id,
            metric=metric,
            frequency=frequency,
            reference_impedance_ohm=None,
            target_value_db=target_value_db,
            tolerance_db=tolerance_db,
            higher_is_better=higher_is_better,
            notes=[f"far-field unit: {FARFIELD_SCALAR_METRICS[metric]['unit']}"],
        )
        candidate_metric = mres
    else:
        resolved = resolve_verified_export(workspace, case_id=case_id, run_id=run_id)
        if not resolved.get("export") or not (resolved.get("validation") or {}).get("ok"):
            return {"ok": False, "error": resolved.get("error") or resolved.get("errors"), "resolved": resolved}
        data = resolved["export"]
        port = port or (data.get("port_order") or ["P1"])[0]
        frequency = float(
            frequency if frequency is not None else (data.get("frequencies") or [None])[0]
        )
        if metric == "reflection_db":
            mres = reflection_db(data, port=port, frequency=frequency)
        elif metric == "coupling_db":
            ports = data.get("port_order") or []
            if port_j is None:
                port_j = next((other for other in ports if other != port), None)
            if port not in ports or port_j not in ports or port == port_j:
                return {"ok": False, "error": "coupling requires two distinct ports in port_order"}
            mres = coupling_db(data, port_i=port, port_j=port_j, frequency=frequency)
        else:
            return {"ok": False, "error": f"unsupported metric {metric}"}
        target = build_target_spec(
            case_id=case_id,
            metric=metric,
            frequency=frequency,
            frequency_unit=data["frequency_unit"],
            port=port if metric == "reflection_db" else None,
            port_i=port if metric == "coupling_db" else None,
            port_j=port_j if metric == "coupling_db" else None,
            reference_impedance_ohm=float(data.get("reference_impedance_ohm") or 50.0),
            target_value_db=target_value_db,
            tolerance_db=tolerance_db,
        )
        candidate_metric = {
            **mres,
            "reference_impedance_ohm": data.get("reference_impedance_ohm"),
            "frequency_unit": data.get("frequency_unit") or "GHz",
        }
    cand = str(candidate_id or f"{case_id}:{run_id}")
    # ledger_verified comes only from resolve_verified_* — not CLI/model args.
    cmp_ = compare_to_target(
        target=target,
        candidate_metric=candidate_metric,
        candidate_id=cand,
        source_mode=resolved.get("source_mode"),
        run_state=resolved.get("run_state"),
        data_hash=resolved.get("data_hash"),
        verified=False,
        convergence=resolved.get("convergence"),
        solve_completed=resolved.get("solve_completed"),
        ledger_verified=bool(resolved.get("ledger_verified")),
        export_hash_ok=bool(resolved.get("export_hash_ok")),
        ledger_case_id=case_id,
    )
    sel = keep_top_k(
        [cmp_],
        case_id=case_id,
        metric=metric,
        k=3,
        condition_group_id=cmp_.get("condition_group_id"),
        board=cmp_.get("board"),
        higher_is_better=higher_is_better,
    )
    written = None
    if write_report:
        written = write_experiment_outputs(
            workspace,
            {
                "case_id": case_id,
                "source_mode": resolved.get("source_mode"),
                "run_state": resolved.get("run_state"),
                "data_hash": resolved.get("data_hash"),
                "spec_hash": (resolved.get("run_record") or {}).get("spec_hash"),
                "run_id": run_id,
                "ledger_verified": resolved.get("ledger_verified"),
                "target": target,
                "comparison": cmp_,
                "selection": sel,
                "doubts": [
                    "Caller cannot self-fill ledger_verified",
                    "Unknown convergence remains unknown",
                ],
                "untested": ["HFSS live Analyze"],
                "next_checks": ["authorize live benchmark only via program policy"],
            },
            json_rel=f"reports/development/cases/{case_id}/w10_verified_{run_id}.json",
            markdown_rel=f"reports/development/cases/{case_id}/w10_verified_{run_id}.md",
        )
    return {
        "ok": bool(cmp_.get("comparable")),
        "resolved": {
            k: resolved.get(k)
            for k in (
                "ledger_verified",
                "export_hash_ok",
                "run_state",
                "source_mode",
                "data_hash",
                "errors",
            )
        },
        "metric": mres,
        "comparison": cmp_,
        "selection": sel,
        "written": written,
        "hfss_solved": False,
    }
