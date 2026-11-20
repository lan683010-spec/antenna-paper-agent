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


def compare_run_to_target(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    metric: str = "reflection_db",
    port: str | None = None,
    frequency: float | None = None,
    target_value_db: float | None = None,
    tolerance_db: float | None = None,
    candidate_id: str | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Official service path: never accepts caller ledger_verified=True alone."""
    resolved = resolve_verified_export(workspace, case_id=case_id, run_id=run_id)
    if not resolved.get("export"):
        return {"ok": False, "error": resolved.get("error"), "resolved": resolved}
    data = resolved["export"]
    port = port or (data.get("port_order") or ["P1"])[0]
    frequency = float(
        frequency if frequency is not None else (data.get("frequencies") or [None])[0]
    )
    if metric == "reflection_db":
        mres = reflection_db(data, port=port, frequency=frequency)
    elif metric == "coupling_db":
        ports = data.get("port_order") or []
        mres = coupling_db(
            data,
            port_i=port,
            port_j=str(ports[min(1, len(ports) - 1)]),
            frequency=frequency,
        )
    else:
        return {"ok": False, "error": f"unsupported metric {metric}"}
    target = build_target_spec(
        case_id=case_id,
        metric=metric,
        frequency=frequency,
        port=port,
        reference_impedance_ohm=float(data.get("reference_impedance_ohm") or 50.0),
        target_value_db=target_value_db,
        tolerance_db=tolerance_db,
    )
    cand = str(candidate_id or f"{case_id}:{run_id}")
    # ledger_verified comes only from resolve_verified_export — not CLI/model args.
    cmp_ = compare_to_target(
        target=target,
        candidate_metric={
            **mres,
            "reference_impedance_ohm": data.get("reference_impedance_ohm"),
            "frequency_unit": data.get("frequency_unit") or "GHz",
        },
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
    board = cmp_.get("board")
    if board in {None, "ineligible"} and resolved.get("source_mode") in {
        "scripted",
        "mock",
        "touchstone",
    }:
        board = "synthetic"
    rank_row = {
        **cmp_,
        "metric": metric,
        "board": board,
        "rankable": bool(cmp_.get("comparable")),
    }
    sel = keep_top_k(
        [rank_row],
        case_id=case_id,
        metric=metric,
        k=3,
        condition_group_id=cmp_.get("condition_group_id"),
        board=board,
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
