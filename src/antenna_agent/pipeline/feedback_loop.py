"""Controlled simulation feedback loop.

Iteration 1 is always the paper nominal baseline. Later rounds are tuned
candidates. The loop never rewrites parameter_evidence.json and never sets
paper_error_proven.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_json_file, write_new_text_in

Proposer = Callable[[int, dict[str, float], list[dict[str, Any]]], dict[str, Any]]
Runner = Callable[[int, str, dict[str, Any], str], dict[str, Any]]


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _bounds(raw: dict[str, Any] | None) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for key, pair in (raw or {}).items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"param_bounds[{key!r}] must be [lo, hi]")
        lo = _as_float(pair[0])
        hi = _as_float(pair[1])
        if lo is None or hi is None or lo > hi:
            raise ValueError(f"param_bounds[{key!r}] is not a finite range")
        out[str(key)] = (lo, hi)
    return out


def _bound_violation(
    params: dict[str, Any],
    bounds: dict[str, tuple[float, float]],
    *,
    baseline: dict[str, Any],
    max_relative_drift_pct: float | None,
) -> str | None:
    for key, value in params.items():
        number = _as_float(value)
        if number is None:
            return f"{key} is not a finite number"
        if number <= 0:
            return f"{key}={number} is not positive"
        if key in bounds:
            lo, hi = bounds[key]
            if number < lo or number > hi:
                return f"{key}={number} outside [{lo}, {hi}]"
    if max_relative_drift_pct is not None:
        for key, base in baseline.items():
            if key not in params:
                continue
            origin = _as_float(base)
            current = _as_float(params[key])
            if origin is None or current is None or origin == 0:
                continue
            pct = abs(current - origin) / abs(origin) * 100.0
            if pct > float(max_relative_drift_pct):
                return f"{key} relative drift {pct} exceeds {max_relative_drift_pct}"
    return None


def _drift(baseline: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for key, base in baseline.items():
        if key not in params:
            continue
        origin = _as_float(base)
        current = _as_float(params[key])
        if origin is None or current is None:
            rows[key] = {"absolute": None, "percent": None}
            continue
        absolute = current - origin
        percent = None if origin == 0 else absolute / abs(origin) * 100.0
        rows[key] = {"absolute": absolute, "percent": percent}
    return rows


def _meets(value: float | None, target: float | None, *, higher_is_better: bool) -> bool | None:
    if value is None or target is None:
        return None
    if higher_is_better:
        return value >= target
    return value <= target


def _improved(value: float | None, best: float | None, *, higher_is_better: bool) -> bool:
    if value is None or best is None:
        return False
    if higher_is_better:
        return value > best
    return value < best


def _evidence_rels(case_id: str) -> tuple[str, str]:
    root = f"reports/development/cases/{case_id}"
    return (
        f"{root}/parameter_evidence.json",
        f"{root}/pipeline_parameter_evidence.json",
    )


def _pipeline_metric(result: dict[str, Any]) -> tuple[Any, Any]:
    """Read the scalar and export hash from a production-pipeline result."""
    metric = result.get("metric") or {}
    value_db = metric.get("value_db") if isinstance(metric, dict) else None
    if value_db is None:
        comparison = result.get("comparison") or {}
        value_db = comparison.get("candidate_value_db") if isinstance(comparison, dict) else None
    artifacts = result.get("artifacts") or {}
    data_hash = artifacts.get("data_hash") if isinstance(artifacts, dict) else None
    return value_db, data_hash


def _live_gate(
    workspace: Path,
    cfg: dict[str, Any],
    *,
    case_id: str,
    run_id: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    from antenna_agent.hashing import sha256_json
    from antenna_agent.security.approval import require_approval
    from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit

    raw_policy = cfg.get("solve_policy") or {}
    policy = raw_policy if isinstance(raw_policy, SolvePolicy) else SolvePolicy(**dict(raw_policy))
    now = time.time()
    if policy.deadline_unix is not None and now > float(policy.deadline_unix):
        return {"ok": False, "errors": ["SolvePolicy.deadline_unix has passed"]}
    decision = authorize_live_submit(
        spec={"solve_authorized": bool(cfg.get("solve_authorized", False))},
        policy=policy,
    )
    target = f"reports/development/pipeline/{case_id}/{run_id}_feedback_loop.json"
    content_hash = f"sha256:{sha256_json(params)}"
    approval = require_approval(
        "submit_live_solve",
        workspace=workspace,
        target=target,
        content_hash=content_hash,
        consume=True,
    )
    errors = list(decision.get("errors") or [])
    if not approval.get("ok"):
        errors.append(str(approval.get("error") or approval.get("error_type") or "approval refused"))
    return {
        "ok": bool(decision.get("ok")) and bool(approval.get("ok")),
        "errors": errors,
        "policy": policy.to_dict(),
        "approval": {k: approval.get(k) for k in ("ok", "error_type", "skipped", "auto")},
    }


def _write_reports(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    report: dict[str, Any],
) -> dict[str, str]:
    json_rel = f"reports/development/pipeline/{case_id}/{run_id}_feedback_loop.json"
    md_rel = f"reports/development/pipeline/{case_id}/{run_id}_feedback_loop.md"
    path = resolve_under_workspace(workspace, json_rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(path, report)
    lines = [
        f"# 仿真反馈闭环 {case_id} / {run_id}",
        "",
        f"- 停止原因：{report.get('stop_reason')}",
        f"- 轮数：{report.get('iterations_run')}",
        f"- paper_error_proven：{report.get('paper_error_proven')}",
        "",
        "各轮由程序生成，不回写 parameter_evidence.json。",
        "",
    ]
    for row in report.get("rounds") or []:
        lines.append(
            f"- 第 {row.get('iteration')} 轮 {row.get('role')} "
            f"run_id={row.get('run_id')} status={row.get('status')} "
            f"value={row.get('value_db')}"
        )
    write_new_text_in(workspace, md_rel, "\n".join(lines) + "\n")
    return {"json_rel": json_rel, "md_rel": md_rel}


def run_feedback_loop(
    workspace: Path,
    cfg: dict[str, Any],
    *,
    proposer: Proposer | None = None,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Run a bounded feedback loop. max_iterations=1 is a single baseline pass."""
    case_id = str(cfg.get("case_id") or "")
    base_run = str(cfg.get("run_id") or f"pipe_{case_id}")
    loop_cfg = dict(cfg.get("feedback_loop") or {})
    try:
        max_iterations = int(loop_cfg.get("max_iterations") or 1)
        patience = int(loop_cfg.get("patience") or 2)
        bounds = _bounds(loop_cfg.get("param_bounds") or {})
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "status": "blocked",
            "stop_reason": "invalid_config",
            "errors": [str(exc)],
            "paper_error_proven": False,
            "hfss_solved": False,
        }
    if max_iterations < 1 or max_iterations > 10:
        return {
            "ok": False,
            "status": "blocked",
            "stop_reason": "invalid_config",
            "errors": ["max_iterations must be between 1 and 10"],
            "paper_error_proven": False,
            "hfss_solved": False,
        }
    if patience < 1:
        return {
            "ok": False,
            "status": "blocked",
            "stop_reason": "invalid_config",
            "errors": ["patience must be >= 1"],
            "paper_error_proven": False,
            "hfss_solved": False,
        }

    nominal = dict(cfg.get("nominal_parameters") or cfg.get("parameters") or {})
    target = _as_float(loop_cfg.get("target_value_db", cfg.get("target_value_db")))
    higher = bool(loop_cfg.get("higher_is_better", False))
    stop_when_met = bool(loop_cfg.get("stop_when_met", True))
    mode = str(cfg.get("mode") or loop_cfg.get("mode") or "scripted")
    drift_cap = loop_cfg.get("max_relative_drift_pct")
    drift_cap_f = None if drift_cap is None else float(drift_cap)

    active_runner = runner or _pipeline_runner(workspace, cfg)
    rounds: list[dict[str, Any]] = []
    best: float | None = None
    streak = 0
    stop_reason = "max_iterations"
    calls = {"n": 0}
    evidence_rels = _evidence_rels(case_id) if case_id else ()
    evidence_before = {
        rel: _read_evidence_bytes(workspace, rel) for rel in evidence_rels
    }

    def _wrapped(iteration: int, role: str, params: dict[str, Any], run_id: str) -> dict[str, Any]:
        calls["n"] += 1
        return active_runner(iteration, role, params, run_id)

    runner_errors: list[str] = []
    for iteration in range(1, max_iterations + 1):
        run_id = f"{base_run}_iter{iteration}"
        if mode == "live":
            from antenna_agent.solve.policy import SolvePolicy

            raw_policy = cfg.get("solve_policy") or {}
            policy = raw_policy if isinstance(raw_policy, SolvePolicy) else SolvePolicy(**dict(raw_policy))
            if iteration > int(policy.max_solve_attempts or 1):
                stop_reason = "max_solve_attempts"
                break
        if iteration == 1:
            params = dict(nominal)
            role = "baseline"
        else:
            role = "tuned_candidate"
            if proposer is None:
                stop_reason = "no_proposer"
                break
            params = dict(proposer(iteration, dict(nominal), list(rounds)) or {})
        violation = _bound_violation(
            params,
            bounds,
            baseline=nominal,
            max_relative_drift_pct=drift_cap_f,
        )
        if violation:
            rounds.append(
                {
                    "iteration": iteration,
                    "run_id": run_id,
                    "role": role,
                    "status": "bound_violation",
                    "error": violation,
                    "parameters": params,
                    "drift_from_baseline": None if iteration == 1 else _drift(nominal, params),
                    "paper_error_proven": False,
                    "sent_to_solver": False,
                    "hfss_solved": False,
                }
            )
            stop_reason = "bound_violation"
            break
        if mode == "live":
            gate = _live_gate(
                workspace, cfg, case_id=case_id, run_id=run_id, params=params
            )
            if not gate.get("ok"):
                rounds.append(
                    {
                        "iteration": iteration,
                        "run_id": run_id,
                        "role": role,
                        "status": "live_unauthorized",
                        "errors": gate.get("errors"),
                        "parameters": params,
                        "paper_error_proven": False,
                        "hfss_solved": False,
                        "sent_to_solver": False,
                    }
                )
                stop_reason = "live_unauthorized"
                break
        result = _wrapped(iteration, role, params, run_id)
        value = _as_float(result.get("value_db", result.get("value")))
        met = _meets(value, target, higher_is_better=higher)
        data_hash = result.get("data_hash")
        delta = None
        if value is not None and target is not None:
            delta = (value - target) if higher else (target - value)
        history = [
            {
                "iteration": previous.get("iteration"),
                "run_id": previous.get("run_id"),
                "role": previous.get("role"),
                "value_db": previous.get("value_db"),
                "data_hash": previous.get("data_hash"),
                "status": previous.get("status"),
            }
            for previous in rounds
        ]
        row: dict[str, Any] = {
            "iteration": iteration,
            "run_id": run_id,
            "role": role,
            "status": "ok" if result.get("ok", True) else "runner_failed",
            "parameters": params,
            "value_db": value,
            "data_hash": data_hash,
            "paper_error_proven": False,
            "hfss_solved": bool(result.get("hfss_solved", False)),
            "board": result.get("board") or ("synthetic" if mode != "live" else "unverified"),
            "sent_to_solver": True,
            "error": None if result.get("ok", True) else (
                result.get("error") or result.get("pipeline_status") or "runner failed"
            ),
            "iteration_feedback": {
                "built_by": "program",
                "iteration": iteration,
                "run_id": run_id,
                "data_hash": data_hash,
                "parameters": dict(params),
                "value_db": value,
                "resonance_summary": result.get("resonance_summary"),
                "delta_toward_better": delta,
                "history": history,
                "param_bounds": {key: list(pair) for key, pair in bounds.items()},
                "rewrites_parameter_evidence": False,
                "rewrites_history": False,
            },
        }
        if iteration == 1:
            row["baseline_met"] = met
            row["tuned_met"] = None
            best = value
            streak = 0
        else:
            row["baseline_met"] = None
            row["tuned_met"] = met
            row["drift_from_baseline"] = _drift(nominal, params)
            if _improved(value, best, higher_is_better=higher):
                best = value
                streak = 0
            else:
                streak += 1
        if row["status"] == "runner_failed":
            runner_errors.append(f"iteration {iteration} runner_failed: {row['error']}")
        rounds.append(row)
        if stop_when_met and met is True:
            stop_reason = "target_met"
            break
        if iteration > 1 and streak >= patience:
            stop_reason = "patience_exhausted"
            break

    any_failed = any(row.get("status") == "runner_failed" for row in rounds)
    target_met = stop_reason == "target_met"
    report_ok = stop_reason in {"max_iterations", "target_met", "patience_exhausted"}
    if any_failed and not target_met:
        report_ok = False
    report = {
        "ok": report_ok,
        "case_id": case_id,
        "run_id": base_run,
        "mode": mode,
        "stop_reason": stop_reason,
        "iterations_run": len(rounds),
        "runner_calls": calls["n"],
        "rounds": rounds,
        "paper_error_proven": False,
        "hfss_solved": False,
        "baseline_met": rounds[0].get("baseline_met") if rounds else None,
        "tuned_met": next(
            (row.get("tuned_met") for row in reversed(rounds) if row.get("role") == "tuned_candidate"),
            None,
        ),
        "parameter_evidence_rewritten": False,
    }
    if runner_errors and not target_met:
        report["errors"] = list(runner_errors)
    if case_id:
        changed = [
            rel
            for rel in evidence_rels
            if _read_evidence_bytes(workspace, rel) != evidence_before.get(rel)
        ]
        if changed:
            report["ok"] = False
            report["parameter_evidence_rewritten"] = True
            report.setdefault("errors", []).append(
                "evidence files changed during the feedback loop: " + ", ".join(changed)
            )
        report["artifacts"] = _write_reports(
            workspace, case_id=case_id, run_id=base_run, report=report
        )
    return report


def _read_evidence_bytes(workspace: Path, rel: str) -> bytes | None:
    from antenna_agent.paths import PathSafetyError

    try:
        path = resolve_under_workspace(workspace, rel)
    except PathSafetyError:
        return None
    if not path.is_file():
        return None
    return path.read_bytes()


def _pipeline_runner(workspace: Path, parent: dict[str, Any]) -> Runner:
    """One independent mainline pass per round. Feedback stays off inside the child."""
    from antenna_agent.pipeline.mainline import run_production_pipeline

    def _run(iteration: int, role: str, params: dict[str, Any], run_id: str) -> dict[str, Any]:
        del iteration, role
        child = dict(parent)
        child["_inside_feedback_loop"] = True
        child["feedback_loop"] = {"enabled": False, "max_iterations": 1}
        child.pop("feedback_loop_max_iterations_override", None)
        child["run_id"] = run_id
        child["feedback_parameters"] = dict(params)
        child["rebuild_evidence"] = False
        result = run_production_pipeline(workspace, config=child)
        value_db, data_hash = _pipeline_metric(result)
        return {
            "ok": bool(result.get("ok")),
            "value_db": value_db,
            "data_hash": data_hash,
            "hfss_solved": bool(result.get("hfss_solved")),
            "board": "synthetic" if str(child.get("mode") or "scripted") != "live" else "unverified",
            "pipeline_status": result.get("status"),
            "error": None if result.get("ok") else (result.get("status") or "pipeline failed"),
        }

    return _run
