"""Additive build, solve and export commands for the HFSS bridge."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from antenna_agent.hfss.bridge import bridge_timeout_seconds, run_bridge
from antenna_agent.hfss.request_identity import (
    resolve_work_copy, setup_content_hash, setup_options, solve_content_hash,
)
from antenna_agent.json_util import load_json_object
from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import refuse_registered_inputs, write_new_json_file

DEFAULT_CONFIG = "config/hfss.json"
BACKEND_MODES = ("live", "scripted", "sdk_stub")


def add_hfss_commands(sub: Any, add_ws: Any) -> None:
    build = sub.add_parser("hfss-build", help="Build an AEDT project from a declarative recipe")
    add_ws(build)
    build.add_argument("--from-spec", required=True)
    build.add_argument("--output-rel", required=True)
    build.add_argument("--config", default=DEFAULT_CONFIG)
    build.add_argument("--backend-mode", choices=("scripted", "live"), default="scripted")
    build.add_argument("--design-name")
    build.add_argument("--preflight", action=argparse.BooleanOptionalAction, default=True)
    graphics = build.add_mutually_exclusive_group()
    graphics.add_argument("--non-graphical", dest="non_graphical", action="store_true")
    graphics.add_argument("--graphical", dest="non_graphical", action="store_false")
    build.set_defaults(non_graphical=True)

    solve = sub.add_parser("hfss-solve", help="Verify a setup or submit an approved solve")
    export = sub.add_parser("hfss-export", help="Export existing S-parameter or far-field results")
    for parser in (solve, export):
        add_ws(parser)
        parser.add_argument("--work-copy", required=True)
        parser.add_argument("--design-name", required=True)
        parser.add_argument("--setup-name", default="Setup1")
        parser.add_argument("--config", default=DEFAULT_CONFIG)
        parser.add_argument("--backend-mode", choices=BACKEND_MODES)
    solve.add_argument("--execute-solve", action="store_true")
    solve.add_argument("--create-setup", action="store_true")
    solve.add_argument("--fmin-ghz", type=float)
    solve.add_argument("--fmax-ghz", type=float)
    solve.add_argument("--count", type=int, default=101)
    solve.add_argument("--solution-freq-ghz", type=float)
    solve.add_argument("--max-passes", type=int, default=10)
    solve.add_argument("--max-delta-s", type=float, default=0.02)
    solve.add_argument("--sweep-type", choices=("Discrete", "Fast", "Interpolating"), default="Interpolating")
    solve.add_argument("--save-fields", action="store_true")
    solve.add_argument("--save-rad-fields", action="store_true")
    solve.add_argument("--infinite-sphere", action="store_true")
    solve.add_argument("--max-wall-time-minutes", type=float, default=10)
    solve.add_argument("--max-attempts", type=int, default=1)
    solve.add_argument("--action-id")

    export.add_argument("--sweep-name", default="Sweep1")
    export.add_argument("--kind", choices=("sparams", "farfield", "both"), default="both")
    export.add_argument("--sphere-name", default="InfiniteSphere1")
    export.add_argument("--frequency-ghz", type=float)
    export.add_argument("--out-rel")
    export.add_argument("--case-id", help="Case owning the far-field run record")
    export.add_argument("--run-id", help="Run record to bind to the far-field export")


def _config(workspace: Path, name: str) -> dict[str, Any]:
    config = Path(name)
    if not config.is_absolute():
        config = resolve_under_workspace(workspace, config)
    if name == DEFAULT_CONFIG and not config.exists():
        return {}
    return load_json_object(config)


def _bridge_python(workspace: Path, cfg: dict[str, Any], mode: str) -> Path:
    raw = cfg.get("bridge_python")
    if not raw:
        if mode == "live":
            raise PathSafetyError("live HFSS requires bridge_python in the HFSS config")
        return Path(sys.executable)
    interpreter = Path(raw)
    if not interpreter.is_absolute():
        interpreter = resolve_under_workspace(workspace, interpreter)
    if not interpreter.is_file():
        raise PathSafetyError(f"bridge python missing: {interpreter}")
    if mode == "live" and not all(isinstance(cfg.get(key), str) and cfg[key].strip()
                                  for key in ("aedt_version", "expected_executable")):
        raise PathSafetyError("live HFSS requires aedt_version and expected_executable")
    return interpreter


def _build(args: argparse.Namespace, workspace: Path, summary: dict[str, Any]) -> tuple[dict[str, Any], int]:
    from antenna_agent.hfss.bridge_build import BridgeBuildBackend
    from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan, resolve_build_target
    from antenna_agent.modeling.dispatcher import build_plan_from_spec

    spec = resolve_under_workspace(workspace, require_workspace_relative(args.from_spec))
    output_rel = require_workspace_relative(args.output_rel)
    plan = build_plan_from_spec(load_json_object(spec), design_name=args.design_name, run_preflight=args.preflight)
    summary.update(plan_hash=plan["plan_hash"], preflight=plan.get("preflight"))
    if plan["status"] == "needs_evidence":
        return {**summary, "status": "needs_evidence", "errors": plan.get("missing") or []}, 2
    preflight = plan.get("preflight")
    if preflight is not None and not preflight["ok"]:
        return {**summary, "status": "refused", "errors": preflight["errors"]}, 2
    resolve_build_target(workspace, output_rel)
    cfg = _config(workspace, args.config)
    mode = args.backend_mode
    if mode == "scripted" and not cfg.get("bridge_python"):
        backend = ScriptedBuildBackend()
    else:
        backend = BridgeBuildBackend(
            bridge_python=_bridge_python(workspace, cfg, mode), workspace=workspace,
            plan=plan, project_rel=output_rel, backend_mode=mode,
            aedt_version=cfg.get("aedt_version"), expected_executable=cfg.get("expected_executable"),
            student_version=bool(cfg.get("student_version")), non_graphical=args.non_graphical,
            path_alias=cfg.get("path_alias"), skip_preflight=not args.preflight,
            enforce_approval=mode == "live",
        )
    report = execute_modeling_plan(
        plan, backend=backend, workspace=workspace, output_rel=output_rel,
        aedt_version=cfg.get("aedt_version"),
    )
    ok = report["ok"] is True
    status = "ok" if ok else report.get("bridge_status") or "failed"
    return {**summary, "status": status, "ok": ok, "build_report": report}, 0 if ok else (2 if status == "refused" else 1)


def _session_request(
    args: argparse.Namespace, workspace: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    target = require_workspace_relative(args.work_copy)
    work = resolve_work_copy(workspace, target)
    cfg = _config(workspace, args.config)
    source = cfg.get("source_project")
    if source:
        original = Path(source)
        if not original.is_absolute():
            original = workspace / original
        refuse_registered_inputs(work, original)
    if not args.design_name.strip() or not args.setup_name.strip():
        raise PathSafetyError("design and setup names must be non-empty")
    mode = args.backend_mode
    if mode is None and args.command == "hfss-export":
        mode = os.environ.get("ANTENNA_AGENT_HFSS_BACKEND") or None
    mode = mode or "live"
    if mode not in BACKEND_MODES:
        raise PathSafetyError(f"unsupported HFSS backend mode: {mode}")
    interpreter = _bridge_python(workspace, cfg, mode)
    return interpreter, work, {
        "workspace": str(workspace), "source_project": source, "target_rel": target, "work_copy": str(work),
        "design_name": args.design_name, "setup_name": args.setup_name, "backend_mode": mode,
        "aedt_version": cfg.get("aedt_version"), "expected_executable": cfg.get("expected_executable"),
        "student_version": bool(cfg.get("student_version")), "new_desktop": True,
        "non_graphical": bool(cfg.get("non_graphical", True)), "path_alias": cfg.get("path_alias"),
    }


def _call(interpreter: Path, op: str, payload: dict[str, Any]) -> dict[str, Any]:
    return run_bridge(
        bridge_python=interpreter, operation=op, payload=payload,
        timeout_seconds=bridge_timeout_seconds(op, max_wall_time_minutes=payload.get("max_wall_time_minutes")),
    )


def _solve(args: argparse.Namespace, workspace: Path, summary: dict[str, Any]) -> tuple[dict[str, Any], int]:
    interpreter, work, payload = _session_request(args, workspace)
    if not math.isfinite(args.max_wall_time_minutes) or args.max_wall_time_minutes <= 0 or args.max_attempts < 1:
        raise ValueError("wall time and attempt limits must be finite and positive")
    live = payload["backend_mode"] == "live"
    summary.update(dry_run=not args.execute_solve, backend_mode=payload["backend_mode"])
    if args.create_setup or args.execute_solve:
        from antenna_agent.hfss.copy_guard import verify_owned_work_copy

        verify_owned_work_copy(workspace, work, source_project=payload.get("source_project"))
    if args.create_setup:
        numeric = (args.fmin_ghz, args.fmax_ghz, args.max_delta_s)
        if (any(value is None or not math.isfinite(value) or value <= 0 for value in numeric)
            or args.fmin_ghz >= args.fmax_ghz or args.count < 2 or args.max_passes < 1
            or (args.solution_freq_ghz is not None and
                (not math.isfinite(args.solution_freq_ghz) or args.solution_freq_ghz <= 0))):
            raise ValueError("invalid setup frequency, sweep count, or convergence options")
        options = setup_options(vars(args))
        digest = setup_content_hash(work, args.design_name, options)
        setup = _call(interpreter, "create_setup_and_sweep", {
            **payload, **options, "content_hash": digest, "enforce_approval": live,
            "max_wall_time_minutes": args.max_wall_time_minutes,
        })
        summary.update(setup_result=setup, setup_content_hash=digest)
        if not setup.get("business_ok"):
            refusal = (setup.get("result") or {}).get("status") == "refused"
            return {**summary, "status": "refused" if refusal else setup["status"]}, 2 if refusal else 1

    digest = solve_content_hash(work, args.design_name, args.setup_name)
    summary["content_hash"] = digest
    operation = "validate_solve_ready"
    if args.execute_solve:
        operation = "submit_analyze"
        payload.update(
            enforce_approval=True, content_hash=digest, solve_authorized=True,
            policy_allow_live_analyze=True, execute_analyze=True,
            max_wall_time_minutes=args.max_wall_time_minutes, max_solve_attempts=args.max_attempts,
            action_id=args.action_id or uuid4().hex,
        )
    bridge = _call(interpreter, operation, payload)
    result = bridge.get("result") or {}
    ok = bridge.get("business_ok") is True
    status = "refused" if result.get("status") == "refused" else bridge["status"]
    return {
        **summary, **bridge, "status": status, "ok": ok,
        "analyze_called": result.get("analyze_called") is True,
    }, 0 if ok else (2 if status == "refused" else 1)


def _export(args: argparse.Namespace, workspace: Path, summary: dict[str, Any]) -> tuple[dict[str, Any], int]:
    from antenna_agent.hfss.job_store import find_owned_solve

    interpreter, work, payload = _session_request(args, workspace)
    out = None
    if args.out_rel:
        out = resolve_under_workspace(workspace, require_workspace_relative(args.out_rel))
        if out.suffix.lower() != ".json" or out.exists():
            raise PathSafetyError("out-rel must be a new workspace-relative .json file")
    if args.frequency_ghz is not None and (not math.isfinite(args.frequency_ghz) or args.frequency_ghz <= 0):
        raise ValueError("frequency-ghz must be finite and positive")
    payload.update(policy_allow_live_export=True, sweep_name=args.sweep_name)
    kinds = ("sparams", "farfield") if args.kind == "both" else (args.kind,)
    job = find_owned_solve(
        work_copy=work, design_name=args.design_name, setup_name=args.setup_name,
        backend_mode=payload["backend_mode"],
    ) or {}
    if job.get("external_job_id"):
        payload["external_job_id"] = job["external_job_id"]
        if "sparams" in kinds and payload["backend_mode"] != "scripted" and job.get("state") == "running":
            summary["solve_status"] = _call(interpreter, "query_solve_status", payload)
    case_id, run_id = args.case_id, args.run_id
    if not case_id and not run_id and "farfield" in kinds:
        case_id, run_id = job.get("case_id"), job.get("run_id")
    if bool(case_id) != bool(run_id) or (run_id and "farfield" not in kinds):
        raise ValueError("far-field run binding requires both case-id and run-id")
    if run_id and out is None:
        from antenna_agent.experiments.verified_results import farfield_export_rel

        out = resolve_under_workspace(workspace, farfield_export_rel(case_id, run_id))
        if out.exists():
            raise PathSafetyError("far-field output already exists")
    if "sparams" in kinds:
        summary["sparams"] = _call(interpreter, "export_sparams", payload)
    if "farfield" in kinds:
        summary["farfield"] = _call(interpreter, "export_farfield", {
            **payload, "sphere_name": args.sphere_name, "frequency_ghz": args.frequency_ghz,
        })
    ok = all(summary[kind].get("business_ok") is True for kind in kinds)
    summary.update(status="ok" if ok else "failed", ok=ok, kind=args.kind)
    if out is not None:
        summary["out_rel"] = out.relative_to(workspace).as_posix()
        if "farfield" in kinds and summary["farfield"].get("business_ok") is True:
            _write_farfield_summary(workspace, out, summary, case_id, run_id, payload)
        else:
            write_new_json_file(out, summary)
    return summary, 0 if ok else 1


def _write_farfield_summary(
    workspace: Path, out: Path, summary: dict[str, Any],
    case_id: str | None, run_id: str | None, request: dict[str, Any],
) -> None:
    from contextlib import nullcontext

    from antenna_agent.metrics.pattern import stamp_farfield_export
    from antenna_agent.solve.records import load_run_record, run_transaction, save_run_record

    transaction = run_transaction(workspace, case_id, run_id) if run_id else nullcontext()
    with transaction:
        data = dict(summary["farfield"]["result"])
        job_id = request.get("external_job_id")
        record = None
        if run_id:
            record = load_run_record(workspace, case_id=case_id, run_id=run_id)
            if record is None or record.get("state") != "succeeded":
                raise ValueError("run-linked export requires a succeeded run record")
            spec = record.get("spec") or {}
            if record.get("mode_executed") and record["mode_executed"] != request["backend_mode"]:
                raise ValueError("far-field backend does not match run")
            if spec.get("work_copy_rel") and resolve_under_workspace(workspace, spec["work_copy_rel"]) != Path(request["work_copy"]):
                raise ValueError("far-field work copy does not match run")
            for key in ("design_name", "setup_name", "sweep_name"):
                if spec.get(key) and spec[key] != request.get(key):
                    raise ValueError(f"far-field {key} does not match run")
            bound_job = (record.get("side_effects") or {}).get("external_job_id")
            if bound_job and job_id and bound_job != job_id:
                raise ValueError("far-field job does not match run")
            job_id = bound_job or job_id
            if record.get("spec_hash"):
                data["spec_hash"] = record["spec_hash"]
        if job_id:
            data["external_job_id"] = job_id
        stamped = stamp_farfield_export(data, case_id=case_id, run_id=run_id)
        summary["farfield"]["result"] = stamped
        write_new_json_file(out, summary)
        if record is not None:
            record.update(farfield_rel=summary["out_rel"], farfield_data_hash=stamped["data_hash"])
            try:
                save_run_record(workspace, record, already_locked=True)
            except Exception:
                out.unlink()
                raise


def run_hfss_command(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    report: dict[str, Any] = {"ok": False, "hfss_solved": False}
    commands = {"hfss-build": _build, "hfss-solve": _solve, "hfss-export": _export}
    if args.command == "hfss-build":
        report.update(plan_hash=None, preflight=None, build_report=None)
    try:
        return commands[args.command](args, workspace, report)
    except (OSError, TypeError, ValueError) as exc:
        return {**report, "status": "failed", "ok": False, "errors": [str(exc)]}, 2
