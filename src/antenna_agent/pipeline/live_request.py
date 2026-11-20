"""Concrete live-run request artifacts (no paid calls / no Analyze in this batch)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_json_file, write_new_text_file


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _env_check() -> dict[str, Any]:
    key_env = "DEEPSEEK_API_KEY"
    has_key = bool(os.environ.get(key_env))
    return {
        "deepseek_api_key_env": key_env,
        "deepseek_api_key_present": has_key,
        "deepseek_api_key_value": None,  # never echo secrets
        "hfss_backend_env": os.environ.get("ANTENNA_AGENT_HFSS_BACKEND"),
        "workspace_env_set": bool(os.environ.get("ANTENNA_AGENT_WORKSPACE")),
        "notes": [
            "API key presence is boolean only; value never written to artifacts",
            "Unverified unit prices / model capabilities are not guessed",
        ],
    }


def build_live_run_request(
    workspace: Path,
    *,
    case_id: str = "C01",
    baseline_run_id: str | None = None,
    experiment_plan_rel: str | None = None,
    run_bundle_rel: str | None = None,
    hfss_config_rel: str = "config/hfss.json",
    deepseek_config_rel: str = "config/examples/deepseek.example.json",
) -> dict[str, Any]:
    """Assemble a concrete request from current artifacts — not an empty template."""
    repo = Path(__file__).resolve().parents[3]
    hfss_path = Path(hfss_config_rel)
    if not hfss_path.is_file():
        cand = workspace / hfss_config_rel
        hfss_path = cand if cand.is_file() else repo / hfss_config_rel
    ds_path = Path(deepseek_config_rel)
    if not ds_path.is_file():
        cand = workspace / deepseek_config_rel
        ds_path = cand if cand.is_file() else repo / deepseek_config_rel

    hfss_cfg = _load_json_if_exists(hfss_path) or {}
    ds_cfg = _load_json_if_exists(ds_path) or {}

    plan = None
    if experiment_plan_rel:
        try:
            plan = _load_json_if_exists(
                resolve_under_workspace(workspace, experiment_plan_rel)
            )
        except Exception:  # noqa: BLE001
            plan = None
    if plan is None:
        for rel in (
            f"reports/development/experiment_plans/{case_id}/pipeline_plan.json",
            f"reports/development/experiment_plans/{case_id}/plan.json",
        ):
            try:
                p = resolve_under_workspace(workspace, rel)
            except Exception:  # noqa: BLE001
                continue
            plan = _load_json_if_exists(p)
            if plan:
                experiment_plan_rel = rel
                break

    bundle = None
    if run_bundle_rel:
        try:
            bundle = _load_json_if_exists(
                resolve_under_workspace(workspace, run_bundle_rel)
            )
        except Exception:  # noqa: BLE001
            bundle = None

    env = _env_check()
    missing: list[str] = []
    if not env["deepseek_api_key_present"]:
        missing.append("DEEPSEEK_API_KEY not set in environment")
    if not hfss_cfg.get("expected_executable"):
        missing.append("hfss expected_executable missing")
    elif not Path(str(hfss_cfg["expected_executable"])).is_file():
        missing.append(
            f"HFSS executable not found at {hfss_cfg.get('expected_executable')!r}"
        )
    if case_id == "C01":
        missing.append(
            "C01 geometry mapping / design_name / setup_name unknown — "
            "variants must not execute until mapping confirmed"
        )
        missing.append("allow_live_analyze remains false for this batch")

    approved = {
        "allow_live_analyze": False,
        "solve_authorized": False,
        "authorize_build": False,
        "authorize_solve": False,
        "pay_deepseek": False,
        "create_new_live_project": False,
        "edit_c01_parameters": False,
    }

    request = {
        "owner": "antenna_agent.live_run_request",
        "schema_version": 1,
        "created_at": time.time(),
        "case_id": case_id,
        "purpose": "baseline_readonly_then_optional_benchmark",
        "baseline_vs_candidates": {
            "baseline_run_id": baseline_run_id,
            "candidate_execution_allowed": False,
            "reason": (
                "C01 unknown mapping must not enter variant execution; "
                "ExperimentPlan remains proposed-only"
            ),
            "experiment_plan_rel": experiment_plan_rel,
            "plan_authorize_solve": (plan or {}).get("authorize_solve"),
            "plan_hash": (plan or {}).get("plan_hash"),
            "blocked_variants": len((plan or {}).get("blocked") or []),
        },
        "project_identity": {
            "source_project": hfss_cfg.get("source_project"),
            "work_copy_policy": "owned copy only; originals read-only",
            "design_name": (bundle or {}).get("design_name"),
            "setup_name": (bundle or {}).get("setup_name"),
            "aedt_version": hfss_cfg.get("aedt_version"),
            "run_bundle_rel": run_bundle_rel,
            "run_bundle_hash": (bundle or {}).get("bundle_hash"),
            "band_ghz": (bundle or {}).get("frequencies_ghz"),
        },
        "deepseek": {
            "provider": ds_cfg.get("provider") or "deepseek",
            "base_url": ds_cfg.get("base_url") or "https://api.deepseek.com",
            "api_key_env": ds_cfg.get("api_key_env") or "DEEPSEEK_API_KEY",
            "model": ds_cfg.get("model"),
            "example_only": bool(ds_cfg.get("example_only", True)),
            "max_model_requests": ds_cfg.get("max_model_requests"),
            "max_output_tokens": ds_cfg.get("max_output_tokens"),
            "request_timeout_seconds": ds_cfg.get("request_timeout_seconds"),
            "max_retries": ds_cfg.get("max_retries"),
            "budget": {
                "max_calls": ds_cfg.get("max_model_requests"),
                "max_output_tokens": ds_cfg.get("max_output_tokens"),
                "max_cost_usd": None,
                "cost_note": "unit price not verified — left unknown (not guessed)",
            },
            "send_materials": [
                "case-local registered excerpts only",
                "desensitize paths/secrets before send",
            ],
            "executed_this_batch": False,
        },
        "hfss": {
            "max_analyze_count": 0,
            "max_wall_time_minutes": None,
            "max_cores": None,
            "work_copy_dir": "hfss_work/",
            "results_dir": f"reports/development/solve_runs/{case_id}/",
            "readonly_precheck_allowed": True,
            "analyze_allowed": False,
            "on_failure": "stop_and_mark_unknown; do not blind-resubmit",
            "reconciliation": "query_solve_run only; ledger state is source of truth",
            "config_path": str(hfss_path).replace("\\", "/"),
            "expected_executable": hfss_cfg.get("expected_executable"),
            "path_alias": hfss_cfg.get("path_alias"),
            "executed_analyze_this_batch": False,
        },
        "approvals": approved,
        "environment_check": env,
        "missing": missing,
        "commands": {
            "pipeline_scripted": (
                f"python -m antenna_agent pipeline-run --workspace <WS> "
                f"--config config/examples/pipeline.engineering_demo.json"
            ),
            "hfss_readonly": (
                f"python -m antenna_agent hfss-readonly --workspace <WS> "
                f"--work-copy <owned_copy.aedt> --design <DESIGN> --setup <SETUP>"
            ),
            "verified_compare": (
                f"python -m antenna_agent verified-compare --workspace <WS> "
                f"--case-id {case_id} --run-id <RUN_ID>"
            ),
            "live_note": (
                "Do not flip allow_live_analyze / solve_authorized without "
                "operator decision after this request is reviewed"
            ),
        },
        "untested": [
            "paid DeepSeek calls",
            "real HFSS Analyze",
            "new live project creation",
            "C01 parameter edits",
        ],
    }
    return request


def write_live_run_request(
    workspace: Path,
    request: dict[str, Any] | None = None,
    *,
    json_rel: str = "reports/development/W10_live_run_request.json",
    md_rel: str = "reports/development/W10_live_run_request.md",
    **kwargs: Any,
) -> dict[str, Any]:
    req = request or build_live_run_request(workspace, **kwargs)
    jp = resolve_under_workspace(workspace, json_rel)
    mp = resolve_under_workspace(workspace, md_rel)
    jp.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(jp, req)
    lines = [
        "# W10 真实运行请求（准备就绪，本批未执行）",
        "",
        f"- case_id: `{req.get('case_id')}`",
        f"- allow_live_analyze: **{req['approvals']['allow_live_analyze']}**",
        f"- solve_authorized: **{req['approvals']['solve_authorized']}**",
        f"- DeepSeek key present: `{req['environment_check']['deepseek_api_key_present']}`",
        f"- HFSS executable configured: `{bool((req.get('hfss') or {}).get('expected_executable'))}`",
        "",
        "## 缺失 / 未批准",
        "",
    ]
    for m in req.get("missing") or []:
        lines.append(f"- {m}")
    lines.extend(
        [
            "",
            "## 建议命令（需人工批准后）",
            "",
            f"- scripted: `{req['commands']['pipeline_scripted']}`",
            f"- readonly: `{req['commands']['hfss_readonly']}`",
            "",
            "本批不调用付费 DeepSeek、不 Analyze、不新建 live 工程、不改 C01 参数。",
            "",
        ]
    )
    write_new_text_file(mp, "\n".join(lines))
    return {
        "ok": True,
        "json": json_rel.replace("\\", "/"),
        "markdown": md_rel.replace("\\", "/"),
        "request": req,
    }
