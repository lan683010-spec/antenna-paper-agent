"""FINAL: real pipeline stages, gates, HTTP/MCP, C02/C03 boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.mcp_server import call_tool, list_tools
from antenna_agent.pipeline.case_draft import second_case_migration_preflight
from antenna_agent.pipeline.mainline import run_production_pipeline
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy


REPO = Path(__file__).resolve().parents[1]


def test_final_pipeline_refuses_nonsynth_defaults(make_workspace):
    ws = make_workspace(name="final_c02_block", seed_examples=False)
    out = run_production_pipeline(
        ws,
        config={"case_id": "C02", "mode": "scripted", "run_id": "c02b"},
    )
    assert out["ok"] is False
    assert out["status"] == "blocked"
    assert any("EngineeringDemo" in b or "port_order" in b or "design_name" in b for b in out["blocks"])


def test_final_pipeline_stages_include_evidence_and_plan(make_workspace):
    ws = make_workspace(name="final_pipe_stages", seed_examples=False)
    cfg = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    cfg["run_id"] = "final_stages"
    cfg["run_modeling_build"] = True
    cfg["modeling_dry_run"] = True
    out = run_production_pipeline(ws, config=cfg)
    assert out["ok"] is True, out
    stages = [s["stage"] for s in out["steps"]]
    assert "paper_evidence" in stages
    assert "experiment_plan" in stages
    assert "modeling" in stages
    assert "verified_compare" in stages


def test_final_live_adapter_calls_bridge_when_authorized(make_workspace):
    ws = make_workspace(name="final_live_gate", seed_examples=False)
    calls: list[str] = []

    def runner(*, operation, payload):
        calls.append(operation)
        assert payload.get("policy_allow_live_analyze") is True
        return {
            "status": "failed",
            "result": {
                "ok": False,
                "state": "failed",
                "analyze_called": False,
                "error": "budget gate (test)",
                "errors": ["budget gate (test)"],
            },
        }

    ad = LiveSolveAdapter(
        workspace=ws,
        policy=SolvePolicy(allow_live_analyze=True, allow_readonly_precheck=True),
        bridge_runner=runner,
    )
    out = ad.submit(
        {
            "mode": "live",
            "solve_authorized": True,
            "design_name": "D",
            "setup_name": "S",
            "work_copy_rel": "w.aedt",
            "aedt_version": "2024.2",
        },
        action_id="act1",
    )
    assert "submit_analyze" in calls
    assert out.get("analyze_called") is False
    assert out.get("ok") is False
    # Unauthorized path must not call bridge analyze.
    calls.clear()
    ad2 = LiveSolveAdapter(
        workspace=ws,
        policy=SolvePolicy(allow_live_analyze=False),
        bridge_runner=runner,
    )
    denied = ad2.submit(
        {
            "mode": "live",
            "solve_authorized": True,
            "design_name": "D",
            "setup_name": "S",
            "work_copy_rel": "w.aedt",
            "aedt_version": "2024.2",
        },
        action_id="act2",
    )
    assert denied.get("ok") is False
    assert "submit_analyze" not in calls


def test_final_c02_migration_awaiting_and_c03_fixture():
    ws = Path(REPO)  # read-only checks against repo examples
    mig = second_case_migration_preflight(ws, case_id="C02")
    assert mig["migration_success"] is False
    # Real public PDF may be registered for offline prep; that is still not migration success.
    assert mig["status"] in {
        "awaiting_real_paper",
        "synthetic_reuse_only",
        "registered_for_migration_preflight",
    }
    if mig["status"] == "registered_for_migration_preflight":
        assert mig.get("solve_authorized") is False
        assert (REPO / "cases/C02/paper.pdf").is_file()
    boundary = json.loads(
        (REPO / "config/examples/cases/C03/boundary_cases.json").read_text(encoding="utf-8")
    )
    ids = {s["id"] for s in boundary["scenarios"]}
    assert "missing_dimensions" in ids
    assert "prompt_injection_in_materials" in ids


def test_final_mcp_and_delivery(make_workspace):
    ws = make_workspace(name="final_mcp", seed_examples=True)
    tools = {t["name"] for t in list_tools()}
    assert "validate_config" in tools and "get_run_status" in tools
    # Copy example config into workspace for validate
    src = REPO / "config/examples/config.port1.json"
    dest = ws / "config/examples/config.port1.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    out = call_tool(
        "validate_config",
        {"workspace": str(ws), "config": "config/examples/config.port1.json"},
    )
    assert out.get("ok") is True or out.get("report") is not None

    pack = build_delivery_pack(ws, case_id="EngineeringDemo", run_id="none")
    # Missing critical artifacts must not claim delivery complete.
    assert pack["ok"] is False
    assert pack["missing_critical"]
    assert (ws / pack["markdown"]).is_file()


def test_final_http_app_importable():
    pytest.importorskip("fastapi")
    from antenna_agent.http_api import create_app

    app = create_app()
    assert app.title.startswith("antenna-agent")
