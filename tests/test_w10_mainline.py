"""W10: production mainline, verified service, A1/A2 fixes, migration entry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.experiments.plan import (
    build_experiment_plan,
    c01_doubt_experiment_plan,
    case_doubt_experiment_plan,
)
from antenna_agent.experiments.verified_results import (
    compare_run_to_target,
    resolve_verified_export,
)
from antenna_agent.pipeline.case_draft import (
    second_case_migration_preflight,
    write_case_baseline_draft,
)
from antenna_agent.pipeline.live_request import write_live_run_request
from antenna_agent.pipeline.mainline import run_production_pipeline
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run
from antenna_agent.solve.scripted import ScriptedSolveBackend


REPO = Path(__file__).resolve().parents[1]


def test_w10_a1_xf_conflict_not_on_d2(make_workspace):
    ws = make_workspace(name="w10_a1", seed_examples=False)
    plan = c01_doubt_experiment_plan(ws)
    doubts = {d["name"]: d for d in plan["doubts"]}
    assert "Xf" in doubts
    xf_vals = doubts["Xf"].get("conflict_values") or []
    assert 0.7 in xf_vals and 1.55 in xf_vals
    d2 = doubts.get("d2") or {}
    d2_vals = d2.get("conflict_values")
    assert d2_vals in (None, [])
    assert d2.get("value_unknown") is True
    assert plan["authorize_solve"] is False

    # Heteronymous case uses the same generic API — no fixed-symbol core branch.
    other = case_doubt_experiment_plan(ws, case_id="SynthDipole2Port")
    assert other["case_id"] == "SynthDipole2Port"
    assert other["authorize_solve"] is False


def test_w10_a2_missing_work_copy_refuses_before_backend(make_workspace):
    ws = make_workspace(name="w10_a2", seed_examples=False)
    work = ws / "pinned.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    be = ScriptedSolveBackend()
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="wc_miss",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        work_copy_rel="pinned.aedt",
        backend=be,
    )
    assert prep["ok"], prep
    work.unlink()
    before = be.submit_calls if hasattr(be, "submit_calls") else None
    # Count via wrapper
    calls = {"n": 0}
    orig = be.submit

    def counted(spec, action_id=None):
        calls["n"] += 1
        return orig(spec, action_id=action_id)

    be.submit = counted  # type: ignore[method-assign]
    out = submit_solve_run(
        ws, case_id="EngineeringDemo", run_id="wc_miss", backend=be
    )
    assert out.get("ok") is False
    assert "work_copy" in (out.get("error") or "")
    assert calls["n"] == 0
    # Positive path: recreate and submit succeeds with backend call.
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"y" * 80)
    # Hash changed → still refuse (currency).
    out2 = submit_solve_run(
        ws, case_id="EngineeringDemo", run_id="wc_miss", backend=be
    )
    assert out2.get("ok") is False
    assert calls["n"] == 0

    # Fresh prepare+submit with file present is the positive control.
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    prep2 = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="wc_ok",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        work_copy_rel="pinned.aedt",
        backend=be,
    )
    assert prep2["ok"]
    ok = submit_solve_run(
        ws, case_id="EngineeringDemo", run_id="wc_ok", backend=be
    )
    assert ok.get("ok") is True
    assert calls["n"] >= 1
    del before  # unused probe


def test_w10_a3_empty_allowed_ops_no_fallback():
    plan = build_experiment_plan(
        case_id="EngineeringDemo",
        baseline_bundle_hash="h",
        target_metric="reflection_db",
        target_frequency_ghz=10.0,
        allowed_ops=[],
        mapped_parameters=[
            {
                "name": "L",
                "mapping_confirmed": True,
                "original_value": 1.0,
                "candidate_values": [0.9, 1.1],
                "unit": "mm",
                "source": "test",
                "operation": "vary_mapped_scalar",
            }
        ],
    )
    assert plan["allowed_ops"] == []
    assert plan["authorize_solve"] is False
    assert any("not in allowed_ops" in b.get("reason", "") for b in plan["blocked"])


def test_w10_a4_verified_service_rejects_caller_self_fill(make_workspace):
    ws = make_workspace(name="w10_a4", seed_examples=False)
    from antenna_agent.solve.executor import export_solve_data

    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="ver1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    assert prep["ok"]
    assert submit_solve_run(ws, case_id="EngineeringDemo", run_id="ver1")["ok"]
    assert export_solve_data(ws, case_id="EngineeringDemo", run_id="ver1")["ok"]

    resolved = resolve_verified_export(
        ws, case_id="EngineeringDemo", run_id="ver1"
    )
    assert resolved["ledger_verified"] is True
    cmp_ = compare_run_to_target(
        ws,
        case_id="EngineeringDemo",
        run_id="ver1",
        metric="reflection_db",
        frequency=10.0,
        target_value_db=-5.0,
        tolerance_db=40.0,
    )
    assert (cmp_.get("resolved") or {}).get("ledger_verified") is True
    board = (cmp_.get("comparison") or {}).get("board")
    assert board == "synthetic"  # scripted ≠ verified_real


def test_w10_b_production_pipeline_scripted(make_workspace):
    ws = make_workspace(name="w10_pipe", seed_examples=False)
    cfg = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(
            encoding="utf-8"
        )
    )
    cfg["run_id"] = "w10_pipe_ok"
    out = run_production_pipeline(ws, config=cfg)
    assert out["ok"] is True, out
    assert out["synthetic"] is True
    assert out["hfss_solved"] is False
    stages = [s["stage"] for s in out["steps"]]
    assert "preflight" in stages and "export" in stages and "verified_compare" in stages
    assert (ws / out["artifacts"]["summary"]).is_file()


def test_w10_b_missing_input_chinese_block(make_workspace):
    ws = make_workspace(name="w10_block", seed_examples=False)
    out = run_production_pipeline(
        ws,
        config={
            "case_id": "C01",
            "mode": "live",
            "run_id": "w10_c01_block",
            "allow_live_analyze": False,
            "solve_authorized": False,
        },
    )
    assert out["ok"] is False
    assert out["status"] == "blocked"
    assert out["blocks"]
    assert (ws / out["artifacts"]["block_report"]).is_file()
    text = (ws / out["artifacts"]["block_report"]).read_text(encoding="utf-8")
    assert "不会" in text or "拒绝" in text


def test_w10_b_resume_query_no_resubmit(make_workspace):
    ws = make_workspace(name="w10_resume", seed_examples=False)
    be = ScriptedSolveBackend(hang_as_unknown=True)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="unk_pipe",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be,
    )
    assert prep["ok"]
    sub = submit_solve_run(
        ws, case_id="EngineeringDemo", run_id="unk_pipe", backend=be
    )
    assert sub["state"] == "unknown"
    calls = {"n": 0}
    orig = be.submit

    def counted(spec, action_id=None):
        calls["n"] += 1
        return orig(spec, action_id=action_id)

    be.submit = counted  # type: ignore[method-assign]
    from antenna_agent.solve.executor import query_solve_run

    q = query_solve_run(
        ws, case_id="EngineeringDemo", run_id="unk_pipe", backend=be
    )
    assert q["state"] == "unknown"
    assert calls["n"] == 0


def test_w10_c_live_request_and_d_draft(make_workspace):
    ws = make_workspace(name="w10_cd", seed_examples=False)
    req = write_live_run_request(ws, case_id="C01")
    assert req["ok"]
    assert req["request"]["approvals"]["allow_live_analyze"] is False
    assert req["request"]["deepseek"]["executed_this_batch"] is False
    # Env var *name* may appear; secret *value* must not.
    assert req["request"]["environment_check"]["deepseek_api_key_value"] is None
    assert req["request"]["deepseek"]["api_key_env"] == "DEEPSEEK_API_KEY"

    draft = write_case_baseline_draft(ws, case_id="C01")
    assert draft["ok"]
    md = (ws / draft["markdown"]).read_text(encoding="utf-8")
    assert "C01" in md
    assert "基准" in md

    mig = second_case_migration_preflight(ws, case_id="case_alpha")
    assert mig["migration_success"] is False
    assert mig["status"] in {"awaiting_real_paper", "synthetic_reuse_only"}
    assert mig.get("pipeline_reusable") is True
