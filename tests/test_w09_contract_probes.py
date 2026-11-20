"""W09-A: four W08 combination contract probes must stay fixed."""

from __future__ import annotations

import json
import os

import pytest

from antenna_agent.experiments.compare import (
    build_target_spec,
    compare_to_target,
    eligibility_from_evidence,
)
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.paths import PathSafetyError
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit
from antenna_agent.solve.records import load_run_record, save_run_record
from antenna_agent.solve.run_bundle import (
    demo_engineering_bundle,
    verify_run_bundle_identity,
    write_run_bundle,
)


def test_w09_a1_readonly_without_analyze_grant(make_workspace, tmp_path):
    ws = make_workspace(name="w09_a1", seed_examples=False)
    adapter = LiveSolveAdapter(
        policy=SolvePolicy(allow_readonly_precheck=True, allow_live_analyze=False),
        workspace=ws,
        bridge_runner=lambda **kw: {
            "status": "ok",
            "hfss_solved": False,
            "result": {
                "ok": True,
                "model_verified": True,
                "setup_verified": True,
                "hfss_solved": False,
                "analyze_called": False,
            },
            "model_verified": True,
            "setup_verified": True,
        },
    )
    work = ws / "work.aedt"
    # Minimal non-FAKE payload so path checks pass when runner short-circuits.
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    spec = {
        "mode": "live",
        "solve_authorized": False,
        "design_name": "DipoleDemo",
        "setup_name": "Setup1",
        "work_copy_rel": "work.aedt",
        "aedt_version": "2024.2",
    }
    out = adapter.validate_solve_ready(spec)
    assert out.get("analyze_called") is False
    assert "solve_authorized" not in " ".join(out.get("errors") or [])
    # Submit gate still requires authorization.
    assert adapter.validate_ready(spec)["ok"] is False


def test_w09_a1_worker_refuses_fake_project(make_workspace):
    from antenna_agent.hfss.bridge import run_bridge

    ws = make_workspace(name="w09_a1w", seed_examples=False)
    fake = ws / "fake.aedt"
    fake.write_text("FAKE PROJECT\nDOES_NOT_EXIST\n", encoding="utf-8")
    env = os.environ.copy()
    env["ANTENNA_AGENT_HFSS_BACKEND"] = "scripted"
    # Use real bridge python with env — inject via monkeypatch on worker through runner.
    adapter = LiveSolveAdapter(
        workspace=ws,
        policy=SolvePolicy(allow_readonly_precheck=True),
        bridge_python=None,
        bridge_runner=None,
    )

    # Direct worker-style check via adapter with custom runner simulating worker refusal.
    def runner(*, operation, payload):
        assert operation == "validate_solve_ready"
        return {
            "status": "failed",
            "hfss_solved": False,
            "result": {
                "ok": False,
                "model_verified": False,
                "setup_verified": False,
                "error": "work_copy does not look like an AEDT project",
            },
            "error": "work_copy does not look like an AEDT project",
        }

    adapter.bridge_runner = runner
    spec = {
        "mode": "live",
        "solve_authorized": True,
        "design_name": "DOES_NOT_EXIST",
        "setup_name": "MISSING_SETUP",
        "work_copy_rel": "fake.aedt",
        "aedt_version": "2024.2",
    }
    out = adapter.validate_solve_ready(spec)
    assert out["ok"] is False
    assert out["model_verified"] is False
    assert out["analyze_called"] is False


def test_w09_a2_tampered_spec_refuses_submit(make_workspace):
    ws = make_workspace(name="w09_a2", seed_examples=False)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="tamper_spec",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    assert prep["ok"]
    rec = load_run_record(ws, case_id="EngineeringDemo", run_id="tamper_spec")
    assert rec is not None
    rec = dict(rec)
    spec = dict(rec["spec"])
    spec["design_name"] = "TAMPERED_DESIGN"
    # Keep old hash / action_id (the W08-02 probe).
    rec["spec"] = spec
    save_run_record(ws, rec)
    out = submit_solve_run(ws, case_id="EngineeringDemo", run_id="tamper_spec")
    assert out.get("ok") is False
    assert "spec_hash" in (out.get("error") or "")


def test_w09_a3_claimed_live_not_real_without_ledger():
    elig = eligibility_from_evidence(
        run_state="succeeded",
        source_mode="live",
        data_hash="anyhash",
        caller_verified=True,
        ledger_verified=False,
        convergence={},
        solve_completed=None,
    )
    assert elig["board"] != "verified_real"
    assert elig["real_board_eligible"] is False

    target = build_target_spec(
        case_id="Demo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        reference_impedance_ohm=50.0,
        target_value_db=-10.0,
        tolerance_db=1.0,
    )
    metric = {
        "ok": True,
        "metric": "reflection_db",
        "port": "P1",
        "frequency": 10.0,
        "frequency_unit": "GHz",
        "value_db": -12.0,
        "reference_impedance_ohm": 50.0,
    }
    f8 = compare_to_target(
        target={**target, "frequency": 8.0},
        candidate_metric={**metric, "frequency": 8.0, "value_db": -18.0},
        candidate_id="f8",
        source_mode="scripted",
        run_state="succeeded",
        data_hash="h8",
        verified=True,
    )
    f12 = compare_to_target(
        target={**target, "frequency": 12.0},
        candidate_metric={**metric, "frequency": 12.0, "value_db": -20.0},
        candidate_id="f12",
        source_mode="scripted",
        run_state="succeeded",
        data_hash="h12",
        verified=True,
    )
    sel = keep_top_k(
        [
            {**f8, "metric": "reflection_db"},
            {**f12, "metric": "reflection_db"},
        ],
        case_id="Demo",
        metric="reflection_db",
        k=3,
        board="synthetic",
    )
    assert sel.get("require_condition_group_selection") is True
    assert sel.get("selected") == []
    assert "f8" in (sel.get("grouped") or {}) or len(sel.get("grouped") or {}) == 2


def test_w09_a4_tampered_bundle_refused(make_workspace):
    ws = make_workspace(name="w09_a4", seed_examples=False)
    bundle = demo_engineering_bundle(ws)
    written = write_run_bundle(ws, bundle)
    assert written["ok"]
    path = ws / written["rel"]
    data = json.loads(path.read_text(encoding="utf-8"))
    stale = data["bundle_hash"]
    data["setup_name"] = "TAMPERED"
    data["bundle_hash"] = stale
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(PathSafetyError):
        write_run_bundle(ws, data, rel=written["rel"])
    assert verify_run_bundle_identity(data)["ok"] is False
    # Authorization must not accept claimed hash alone.
    pol = SolvePolicy(
        allow_live_analyze=True,
        require_run_bundle_hash=stale,
    )
    auth = authorize_live_submit(
        spec={"solve_authorized": True, "spec_hash": "x"},
        policy=pol,
        run_bundle=data,
    )
    assert auth["ok"] is False
    assert auth.get("analyze_permitted") is False
