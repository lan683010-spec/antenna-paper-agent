"""FINAL b3 four-group wrap-up: solve chain, identity, proposals, delivery."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.hfss import _bridge_worker
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.hfss.sdk_stub import SdkStubBackend
from antenna_agent.metrics.pattern import (
    active_reflection_delta_db,
    directivity_dbi,
    radiation_pattern,
    scan_loss_db,
)
from antenna_agent.pipeline.mainline import _validate_evidence_identity, run_production_pipeline
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy


REPO = Path(__file__).resolve().parents[1]


def test_b3a_sdk_false_is_not_success():
    class _S:
        name = "S"

        def analyze(self):
            return False

    class _H:
        setups = [_S()]

    be = LivePyaedtBackend(aedt_version="2024.2", expected_executable="x")
    be._hfss = _H()
    be._owned = True
    be._pid = 12345
    out = be.analyze_setup(setup_name="S", action_id="sdk_false")
    assert out["ok"] is False
    assert out["analyze_called"] is True
    assert out["state"] == "failed"
    assert out.get("external_job_id") is None


def test_b3a_budget_boolean_alone_refused():
    ok, err = _bridge_worker._budget_ok({"execute_analyze": True})
    assert ok is False
    assert err and "numeric" in err


def test_b3a_production_path_sdk_stub_submit_query_export(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_BACKEND", "sdk_stub")
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    work = tmp_path / "owned.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 100)
    from antenna_agent.hfss.copy_guard import record_owned_work_copy

    record_owned_work_copy(tmp_path, work)

    calls: list[str] = []

    def runner(*, operation, payload):
        calls.append(operation)
        # Drive real worker handlers (fresh "process" semantics per call).
        if operation == "submit_analyze":
            body, code = _bridge_worker._handle_submit_analyze(payload)
            return {"status": "ok" if code == 0 else "failed", "result": body, **body}
        if operation == "query_solve_status":
            body = _bridge_worker._handle_query_solve(payload)
            return {"status": "ok", "result": body, **body}
        if operation == "export_sparams":
            body, code = _bridge_worker._handle_export_sparams(payload)
            return {"status": "ok" if code == 0 else "failed", "result": body, **body}
        return {"status": "failed", "error": f"unexpected {operation}"}

    ad = LiveSolveAdapter(
        workspace=tmp_path,
        policy=SolvePolicy(
            allow_live_analyze=True,
            allow_live_export=True,
            allow_readonly_precheck=True,
            max_solve_attempts=2,
        ),
        bridge_runner=runner,
    )
    spec = {
        "mode": "live",
        "solve_authorized": True,
        "design_name": "DipoleDemo",
        "setup_name": "Setup1",
        "work_copy_rel": "owned.aedt",
        "aedt_version": "2024.2",
        "port_order": ["P1", "P2"],
        "frequencies_ghz": [10.0],
        "max_solve_attempts": 2,
        "execute_analyze": True,
    }
    sub = ad.submit(spec, action_id="act_stub")
    assert sub["ok"] is True, sub
    assert sub["analyze_called"] is True
    job = sub["external_job_id"]
    assert job

    # New "process" query must reopen and advance to succeeded.
    q = ad.poll(spec, external_job_id=job)
    assert q["state"] == "succeeded", q

    # Export injects job id from caller (executor does this from RunRecord).
    export_spec = dict(spec)
    export_spec["external_job_id"] = job
    exp = ad.export_sparams(export_spec)
    assert exp.get("ok") is True, exp
    assert exp.get("s_ri"), exp
    assert "submit_analyze" in calls and "query_solve_status" in calls and "export_sparams" in calls


def test_b3a_sdk_stub_open_counts_on_query_export(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_BACKEND", "sdk_stub")
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    work = tmp_path / "w.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"y" * 100)
    payload = {
        "policy_allow_live_analyze": True,
        "solve_authorized": True,
        "execute_analyze": True,
        "max_solve_attempts": 1,
        "setup_name": "Setup1",
        "design_name": "DipoleDemo",
        "action_id": "c1",
        "work_copy": str(work),
        "port_order": ["P1", "P2"],
        "frequencies_ghz": [10.0],
        "aedt_version": "2024.2",
        "expected_executable": "",
    }
    body, code = _bridge_worker._handle_submit_analyze(payload)
    assert code == 0, body
    job = body["external_job_id"]
    q = _bridge_worker._handle_query_solve(
        {"external_job_id": job, "work_copy": str(work), "aedt_version": "2024.2"}
    )
    assert q["state"] == "succeeded"
    exp, ecode = _bridge_worker._handle_export_sparams(
        {
            "policy_allow_live_export": True,
            "external_job_id": job,
            "work_copy": str(work),
            "port_order": ["P1", "P2"],
            "setup_name": "Setup1",
            "aedt_version": "2024.2",
            "expected_executable": "",
        }
    )
    assert ecode == 0, exp
    assert exp.get("reopened_work_copy") is True
    assert exp.get("s_ri")


def test_b3b_missing_source_identity_refused():
    out = _validate_evidence_identity(
        {"case_id": "C01", "rows": []},
        case_id="C01",
        expected_source_hash="abc",
        expected_processing_version="1",
    )
    assert out["ok"] is False
    assert any("missing" in e for e in out["errors"])


def test_b3b_foreign_farfield_refused():
    ff = {
        "case_id": "Other",
        "samples": [
            {"theta_deg": 0, "phi_deg": 0, "gain_dbi": 5.0, "directivity_dbi": 6.0}
        ],
    }
    assert directivity_dbi(ff, case_id="C01")["ok"] is False
    assert radiation_pattern(ff, case_id="C01")["ok"] is False


def test_b3b_proxy_metric_not_named_scan_loss():
    from antenna_agent.solve.scripted import ScriptedSolveBackend

    data = ScriptedSolveBackend().export_sparams(
        {
            "design_name": "D",
            "setup_name": "S",
            "port_order": ["P1", "P2"],
            "frequencies_ghz": [10.0],
        }
    )
    n = 2
    a0 = [[1.0, 0.0] for _ in range(n)]
    a1 = [[0.7, 0.0], [0.7, 0.0]]
    proxy = active_reflection_delta_db(
        sparam=data,
        excitations_boresight=a0,
        excitations_scanned=a1,
        port="P1",
        frequency=10.0,
        case_id="Demo",
    )
    assert proxy["ok"] is True
    assert proxy["metric"] == "active_reflection_delta_db"
    assert proxy["comparable_to_scan_loss"] is False
    # True far-field scan_loss still refused without exports
    assert scan_loss_db(case_id="Demo")["ok"] is False


def test_b3c_same_model_different_proposals(make_workspace):
    ws = make_workspace(name="b3c_prop", seed_examples=False)
    base = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    base["model"] = "identical-name"
    a = dict(base)
    a["run_id"] = "pa"
    a["structured_proposal"] = {
        "case_id": "EngineeringDemo",
        "variants": [{"id": "only"}],
    }
    b = dict(base)
    b["run_id"] = "pb"
    b["structured_proposal"] = {
        "case_id": "EngineeringDemo",
        "variants": [{"id": "x"}, {"id": "y"}],
        "notes": ["different structured proposal under same model name"],
    }
    out_a = run_production_pipeline(ws, config=a)
    out_b = run_production_pipeline(ws, config=b)
    assert out_a["ok"] and out_b["ok"]
    pa = next(s for s in out_a["steps"] if s["stage"] == "experiment_plan")
    pb = next(s for s in out_b["steps"] if s["stage"] == "experiment_plan")
    assert pa["variants"] != pb["variants"]
    assert pa["proposal_hash"] != pb["proposal_hash"]
    assert pa.get("plan_hash") != pb.get("plan_hash")


def test_b3c_illegal_proposal_case_refused(make_workspace):
    from antenna_agent.pipeline.proposal import extract_structured_proposal

    bad = extract_structured_proposal(
        case_id="C01",
        cfg={"structured_proposal": {"case_id": "Other", "variants": []}},
    )
    assert bad["ok"] is False


def test_b3d_empty_json_not_complete(make_workspace):
    ws = make_workspace(name="b3d_empty", seed_examples=False)
    for rel in (
        "reports/development/cases/Demo/parameter_evidence.json",
        "reports/development/pipeline/Demo/run_summary.json",
        "reports/development/solve_runs/Demo/run_sparam.json",
    ):
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    pack = build_delivery_pack(
        ws,
        case_id="Demo",
        run_id="run",
        require_critical=True,
        require_native_project=False,
    )
    assert pack["ok"] is False
    assert pack["pack"]["delivery_complete"] is False
    assert pack["unusable"] or pack["missing_critical"]
