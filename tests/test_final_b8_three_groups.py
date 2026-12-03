"""b8: preserve non-target settings; ledger identity/budget; formal reopen→delivery."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.delivery.reopen_evidence import (
    persist_reopen_evidence,
    validate_reopen_evidence,
)
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
from antenna_agent.pipeline.proposal import apply_dimension_parameters_to_modeling_plan
from antenna_agent.solve.policy import SolvePolicy


REPO = Path(__file__).resolve().parents[1]


def test_b8g1_overlay_preserves_materials_port_units():
    cfg = load_dipole_config()
    cfg["materials"] = {"conductor": "copper", "air": "vacuum"}
    cfg["port"] = {
        "name": "CustomPort",
        "impedance_ohm": 75.0,
        "integration_line": "x",
    }
    cfg["length_unit"] = "mm"
    plan = build_center_fed_dipole_plan(cfg)
    # Prove source plan carries non-default settings.
    ents = {e["id"]: e for e in plan["entities"]}
    assert ents["arm_pos"]["material"] == "copper"
    assert plan["ports"][0]["name"] == "CustomPort"
    assert plan["ports"][0]["impedance_ohm"] == 75.0

    out = apply_dimension_parameters_to_modeling_plan(
        plan, {"length_mm": 5, "gap": 2}
    )
    assert out["proposal_dimensions_applied"] is True
    ents2 = {e["id"]: e for e in out["entities"]}
    assert ents2["arm_pos"]["material"] == "copper"
    assert ents2["arm_neg"]["material"] == "copper"
    assert out["ports"][0]["name"] == "CustomPort"
    assert out["ports"][0]["impedance_ohm"] == 75.0
    assert out["ports"][0]["integration_line"] == "x"
    assert out["length_unit"] == "mm"
    # Contact still holds after resize.
    neg_right = ents2["arm_neg"]["origin"]["x"] + ents2["arm_neg"]["size"]["x"]
    assert neg_right == pytest.approx(-1.0)

    # Missing recovered fields must refuse Demo fill.
    broken = dict(plan)
    broken["entities"] = [e for e in plan["entities"] if e["id"] != "air_box"]
    refused = apply_dimension_parameters_to_modeling_plan(broken, {"length_mm": 5})
    assert refused["proposal_dimensions_applied"] is False
    assert any("missing_entity" in e for e in refused.get("proposal_dimension_errors") or [])


def test_b8g2_ledger_identity_and_budget_two_actions(tmp_path, monkeypatch):
    from antenna_agent.hfss import _bridge_worker as worker

    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    analyze_count = {"n": 0}

    class Setup:
        name = "S1"

        def analyze(self, **kwargs):
            analyze_count["n"] += 1
            time.sleep(0.01)
            return True

    class FakeBackend:
        design_name = "D"

        def __init__(self, *a, **k):
            self._hfss = SimpleNamespace(setups=[Setup()])
            self._owned = True
            self._pid = 12345

        def open_project(self, **kwargs):
            return {"ok": True}

        def analyze_setup(self, **kwargs):
            self._hfss.setups[0].analyze(
                **{k: v for k, v in kwargs.items() if k in {"cores", "num_cores"}}
            )
            return {
                "ok": True,
                "analyze_called": True,
                "state": "running",
                "hfss_solved": False,
                "external_job_id": f"live-job:{kwargs.get('action_id')}:{self._pid}",
                "errors": [],
                "analyze_kwargs": {"cores": kwargs.get("max_cores")},
            }

        def close_owned(self):
            return {"status": "succeeded"}

    monkeypatch.setattr(worker, "_make_backend", lambda payload: FakeBackend())
    monkeypatch.setattr(worker, "_pyaedt_available", lambda: True)
    monkeypatch.setattr(worker, "_backend_mode", lambda: "live")

    work = tmp_path / "w.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    base = {
        "setup_name": "S1",
        "design_name": "D",
        "policy_allow_live_analyze": True,
        "solve_authorized": True,
        "max_solve_attempts": 2,
        "max_cores": 4,
        "max_wall_time_minutes": 5,
        "work_copy": str(work),
    }
    from antenna_agent.hfss.copy_guard import record_owned_work_copy
    from antenna_agent.hfss.request_identity import solve_content_hash
    from antenna_agent.security.approval import issue_approval

    work = tmp_path / "w.aedt"
    record_owned_work_copy(tmp_path, work)
    digest = solve_content_hash(work, "D", "S1")
    base.update(workspace=str(tmp_path), target_rel=work.name, content_hash=digest)
    for _ in range(4):
        assert issue_approval("submit_live_solve", workspace=tmp_path, target=work.name,
                              content_hash=digest, reason="offline worker ledger test")["ok"]
    first, c1 = worker._handle_submit_analyze({**base, "action_id": "first"})
    assert c1 == 0
    assert first["external_job_id"] == "live-job:first:12345"
    assert first["external_job_id"] != first.get("store_key")
    assert analyze_count["n"] == 1
    assert first["cumulative_analyze_count"] == 1

    replay, c2 = worker._handle_submit_analyze({**base, "action_id": "first"})
    assert c2 == 0
    assert replay.get("idempotent_replay") is True
    assert replay["external_job_id"] == "live-job:first:12345"
    assert analyze_count["n"] == 1

    second, c3 = worker._handle_submit_analyze({**base, "action_id": "second"})
    assert c3 == 0, second
    assert second["external_job_id"] == "live-job:second:12345"
    assert analyze_count["n"] == 2
    assert second["cumulative_analyze_count"] == 2

    third, c4 = worker._handle_submit_analyze({**base, "action_id": "third"})
    assert c4 != 0
    assert third.get("analyze_called") is False
    assert "exhausted" in (third.get("error") or "")


def test_b8g2_join_timeout_marks_unknown(tmp_path):
    class Setup:
        name = "Setup1"

        def analyze(self, **kwargs):
            time.sleep(0.05)
            return True

    be = LivePyaedtBackend(
        aedt_version="2024.2",
        expected_executable="C:/fake/ansysedt.exe",
        injected_hfss=SimpleNamespace(setups=[Setup()], odesign=object()),
        injected_desktop=object(),
        injected_pid=7,
    )
    out = be.analyze_setup(
        setup_name="Setup1",
        action_id="t1",
        max_cores=2,
        max_wall_time_minutes=0.00005,  # 0.003s
        deadline_unix=time.time() + 60,
    )
    assert out["analyze_called"] is True
    assert out["state"] == "unknown"
    assert out["ok"] is False
    assert out.get("external_job_id")


def test_b8g3_boolean_reopen_declaration_refused(make_workspace):
    ws = make_workspace(name="b8g3_decl", seed_examples=False)
    case = "Demo"
    for rel, data in {
        f"reports/development/cases/{case}/parameter_evidence.json": {
            "case_id": case,
            "owner": "antenna_agent.parameter_evidence",
            "source_hash": "a" * 64,
            "rows": [],
        },
        f"reports/development/pipeline/{case}/run_summary.json": {
            "case_id": case,
            "run_id": "run",
            "ok": True,
            "status": "succeeded",
        },
        f"reports/development/solve_runs/{case}/run_sparam.json": {
            "case_id": case,
            "run_id": "run",
            "format": "antenna_agent.sparam_v1",
            "frequency_unit": "GHz",
            "frequencies": [10.0],
            "port_order": ["P1"],
            "reference_impedance_ohm": 50.0,
            "s_ri": [[[[0.2, 0.0]]]],
            "n_ports": 1,
            "source_mode": "live",
        },
        f"reports/development/cases/{case}/project_reopen.json": {
            "ok": True,
            "reopened": True,
            "case_id": case,
            "run_id": "run",
        },
    }.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
    (ws / f"reports/development/cases/{case}/W10_baseline_draft.md").write_text(
        "# Demo 报告\n\n含证据与求解字样但未绑定。\n",
        encoding="utf-8",
    )
    work = ws / "owned.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"nonsense" * 40)
    pack = build_delivery_pack(
        ws, case_id=case, run_id="run", work_copy_rel="owned.aedt"
    )
    assert pack["ok"] is False
    assert pack["pack"]["delivery_complete"] is False
    assert pack["pack"]["native_project"]["reopen_verified"] is False


def test_b8g3_tool_reopen_persisted_and_consumed(make_workspace):
    ws = make_workspace(name="b8g3_tool", seed_examples=False)
    case = "Demo"
    run = "r1"
    work = ws / "work" / "copy.aedt"
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    evidence = persist_reopen_evidence(
        ws,
        case_id=case,
        run_id=run,
        work_copy_rel="work/copy.aedt",
        tool_result={
            "status": "reopened",
            "reopened": True,
            "ok": True,
            "design_name": "D",
            "objects": [{"name": "arm"}],
            "ports": [{"name": "P1"}],
            "hfss_solved": False,
            "errors": [],
        },
        source_tool="execute_modeling_plan",
        backend="LiveBuildBackend",
        aedt_version="2026.1",
        evidence_kind="live_reopen",
    )
    assert evidence["ok"] is True
    raw = json.loads((ws / evidence["rel"]).read_text(encoding="utf-8"))
    digest = __import__("hashlib").sha256(work.read_bytes()).hexdigest()
    checked = validate_reopen_evidence(
        raw,
        case_id=case,
        run_id=run,
        work_copy_rel="work/copy.aedt",
        work_copy_sha256=digest,
        delivery_type="case_complete",
    )
    assert checked["ok"] is True

    # Full delivery with formal chain.
    (ws / f"reports/development/cases/{case}/parameter_evidence.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    (ws / f"reports/development/cases/{case}/parameter_evidence.json").write_text(
        json.dumps(
            {
                "case_id": case,
                "owner": "antenna_agent.parameter_evidence",
                "source_hash": "a" * 64,
                "rows": [{"symbol": "L"}],
            }
        ),
        encoding="utf-8",
    )
    (ws / f"reports/development/pipeline/{case}/{run}_summary.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    (ws / f"reports/development/pipeline/{case}/{run}_summary.json").write_text(
        json.dumps(
            {"case_id": case, "run_id": run, "ok": True, "status": "succeeded"}
        ),
        encoding="utf-8",
    )
    (ws / f"reports/development/solve_runs/{case}/{run}_sparam.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    from antenna_agent.solve.executor import canonical_export_body_hash

    export = {
        "case_id": case,
        "run_id": run,
        "owner": "antenna_agent.sparam_export",
        "format": "antenna_agent.sparam_v1",
        "frequency_unit": "GHz",
        "frequencies": [10.0],
        "port_order": ["P1"],
        "reference_impedance_ohm": 50.0,
        "s_ri": [[[[0.1, 0.0]]]],
        "n_ports": 1,
        "source_mode": "live",
        "external_job_id": "live-job:r1:1",
        "spec_hash": "e" * 64,
    }
    export["data_hash"] = canonical_export_body_hash(export)
    (ws / f"reports/development/solve_runs/{case}/{run}_sparam.json").write_text(
        json.dumps(export), encoding="utf-8"
    )
    (ws / f"reports/development/cases/{case}/W10_baseline_draft.md").write_text(
        f"# {case} 交付\n\nrun_id={run} 证据与求解数据已引用。\n",
        encoding="utf-8",
    )
    pack = build_delivery_pack(
        ws, case_id=case, run_id=run, work_copy_rel="work/copy.aedt"
    )
    assert pack["ok"] is True, pack
    assert pack["pack"]["native_project"]["reopen_verified"] is True


def test_b8_offline_partial_pipeline_no_handfill(make_workspace):
    """Production entry with scripted doubles → offline_partial, never case_complete."""
    from antenna_agent.pipeline.mainline import run_production_pipeline

    ws = make_workspace(name="b8_e2e", seed_examples=False)
    cfg = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    cfg.update(
        {
            "run_id": "b8_e2e",
            "mode": "scripted",
            "run_modeling_build": True,
            "modeling_dry_run": True,
            "solve_authorized": False,
            "allow_live_analyze": False,
        }
    )
    out = run_production_pipeline(ws, config=cfg)
    assert out["ok"] is True, out
    assert out.get("hfss_solved") is False
    case = cfg["case_id"]
    pack = build_delivery_pack(
        ws,
        case_id=case,
        run_id="b8_e2e",
        delivery_type="offline_partial",
        require_native_project=False,
        require_sparam=False,
    )
    assert pack["pack"]["delivery_complete"] is False
    assert pack["pack"].get("partial") is True
    # Hand-written boolean reopen must not verify under case_complete.
    fake = {
        "ok": True,
        "reopened": True,
        "case_id": case,
        "run_id": "b8_e2e",
    }
    assert (
        validate_reopen_evidence(
            fake,
            case_id=case,
            run_id="b8_e2e",
            work_copy_rel="work/x.aedt",
            work_copy_sha256="a" * 64,
            delivery_type="case_complete",
        )["ok"]
        is False
    )
