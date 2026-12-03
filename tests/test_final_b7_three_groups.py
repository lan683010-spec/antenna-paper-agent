"""b7: geometry factory consume, budget→SDK+ledger, delivery semantic verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
from antenna_agent.modeling.patch import build_microstrip_probe_patch_plan
from antenna_agent.pipeline.mainline import _stage_modeling
from antenna_agent.pipeline.proposal import apply_dimension_parameters_to_modeling_plan
from antenna_agent.solve.policy import SolvePolicy


REPO = Path(__file__).resolve().parents[1]


def test_b7g1_proposal_factory_recomputes_contacts():
    plan = build_center_fed_dipole_plan(load_dipole_config())
    out = apply_dimension_parameters_to_modeling_plan(
        plan, {"length_mm": 5, "gap": 2, "width": 3, "mystery_dim": 9}
    )
    assert out["proposal_parameter_status"]["length_mm"] == "applied"
    assert out["proposal_parameter_status"]["gap"] == "applied"
    assert out["proposal_parameter_status"]["width"] == "applied"
    assert out["proposal_parameter_status"]["mystery_dim"] == "unsupported"
    assert out["proposal_dimensions_applied"] is True
    assert not out.get("proposal_contact_errors")

    ents = {e["id"]: e for e in out["entities"]}
    gap = float(ents["feed_gap"]["size"]["x"])
    assert gap == pytest.approx(2.0)
    neg_right = ents["arm_neg"]["origin"]["x"] + ents["arm_neg"]["size"]["x"]
    pos_left = ents["arm_pos"]["origin"]["x"]
    assert neg_right == pytest.approx(-1.0)
    assert pos_left == pytest.approx(1.0)
    assert ents["arm_neg"]["size"]["x"] == pytest.approx(5.0)
    assert ents["arm_pos"]["size"]["y"] == pytest.approx(3.0)
    # Air box must enclose 2*arm + gap.
    air = ents["air_box"]
    assert air["size"]["x"] >= 2 * 5.0 + 2.0


def test_b7g2_live_backend_passes_cores_and_deadline(tmp_path, monkeypatch):
    calls: list[dict] = []

    class Setup:
        name = "Setup1"

        def analyze(self, **kwargs):
            calls.append(dict(kwargs))
            time.sleep(0.02)
            return True

    hfss = SimpleNamespace(setups=[Setup()], odesign=object())
    be = LivePyaedtBackend(
        aedt_version="2024.2",
        expected_executable="C:/fake/ansysedt.exe",
        injected_hfss=hfss,
        injected_desktop=object(),
        injected_pid=4242,
    )
    # Past deadline → refuse before SDK.
    past = be.analyze_setup(
        setup_name="Setup1",
        action_id="a1",
        max_cores=4,
        deadline_unix=time.time() - 1,
    )
    assert past["ok"] is False
    assert past["state"] == "unknown"
    assert calls == []

    # Cores reach SDK kwargs; short wall marks unknown after slow analyze.
    out = be.analyze_setup(
        setup_name="Setup1",
        action_id="a2",
        max_cores=4,
        max_wall_time_minutes=0.0001,
        deadline_unix=time.time() + 60,
    )
    assert calls and ("cores" in calls[0] or "num_cores" in calls[0])
    assert calls[0].get("cores") == 4 or calls[0].get("num_cores") == 4
    assert out["analyze_called"] is True
    assert out["state"] == "unknown"
    assert out["ok"] is False


def test_b7g2_worker_action_ledger_idempotent(tmp_path, monkeypatch):
    from antenna_agent.hfss import _bridge_worker as worker
    from antenna_agent.hfss import job_store

    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_BACKEND", "sdk_stub")

    analyze_count = {"n": 0}

    class Setup:
        name = "S1"

        def analyze(self, **kwargs):
            analyze_count["n"] += 1
            return True

    class FakeBackend:
        design_name = "D"

        def __init__(self, *a, **k):
            self._hfss = SimpleNamespace(setups=[Setup()])
            self._owned = True

        def open_project(self, **kwargs):
            return {"ok": True}

        def analyze_setup(self, **kwargs):
            result = self._hfss.setups[0].analyze(
                **{k: v for k, v in kwargs.items() if k in {"cores", "num_cores"}}
            )
            return {
                "ok": True,
                "analyze_called": True,
                "state": "running",
                "hfss_solved": False,
                "external_job_id": "job-ledger-1",
                "errors": [],
                "analyze_kwargs": {
                    "cores": kwargs.get("max_cores"),
                },
            }

        def close_owned(self):
            return {"status": "succeeded"}

    monkeypatch.setattr(worker, "_make_backend", lambda payload: FakeBackend())
    monkeypatch.setattr(worker, "_pyaedt_available", lambda: True)
    monkeypatch.setattr(worker, "_backend_mode", lambda: "live")

    payload = {
        "action_id": "act-ledger-unique",
        "setup_name": "S1",
        "design_name": "D",
        "policy_allow_live_analyze": True,
        "solve_authorized": True,
        "max_solve_attempts": 2,
        "max_cores": 4,
        "max_wall_time_minutes": 5,
        "work_copy": str(tmp_path / "w.aedt"),
    }
    (tmp_path / "w.aedt").write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    from antenna_agent.hfss.copy_guard import record_owned_work_copy
    from antenna_agent.hfss.request_identity import solve_content_hash
    from antenna_agent.security.approval import issue_approval

    work = tmp_path / "w.aedt"
    record_owned_work_copy(tmp_path, work)
    digest = solve_content_hash(work, "D", "S1")
    payload.update(workspace=str(tmp_path), target_rel=work.name, content_hash=digest)
    for _ in range(2):
        assert issue_approval("submit_live_solve", workspace=tmp_path, target=work.name,
                              content_hash=digest, reason="offline worker ledger test")["ok"]
    first, code1 = worker._handle_submit_analyze(payload)
    second, code2 = worker._handle_submit_analyze(payload)
    assert code1 == 0 and first.get("analyze_called") is True
    assert analyze_count["n"] == 1
    assert second.get("idempotent_replay") is True
    assert analyze_count["n"] == 1
    assert first.get("analyze_kwargs", {}).get("cores") == 4 or first.get(
        "analyze_kwargs"
    )
    pol = SolvePolicy(max_cores=4, max_wall_time_minutes=1.0, deadline_unix=time.time() + 10)
    assert pol.to_dict()["max_cores"] == 4


def test_b7g3_delivery_refuses_junk_scripted_header_only(make_workspace):
    ws = make_workspace(name="b7g3_junk", seed_examples=False)
    case = "Demo"
    for rel, data in {
        f"reports/development/cases/{case}/parameter_evidence.json": {"junk": 1},
        f"reports/development/pipeline/{case}/run_summary.json": {"junk": 1},
        f"reports/development/solve_runs/{case}/run_sparam.json": {
            "format": "antenna_agent.sparam_v1",
            "frequency_unit": "GHz",
            "frequencies": [10.0],
            "port_order": ["P1"],
            "reference_impedance_ohm": 50.0,
            "s_ri": [[[[0.2, 0.0]]]],
            "n_ports": 1,
            "source_mode": "scripted",
        },
    }.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
    (ws / f"reports/development/cases/{case}/W10_baseline_draft.md").write_text(
        "# 无关中文报告\n\n没有案例绑定。\n",
        encoding="utf-8",
    )
    work = ws / "fake.aedt"
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"nonsense" * 40)
    pack = build_delivery_pack(
        ws, case_id=case, run_id="run", work_copy_rel="fake.aedt"
    )
    assert pack["ok"] is False
    assert pack["pack"]["delivery_complete"] is False
    assert pack["pack"]["native_project"]["usable"] is False
    assert pack["pack"]["native_project"].get("looks_like_project") is True
    assert pack["pack"]["native_project"].get("reopen_verified") is False

    # offline_partial never claims case_complete.
    partial = build_delivery_pack(
        ws,
        case_id=case,
        run_id="run",
        delivery_type="offline_partial",
        require_native_project=False,
        require_sparam=False,
        critical_rels=[f"reports/development/cases/{case}/parameter_evidence.json"],
    )
    assert partial["pack"]["delivery_complete"] is False
    assert partial["pack"].get("partial") is True


def test_b7_c02_partial_patch_path_and_silent_refuse(make_workspace):
    ws = make_workspace(name="b7_c02", seed_examples=False)
    src = REPO / "cases/C02/structure_support.json"
    dest = ws / "cases/C02/structure_support.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    blocked = _stage_modeling(
        ws,
        case_id="C02",
        cfg={"run_modeling_build": True, "mode": "scripted"},
    )
    assert blocked.get("ok") is False
    assert "structure_support" in (blocked.get("error") or "")

    # Missing substrate height must refuse inventing zeros.
    with pytest.raises(ValueError, match="missing"):
        build_microstrip_probe_patch_plan(
            {
                "case_id": "C02",
                "acknowledge_partial_patch": True,
                "geometry": {"patch_side_mm": 11.6, "substrate_side_mm": 11.6},
            }
        )

    ok = _stage_modeling(
        ws,
        case_id="C02",
        cfg={
            "run_modeling_build": True,
            "mode": "scripted",
            "build_partial_patch": True,
            "acknowledge_partial_patch": True,
            "family_id": "microstrip_probe_fed_patch",
            "modeling_dry_run": True,
            "patch_geometry": {
                "patch_side_mm": 11.6,
                "substrate_height_mm": 1.6,
                "substrate_side_mm": 11.6,
                "note": "height still figure-unconfirmed; operator-supplied for partial only",
            },
            "assumptions": ["operator-supplied substrate height for partial dry-run"],
        },
    )
    assert ok.get("ok") is True, ok
    assert ok.get("partial_structure") is True
    assert ok.get("reproduction_complete") is False
    assert "srr" in (ok.get("omitted_structures") or [])
    # Still not a full reproduction claim in structure_support.
    support = json.loads(dest.read_text(encoding="utf-8"))
    assert support["offline_ready"]["migration_success"] is False
    assert support["builder_support"]["srr_and_switches"].startswith("unsupported")
