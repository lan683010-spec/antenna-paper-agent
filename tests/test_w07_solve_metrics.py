"""W07-B/C: SolveSpec executor + S-parameter metrics (offline Scripted)."""

from __future__ import annotations

import math

import pytest

from antenna_agent.metrics.indicators import (
    active_reflection_db,
    bandwidth_intervals_db,
    coupling_db,
    reflection_db,
)
from antenna_agent.metrics.sparam import validate_sparam_dataset
from antenna_agent.metrics.touchstone import export_touchstone_ri, import_touchstone_ri
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    query_solve_run,
    submit_solve_run,
)
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.scripted import ScriptedSolveBackend


def test_prepare_refuses_missing_design_setup(make_workspace):
    ws = make_workspace(name="w07_solve_gap", seed_examples=False)
    out = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="r_gap",
        design_name=None,
        setup_name=None,
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
    )
    assert out.get("ok") is False
    assert any("design_name" in e or "setup_name" in e for e in (out.get("errors") or []))


def test_scripted_prepare_submit_export_idempotent(make_workspace):
    ws = make_workspace(name="w07_solve_ok", seed_examples=False)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="r1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1", "P2"],
        frequencies_ghz=[8.0, 10.0, 12.0],
        mode="scripted",
    )
    assert prep["ok"] is True
    sub = submit_solve_run(ws, case_id="EngineeringDemo", run_id="r1")
    assert sub["ok"] is True
    sub2 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="r1")
    assert sub2.get("idempotent_skip") is True
    q = query_solve_run(ws, case_id="EngineeringDemo", run_id="r1")
    assert q["run_record"]["state"] in {"running", "succeeded"}
    exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="r1")
    assert exp["ok"] is True
    data = exp.get("sparam") or __import__("json").loads(
        (ws / exp["export_rel"]).read_text(encoding="utf-8")
    )
    assert validate_sparam_dataset(data)["ok"] is True
    assert data["n_ports"] == 2
    exp2 = export_solve_data(ws, case_id="EngineeringDemo", run_id="r1")
    assert exp2.get("reused") is True


def test_unknown_blocks_resubmit(make_workspace):
    ws = make_workspace(name="w07_unknown", seed_examples=False)
    be = ScriptedSolveBackend(hang_as_unknown=True)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="r_u",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be,
    )
    assert prep["ok"]
    sub = submit_solve_run(ws, case_id="EngineeringDemo", run_id="r_u", backend=be)
    assert sub.get("state") == "unknown"
    again = submit_solve_run(ws, case_id="EngineeringDemo", run_id="r_u", backend=be)
    assert again.get("ok") is False
    assert "unknown" in (again.get("error") or "")


def test_live_adapter_refuses_without_auth_and_never_analyzes(make_workspace):
    adapter = LiveSolveAdapter()
    spec = {
        "mode": "live",
        "solve_authorized": False,
        "design_name": "D",
        "setup_name": "S",
        "work_copy_rel": "x.aedt",
        "aedt_version": "2024.2",
    }
    assert adapter.validate_ready(spec)["ok"] is False
    spec["solve_authorized"] = True
    out = adapter.submit(spec, action_id="a1")
    assert out.get("analyze_called") is False
    assert out.get("ok") is False


def test_metrics_hand_calculable_and_guards():
    # 1-port single frequency: S11 = 0.5 + 0j => -6.0206 dB
    data = {
        "frequencies": [10.0],
        "frequency_unit": "GHz",
        "port_order": ["P1", "P2"],
        "n_ports": 2,
        "reference_impedance_ohm": 50.0,
        "s_ri": [
            [
                [[0.5, 0.0], [0.1, 0.0]],
                [[0.2, 0.0], [0.0, 0.0]],
            ]
        ],
        "source_mode": "mock",
    }
    assert validate_sparam_dataset(data)["ok"]
    r = reflection_db(data, port="P1", frequency=10.0)
    assert r["ok"]
    assert abs(r["value_db"] - (20 * math.log10(0.5))) < 1e-9
    # zero reflection at P2
    r0 = reflection_db(data, port="P2", frequency=10.0)
    assert r0["value_db"] == float("-inf")
    c = coupling_db(data, port_i="P1", port_j="P2", frequency=10.0)
    assert abs(c["value_db"] - (20 * math.log10(0.1))) < 1e-9
    # active reflection div0
    bad = active_reflection_db(
        data, port="P1", excitations=[[0.0, 0.0], [1.0, 0.0]], frequency=10.0
    )
    assert bad["ok"] is False
    good = active_reflection_db(
        data, port="P1", excitations=[[1.0, 0.0], [0.0, 0.0]], frequency=10.0
    )
    assert good["ok"] is True
    # no extrapolation: missing frequency
    with pytest.raises(ValueError):
        reflection_db(data, port="P1", frequency=99.0)
    bw = bandwidth_intervals_db(
        {
            **data,
            "frequencies": [1.0, 2.0, 3.0, 4.0],
            "s_ri": [
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],  # ~ -14 dB
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],
                [[[0.5, 0], [0, 0]], [[0, 0], [0.5, 0]]],  # ~ -6 dB
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],
            ],
        },
        port="P1",
        threshold_db=-10.0,
    )
    assert bw["ok"]
    assert len(bw["intervals"]) >= 1


def test_touchstone_ri_roundtrip_and_ma_import():
    data = {
        "frequencies": [1.0, 2.0],
        "frequency_unit": "GHz",
        "port_order": ["A", "B"],
        "n_ports": 2,
        "reference_impedance_ohm": 50.0,
        "s_ri": [
            [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]],
            [[[0.11, 0.21], [0.31, 0.41]], [[0.51, 0.61], [0.71, 0.81]]],
        ],
        "source_mode": "mock",
    }
    text = export_touchstone_ri(data)
    back = import_touchstone_ri(text, port_order=["A", "B"])
    assert back["n_ports"] == 2
    assert back["frequencies"] == [1.0, 2.0]
    # HFSS SDK default ComplexFormat=0 exports MA; convert to RI.
    ma = import_touchstone_ri("# GHz S MA R 50\n1 0.5 90\n", n_ports=1)
    assert ma["n_ports"] == 1
    re_v, im_v = ma["s_ri"][0][0][0]
    assert abs(re_v - 0.0) < 1e-9
    assert abs(im_v - 0.5) < 1e-9
    assert ma["touchstone_source_format"] == "MA"
    with pytest.raises(ValueError):
        import_touchstone_ri("# GHz S DB R 50\n1 0.1 0\n")
