"""W08-A: four W07 contract probes must stay fixed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.experiments.compare import build_target_spec, compare_to_target
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.metrics.touchstone import export_touchstone_ri, import_touchstone_ri
from antenna_agent.paths import PathSafetyError
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    submit_solve_run,
)
from antenna_agent.solve.scripted import ScriptedSolveBackend


class CountingFailBackend(ScriptedSolveBackend):
    def __init__(self) -> None:
        super().__init__(fail_submit=True)
        self.calls = 0

    def submit(self, spec, *, action_id: str):
        self.calls += 1
        return super().submit(spec, action_id=action_id)


class TimeoutAfterBoundaryBackend(ScriptedSolveBackend):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def submit(self, spec, *, action_id: str):
        self.calls += 1
        raise TimeoutError("simulated submit timeout after boundary")


def test_w08_a1_budget_counts_failed_and_timeout_becomes_unknown(make_workspace):
    ws = make_workspace(name="w08_a1", seed_examples=False)
    be = CountingFailBackend()
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="budget1",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
        max_solve_attempts=1,
        backend=be,
    )
    assert prep["ok"]
    first = submit_solve_run(ws, case_id="EngineeringDemo", run_id="budget1", backend=be)
    assert first.get("state") == "failed"
    assert be.calls == 1
    second = submit_solve_run(ws, case_id="EngineeringDemo", run_id="budget1", backend=be)
    assert second.get("ok") is False
    assert "max_solve_attempts" in (second.get("error") or "")
    assert be.calls == 1  # no second backend call

    be2 = TimeoutAfterBoundaryBackend()
    prep2 = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="timeout1",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be2,
        max_solve_attempts=1,
    )
    assert prep2["ok"]
    out = submit_solve_run(ws, case_id="EngineeringDemo", run_id="timeout1", backend=be2)
    assert out.get("state") == "unknown"
    assert be2.calls == 1
    again = submit_solve_run(ws, case_id="EngineeringDemo", run_id="timeout1", backend=be2)
    assert again.get("ok") is False
    assert "unknown" in (again.get("error") or "")
    assert be2.calls == 1


def test_w08_a2_touchstone_2port_order_and_refuse_ambiguous_n():
    # External fixture (not self round-trip): IBIS 1.x order S11 S21 S12 S22
    # f=1; S11=0.11+0j; S21=0.21+0j; S12=0.12+0j; S22=0.22+0j
    text = "# GHZ S RI R 50\n1 0.11 0 0.21 0 0.12 0 0.22 0\n"
    data = import_touchstone_ri(text, port_order=["P1", "P2"])
    assert data["s_ri"][0][0][0] == [0.11, 0.0]  # S11
    assert data["s_ri"][0][1][0] == [0.21, 0.0]  # S21
    assert data["s_ri"][0][0][1] == [0.12, 0.0]  # S12
    assert data["s_ri"][0][1][1] == [0.22, 0.0]  # S22
    exported = export_touchstone_ri(data)
    back = import_touchstone_ri(exported, port_order=["P1", "P2"])
    assert back["s_ri"][0][1][0][0] == pytest.approx(0.21)

    # Ambiguous length must refuse smallest-N guess (9 tokens fits N=1 and N=2? 
    # N=1 block=3; N=2 block=9 → 9 tokens fits both 1 and 2)
    ambiguous = "# GHZ S RI R 50\n1 0.1 0 0.2 0 0.3 0 0.4 0\n"
    with pytest.raises(ValueError, match="ambiguous|port_order|n_ports"):
        import_touchstone_ri(ambiguous)

    with pytest.raises(ValueError, match="2\\.x|version"):
        import_touchstone_ri("[Version] 2.0\n# GHZ S RI R 50\n1 0.1 0\n", n_ports=1)


def test_w08_a3_missing_conditions_and_board_isolation():
    target = build_target_spec(
        case_id="Demo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        reference_impedance_ohm=50.0,
        target_value_db=-10.0,
        tolerance_db=1.0,
    )
    missing = {
        "ok": True,
        "metric": "reflection_db",
        # frequency intentionally absent
        "frequency_unit": "GHz",
        "port": "P1",
        "value_db": -15.0,
        "reference_impedance_ohm": 50.0,
    }
    cmp_ = compare_to_target(
        target=target,
        candidate_metric=missing,
        candidate_id="miss",
        verified=True,
        run_state="succeeded",
        source_mode="scripted",
        data_hash="abc",
    )
    assert cmp_["comparable"] is False
    assert cmp_["rankable"] is False

    scripted = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "frequency_unit": "GHz",
            "value_db": -20.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="scripted_8",
        verified=True,
        run_state="succeeded",
        source_mode="scripted",
        data_hash="h_scripted",
    )
    liveish = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 12.0,  # different frequency → not same group
            "frequency_unit": "GHz",
            "value_db": -30.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="live_12",
        verified=True,
        run_state="succeeded",
        source_mode="live",
        data_hash="h_live",
        solve_completed=True,
        convergence={"numerically_converged": True},
    )
    assert scripted["comparable"] is True
    assert liveish["comparable"] is False  # frequency mismatch vs target 10
    # Even if we force comparable rows of different boards/freqs into ranking:
    rows = [
        {**scripted, "metric": "reflection_db"},
        {
            "case_id": "Demo",
            "metric": "reflection_db",
            "candidate_id": "live_12",
            "candidate_value_db": -30.0,
            "comparable": True,
            "rankable": True,
            "verified": True,
            "run_state": "succeeded",
            "source_mode": "live",
            "board": "verified_real",
            "condition_group_id": "other_group",
            "data_hash": "h_live",
        },
    ]
    sel = keep_top_k(
        rows,
        case_id="Demo",
        metric="reflection_db",
        k=3,
        condition_group_id=scripted["condition_group_id"],
        board="synthetic",
    )
    ids = [s["candidate_id"] for s in sel["selected"]]
    assert ids == ["scripted_8"]
    assert "live_12" not in ids


def test_w08_a4_tampered_export_hash_refused(make_workspace):
    ws = make_workspace(name="w08_a4", seed_examples=False)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="tamper1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1", "P2"],
        frequencies_ghz=[8.0, 10.0],
        mode="scripted",
    )
    assert prep["ok"]
    sub = submit_solve_run(ws, case_id="EngineeringDemo", run_id="tamper1")
    assert sub.get("ok")
    exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="tamper1")
    assert exp["ok"]
    path = ws / exp["export_rel"]
    data = json.loads(path.read_text(encoding="utf-8"))
    stale_hash = data["data_hash"]
    data["s_ri"][0][0][0][0] = 0.999  # tamper body
    data["data_hash"] = stale_hash  # keep old claim
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(PathSafetyError, match="tampered|different content"):
        export_solve_data(ws, case_id="EngineeringDemo", run_id="tamper1")
