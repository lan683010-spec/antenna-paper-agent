"""W08-B/C/D: controlled worker wiring, RunBundle, inspect view."""

from __future__ import annotations

from antenna_agent.solve.inspect_view import (
    inspect_case,
    inspect_run,
    write_inspect_html,
)
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit
from antenna_agent.solve.run_bundle import (
    c01_preparation_checklist,
    demo_engineering_bundle,
    write_run_bundle,
)
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    submit_solve_run,
)


def test_live_adapter_injectable_bridge_never_analyzes(make_workspace):
    calls = []
    ws = make_workspace(name="w08_bridge_inj", seed_examples=False)
    (ws / "work.aedt").write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)

    def runner(*, operation, payload):
        calls.append(operation)
        return {
            "status": "ok",
            "business_ok": True,
            "hfss_solved": False,
            "error": None,
            "ok": True,
            "result": {
                "ok": True,
                "model_verified": True,
                "setup_verified": True,
                "hfss_solved": False,
                "analyze_called": False,
            },
        }

    adapter = LiveSolveAdapter(
        bridge_runner=runner,
        workspace=ws,
        policy=SolvePolicy(allow_live_analyze=False, allow_readonly_precheck=True),
    )
    spec = {
        "mode": "live",
        "solve_authorized": True,
        "design_name": "D",
        "setup_name": "S",
        "work_copy_rel": "work.aedt",
        "aedt_version": "2024.2",
    }
    ready = adapter.validate_solve_ready(spec, run_bridge_precheck=True)
    assert ready["analyze_called"] is False
    assert "validate_solve_ready" in calls or "read_readonly" in calls
    sub = adapter.submit(spec, action_id="a1")
    assert sub.get("analyze_called") is False
    assert sub.get("ok") is False
    auth = authorize_live_submit(spec=spec, policy=adapter.policy)
    assert auth["ok"] is False  # policy blocks even if spec authorized


def test_run_bundle_demo_and_c01_blocked(make_workspace):
    ws = make_workspace(name="w08_bundle", seed_examples=False)
    demo = demo_engineering_bundle(ws)
    assert demo["executable"] is True
    assert demo["analyze_authorized"] is False
    written = write_run_bundle(ws, demo)
    assert written["ok"]
    c01 = c01_preparation_checklist(ws)
    assert c01["executable"] is False
    assert any("C01" in g["item"] or "port" in g["item"] for g in c01["gaps"])
    assert c01["analyze_authorized"] is False


def test_inspect_run_html_readonly(make_workspace):
    ws = make_workspace(name="w08_inspect", seed_examples=False)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="ins1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
    )
    assert prep["ok"]
    assert submit_solve_run(ws, case_id="EngineeringDemo", run_id="ins1")["ok"]
    assert export_solve_data(ws, case_id="EngineeringDemo", run_id="ins1")["ok"]
    view = inspect_run(ws, case_id="EngineeringDemo", run_id="ins1")
    assert view["ok"]
    assert view["readonly"] is True
    assert view["export"]["hash_ok"] is True
    html_out = write_inspect_html(ws, view)
    assert html_out["ok"]
    text = (ws / html_out["rel"]).read_text(encoding="utf-8")
    assert "Readonly" in text
    assert "solve" in text.lower()
    assert "button" not in text.lower()
    case = inspect_case(ws, case_id="EngineeringDemo")
    assert any(r["run_id"] == "ins1" for r in case["runs"])
