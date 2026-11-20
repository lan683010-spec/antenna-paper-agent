"""W09-B/C/D: preflight, experiment plan, charted inspect."""

from __future__ import annotations

from antenna_agent.experiments.plan import (
    c01_doubt_experiment_plan,
    demo_experiment_plan,
    write_experiment_plan,
)
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    submit_solve_run,
)
from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
from antenna_agent.solve.preflight import validate_run_bundle
from antenna_agent.solve.run_bundle import demo_engineering_bundle, write_run_bundle


def test_preflight_and_experiment_plans(make_workspace):
    ws = make_workspace(name="w09_bcd", seed_examples=False)
    bundle = demo_engineering_bundle(ws)
    written = write_run_bundle(ws, bundle)
    pre = validate_run_bundle(ws, bundle)
    assert pre["schema_valid"] is True
    assert pre["analyze_authorized"] is False
    assert pre["ready"] is True
    assert pre["capability"]["live_analyze"] in {
        "gated_by_policy",
        "authorized",
        "disabled_this_batch",  # legacy wording accepted during transition
    }
    assert pre["analyze_authorized"] is False

    demo_plan = demo_experiment_plan(ws, bundle_hash=bundle["bundle_hash"])
    assert demo_plan["authorize_solve"] is False
    assert any(v["status"] == "proposed" for v in demo_plan["variants"])
    assert write_experiment_plan(ws, demo_plan)["ok"]

    c01 = c01_doubt_experiment_plan(ws)
    assert c01["case_id"] == "C01"
    assert any("conflict" in g.get("next_check", "") for g in c01["gaps"]) or any(
        v.get("preserves_conflict") for v in c01["variants"]
    )
    # mapping not confirmed → blocked/gaps, never auto-picked single value
    assert c01["authorize_solve"] is False


def test_inspect_html_has_tables_and_chart(make_workspace):
    ws = make_workspace(name="w09_chart", seed_examples=False)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="chart1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[8.0, 10.0, 12.0],
    )
    assert prep["ok"]
    assert submit_solve_run(ws, case_id="EngineeringDemo", run_id="chart1")["ok"]
    assert export_solve_data(ws, case_id="EngineeringDemo", run_id="chart1")["ok"]
    view = inspect_run(
        ws, case_id="EngineeringDemo", run_id="chart1", write_chart=True
    )
    assert view["ok"]
    assert view["metrics_table"]
    assert view["chart"]["ok"]
    assert (ws / view["chart"]["svg_rel"]).is_file()
    html_out = write_inspect_html(ws, view)
    text = (ws / html_out["rel"]).read_text(encoding="utf-8")
    assert "Events" in text and "Metrics" in text
    assert "button" not in text.lower()
    assert "<table>" in text
    assert "Raw JSON" in text
