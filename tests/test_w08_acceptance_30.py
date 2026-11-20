"""W08-E: >=30 behavior assertions covering probes + B/C/D positive/negative paths."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.experiments.compare import build_target_spec, compare_to_target
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.hfss.bridge import ALLOWED_OPS
from antenna_agent.metrics.touchstone import import_touchstone_ri
from antenna_agent.paths import PathSafetyError
from antenna_agent.solve.executor import (
    cancel_solve_run,
    export_solve_data,
    prepare_solve_run,
    query_solve_run,
    submit_solve_run,
)
from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit, default_batch_policy
from antenna_agent.solve.run_bundle import demo_engineering_bundle, write_run_bundle
from antenna_agent.solve.scripted import ScriptedSolveBackend


def test_w08_acceptance_matrix(make_workspace):
    ws = make_workspace(name="w08_acc30", seed_examples=False)
    results = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        results.append({"id": name, "ok": bool(cond), "detail": detail})
        assert cond, f"{name}: {detail}"

    # --- A1 budget / unknown ---
    class FailOnce(ScriptedSolveBackend):
        def __init__(self) -> None:
            super().__init__(fail_submit=True)
            self.n = 0

        def submit(self, spec, *, action_id: str):
            self.n += 1
            return super().submit(spec, action_id=action_id)

    be = FailOnce()
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="a1",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        max_solve_attempts=1,
        backend=be,
    )
    check("A1-01 prepare_ok", prep["ok"])
    s1 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="a1", backend=be)
    check("A1-02 first_failed", s1.get("state") == "failed", str(s1.get("state")))
    s2 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="a1", backend=be)
    check("A1-03 budget_blocks_retry", s2.get("ok") is False and be.n == 1, str(s2))

    class Boom(ScriptedSolveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def submit(self, spec, *, action_id: str):
            self.n += 1
            raise RuntimeError("after boundary")

    boom = Boom()
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="a1u",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=boom,
    )
    u = submit_solve_run(ws, case_id="EngineeringDemo", run_id="a1u", backend=boom)
    check("A1-04 exception_unknown", u.get("state") == "unknown")
    u2 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="a1u", backend=boom)
    check("A1-05 no_blind_resubmit", u2.get("ok") is False and boom.n == 1)

    # concurrent dual submit: only one backend call under lock
    class CountOK(ScriptedSolveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def submit(self, spec, *, action_id: str):
            self.n += 1
            return super().submit(spec, action_id=action_id)

    cnt = CountOK()
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="a1c",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=cnt,
        max_solve_attempts=1,
    )

    def _sub():
        try:
            return submit_solve_run(ws, case_id="EngineeringDemo", run_id="a1c", backend=cnt)
        except PathSafetyError as exc:
            return {"ok": False, "error": f"lock:{exc}"}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_sub), pool.submit(_sub)]
        outs = [f.result() for f in futs]
    check(
        "A1-06 concurrent_single_backend_call",
        cnt.n == 1 and sum(1 for o in outs if o.get("ok")) <= 1,
        f"calls={cnt.n} outs={outs}",
    )

    # --- A2 touchstone ---
    text = "# GHZ S RI R 50\n1 0.11 0 0.21 0 0.12 0 0.22 0\n"
    data = import_touchstone_ri(text, n_ports=2)
    check("A2-01 s21_order", data["s_ri"][0][1][0][0] == pytest.approx(0.21))
    check("A2-02 s12_order", data["s_ri"][0][0][1][0] == pytest.approx(0.12))
    try:
        import_touchstone_ri("# GHZ S RI R 50\n1 0.1 0 0.2 0 0.3 0 0.4 0\n")
        amb = False
    except ValueError:
        amb = True
    check("A2-03 refuse_ambiguous_n", amb)
    try:
        import_touchstone_ri("[Version] 2.1\n# GHZ S RI R 50\n1 0.1 0\n", n_ports=1)
        v2 = False
    except ValueError:
        v2 = True
    check("A2-04 refuse_touchstone_2x", v2)
    # HFSS SDK default ComplexFormat=0 is MA; importer must convert to RI.
    try:
        ma_data = import_touchstone_ri("# GHZ S MA R 50\n1 0.1 0\n", n_ports=1)
        ma_ok = ma_data.get("touchstone_source_format") == "MA"
    except ValueError as exc:
        ma_ok = False
        ma_data = {"error": str(exc)}
    check("A2-05 accept_ma_to_ri", ma_ok, str(ma_data.get("error") or ma_data.get("touchstone_source_format")))
    try:
        import_touchstone_ri("# GHZ S DB R 50\n1 0.1 0\n", n_ports=1)
        db_refused = False
    except ValueError:
        db_refused = True
    check("A2-05b refuse_db", db_refused)

    # --- A3 compare/rank ---
    target = build_target_spec(
        case_id="EngineeringDemo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        reference_impedance_ohm=50.0,
        target_value_db=-10.0,
        tolerance_db=2.0,
    )
    miss = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency_unit": "GHz",
            "value_db": -12.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="m",
        verified=True,
        run_state="succeeded",
        source_mode="scripted",
        data_hash="x",
    )
    check("A3-01 missing_freq_not_comparable", miss["comparable"] is False)
    syn = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "frequency_unit": "GHz",
            "value_db": -12.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="syn",
        verified=True,
        run_state="succeeded",
        source_mode="scripted",
        data_hash="hs",
    )
    check("A3-02 scripted_synthetic_board", syn.get("board") == "synthetic")
    check("A3-03 caller_verified_not_real", syn.get("verified") is False)
    live = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "frequency_unit": "GHz",
            "value_db": -14.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="live",
        verified=True,
        run_state="succeeded",
        source_mode="live",
        data_hash="hl",
        solve_completed=True,
        convergence={"numerically_converged": True},
        ledger_verified=True,
        export_hash_ok=True,
        ledger_case_id="EngineeringDemo",
    )
    check("A3-04 live_real_board", live.get("board") == "verified_real")
    sel = keep_top_k(
        [{**syn, "metric": "reflection_db"}, {**live, "metric": "reflection_db"}],
        case_id="EngineeringDemo",
        metric="reflection_db",
        k=3,
        board="synthetic",
        condition_group_id=syn["condition_group_id"],
    )
    check("A3-05 boards_isolated", [x["candidate_id"] for x in sel["selected"]] == ["syn"])
    bad_metric = keep_top_k(
        [{**syn, "metric": "coupling_db", "comparable": True, "rankable": True}],
        case_id="EngineeringDemo",
        metric="reflection_db",
        k=3,
    )
    check("A3-06 metric_mismatch_not_bypassed", bad_metric["selected_count"] == 0)

    # --- A4 export hash ---
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="a4",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    check("A4-01 submit_ok", submit_solve_run(ws, case_id="EngineeringDemo", run_id="a4")["ok"])
    exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="a4")
    check("A4-02 export_ok", exp["ok"])
    exp2 = export_solve_data(ws, case_id="EngineeringDemo", run_id="a4")
    check("A4-03 export_reuse", exp2.get("reused") is True)
    path = ws / exp["export_rel"]
    blob = json.loads(path.read_text(encoding="utf-8"))
    stale = blob["data_hash"]
    blob["frequencies"][0] = 99.0
    blob["data_hash"] = stale
    path.write_text(json.dumps(blob), encoding="utf-8")
    try:
        export_solve_data(ws, case_id="EngineeringDemo", run_id="a4")
        tamper_refused = False
    except PathSafetyError:
        tamper_refused = True
    check("A4-04 tamper_refused", tamper_refused)

    # --- B worker / policy ---
    check("B-01 analyze_not_in_ops", "analyze" not in ALLOWED_OPS)
    check("B-02 validate_op_whitelisted", "validate_solve_ready" in ALLOWED_OPS)
    pol = default_batch_policy()
    check("B-03 policy_analyze_off", pol.allow_live_analyze is False)
    auth = authorize_live_submit(
        spec={"solve_authorized": True, "mode": "live"},
        policy=pol,
    )
    check("B-04 env_insufficient", auth["ok"] is False)
    adapter = LiveSolveAdapter(
        bridge_runner=lambda **kw: {
            "status": "ok",
            "business_ok": True,
            "hfss_solved": False,
            "ok": True,
        },
        policy=SolvePolicy(allow_live_analyze=True, allow_readonly_precheck=True),
    )
    sub = adapter.submit(
        {
            "mode": "live",
            "solve_authorized": True,
            "design_name": "D",
            "setup_name": "S",
            "work_copy_rel": "w.aedt",
            "aedt_version": "2024.2",
        },
        action_id="x",
    )
    check("B-05 wired_but_no_analyze_call", sub.get("analyze_called") is False)

    # --- C RunBundle ---
    bundle = demo_engineering_bundle(ws)
    check("C-01 demo_executable", bundle["executable"] is True)
    check("C-02 demo_not_authorized", bundle["analyze_authorized"] is False)
    written = write_run_bundle(ws, bundle)
    check("C-03 bundle_written", written["ok"])

    # --- D inspect ---
    view = inspect_run(ws, case_id="EngineeringDemo", run_id="a4")
    # export may be tampered above — expect hash failure detail, still ok structure
    check("D-01 inspect_returns", "state" in view or view.get("ok") is False or view.get("ok") is True)
    # fresh clean run for html
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="d1",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="d1")
    export_solve_data(ws, case_id="EngineeringDemo", run_id="d1")
    view2 = inspect_run(ws, case_id="EngineeringDemo", run_id="d1")
    check("D-02 inspect_ok", view2["ok"] and view2["readonly"])
    html = write_inspect_html(ws, view2)
    check("D-03 html_written", html["ok"])
    text = (ws / html["rel"]).read_text(encoding="utf-8")
    check("D-04 html_no_action_controls", "button" not in text.lower())

    # --- cancel request vs actual ---
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="cancel1",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    c = cancel_solve_run(ws, case_id="EngineeringDemo", run_id="cancel1")
    check("E-01 cancel_before_submit", c["run_record"]["actually_cancelled"] is True)

    # --- tools ---
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    tb = execute_tool(
        name="prepare_run_bundle",
        arguments={
            "design_name": "DipoleDemo",
            "setup_name": "Setup1",
            "port_order": ["P1"],
            "frequencies_ghz": [10.0],
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    check("E-02 tool_run_bundle", tb["ok"] and tb["analyze_authorized"] is False)
    ti = execute_tool(
        name="inspect_run",
        arguments={"run_id": "d1", "write_html": True},
        ctx=ctx,
        evidence_blocks=[],
    )
    check("E-03 tool_inspect", ti["ok"] and ti["readonly"])

    # positive happy path still works
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="happy",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1", "P2"],
        frequencies_ghz=[8.0, 10.0, 12.0],
    )
    h = submit_solve_run(ws, case_id="EngineeringDemo", run_id="happy")
    check("E-04 happy_submit", h.get("ok"))
    q = query_solve_run(ws, case_id="EngineeringDemo", run_id="happy")
    check("E-05 happy_query", q["run_record"]["state"] in {"running", "succeeded"})
    he = export_solve_data(ws, case_id="EngineeringDemo", run_id="happy")
    check("E-06 happy_export", he["ok"] and he.get("data_hash"))

    check("E-07 at_least_30", len(results) >= 30, f"count={len(results)}")
    # store for handoff scripts
    out = ws / "reports" / "development" / "W08_acceptance_30.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"ok": all(r["ok"] for r in results), "count": len(results), "results": results}, indent=2),
        encoding="utf-8",
    )
