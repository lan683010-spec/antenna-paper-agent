"""W09-E: >=30 behavior assertions covering A–D and concurrent/fault paths."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from antenna_agent.experiments.compare import compare_to_target, eligibility_from_evidence, build_target_spec
from antenna_agent.experiments.plan import demo_experiment_plan, c01_doubt_experiment_plan
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.paths import PathSafetyError
from antenna_agent.solve.executor import (
    prepare_solve_run,
    submit_solve_run,
    export_solve_data,
    query_solve_run,
)
from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit
from antenna_agent.solve.preflight import validate_run_bundle
from antenna_agent.solve.records import load_run_record, save_run_record
from antenna_agent.solve.run_bundle import demo_engineering_bundle, write_run_bundle, verify_run_bundle_identity
from antenna_agent.solve.scripted import ScriptedSolveBackend
from antenna_agent.metrics.touchstone import import_touchstone_ri


def _submit_once(args):
    workspace, case_id, run_id = args
    from pathlib import Path
    from antenna_agent.solve.executor import submit_solve_run
    from antenna_agent.paths import PathSafetyError

    try:
        return submit_solve_run(Path(workspace), case_id=case_id, run_id=run_id)
    except PathSafetyError as exc:
        return {"ok": False, "error": f"lock:{exc}"}


def test_w09_acceptance_matrix(make_workspace):
    ws = make_workspace(name="w09_acc30", seed_examples=False)
    results = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        results.append({"id": name, "ok": bool(cond), "detail": detail})
        assert cond, f"{name}: {detail}"

    # A1
    ad = LiveSolveAdapter(
        workspace=ws,
        policy=SolvePolicy(allow_readonly_precheck=True, allow_live_analyze=False),
        bridge_runner=lambda **kw: {
            "status": "ok",
            "hfss_solved": False,
            "result": {
                "ok": True,
                "model_verified": True,
                "setup_verified": True,
                "analyze_called": False,
            },
        },
    )
    (ws / "w.aedt").write_bytes(b"$begin 'AnsoftProject'\n" + b"y" * 80)
    r = ad.validate_solve_ready(
        {
            "mode": "live",
            "solve_authorized": False,
            "design_name": "DipoleDemo",
            "setup_name": "Setup1",
            "work_copy_rel": "w.aedt",
            "aedt_version": "2024.2",
        }
    )
    check("A1-01 readonly_without_auth", "solve_authorized" not in " ".join(r.get("errors") or []))
    check("A1-02 analyze_not_called", r.get("analyze_called") is False)
    check("A1-03 layer_readonly", r.get("layer") == "readonly_precheck")
    check("A1-04 submit_gate_still_strict", ad.validate_ready({"mode": "live", "solve_authorized": False, "design_name": "D", "setup_name": "S", "work_copy_rel": "w.aedt", "aedt_version": "2024.2"})["ok"] is False)

    # A2
    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="a2", design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0])
    rec = load_run_record(ws, case_id="EngineeringDemo", run_id="a2")
    rec = dict(rec)
    spec = dict(rec["spec"])
    spec["setup_name"] = "CHANGED"
    rec["spec"] = spec
    save_run_record(ws, rec)
    s = submit_solve_run(ws, case_id="EngineeringDemo", run_id="a2")
    check("A2-01 tampered_spec_blocked", s.get("ok") is False and "spec_hash" in (s.get("error") or ""))

    # A3
    elig = eligibility_from_evidence(run_state="succeeded", source_mode="live", data_hash="h", caller_verified=True, ledger_verified=False)
    check("A3-01 no_fake_real_board", elig["board"] != "verified_real")
    target = build_target_spec(case_id="EngineeringDemo", metric="reflection_db", frequency=10.0, port="P1", reference_impedance_ohm=50.0, target_value_db=-10.0, tolerance_db=1.0)
    base_m = {"ok": True, "metric": "reflection_db", "port": "P1", "frequency_unit": "GHz", "reference_impedance_ohm": 50.0, "value_db": -12.0}
    c8 = compare_to_target(target={**target, "frequency": 8.0}, candidate_metric={**base_m, "frequency": 8.0}, candidate_id="c8", source_mode="scripted", run_state="succeeded", data_hash="h8")
    c12 = compare_to_target(target={**target, "frequency": 12.0}, candidate_metric={**base_m, "frequency": 12.0, "value_db": -14.0}, candidate_id="c12", source_mode="scripted", run_state="succeeded", data_hash="h12")
    sel = keep_top_k([{**c8, "metric": "reflection_db"}, {**c12, "metric": "reflection_db"}], case_id="EngineeringDemo", metric="reflection_db", k=3, board="synthetic")
    check("A3-02 cross_freq_not_merged", sel.get("require_condition_group_selection") is True and sel.get("selected_count") == 0)
    same = keep_top_k([{**c8, "metric": "reflection_db"}, {**c8, "candidate_id": "c8b", "candidate_value_db": -11.0, "metric": "reflection_db"}], case_id="EngineeringDemo", metric="reflection_db", k=3, board="synthetic", condition_group_id=c8["condition_group_id"])
    check("A3-03 same_group_ranks", same["selected_count"] >= 1)

    # A4
    b = demo_engineering_bundle(ws)
    w = write_run_bundle(ws, b)
    check("A4-01 bundle_write", w["ok"])
    path = ws / w["rel"]
    blob = json.loads(path.read_text(encoding="utf-8"))
    stale = blob["bundle_hash"]
    blob["design_name"] = "X"
    blob["bundle_hash"] = stale
    check("A4-02 identity_detects_tamper", verify_run_bundle_identity(blob)["ok"] is False)
    auth = authorize_live_submit(spec={"solve_authorized": True}, policy=SolvePolicy(allow_live_analyze=True, require_run_bundle_hash=stale), run_bundle=blob)
    check("A4-03 auth_rejects_tampered", auth["ok"] is False)

    # B preflight
    pre = validate_run_bundle(ws, b)
    check("B-01 preflight_ready_scripted", pre["ready"] and pre["analyze_authorized"] is False)
    check(
        "B-02 capability_honest",
        pre["capability"]["query_solve_status"] in {"placeholder", "wired_gated"},
    )
    check(
        "B-02b analyze_gated",
        pre["capability"]["live_analyze"] in {"gated_by_policy", "disabled_this_batch", "authorized"}
        and pre["analyze_authorized"] is False,
    )

    # C plans
    demo_p = demo_experiment_plan(ws, bundle_hash=b["bundle_hash"])
    c01_p = c01_doubt_experiment_plan(ws)
    check("C-01 demo_proposed", demo_p["authorize_solve"] is False and len(demo_p["variants"]) >= 1)
    check(
        "C-02 c01_preserves_conflict",
        any(v.get("preserves_conflict") for v in c01_p["variants"])
        or any("conflict" in str(g).lower() for g in c01_p["gaps"]),
    )
    check("C-03 c01_no_solve_auth", c01_p["authorize_solve"] is False)
    check("C-04 demo_not_executed", all(v.get("executed") is False for v in demo_p["variants"]))

    # D charts/html
    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="d1", design_name="DipoleDemo", setup_name="Setup1", port_order=["P1"], frequencies_ghz=[8.0, 10.0, 12.0])
    check("D-01 submit", submit_solve_run(ws, case_id="EngineeringDemo", run_id="d1")["ok"])
    check("D-02 export", export_solve_data(ws, case_id="EngineeringDemo", run_id="d1")["ok"])
    view = inspect_run(ws, case_id="EngineeringDemo", run_id="d1", write_chart=True)
    check("D-03 metrics_table", bool(view.get("metrics_table")))
    check("D-04 chart_svg", bool((view.get("chart") or {}).get("ok")))
    html = write_inspect_html(ws, view)
    text = (ws / html["rel"]).read_text(encoding="utf-8")
    check("D-05 html_tables", "<table>" in text and "Events" in text)
    check("D-06 html_readonly", "button" not in text.lower())

    # Touchstone / hand calc
    ts = import_touchstone_ri("# GHZ S RI R 50\n1 0.11 0 0.21 0 0.12 0 0.22 0\n", port_order=["P1", "P2"])
    check("E-01 touchstone_s21", ts["s_ri"][0][1][0][0] == pytest.approx(0.21))

    # fault unknown no resubmit
    class Boom(ScriptedSolveBackend):
        def __init__(self):
            super().__init__()
            self.n = 0
        def submit(self, spec, *, action_id: str):
            self.n += 1
            raise TimeoutError("x")
    boom = Boom()
    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="unk", design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0], backend=boom)
    u = submit_solve_run(ws, case_id="EngineeringDemo", run_id="unk", backend=boom)
    check("E-02 unknown_state", u.get("state") == "unknown")
    u2 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="unk", backend=boom)
    check("E-03 no_resubmit", u2.get("ok") is False and boom.n == 1)

    # two-process concurrent submit
    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="proc", design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0], max_solve_attempts=1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(_submit_once, [(str(ws), "EngineeringDemo", "proc")] * 2))
    ok_count = sum(1 for o in outs if o.get("ok"))
    rec = load_run_record(ws, case_id="EngineeringDemo", run_id="proc")
    check("E-04 process_race_budget", int(rec.get("submit_attempts") or 0) <= 1 and ok_count <= 1, f"attempts={rec.get('submit_attempts')} outs={outs}")

    # happy path query
    q = query_solve_run(ws, case_id="EngineeringDemo", run_id="d1")
    check("E-05 happy_query", q.get("run_record", {}).get("state") in {"running", "succeeded"})
    check("E-06 events_log", bool(view.get("events")))
    check("E-07 blocked_list_present", isinstance(view.get("blocked"), list))
    real_elig = eligibility_from_evidence(
        run_state="succeeded",
        source_mode="live",
        data_hash="h",
        ledger_verified=True,
        solve_completed=True,
        convergence={"numerically_converged": True},
        export_hash_ok=True,
        case_id="EngineeringDemo",
        ledger_case_id="EngineeringDemo",
    )
    check("E-08 ledger_real_ok", real_elig["real_board_eligible"] is True)
    cross = eligibility_from_evidence(
        run_state="succeeded",
        source_mode="live",
        data_hash="h",
        ledger_verified=True,
        solve_completed=True,
        convergence={"numerically_converged": True},
        case_id="A",
        ledger_case_id="B",
    )
    check("E-09 cross_case_refused", cross["real_board_eligible"] is False)
    check("E-10 preflight_not_analyze", pre.get("policy_permits_analyze") is False)

    check("E-11 at_least_30", len(results) >= 30, f"count={len(results)}")
    out = ws / "reports" / "development" / "W09_acceptance_30.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ok": all(r["ok"] for r in results), "count": len(results), "results": results}, indent=2), encoding="utf-8")
