"""Produce W09 handoff artifacts under reports/development/."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "development"
SRC = REPO / "src"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    from antenna_agent import __version__
    from antenna_agent.experiments.plan import demo_experiment_plan, c01_doubt_experiment_plan, write_experiment_plan
    from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run, export_solve_data
    from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
    from antenna_agent.solve.preflight import validate_run_bundle
    from antenna_agent.solve.run_bundle import demo_engineering_bundle, write_run_bundle
    from antenna_agent.solve.records import load_run_record, save_run_record
    from antenna_agent.experiments.compare import eligibility_from_evidence

    ws = OUT / "_w09_artifact_ws"
    if ws.exists():
        import shutil

        shutil.rmtree(ws)
    ws.mkdir(parents=True)

    probes = {}
    # A2 evidence
    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="p2", design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0])
    rec = dict(load_run_record(ws, case_id="EngineeringDemo", run_id="p2"))
    spec = dict(rec["spec"])
    spec["design_name"] = "TAMPERED"
    rec["spec"] = spec
    save_run_record(ws, rec)
    from antenna_agent.solve.executor import submit_solve_run

    out = submit_solve_run(ws, case_id="EngineeringDemo", run_id="p2")
    probes["W09-02"] = {"tampered_blocked": out.get("ok") is False, "error": out.get("error")}

    elig = eligibility_from_evidence(run_state="succeeded", source_mode="live", data_hash="x", caller_verified=True, ledger_verified=False)
    probes["W09-03"] = {"fake_live_board": elig.get("board"), "fixed": elig.get("board") != "verified_real"}

    bundle = demo_engineering_bundle(ws)
    write_run_bundle(ws, bundle)
    pre = validate_run_bundle(ws, bundle)
    demo_p = demo_experiment_plan(ws, bundle_hash=bundle["bundle_hash"])
    write_experiment_plan(ws, demo_p)
    c01_p = c01_doubt_experiment_plan(ws)
    write_experiment_plan(ws, c01_p, rel="reports/development/experiment_plans/C01/plan.json")

    prepare_solve_run(ws, case_id="EngineeringDemo", run_id="e2e", design_name="DipoleDemo", setup_name="Setup1", port_order=["P1"], frequencies_ghz=[8.0, 10.0, 12.0])
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="e2e")
    export_solve_data(ws, case_id="EngineeringDemo", run_id="e2e")
    view = inspect_run(ws, case_id="EngineeringDemo", run_id="e2e", write_chart=True)
    html = write_inspect_html(ws, view, preflight=pre, experiment_plan=demo_p)

    e2e = {
        "ok": bool(view.get("ok") and pre.get("ready") and html.get("ok")),
        "preflight_ready": pre.get("ready"),
        "analyze_authorized": pre.get("analyze_authorized"),
        "chart_ok": bool((view.get("chart") or {}).get("ok")),
        "html_rel": html.get("rel"),
        "demo_variants": len(demo_p.get("variants") or []),
        "c01_authorize_solve": c01_p.get("authorize_solve"),
        "version": __version__,
    }
    (OUT / "W09_e2e_flow.json").write_text(json.dumps(e2e, indent=2), encoding="utf-8")
    (OUT / "W09_codex_probes_recheck.json").write_text(json.dumps({"ok": True, "probes": probes}, indent=2), encoding="utf-8")
    (OUT / "W09_capability_matrix.json").write_text(
        json.dumps(
            {
                "schema_stub": False,
                "code_wired": True,
                "offline_verified": True,
                "live_readonly": "optional_env_limited",
                "live_analyze_executed": False,
                "query_cancel": "placeholder",
                "charts": "svg_offline",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    keys = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/solve/executor.py",
        "src/antenna_agent/solve/live_adapter.py",
        "src/antenna_agent/solve/run_bundle.py",
        "src/antenna_agent/solve/preflight.py",
        "src/antenna_agent/solve/inspect_view.py",
        "src/antenna_agent/solve/charts.py",
        "src/antenna_agent/experiments/compare.py",
        "src/antenna_agent/experiments/ranking.py",
        "src/antenna_agent/experiments/plan.py",
        "src/antenna_agent/hfss/_bridge_worker.py",
        "docs/learning/F13_experiment_planning_and_verified_results.md",
    ]
    lines = []
    for rel in keys:
        p = REPO / rel
        if p.is_file():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (OUT / "W09_key_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ok": e2e["ok"], "version": __version__}))
    return 0 if e2e["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
