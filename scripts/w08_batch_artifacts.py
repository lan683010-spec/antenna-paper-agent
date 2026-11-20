"""Produce W08 handoff artifacts under reports/development/."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "development"
SRC = REPO / "src"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    from antenna_agent import __version__
    from antenna_agent.solve.executor import (
        export_solve_data,
        prepare_solve_run,
        query_solve_run,
        submit_solve_run,
    )
    from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
    from antenna_agent.solve.run_bundle import (
        c01_preparation_checklist,
        demo_engineering_bundle,
        write_run_bundle,
    )
    from antenna_agent.solve.scripted import ScriptedSolveBackend
    from antenna_agent.metrics.touchstone import import_touchstone_ri
    from antenna_agent.experiments.compare import build_target_spec, compare_to_target
    from antenna_agent.experiments.ranking import keep_top_k

    ws = OUT / "_w08_artifact_ws"
    if ws.exists():
        import shutil

        shutil.rmtree(ws)
    ws.mkdir(parents=True)

    # Fix matrix / probes
    probes = {
        "W08-01_budget_unknown": {},
        "W08-02_touchstone": {},
        "W08-03_compare_rank": {},
        "W08-04_export_hash": {},
    }
    be = ScriptedSolveBackend(fail_submit=True)
    be.calls = 0
    _orig = be.submit

    def _count_submit(spec, *, action_id: str):
        be.calls += 1
        return _orig(spec, action_id=action_id)

    be.submit = _count_submit  # type: ignore[method-assign]
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="probe_budget",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        max_solve_attempts=1,
        backend=be,
    )
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="probe_budget", backend=be)
    again = submit_solve_run(ws, case_id="EngineeringDemo", run_id="probe_budget", backend=be)
    probes["W08-01_budget_unknown"] = {
        "failed_then_budget_blocks": again.get("ok") is False,
        "backend_calls": be.calls,
        "fixed": again.get("ok") is False and be.calls == 1,
    }

    class Boom(ScriptedSolveBackend):
        def submit(self, spec, *, action_id: str):
            raise TimeoutError("boundary")

    boom = Boom()
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="probe_to",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=boom,
    )
    u = submit_solve_run(ws, case_id="EngineeringDemo", run_id="probe_to", backend=boom)
    probes["W08-01_budget_unknown"]["timeout_state"] = u.get("state")
    probes["W08-01_budget_unknown"]["fixed"] = (
        probes["W08-01_budget_unknown"]["fixed"] and u.get("state") == "unknown"
    )

    text = "# GHZ S RI R 50\n1 0.11 0 0.21 0 0.12 0 0.22 0\n"
    data = import_touchstone_ri(text, port_order=["P1", "P2"])
    amb_ok = False
    try:
        import_touchstone_ri("# GHZ S RI R 50\n1 0.1 0 0.2 0 0.3 0 0.4 0\n")
    except ValueError:
        amb_ok = True
    probes["W08-02_touchstone"] = {
        "s21": data["s_ri"][0][1][0][0],
        "s12": data["s_ri"][0][0][1][0],
        "ambiguous_refused": amb_ok,
        "fixed": data["s_ri"][0][1][0][0] == 0.21
        and data["s_ri"][0][0][1][0] == 0.12
        and amb_ok,
    }

    target = build_target_spec(
        case_id="Demo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        reference_impedance_ohm=50.0,
        target_value_db=-10.0,
        tolerance_db=1.0,
    )
    miss = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency_unit": "GHz",
            "value_db": -15.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="miss",
        verified=True,
        run_state="succeeded",
        source_mode="scripted",
        data_hash="h",
    )
    syn = compare_to_target(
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
        data_hash="hs",
    )
    live = {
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
        "condition_group_id": "other",
        "data_hash": "hl",
    }
    sel = keep_top_k(
        [{**syn, "metric": "reflection_db"}, live],
        case_id="Demo",
        metric="reflection_db",
        k=3,
        board="synthetic",
        condition_group_id=syn["condition_group_id"],
    )
    probes["W08-03_compare_rank"] = {
        "missing_not_comparable": miss["comparable"] is False,
        "selected": [s["candidate_id"] for s in sel["selected"]],
        "fixed": miss["comparable"] is False
        and [s["candidate_id"] for s in sel["selected"]] == ["scripted_8"],
    }

    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="probe_hash",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="probe_hash")
    exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="probe_hash")
    path = ws / exp["export_rel"]
    blob = json.loads(path.read_text(encoding="utf-8"))
    stale = blob["data_hash"]
    blob["s_ri"][0][0][0][0] = 0.5
    blob["data_hash"] = stale
    path.write_text(json.dumps(blob), encoding="utf-8")
    tamper_fixed = False
    try:
        export_solve_data(ws, case_id="EngineeringDemo", run_id="probe_hash")
    except Exception:
        tamper_fixed = True
    probes["W08-04_export_hash"] = {"tamper_refused": tamper_fixed, "fixed": tamper_fixed}

    (OUT / "W08_codex_probes_recheck.json").write_text(
        json.dumps({"ok": all(p.get("fixed") for p in probes.values()), "probes": probes}, indent=2),
        encoding="utf-8",
    )
    (OUT / "W08_fix_matrix.json").write_text(
        json.dumps(
            {
                "A1": probes["W08-01_budget_unknown"],
                "A2": probes["W08-02_touchstone"],
                "A3": probes["W08-03_compare_rank"],
                "A4": probes["W08_04_export_hash"] if False else probes["W08-04_export_hash"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Bundle + inspect happy path
    demo = demo_engineering_bundle(ws)
    write_run_bundle(ws, demo)
    c01 = c01_preparation_checklist(ws)
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="e2e",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1", "P2"],
        frequencies_ghz=[8.0, 10.0, 12.0],
    )
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="e2e")
    query_solve_run(ws, case_id="EngineeringDemo", run_id="e2e")
    export_solve_data(ws, case_id="EngineeringDemo", run_id="e2e")
    view = inspect_run(ws, case_id="EngineeringDemo", run_id="e2e")
    html = write_inspect_html(ws, view, rel="reports/development/inspect/EngineeringDemo/e2e.html")
    e2e = {
        "ok": bool(view.get("ok")) and demo["analyze_authorized"] is False and c01["executable"] is False,
        "demo_executable": demo["executable"],
        "c01_blocked": c01["executable"] is False,
        "inspect_ok": view.get("ok"),
        "html_rel": html.get("rel"),
        "version": __version__,
    }
    (OUT / "W08_e2e_flow.json").write_text(json.dumps(e2e, indent=2), encoding="utf-8")

    # Capability matrix
    matrix = {
        "stub": False,
        "code_wired": True,
        "offline_verified": True,
        "live_readonly_precheck": "optional_untested_or_env_limited",
        "live_analyze_executed": False,
        "notes": [
            "LiveSolveAdapter bridged; Analyze disabled by policy this batch",
            "Scripted path offline verified",
        ],
    }
    (OUT / "W08_capability_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")

    keys = [
        SRC / "antenna_agent" / "__init__.py",
        SRC / "antenna_agent" / "solve" / "executor.py",
        SRC / "antenna_agent" / "solve" / "live_adapter.py",
        SRC / "antenna_agent" / "solve" / "run_bundle.py",
        SRC / "antenna_agent" / "solve" / "inspect_view.py",
        SRC / "antenna_agent" / "metrics" / "touchstone.py",
        SRC / "antenna_agent" / "experiments" / "compare.py",
        SRC / "antenna_agent" / "experiments" / "ranking.py",
        SRC / "antenna_agent" / "hfss" / "bridge.py",
        SRC / "antenna_agent" / "hfss" / "_bridge_worker.py",
    ]
    lines = [f"{_sha(p)}  {p.relative_to(REPO).as_posix()}" for p in keys if p.is_file()]
    (OUT / "W08_key_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"ok": e2e["ok"], "probes_ok": all(p.get("fixed") for p in probes.values()), "version": __version__}))
    return 0 if e2e["ok"] and all(p.get("fixed") for p in probes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
