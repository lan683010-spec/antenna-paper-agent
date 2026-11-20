"""W07-E: production tool flows + SQLite cross-process resume for solve unknown."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run
from antenna_agent.solve.scripted import ScriptedSolveBackend


REPO = Path(__file__).resolve().parents[1]


def test_tool_scripted_solve_metric_report_chain(make_workspace):
    ws = make_workspace(name="w07_tool_chain", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    prep = execute_tool(
        name="prepare_solve_spec",
        arguments={
            "run_id": "demo_r1",
            "design_name": "DipoleDemo",
            "setup_name": "Setup1",
            "port_order": ["P1"],
            "frequencies_ghz": [9.0, 10.0, 11.0],
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    assert prep["ok"], prep
    run_id = prep["run_id"]
    # force succeed via query/export
    from antenna_agent.solve.executor import query_solve_run, export_solve_data

    query_solve_run(ws, case_id="EngineeringDemo", run_id=run_id)
    exp = execute_tool(
        name="export_solve_data",
        arguments={"run_id": run_id},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert exp["ok"], exp
    met = execute_tool(
        name="compute_sparam_metrics",
        arguments={
            "sparam_rel": exp["export_rel"],
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    assert met["ok"], met
    rep = execute_tool(
        name="compare_experiment_report",
        arguments={
            "sparam_rel": exp["export_rel"],
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "target_value_db": -5.0,
            "tolerance_db": 20.0,
            "candidate_id": "syn_demo",
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    assert rep["ok"], rep
    assert (ws / rep["written"]["markdown"]).is_file()


def test_unknown_solve_resume_no_resubmit(make_workspace):
    ws = make_workspace(name="w07_unknown_resume", seed_examples=False)
    be = ScriptedSolveBackend(hang_as_unknown=True)
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="unk1",
        thread_id="thr_solve_unk",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be,
    )
    assert prep["ok"]
    sub = submit_solve_run(ws, case_id="EngineeringDemo", run_id="unk1", backend=be)
    assert sub["state"] == "unknown"

    code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO / 'src')!r})
from antenna_agent.solve.executor import submit_solve_run, query_solve_run
from antenna_agent.solve.scripted import ScriptedSolveBackend
ws = Path({str(ws)!r})
be = ScriptedSolveBackend(hang_as_unknown=True)
q = query_solve_run(ws, case_id='EngineeringDemo', run_id='unk1', backend=be)
s = submit_solve_run(ws, case_id='EngineeringDemo', run_id='unk1', backend=be)
print('RESUME_SOLVE', json.dumps({{
  'query_state': q.get('state'),
  'submit_ok': s.get('ok'),
  'submit_error': s.get('error'),
  'idempotent_skip': s.get('idempotent_skip'),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_SOLVE ")][-1]
    out = json.loads(line[len("RESUME_SOLVE ") :])
    assert out["query_state"] == "unknown"
    assert out["submit_ok"] is False
    assert "unknown" in (out.get("submit_error") or "")


def test_graph_gap_path_honest_stop(make_workspace):
    """Missing dimensions => needs_evidence / no fake plan success."""
    ws = make_workspace(name="w07_gap_graph", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = sorted(operator_policy(ws, case_id="OtherCase").allowed_libraries)
    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {
                        "name": "suggest_evidence_plan",
                        "arguments": json.dumps(
                            {"task": "复现未知阵列结构"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "2",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps(
                            {"reason": "结构族不支持且缺尺寸"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
    ]
    rep, code = run_agent(
        workspace=ws,
        case_id="OtherCase",
        question="缺证据时请停止",
        mode="mock",
        thread_id="thr_gap",
        scripted_adapter=ScriptedModelAdapter(script=script),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    assert rep.get("answer_status") in {"needs_evidence", "abstained"} or rep.get(
        "status"
    ) in {"finished", "needs_evidence"}
    # Must not claim paper solved
    assert rep.get("solve_authorized") is False
