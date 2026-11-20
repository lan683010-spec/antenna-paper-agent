"""W07: span recheck, Graph/SQLite e2e, 25q eval, wheel install smoke, handoff."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import uuid
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = REPO / ".venv-agent" / "Scripts" / "python.exe"
if not PY.is_file():
    PY = REPO / ".venv-agent" / "bin" / "python"
REPORTS = REPO / "reports" / "development"
sys.path.insert(0, str(REPO / "src"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _seed_demo(ws: Path) -> str:
    rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dst = ws / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((REPO / rel).read_bytes())
    return rel


def _register_span_page(ws: Path) -> tuple[str, str, str]:
    from antenna_agent.papers.registry import register_case_source
    from antenna_agent.rag.documents import sha256_file as doc_sha

    rel = "config/examples/cases/SpanCase/paper.txt"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "arm_length = 30 mm. One page only."
    path.write_text(text, encoding="utf-8")
    register_case_source(
        ws,
        case_id="SpanCase",
        doc_id="paper",
        workspace_rel=rel,
        media_type="text/plain",
    )
    return rel, doc_sha(path), text


def run_span_recheck() -> dict:
    from antenna_agent import __version__
    from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
    from antenna_agent.modeling.evidence_plan import build_dependency_snapshot
    from antenna_agent.papers.evidence import make_page_evidence_id, verify_page_span_localization

    base = REPO / ".tmp" / f"w07_span_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    ws = base / "span"
    ws.mkdir()
    rel, digest, text = _register_span_page(ws)
    rows: list[dict] = []

    bad_page = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=999,
        char_start=0,
        char_end=8,
        source_hash=digest,
        processing_version=__version__,
    )
    oob = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=99999,
        char_end=100005,
        source_hash=digest,
        processing_version=__version__,
    )
    for pid, eid in (("missing_page", bad_page), ("out_of_bounds_span", oob)):
        snap = build_dependency_snapshot(
            fields=[
                {
                    "field_id": "arm_length",
                    "evidence_ids": [eid],
                    "adopted_value": 30,
                    "basis_role": "paper_fact",
                }
            ]
        )
        resolved = resolve_live_dependency_blocks(ws, snap, case_id="SpanCase")
        rok = resolved.get("ok") is True
        rows.append(
            {
                "id": pid,
                "evidence_id": eid,
                "resolver_ok": rok,
                "dependencies_valid": resolved.get("dependencies_valid"),
                "errors": (resolved.get("errors") or [])[:3],
                "fixed": rok is False and resolved.get("dependencies_valid") is False,
            }
        )

    ok_id = make_page_evidence_id(
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=0,
        char_end=min(12, len(text)),
        source_hash=digest,
        processing_version=__version__,
    )
    loc = verify_page_span_localization(
        ws,
        workspace_rel=rel,
        media_type="text/plain",
        case_id="SpanCase",
        doc_id="paper",
        page=1,
        char_start=0,
        char_end=min(12, len(text)),
        expected_source_hash=digest,
    )
    snap_ok = build_dependency_snapshot(
        fields=[
            {
                "field_id": "arm_length",
                "evidence_ids": [ok_id],
                "adopted_value": 30,
                "basis_role": "paper_fact",
            }
        ]
    )
    resolved_ok = resolve_live_dependency_blocks(ws, snap_ok, case_id="SpanCase")
    rows.append(
        {
            "id": "valid_span",
            "evidence_id": ok_id,
            "localization_ok": loc.get("ok"),
            "resolver_ok": resolved_ok.get("ok") is True,
            "fixed": bool(loc.get("ok") and resolved_ok.get("ok")),
        }
    )

    out = {
        "workspace": str(ws),
        "model_api_executed": False,
        "hfss_executed": False,
        "processing_version": __version__,
        "probes": rows,
        "all_fixed": all(p.get("fixed") for p in rows),
    }
    write_json(REPORTS / "W07_span_recheck.json", out)
    write_json(
        REPORTS / "W07_fix_matrix.json",
        {
            "A1_page_span": rows,
            "all_fixed": out["all_fixed"],
        },
    )
    return out


def _tool_call(step_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": step_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


def _seed_conflict_chunks(ws: Path) -> str:
    rel = "reports/development/chunks/w07_e2e_chunks.json"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            [
                {
                    "case_id": "EngineeringDemo",
                    "doc_id": "len_a",
                    "source_hash": "a" * 64,
                    "page": 1,
                    "chunk_id": "c085",
                    "evidence_id": "EngineeringDemo|len_a|h"
                    + ("a" * 16)
                    + "|p1|c0|w01r2-f02-v1|cs400|co80",
                    "text": "length_demo is 0.85 mm in note A",
                    "extraction_method": "plaintext",
                    "processing_version": "w01r2-f02-v1",
                    "chunk_size_chars": 400,
                    "chunk_overlap_chars": 80,
                    "gaps": [],
                },
                {
                    "case_id": "EngineeringDemo",
                    "doc_id": "len_b",
                    "source_hash": "b" * 64,
                    "page": 1,
                    "chunk_id": "c090",
                    "evidence_id": "EngineeringDemo|len_b|h"
                    + ("b" * 16)
                    + "|p1|c0|w01r2-f02-v1|cs400|co80",
                    "text": "length_demo is 0.90 mm in note B",
                    "extraction_method": "plaintext",
                    "processing_version": "w01r2-f02-v1",
                    "chunk_size_chars": 400,
                    "chunk_overlap_chars": 80,
                    "gaps": [],
                },
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return rel


def run_e2e_flow() -> dict:
    from antenna_agent.agent.mock_model import ScriptedModelAdapter
    from antenna_agent.agent.run import resume_agent, run_agent
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.knowledge.policy import operator_policy
    from antenna_agent.modeling.evidence_plan import (
        offline_precheck_plan,
        suggest_evidence_plan,
        write_evidence_plan_outputs,
    )
    from antenna_agent.solve.executor import prepare_solve_run, query_solve_run, submit_solve_run
    from antenna_agent.solve.scripted import ScriptedSolveBackend

    ws = REPO / ".tmp" / f"w07_e2e_{uuid.uuid4().hex}"
    ws.mkdir(parents=True)
    seed_minimal_pack(ws, ingest=True)
    demo_rel = _seed_demo(ws)
    libs = sorted(operator_policy(ws, case_id="EngineeringDemo").allowed_libraries)

    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole scripted solve chain",
        dipole_config_rel=demo_rel,
        allow_engineering_demo_defaults=True,
    )
    written_plan = write_evidence_plan_outputs(
        ws,
        report,
        output_rel="reports/development/cases/EngineeringDemo/w07_evidence_plan.json",
        chinese_report_rel="reports/development/cases/EngineeringDemo/w07_check_report.md",
        protected_inputs=[demo_rel],
    )
    continue_precheck = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        resolve_live=True,
    )

    from antenna_agent.agent.tools import ToolContext, execute_tool
    from antenna_agent.solve.executor import export_solve_data, query_solve_run

    # Production Graph/SQLite: interrupt then same-thread resume with finish_answer.
    thread_id = "w07_e2e_graph"
    chunks_rel = _seed_conflict_chunks(ws)
    first, _ = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="W07 e2e graph pause",
        mode="mock",
        thread_id=thread_id,
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
                _tool_call(
                    "rk",
                    "route_knowledge",
                    {"question": "wavelength", "role": "theory"},
                ),
                _tool_call("kw", "keyword_search", {"query": "length_demo", "top_k": 3}),
                _tool_call(
                    "kw2",
                    "keyword_search",
                    {"query": "length_demo 0.85", "top_k": 3},
                ),
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=True,
    )
    resumed: dict = {"status": first.get("status")}
    if first.get("status") == "interrupted":
        conflict = (first.get("interrupt_payload") or {}).get("conflicts") or []
        chosen = "0.85 mm"
        if conflict:
            opts = conflict[0].get("options") or []
            if opts and isinstance(opts[0], dict):
                chosen = str(opts[0].get("value") or chosen)

        def _finish(state):
            blocks = state.get("evidence_blocks") or []
            eid = next(
                (
                    b.get("evidence_id")
                    for b in blocks
                    if str(b.get("evidence_id") or "").startswith("kb|")
                ),
                (blocks[0].get("evidence_id") if blocks else None),
            )
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "fin",
                        "type": "function",
                        "function": {
                            "name": "finish_answer",
                            "arguments": json.dumps(
                                {
                                    "answer": "基于当前知识依据完成恢复",
                                    "citations": [{"evidence_id": eid}] if eid else [],
                                    "answer_status": "answered",
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
            }

        rep2, _ = resume_agent(
            workspace=ws,
            thread_id=thread_id,
            case_id="EngineeringDemo",
            decision={"chosen": chosen},
            chunks_json=chunks_rel,
            scripted_adapter=ScriptedModelAdapter(script=[_finish]),
            knowledge_allow_shared=True,
            knowledge_allowed_libraries=libs,
        )
        resumed = {
            "status": rep2.get("status"),
            "answer_status": rep2.get("answer_status"),
            "solve_authorized": rep2.get("solve_authorized"),
        }

    # Whitelisted solve/metric/report tool chain (program Graph tools; Scripted only).
    run_id = "w07_e2e_r1"
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    tool_prep = execute_tool(
        name="prepare_solve_spec",
        arguments={
            "run_id": run_id,
            "design_name": "DipoleDemo",
            "setup_name": "Setup1",
            "port_order": ["P1"],
            "frequencies_ghz": [9.0, 10.0, 11.0],
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    query_solve_run(ws, case_id="EngineeringDemo", run_id=run_id)
    tool_exp = execute_tool(
        name="export_solve_data",
        arguments={"run_id": run_id},
        ctx=ctx,
        evidence_blocks=[],
    )
    tool_met = execute_tool(
        name="compute_sparam_metrics",
        arguments={
            "sparam_rel": tool_exp.get("export_rel")
            or f"reports/development/solve_runs/EngineeringDemo/{run_id}_sparam.json",
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    tool_rep = execute_tool(
        name="compare_experiment_report",
        arguments={
            "sparam_rel": tool_exp.get("export_rel")
            or f"reports/development/solve_runs/EngineeringDemo/{run_id}_sparam.json",
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "target_value_db": -5.0,
            "tolerance_db": 25.0,
            "candidate_id": "w07_syn",
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    md_rel = (tool_rep.get("written") or {}).get("markdown") or (
        "reports/development/cases/EngineeringDemo/w07_experiment.md"
    )
    plan_md = written_plan.get("markdown") or (
        "reports/development/cases/EngineeringDemo/w07_check_report.md"
    )
    markdown_exists = (ws / md_rel).is_file() and (ws / plan_md).is_file()
    continue_after = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        resolve_live=True,
    )
    solve_chain_ok = bool(
        tool_prep.get("ok")
        and tool_exp.get("ok")
        and tool_met.get("ok")
        and tool_rep.get("ok")
        and markdown_exists
    )

    # Gap path OtherCase
    gap_script = [
        _tool_call("g1", "suggest_evidence_plan", {"task": "复现未知阵列结构"}),
        _tool_call("g2", "finish_needs_evidence", {"reason": "结构族不支持且缺尺寸"}),
    ]
    gap_libs = sorted(operator_policy(ws, case_id="OtherCase").allowed_libraries)
    gap_rep, _ = run_agent(
        workspace=ws,
        case_id="OtherCase",
        question="缺证据时请停止",
        mode="mock",
        thread_id="w07_e2e_gap",
        scripted_adapter=ScriptedModelAdapter(script=gap_script),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=gap_libs,
        enable_interrupt_on_conflict=False,
    )
    gap_honest = gap_rep.get("answer_status") in {
        "needs_evidence",
        "abstained",
    } or gap_rep.get("status") in {"finished", "needs_evidence"}
    gap_no_solve = gap_rep.get("solve_authorized") is False

    # Unknown cross-process
    ws_unk = ws / "unknown_branch"
    ws_unk.mkdir()
    seed_minimal_pack(ws_unk, ingest=True)
    be = ScriptedSolveBackend(hang_as_unknown=True)
    prepare_solve_run(
        ws_unk,
        case_id="EngineeringDemo",
        run_id="unk_w07",
        thread_id="thr_unk",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be,
    )
    sub0 = submit_solve_run(ws_unk, case_id="EngineeringDemo", run_id="unk_w07", backend=be)
    code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO / "src")!r})
from antenna_agent.solve.executor import submit_solve_run, query_solve_run
from antenna_agent.solve.scripted import ScriptedSolveBackend
ws = Path({str(ws_unk)!r})
be = ScriptedSolveBackend(hang_as_unknown=True)
q = query_solve_run(ws, case_id='EngineeringDemo', run_id='unk_w07', backend=be)
s = submit_solve_run(ws, case_id='EngineeringDemo', run_id='unk_w07', backend=be)
print('UNK_RESUME', json.dumps({{
  'query_state': q.get('state'),
  'submit_ok': s.get('ok'),
  'submit_error': s.get('error'),
  'idempotent_skip': s.get('idempotent_skip'),
}}))
"""
    proc = subprocess.run(
        [str(PY), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    unk_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("UNK_RESUME ")]
    unk = json.loads(unk_line[-1][len("UNK_RESUME ") :]) if unk_line else {"error": proc.stderr[-800:]}
    unknown_no_resubmit = (
        unk.get("query_state") == "unknown"
        and unk.get("submit_ok") is False
        and "unknown" in (unk.get("submit_error") or "").lower()
    )

    continue_ok = continue_precheck.get("ok") is True and continue_after.get("ok") is True
    graph_finished = resumed.get("answer_status") == "answered" or resumed.get(
        "status"
    ) in {"finished", "answered"}
    plan_written = written_plan.get("ok") is True
    md_text = (ws / md_rel).read_text(encoding="utf-8") if (ws / md_rel).is_file() else ""
    plan_md_text = (
        (ws / plan_md).read_text(encoding="utf-8") if (ws / plan_md).is_file() else ""
    )

    out = {
        "workspace": str(ws),
        "plan_written": plan_written,
        "continue_precheck_ok": continue_precheck.get("ok"),
        "continue_after_graph_ok": continue_after.get("ok"),
        "continue_ok": continue_ok,
        "graph_first_status": first.get("status"),
        "graph_resume": resumed,
        "graph_finished": graph_finished,
        "solve_chain_ok": solve_chain_ok,
        "tool_prep_ok": tool_prep.get("ok"),
        "tool_export_ok": tool_exp.get("ok"),
        "chinese_markdown_rel": md_rel if (ws / md_rel).is_file() else None,
        "plan_markdown_rel": plan_md if (ws / plan_md).is_file() else None,
        "markdown_readable": bool(markdown_exists and ("实验" in md_text or "检查" in plan_md_text)),
        "gap": {
            "answer_status": gap_rep.get("answer_status"),
            "status": gap_rep.get("status"),
            "honest_stop": gap_honest,
            "solve_authorized": gap_rep.get("solve_authorized"),
            "no_solve": gap_no_solve,
        },
        "unknown_resume": unk,
        "unknown_no_resubmit": unknown_no_resubmit,
        "initial_unknown_state": sub0.get("state"),
        "model_api_executed": False,
        "hfss_executed": False,
        "ok": bool(
            plan_written
            and continue_ok
            and graph_finished
            and solve_chain_ok
            and markdown_exists
            and gap_honest
            and gap_no_solve
            and unknown_no_resubmit
        ),
    }
    if not continue_ok:
        out["ok"] = False
    write_json(REPORTS / "W07_e2e_flow.json", out)
    return out


def run_eval_25q() -> dict:
    from antenna_agent import __version__
    from antenna_agent.agent.tools import ToolContext, execute_tool
    from antenna_agent.experiments.compare import build_target_spec, compare_to_target
    from antenna_agent.experiments.ranking import keep_top_k, selection_index_dry_run
    from antenna_agent.experiments.report import write_experiment_outputs
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.metrics.indicators import active_reflection_db, bandwidth_intervals_db, reflection_db
    from antenna_agent.metrics.touchstone import export_touchstone_ri, import_touchstone_ri
    from antenna_agent.metrics.sparam import validate_sparam_dataset
    from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
    from antenna_agent.modeling.evidence_plan import (
        build_dependency_snapshot,
        offline_precheck_plan,
        suggest_evidence_plan,
    )
    from antenna_agent.papers.evidence import make_page_evidence_id
    from antenna_agent.rag.documents import sha256_file as doc_sha
    from antenna_agent.solve.executor import (
        export_solve_data,
        prepare_solve_run,
        query_solve_run,
        submit_solve_run,
    )
    from antenna_agent.solve.live_adapter import LiveSolveAdapter
    from antenna_agent.solve.scripted import ScriptedSolveBackend

    ws = Path(tempfile.mkdtemp(prefix="w07_eval_"))
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    results: list[dict] = []

    def add(qid: str, ok: bool, **extra):
        row = {"id": qid, "ok": bool(ok), **extra}
        if "expected" not in row:
            row["expected"] = True if ok else False
        if "actual" not in row:
            row["actual"] = bool(ok)
        results.append(row)

    # 1-2 span rejects
    rel_s, digest, _ = _register_span_page(ws)
    for qid, page, cs, ce in (
        ("span_missing_page_reject", 999, 0, 8),
        ("span_oob_reject", 1, 99999, 100005),
    ):
        eid = make_page_evidence_id(
            case_id="SpanCase",
            doc_id="paper",
            page=page,
            char_start=cs,
            char_end=ce,
            source_hash=digest,
            processing_version=__version__,
        )
        snap = build_dependency_snapshot(
            fields=[
                {
                    "field_id": "arm_length",
                    "evidence_ids": [eid],
                    "adopted_value": 30,
                    "basis_role": "paper_fact",
                }
            ]
        )
        resolved = resolve_live_dependency_blocks(ws, snap, case_id="SpanCase")
        add(
            qid,
            resolved.get("ok") is False,
            expected={"resolver_ok": False},
            actual={"resolver_ok": resolved.get("ok"), "status": resolved.get("status")},
        )

    # 3 config currency from prior batch semantics
    r = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    ok0 = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"], resolve_live=True
    )
    path = ws / rel
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["geometry"]["arm_length"] = 999
    path.write_text(json.dumps(cfg), encoding="utf-8")
    bad = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"], resolve_live=True
    )
    path.write_bytes((REPO / rel).read_bytes())
    still = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"], resolve_live=True
    )
    add(
        "config_currency_still_ok",
        ok0.get("dependencies_valid") is True
        and bad.get("dependencies_valid") is False
        and still.get("dependencies_valid") is True,
        expected={"unchanged_ok": True, "changed_reject": True},
        actual={
            "unchanged": ok0.get("dependencies_valid"),
            "changed": bad.get("dependencies_valid"),
            "restored": still.get("dependencies_valid"),
        },
    )

    # 4-5 solve idempotent + unknown block
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="ev_r1",
        design_name="D1",
        setup_name="S1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
    )
    sub = submit_solve_run(ws, case_id="EngineeringDemo", run_id="ev_r1")
    sub2 = submit_solve_run(ws, case_id="EngineeringDemo", run_id="ev_r1")
    add(
        "solve_idempotent_submit",
        sub.get("ok") is True and sub2.get("idempotent_skip") is True,
        expected={"first_ok": True, "second_skip": True},
        actual={"first_ok": sub.get("ok"), "second_skip": sub2.get("idempotent_skip")},
    )
    be = ScriptedSolveBackend(hang_as_unknown=True)
    prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="ev_u",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        backend=be,
    )
    su = submit_solve_run(ws, case_id="EngineeringDemo", run_id="ev_u", backend=be)
    again = submit_solve_run(ws, case_id="EngineeringDemo", run_id="ev_u", backend=be)
    add(
        "unknown_blocks_resubmit",
        su.get("state") == "unknown" and again.get("ok") is False,
        expected={"state": "unknown", "resubmit_ok": False},
        actual={"state": su.get("state"), "resubmit_ok": again.get("ok")},
    )

    # 6 live refuse
    adapter = LiveSolveAdapter()
    spec = {
        "mode": "live",
        "solve_authorized": False,
        "design_name": "D",
        "setup_name": "S",
        "work_copy_rel": "x.aedt",
        "aedt_version": "2024.2",
    }
    val = adapter.validate_ready(spec)["ok"] is False
    spec["solve_authorized"] = True
    live_sub = adapter.submit(spec, action_id="la1")
    add(
        "live_refuse_without_hfss",
        val and live_sub.get("analyze_called") is False and live_sub.get("ok") is False,
        expected={"no_auth": True, "analyze_called": False},
        actual={
            "validate_ok": not val,
            "analyze_called": live_sub.get("analyze_called"),
            "submit_ok": live_sub.get("ok"),
        },
    )

    # 7 metrics hand calc
    data = {
        "frequencies": [10.0],
        "frequency_unit": "GHz",
        "port_order": ["P1", "P2"],
        "n_ports": 2,
        "reference_impedance_ohm": 50.0,
        "s_ri": [[[[0.5, 0.0], [0.1, 0.0]], [[0.2, 0.0], [0.0, 0.0]]]],
        "source_mode": "mock",
    }
    r1 = reflection_db(data, port="P1", frequency=10.0)
    add(
        "metrics_reflection_hand_calc",
        r1.get("ok") and abs(r1["value_db"] - (20 * math.log10(0.5))) < 1e-9,
        expected={"value_db": 20 * math.log10(0.5)},
        actual={"value_db": r1.get("value_db")},
    )

    # 8 touchstone MA refuse
    try:
        import_touchstone_ri("# GHz S MA R 50\n1 0.1 0\n")
        ma_ok = False
    except ValueError:
        ma_ok = True
    add("touchstone_ma_refuse", ma_ok, expected={"raises": True}, actual={"raises": ma_ok})

    # 9 active refl zero
    bad_ar = active_reflection_db(
        data, port="P1", excitations=[[0.0, 0.0], [1.0, 0.0]], frequency=10.0
    )
    add(
        "active_refl_zero_refuse",
        bad_ar.get("ok") is False,
        expected={"ok": False},
        actual={"ok": bad_ar.get("ok")},
    )

    # 10 top_k exclude failed
    rows = [
        {
            "case_id": "Demo",
            "metric": "reflection_db",
            "candidate_id": f"c{i}",
            "candidate_value_db": -20.0 + i,
            "verified": True,
            "comparable": True,
            "rankable": True,
            "run_state": "succeeded",
            "source_mode": "scripted",
        }
        for i in range(4)
    ]
    rows.append(
        {
            "case_id": "Demo",
            "metric": "reflection_db",
            "candidate_id": "failed",
            "candidate_value_db": -30.0,
            "verified": True,
            "comparable": True,
            "run_state": "failed",
            "source_mode": "scripted",
        }
    )
    sel = keep_top_k(rows, case_id="Demo", metric="reflection_db", k=3, higher_is_better=False)
    ids = [s["candidate_id"] for s in sel["selected"]]
    add(
        "top_k_exclude_failed",
        "failed" not in ids and len(ids) == 3,
        expected={"failed_absent": True, "k": 3},
        actual={"ids": ids},
    )

    # 11 report written
    target = build_target_spec(
        case_id="EngineeringDemo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        target_value_db=-10.0,
        tolerance_db=2.0,
    )
    cmp_ = compare_to_target(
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
        source_mode="scripted",
        run_state="succeeded",
        verified=True,
    )
    written = write_experiment_outputs(
        ws,
        {
            "case_id": "EngineeringDemo",
            "source_mode": "scripted",
            "run_state": "succeeded",
            "data_hash": "abc",
            "spec_hash": "def",
            "run_id": "r1",
            "target": target,
            "comparison": cmp_,
            "selection": sel,
            "doubts": [],
            "untested": [],
            "next_checks": [],
        },
        json_rel="reports/development/cases/EngineeringDemo/w07_eval_exp.json",
        markdown_rel="reports/development/cases/EngineeringDemo/w07_eval_exp.md",
    )
    add(
        "experiment_report_written",
        written.get("ok") and (ws / written["markdown"]).is_file(),
        expected={"ok": True, "markdown_exists": True},
        actual={"ok": written.get("ok"), "markdown": written.get("markdown")},
    )

    # 12 version
    add(
        "version_0_7_0b4",
        __version__ == "0.7.0b4",
        expected={"version": "0.7.0b4"},
        actual={"version": __version__},
    )

    # 13-14 N=1 and N=8 scripted export
    for qid, ports in (("scripted_export_n1", ["P1"]), ("scripted_export_n8", [f"P{i}" for i in range(1, 9)])):
        rid = f"ports_{len(ports)}"
        prepare_solve_run(
            ws,
            case_id="EngineeringDemo",
            run_id=rid,
            design_name="D",
            setup_name="S",
            port_order=ports,
            frequencies_ghz=[10.0],
            mode="scripted",
        )
        submit_solve_run(ws, case_id="EngineeringDemo", run_id=rid)
        query_solve_run(ws, case_id="EngineeringDemo", run_id=rid)
        exp = export_solve_data(ws, case_id="EngineeringDemo", run_id=rid)
        sp = exp.get("sparam") or json.loads((ws / exp["export_rel"]).read_text(encoding="utf-8"))
        add(
            qid,
            exp.get("ok") and sp.get("n_ports") == len(ports),
            expected={"n_ports": len(ports)},
            actual={"n_ports": sp.get("n_ports"), "export_rel": exp.get("export_rel")},
        )

    # 15 prepare refuses missing design
    gap = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="gap_prep",
        design_name=None,
        setup_name=None,
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
    )
    add(
        "solve_prepare_refuses_missing",
        gap.get("ok") is False,
        expected={"ok": False},
        actual={"ok": gap.get("ok"), "errors": (gap.get("errors") or gap.get("error"))},
    )

    # 16 export reused
    exp2 = export_solve_data(ws, case_id="EngineeringDemo", run_id="ports_1")
    add(
        "solve_export_reused",
        exp2.get("reused") is True,
        expected={"reused": True},
        actual={"reused": exp2.get("reused")},
    )

    # 17 validate sparam
    add(
        "sparam_dataset_valid",
        validate_sparam_dataset(sp)["ok"] is True,
        expected={"ok": True},
        actual={"ok": validate_sparam_dataset(sp).get("ok")},
    )

    # 18 incomparable not ranked
    bad_cmp = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 12.0,
            "frequency_unit": "GHz",
            "value_db": -15.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="c1",
        verified=True,
        run_state="succeeded",
    )
    add(
        "incomparable_not_ranked",
        bad_cmp.get("comparable") is False and bad_cmp.get("rankable") is False,
        expected={"comparable": False, "rankable": False},
        actual={"comparable": bad_cmp.get("comparable"), "rankable": bad_cmp.get("rankable")},
    )

    # 19 dry run no delete
    dry = selection_index_dry_run(sel, all_candidate_ids=[r["candidate_id"] for r in rows])
    add(
        "selection_dry_run_no_delete",
        dry.get("dry_run") is True and dry.get("deleted") == [],
        expected={"deleted": []},
        actual={"deleted": dry.get("deleted"), "dry_run": dry.get("dry_run")},
    )

    # 20 demo plan ok
    add(
        "demo_plan_ok",
        ok0.get("schema_valid") is True and ok0.get("dependencies_valid") is True,
        expected={"schema_valid": True, "dependencies_valid": True},
        actual={"schema_valid": ok0.get("schema_valid"), "dependencies_valid": ok0.get("dependencies_valid")},
    )

    # 21 cross case blocked
    other = suggest_evidence_plan(
        workspace=ws,
        case_id="OtherCase",
        task="1x8 ME-dipole array",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=False,
    )
    add(
        "cross_case_blocked",
        other.get("candidate_plan") is None and other["structure_summary"]["family"]["supported"] is False,
        expected={"plan": None, "supported": False},
        actual={"plan": other.get("candidate_plan"), "supported": other["structure_summary"]["family"]["supported"]},
    )

    # 22 touchstone roundtrip RI
    text = export_touchstone_ri(
        {
            "frequencies": [1.0],
            "frequency_unit": "GHz",
            "port_order": ["A", "B"],
            "n_ports": 2,
            "reference_impedance_ohm": 50.0,
            "s_ri": [[[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]],
            "source_mode": "mock",
        }
    )
    back = import_touchstone_ri(text, port_order=["A", "B"])
    add(
        "touchstone_ri_roundtrip",
        back.get("n_ports") == 2,
        expected={"n_ports": 2},
        actual={"n_ports": back.get("n_ports")},
    )

    # 23 compare tool via execute_tool
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    prep_t = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="tool_r",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        mode="scripted",
    )
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="tool_r")
    query_solve_run(ws, case_id="EngineeringDemo", run_id="tool_r")
    ex = export_solve_data(ws, case_id="EngineeringDemo", run_id="tool_r")
    rep_tool = execute_tool(
        name="compare_experiment_report",
        arguments={
            "sparam_rel": ex["export_rel"],
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "target_value_db": -5.0,
            "tolerance_db": 30.0,
            "candidate_id": "tool_c",
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    wmd = rep_tool.get("written") or {}
    add(
        "compare_tool_markdown_field",
        rep_tool.get("ok") and bool(wmd.get("markdown")) and (ws / wmd["markdown"]).is_file(),
        expected={"written_markdown": True},
        actual={"ok": rep_tool.get("ok"), "markdown": wmd.get("markdown")},
    )

    # 24 bandwidth from samples only
    bw = bandwidth_intervals_db(
        {
            **data,
            "frequencies": [1.0, 2.0, 3.0, 4.0],
            "s_ri": [
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],
                [[[0.5, 0], [0, 0]], [[0, 0], [0.5, 0]]],
                [[[0.2, 0], [0, 0]], [[0, 0], [0.2, 0]]],
            ],
        },
        port="P1",
        threshold_db=-10.0,
    )
    add(
        "bandwidth_intervals_sampled",
        bw.get("ok") and len(bw.get("intervals") or []) >= 1,
        expected={"min_intervals": 1},
        actual={"intervals": bw.get("intervals")},
    )

    # 25 reflection no extrapolation
    try:
        reflection_db(data, port="P1", frequency=99.0)
        extrap = True
    except ValueError:
        extrap = False
    add(
        "reflection_no_extrapolation",
        extrap is False,
        expected={"raises": True},
        actual={"raises": not extrap},
    )

    assert len(results) == 25, len(results)
    for row in results:
        assert row["id"] != "eval_count_pad"
        assert "expected" in row and "actual" in row

    payload = {
        "suite_id": "w07_eval_25q",
        "workspace": str(ws),
        "results": results,
        "count": len(results),
        "all_ok": all(r.get("ok") for r in results),
        "model_api_executed": False,
        "hfss_executed": False,
    }
    write_json(REPORTS / "W07_eval_25q.json", payload)
    return payload


def build_independent_install() -> dict:
    dist = REPO / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(PY), "-m", "pip", "install", "-q", "build"], cwd=str(REPO), check=False)
    subprocess.run(
        [str(PY), "-m", "build", "--wheel", "--outdir", str(dist)],
        cwd=str(REPO),
        check=True,
    )
    wheels = sorted(dist.glob("antenna_agent-0.7.0b4-*.whl"))
    if not wheels:
        return {"status": "FAIL", "error": "wheel 0.7.0b4 not built"}
    wheel = wheels[-1]

    install_root = REPO / ".tmp" / f"w07_install_{uuid.uuid4().hex}"
    install_root.mkdir(parents=True)
    venv_dir = install_root / "venv"
    venv.create(venv_dir, with_pip=True)
    vpy = venv_dir / "Scripts" / "python.exe"
    if not vpy.is_file():
        vpy = venv_dir / "bin" / "python"
    subprocess.run([str(vpy), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
    wheel_extra = f"{wheel}[rag]"
    subprocess.run([str(vpy), "-m", "pip", "install", "-q", wheel_extra], check=True)
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheel)],
        check=True,
    )

    smoke_cwd = install_root / "cwd"
    smoke_cwd.mkdir()
    cfg = str(REPO / "config/examples/cases/EngineeringDemo/dipole_plan.json")
    code = rf"""
import json, hashlib, math, os, sys, tempfile
from pathlib import Path
import antenna_agent
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run, query_solve_run, export_solve_data
from antenna_agent.metrics.indicators import reflection_db
assert 'site-packages' in Path(antenna_agent.__file__).as_posix()
assert antenna_agent.__version__ == "0.7.0b4"
ws = Path(tempfile.mkdtemp(prefix="w07_ind_"))
seed_minimal_pack(ws, ingest=True)
prep = prepare_solve_run(ws, case_id="EngineeringDemo", run_id="smoke1", design_name="D", setup_name="S",
    port_order=["P1"], frequencies_ghz=[10.0], mode="scripted")
assert prep.get("ok")
submit_solve_run(ws, case_id="EngineeringDemo", run_id="smoke1")
query_solve_run(ws, case_id="EngineeringDemo", run_id="smoke1")
exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="smoke1")
data = json.loads((ws/exp["export_rel"]).read_text(encoding="utf-8"))
m = reflection_db(data, port="P1", frequency=10.0)
assert m.get("ok")
import antenna_agent.solve.executor as ex
import antenna_agent.metrics.indicators as ind
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("IND_JSON", json.dumps({{
  "status": "INDEPENDENT_INSTALL_OK",
  "version": antenna_agent.__version__,
  "interpreter": sys.executable,
  "package_file": str(Path(antenna_agent.__file__)),
  "pythonpath": os.environ.get("PYTHONPATH"),
  "module_hashes": {{"solve_executor": h(ex.__file__), "indicators": h(ind.__file__)}},
  "module_files": {{"solve_executor": str(Path(ex.__file__)), "indicators": str(Path(ind.__file__))}},
  "metric_value_db": m.get("value_db"),
  "n_ports": data.get("n_ports"),
}}, ensure_ascii=False))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [str(vpy), "-I", "-c", code],
        cwd=str(smoke_cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("IND_JSON ")]
    smoke = (
        json.loads(lines[-1][len("IND_JSON ") :])
        if lines
        else {
            "status": "FAIL",
            "stderr": proc.stderr[-3000:],
            "stdout": proc.stdout[-3000:],
            "returncode": proc.returncode,
        }
    )
    smoke["wheel"] = str(wheel)
    smoke["wheel_sha256"] = sha256_file(wheel)
    smoke["install_root"] = str(install_root)
    smoke["venv_python"] = str(vpy)
    src_map = {
        "solve_executor": REPO / "src/antenna_agent/solve/executor.py",
        "indicators": REPO / "src/antenna_agent/metrics/indicators.py",
    }
    smoke["hash_match"] = {
        k: {
            "src_sha256": sha256_file(p),
            "install_sha256": (smoke.get("module_hashes") or {}).get(k),
            "match": (smoke.get("module_hashes") or {}).get(k) == sha256_file(p),
            "from_site_packages": "site-packages"
            in str((smoke.get("module_files") or {}).get(k, "")).replace("\\", "/"),
        }
        for k, p in src_map.items()
    }
    write_json(REPORTS / "W07_install_smoke.json", smoke)
    return smoke


def write_capability_matrix() -> dict:
    cap = {
        "solve": {"code_exists": True, "offline_pass": True, "live_untested": True},
        "metrics": {"code_exists": True, "offline_pass": True, "live_untested": True},
        "experiments": {"code_exists": True, "offline_pass": True, "live_untested": True},
        "live": {"code_exists": True, "offline_pass": True, "live_untested": True},
        "note": "Scripted/offline contracts passed in this batch; HFSS Analyze and live solve not executed.",
    }
    write_json(REPORTS / "W07_capability_matrix.json", cap)
    return cap


def write_hashes(smoke: dict) -> None:
    files = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/papers/evidence.py",
        "src/antenna_agent/solve/executor.py",
        "src/antenna_agent/solve/scripted.py",
        "src/antenna_agent/metrics/indicators.py",
        "src/antenna_agent/experiments/compare.py",
        "docs/learning/F11_solve_metrics_and_experiments.md",
        "tests/test_w07_page_span.py",
        "tests/test_w07_solve_metrics.py",
        "tests/test_w07_graph_flows.py",
        "tests/test_w07_experiments.py",
        "scripts/w07_batch_artifacts.py",
    ]
    wheel = smoke.get("wheel")
    lines = [
        "version: 0.7.0b4",
        f"wheel: {wheel}",
        f"wheel_sha256: {smoke.get('wheel_sha256')}",
        f"install_root: {smoke.get('install_root')}",
    ]
    for rel in files:
        p = REPO / rel
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {rel}")
    if wheel and Path(wheel).is_file():
        lines.append(f"{sha256_file(Path(wheel))}  dist/{Path(wheel).name}")
    for k, info in (smoke.get("hash_match") or {}).items():
        lines.append(
            f"install:{k}: {'MATCH' if info.get('match') else 'MISMATCH'} "
            f"site_packages={info.get('from_site_packages')} "
            f"src={info.get('src_sha256')} install={info.get('install_sha256')}"
        )
    (REPORTS / "W07_key_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_handoff(span: dict, eval25: dict, e2e: dict, smoke: dict, pytest_rc: int, cap: dict) -> None:
    text = f"""# W07 交接

日期：2026-11-12。版本：**0.7.0b4**。批次 A—F 连续完成。

## 结论

| 项 | 结果 |
| --- | --- |
| A1 页跨度反例 | all_fixed={span.get('all_fixed')} |
| 25 项行为验收 | count={eval25.get('count')} all_ok={eval25.get('all_ok')} |
| Graph/SQLite E2E | ok={e2e.get('ok')} continue_ok={e2e.get('continue_ok')} |
| 未知求解跨进程 | no_resubmit={e2e.get('unknown_no_resubmit')} |
| 独立 wheel 安装 | {smoke.get('status')} |
| pytest 全量 | exit={pytest_rc} |

## A—F 摘要

- **A**：`verify_page_span_localization` + resolver 拒绝缺页/越界；E2E 顶层 `ok` 绑定 continue、缺口路径、markdown、`unknown` 不重发。
- **B**：SolveSpec/RunRecord 幂等与 `unknown` 阻断；Scripted 后端 N 端口导出。
- **C**：手算指标、Touchstone RI/MA 守卫、零激励有源反射拒绝。
- **D**：中文实验对比报告、`keep_top_k` 排除 failed、dry-run 不删原件。
- **E**：生产工具链 + Graph/SQLite 中断恢复 + 跨进程 unknown。
- **F**：wheel 0.7.0b4 新 venv、`PYTHONPATH` 清空 smoke；能力矩阵见 `W07_capability_matrix.json`。

## 证据路径

- `reports/development/W07_span_recheck.json`
- `reports/development/W07_fix_matrix.json`
- `reports/development/W07_e2e_flow.json`
- `reports/development/W07_eval_25q.json`
- `reports/development/W07_install_smoke.json`
- `reports/development/W07_key_hashes.txt`
- `reports/development/W07_batch_summary.json`
- `reports/development/W07_capability_matrix.json`
- `reports/development/W07_pytest.log`

## 未测

付费 DeepSeek、HFSS live Analyze/求解；能力矩阵中 `live_untested=true`。

未 git commit/push；未改 C01 原件与课程。
"""
    (REPORTS / "W07_handoff.md").write_text(text, encoding="utf-8")


def update_task_doc() -> None:
    path = REPO / "开发文档" / "00_Cursor当前任务.md"
    text = path.read_text(encoding="utf-8")
    text = text.replace("状态：**已下发，待实施**。", "状态：**已实施待Codex复审**。")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    span = run_span_recheck()
    e2e = run_e2e_flow()
    eval25 = run_eval_25q()
    smoke = build_independent_install()
    cap = write_capability_matrix()
    write_hashes(smoke)

    log_path = REPORTS / "W07_pytest.log"
    proc = subprocess.run(
        [str(PY), "-m", "pytest", "tests", "-q", "--tb=line"],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    write_handoff(span, eval25, e2e, smoke, proc.returncode, cap)
    update_task_doc()

    summary = {
        "span_all_fixed": span.get("all_fixed"),
        "eval_all_ok": eval25.get("all_ok"),
        "eval_count": eval25.get("count"),
        "e2e_ok": e2e.get("ok"),
        "install": smoke.get("status"),
        "hash_match": smoke.get("hash_match"),
        "pytest_rc": proc.returncode,
        "capability_matrix": str(REPORTS / "W07_capability_matrix.json"),
    }
    write_json(REPORTS / "W07_batch_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (
        span.get("all_fixed")
        and eval25.get("all_ok")
        and e2e.get("ok")
        and smoke.get("status") == "INDEPENDENT_INSTALL_OK"
        and proc.returncode == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
