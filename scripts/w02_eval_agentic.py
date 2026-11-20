#!/usr/bin/env python3
"""Compare two-step RAG vs Agentic RAG on the same ≥12-question synthetic set.

Mock/scripted model paths measure contracts (tool counts, stops, citations),
not real DeepSeek semantic accuracy. Writes only under a unique eval child dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.agent.mock_model import (
    ScriptedModelAdapter,
    conflict_interrupt_script,
    default_two_search_script,
    illegal_tool_script,
    no_answer_script,
)
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)
from antenna_agent.rag.generate import MockGenerator, two_step_rag
from antenna_agent.rag.keyword import keyword_search


def _seed_case(ws: Path, repo_cases: Path, case_id: str) -> None:
    src = repo_cases / case_id / "paper_en.txt"
    rel = f"config/examples/cases/{case_id}/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    cn = repo_cases / case_id / "paper_zh.txt"
    if cn.is_file():
        dest_zh = ws / f"config/examples/cases/{case_id}/paper_zh.txt"
        dest_zh.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cn, dest_zh)
        pages_zh = load_text_pages(
            ws,
            f"config/examples/cases/{case_id}/paper_zh.txt",
            case_id=case_id,
            doc_id=f"{case_id}_zh",
        )
        chunks_zh = chunk_pages(pages_zh)
        write_chunk_manifest_safe(
            workspace=ws,
            chunks=chunks_zh,
            registered_inputs=[dest_zh],
            case_id=case_id,
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    pages = load_text_pages(ws, rel, case_id=case_id, doc_id=f"{case_id}_en")
    chunks = chunk_pages(pages)
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunks,
        registered_inputs=[dest],
        case_id=case_id,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )


def _load_chunks(ws: Path, case_id: str):
    from antenna_agent.rag.documents import current_pointer_relative, load_chunks_json
    from antenna_agent.paths import resolve_under_workspace

    pointer = resolve_under_workspace(ws, current_pointer_relative(case_id))
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    path = resolve_under_workspace(ws, meta["manifest_rel"])
    return [c for c in load_chunks_json(path) if c.case_id == case_id]


def _script_for_question(q: dict[str, Any]):
    qtype = q.get("type")
    if qtype == "no_answer":
        return no_answer_script()
    if qtype == "conflict":
        return conflict_interrupt_script()
    if qtype == "cross_case_trap":
        return default_two_search_script()
    return default_two_search_script()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--repo-cases", required=True)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    parent = Path(args.workspace)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eval_root = parent / f"eval_w02_{stamp}_{uuid.uuid4().hex[:8]}"
    eval_root.mkdir(parents=True, exist_ok=False)
    repo_cases = Path(args.repo_cases)
    qpath = Path(args.questions) if args.questions else repo_cases / "eval_questions.json"
    questions = json.loads(qpath.read_text(encoding="utf-8"))
    assert len(questions) >= 12, "need at least 12 questions"

    for case_id in sorted({q["case_id"] for q in questions}):
        _seed_case(eval_root, repo_cases, case_id)

    rows: list[dict[str, Any]] = []
    for q in questions:
        case_id = q["case_id"]
        question = q["question"]
        chunks = _load_chunks(eval_root, case_id)
        t0 = time.perf_counter()
        hits = keyword_search(chunks, question, case_id=case_id, top_k=5)
        two = two_step_rag(
            question=question,
            hits=hits,
            generator=MockGenerator(),
        )
        two_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        script = _script_for_question(q)
        agent_report, agent_code = run_agent(
            workspace=eval_root,
            case_id=case_id,
            question=question,
            mode="mock",
            thread_id=f"eval_{q['id']}",
            scripted_adapter=ScriptedModelAdapter(script=script),
            enable_interrupt_on_conflict=(q.get("type") == "conflict"),
            max_model_requests=6,
            max_tool_calls=8,
        )
        if agent_report.get("status") == "interrupted" and q.get("type") == "conflict":
            agent_report, agent_code = resume_agent(
                workspace=eval_root,
                thread_id=f"eval_{q['id']}",
                case_id=case_id,
                decision={"chosen": "0.85 mm"},
                scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
            )
        agent_ms = (time.perf_counter() - t1) * 1000

        # Illegal-tool sibling for one question id.
        illegal_note = None
        if q["id"] == "q04":
            illegal_report, _ = run_agent(
                workspace=eval_root,
                case_id=case_id,
                question="illegal probe",
                mode="mock",
                thread_id=f"eval_{q['id']}_illegal",
                scripted_adapter=ScriptedModelAdapter(script=illegal_tool_script()),
                enable_interrupt_on_conflict=False,
            )
            illegal_note = {
                "status": illegal_report.get("status"),
                "stop_reason": illegal_report.get("stop_reason"),
            }

        expected_stop = {
            "no_answer": "no_progress",
            "conflict": None,  # interrupt then resume → finished/needs_evidence
            "cross_case_trap": None,
        }.get(q.get("type"))
        methods = []
        queries = []
        for action in (agent_report.get("action_results") or {}).values():
            if not isinstance(action, dict):
                continue
            if action.get("method"):
                methods.append(action.get("method"))
            if action.get("query"):
                queries.append(action.get("query"))
        citations = agent_report.get("citations") or []
        citation_checks = []
        for cite in citations:
            if not isinstance(cite, dict):
                citation_checks.append({"ok": False, "reason": "not_object"})
                continue
            eid = cite.get("evidence_id")
            citation_checks.append(
                {
                    "evidence_id": eid,
                    "in_evidence_ids": eid in (agent_report.get("evidence_ids") or []),
                    "has_page": cite.get("page") is not None,
                    "case_id": cite.get("case_id"),
                }
            )

        # Budget isolation: tiny context must fail visibly (not silent ignore).
        budget_isolation = None
        if q["id"] == "q01":
            budget_report, _ = run_agent(
                workspace=eval_root,
                case_id=case_id,
                question=question,
                mode="mock",
                thread_id=f"eval_{q['id']}_budget",
                scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
                enable_interrupt_on_conflict=False,
                max_context_chars=8,
                max_model_requests=4,
            )
            budget_isolation = {
                "stop_reason": budget_report.get("stop_reason"),
                "status": budget_report.get("status"),
                "assert_failed_visible": budget_report.get("stop_reason") == "max_context_chars",
            }

        # Version/identity isolation: wrong expected_identity_key must refuse on vector path.
        version_isolation = None
        if q["id"] == "q07":
            from antenna_agent.agent.mock_model import vector_then_finish_script

            try:
                bad, bad_code = run_agent(
                    workspace=eval_root,
                    case_id=case_id,
                    question=question,
                    mode="mock",
                    thread_id=f"eval_{q['id']}_bad_identity",
                    scripted_adapter=ScriptedModelAdapter(script=vector_then_finish_script()),
                    enable_interrupt_on_conflict=False,
                    allow_vector=True,
                    collection_name="nonexistent_collection",
                    expected_identity_key="deliberately_wrong_identity",
                    embedder=object(),
                )
                methods = [
                    a.get("method")
                    for a in (bad.get("action_results") or {}).values()
                    if isinstance(a, dict)
                ]
                tool_errors = [
                    a.get("error") or a.get("error_type")
                    for a in (bad.get("action_results") or {}).values()
                    if isinstance(a, dict) and (a.get("ok") is False or a.get("error"))
                ]
                failed_visible = bool(tool_errors) or bad.get("status") in {
                    "failed",
                    "needs_evidence",
                    "budget_exhausted",
                }
                version_isolation = {
                    "status": bad.get("status"),
                    "errors": bad.get("errors"),
                    "tool_errors": tool_errors,
                    "methods": methods,
                    "exit_code": bad_code,
                    "assert_failed_visible": failed_visible,
                    "note": "wrong identity/collection on vector_search must not silently succeed",
                }
            except Exception as exc:  # noqa: BLE001
                version_isolation = {
                    "raised": type(exc).__name__,
                    "message": str(exc)[:200],
                    "assert_failed_visible": True,
                }

        rows.append(
            {
                "id": q["id"],
                "case_id": case_id,
                "type": q.get("type"),
                "question": question,
                "expected_termination": expected_stop or q.get("type"),
                "two_step": {
                    "answer_status": two.get("answer_status"),
                    "citations": len(two.get("citations") or []),
                    "context_chars": sum(len(h.text) for h in hits),
                    "elapsed_ms": round(two_ms, 2),
                    "path": "keyword+MockGenerator",
                    "queries": [question],
                    "methods": ["keyword"],
                },
                "agentic": {
                    "status": agent_report.get("status"),
                    "answer_status": agent_report.get("answer_status"),
                    "stop_reason": agent_report.get("stop_reason"),
                    "actual_termination": agent_report.get("stop_reason")
                    or agent_report.get("status"),
                    "model_requests": agent_report.get("model_requests"),
                    "tool_calls": agent_report.get("tool_calls"),
                    "http_attempts": agent_report.get("http_attempts"),
                    "citations": len(citations),
                    "citation_checks": citation_checks,
                    "evidence_ids": list(agent_report.get("evidence_ids") or []),
                    "queries": queries or list(agent_report.get("seen_queries") or []),
                    "methods": methods,
                    "context_chars_bound": agent_report.get("max_context_chars"),
                    "usage_unknown": bool(agent_report.get("usage_unknown")),
                    "elapsed_ms": round(agent_ms, 2),
                    "exit_code": agent_code,
                    "model_api_executed": agent_report.get("model_api_executed"),
                    "path": "ScriptedModelAdapter+tools",
                    "token_usage_unknown": True,
                    "note": "mock contract path; not real DeepSeek accuracy",
                },
                "budget_isolation": budget_isolation,
                "version_isolation": version_isolation,
                "illegal_sibling": illegal_note,
            }
        )

    report = {
        "eval": "w02_two_step_vs_agentic",
        "question_count": len(rows),
        "workspace": str(eval_root),
        "deepseek_live_executed": False,
        "hfss_executed": False,
        "model_api_executed": False,
        "rows": rows,
    }
    out = Path(args.report) if args.report else eval_root / "w02_eval_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), "questions": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
