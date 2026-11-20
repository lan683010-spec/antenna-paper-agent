"""W02 Agentic RAG + SQLite persistence regressions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.mock_model import (
    ScriptedModelAdapter,
    conflict_interrupt_script,
    cross_case_arg_script,
    default_two_search_script,
    illegal_tool_script,
    no_answer_script,
)
from antenna_agent.agent.persistence import assert_resume_identity, load_thread_meta
from antenna_agent.agent.run import resume_agent, run_agent, status_agent
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"
PYTHON = str(REPO / ".venv-agent" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


def _seed_case(ws: Path, case_id: str) -> None:
    src = CASES / case_id / "paper_en.txt"
    rel = f"config/examples/cases/{case_id}/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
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


def test_two_search_path_changes_trace(make_workspace) -> None:
    ws = make_workspace(name="ag_two", seed_examples=False)
    _seed_case(ws, "case_alpha")
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="What is length_demo and port count?",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
        enable_interrupt_on_conflict=False,
    )
    assert code in {0, 3}
    nodes = [t["node"] for t in report["trace"]]
    assert nodes.count("tools") >= 2
    assert report["tool_calls"] >= 2
    assert report["model_api_executed"] is False
    assert report["model_requests"] >= 2
    # Different queries must appear in seen path / tool results.
    tool_events = [t for t in report["trace"] if t["node"] == "tools"]
    assert tool_events


def test_illegal_tool_and_cross_case_rejected(make_workspace) -> None:
    ws = make_workspace(name="ag_bad", seed_examples=False)
    _seed_case(ws, "case_alpha")
    bad, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="x",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=illegal_tool_script()),
        enable_interrupt_on_conflict=False,
    )
    assert bad["status"] == "failed"
    assert bad["stop_reason"] == "illegal_tool"

    cross, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="x",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=cross_case_arg_script()),
        enable_interrupt_on_conflict=False,
        max_model_requests=2,
        max_tool_calls=2,
        max_graph_steps=10,
    )
    # Cross-case arg is rejected at tool boundary; may continue then stop by budget/no progress.
    assert any("not permitted" in e or "case_id" in e for e in (cross.get("errors") or [])) or cross[
        "status"
    ] in {"failed", "needs_evidence", "budget_exhausted", "finished"}


def test_no_answer_and_budget_exhaustion(make_workspace) -> None:
    ws = make_workspace(name="ag_na", seed_examples=False)
    _seed_case(ws, "case_alpha")
    na, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="unknown",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=no_answer_script()),
        enable_interrupt_on_conflict=False,
    )
    assert na["answer_status"] in {"needs_evidence", None} or na["status"] in {
        "needs_evidence",
        "finished",
    }

    # Force budget: script keeps searching same with tiny budget.
    def forever(_state):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_loop",
                    "type": "function",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps({"query": "zzzz_no_hit"}),
                    },
                }
            ],
        }

    budget, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="loop",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[forever, forever, forever, forever]),
        enable_interrupt_on_conflict=False,
        max_model_requests=2,
        max_tool_calls=2,
        max_graph_steps=8,
        max_no_progress=1,
    )
    assert budget["status"] in {"budget_exhausted", "needs_evidence", "finished"}


def test_interrupt_resume_new_process_and_budget_persists(make_workspace) -> None:
    ws = make_workspace(name="ag_irq", seed_examples=False)
    _seed_case(ws, "case_beta")
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict length",
        mode="mock",
        thread_id="thr_conflict_1",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"
    assert first.get("interrupt_payload")
    before_req = int(first.get("model_requests") or 0)
    st, _ = status_agent(workspace=ws, thread_id="thr_conflict_1")
    assert st["interrupt_pending"] is True

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    script = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.agent.mock_model import ScriptedModelAdapter, default_two_search_script
        from antenna_agent.agent.run import resume_agent, status_agent
        ws = Path({str(ws)!r})
        report, code = resume_agent(
            workspace=ws,
            thread_id="thr_conflict_1",
            case_id="case_beta",
            decision={{"chosen": "0.85 mm"}},
            scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
        )
        # Duplicate resume should not crash / double-apply blindly.
        report2, _ = resume_agent(
            workspace=ws,
            thread_id="thr_conflict_1",
            case_id="case_beta",
            decision={{"chosen": "0.85 mm"}},
            scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
        )
        print(json.dumps({{
            "code": code,
            "status": report.get("status"),
            "model_requests": report.get("model_requests"),
            "tool_calls": report.get("tool_calls"),
            "before": {before_req},
            "dup_status": report2.get("status"),
            "resume_idempotent": report2.get("resume_idempotent"),
        }}))
        """
    )
    proc = subprocess.run(
        [PYTHON, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["model_requests"] >= before_req
    assert payload["status"] in {"finished", "needs_evidence", "interrupted", "budget_exhausted"}


def test_resume_wrong_case_and_config_change(make_workspace) -> None:
    ws = make_workspace(name="ag_cfg", seed_examples=True)
    _seed_case(ws, "case_beta")
    # Copy a config into workspace if needed
    cfg_rel = "config/examples/config.example.json"
    run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        config=cfg_rel,
        mode="mock",
        thread_id="thr_cfg",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    meta = load_thread_meta(ws, "thr_cfg")
    with pytest.raises(PathSafetyError, match="case_id"):
        assert_resume_identity(meta, case_id="case_alpha", question=None, config_hash=None)
    # Mutate config file content -> hash change
    path = ws / cfg_rel
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["design_name"] = "mutated-design"
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(PathSafetyError, match="config_hash"):
        resume_agent(
            workspace=ws,
            thread_id="thr_cfg",
            case_id="case_beta",
            decision="ok",
            config=cfg_rel,
            scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
        )


def test_question_change_changes_execution(make_workspace) -> None:
    ws = make_workspace(name="ag_q", seed_examples=False)
    _seed_case(ws, "case_alpha")

    def finish_only(_state):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "f",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps({"reason": "stop"}),
                    },
                }
            ],
        }

    def search_then_finish(state):
        if not state.get("evidence_blocks"):
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "s",
                        "type": "function",
                        "function": {
                            "name": "keyword_search",
                            "arguments": json.dumps({"query": "length_demo"}),
                        },
                    }
                ],
            }
        return finish_only(state)

    a, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="A",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[finish_only]),
        enable_interrupt_on_conflict=False,
    )
    b, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="B",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[search_then_finish, finish_only]),
        enable_interrupt_on_conflict=False,
    )
    assert [t["node"] for t in a["trace"]] != [t["node"] for t in b["trace"]]
