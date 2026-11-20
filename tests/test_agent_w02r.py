"""W02-R regressions converted from Codex probes W02-01..08 plus sibling cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.mock_model import ScriptedModelAdapter, conflict_interrupt_script
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.agent.tools import execute_tool, ToolContext, validate_tool_arguments
from antenna_agent.llm.client import DeepSeekClient
from antenna_agent.llm.config import load_deepseek_config
from antenna_agent.llm.errors import LLMRateLimitError
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"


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


def _assistant_with_tools(tool_calls: list[dict], *, finish_reason: str = "tool_calls") -> dict:
    return {
        "id": "chatcmpl_test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "model": "deepseek-flash",
    }


def test_w02_01_http_budget_cap_blocks_retry_after_429(make_workspace) -> None:
    """Cap=1: 429 must not send a second HTTP request."""
    ws = make_workspace(name="w02r01", seed_examples=False)
    _seed_case(ws, "case_alpha")
    transport = ScriptedTransport(
        responses=[
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(
                status_code=200,
                headers={},
                body=json.dumps(
                    _assistant_with_tools(
                        [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "finish_needs_evidence",
                                    "arguments": json.dumps({"reason": "stop"}),
                                },
                            }
                        ]
                    )
                ).encode("utf-8"),
            ),
        ]
    )
    client = DeepSeekClient(
        load_deepseek_config(REPO / "config" / "examples" / "deepseek.example.json"),
        transport=transport,
        api_key="test-key-not-real",
    )
    # Direct client path with remaining=1
    with pytest.raises(LLMRateLimitError):
        client.chat_completions(
            messages=[{"role": "user", "content": "hi"}],
            remaining_http_attempts=1,
        )
    assert client.request_count == 1

    # Graph live path: max_model_requests=1 implies max_http=1
    transport2 = ScriptedTransport(
        responses=[
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
        ]
    )
    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="budget",
        mode="live",
        thread_id="thr_w02_01",
        transport=transport2,
        api_key="test-key-not-real",
        max_model_requests=1,
        max_http_attempts=1,
        enable_interrupt_on_conflict=False,
    )
    assert report.get("http_attempts") == 1
    assert report.get("status") in {"failed", "budget_exhausted"}
    assert len(transport2.calls) == 1


def test_w02_02_repeat_hits_do_not_reset_no_progress(make_workspace) -> None:
    ws = make_workspace(name="w02r02", seed_examples=False)
    _seed_case(ws, "case_alpha")

    def same_search(_state):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_rep_{_state.get('model_requests')}",
                    "type": "function",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps({"query": "length_demo", "top_k": 3}),
                    },
                }
            ],
        }

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="repeat",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(
            script=[same_search, same_search, same_search, same_search, same_search]
        ),
        enable_interrupt_on_conflict=False,
        max_model_requests=5,
        max_no_progress=2,
        max_tool_calls=10,
        max_graph_steps=20,
    )
    assert len(set(report.get("evidence_ids") or [])) <= 3
    assert report.get("stop_reason") == "no_progress"
    assert int(report.get("no_progress_count") or 0) >= 2
    assert report.get("status") == "needs_evidence"


def test_w02_03_resume_omit_config_still_rehashes(make_workspace) -> None:
    ws = make_workspace(name="w02r03", seed_examples=True)
    _seed_case(ws, "case_beta")
    cfg_rel = "config/examples/config.example.json"
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        config=cfg_rel,
        mode="mock",
        thread_id="thr_w02_03",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"
    path = ws / cfg_rel
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["design_name"] = "mutated-after-interrupt"
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(PathSafetyError, match="config_hash"):
        resume_agent(
            workspace=ws,
            thread_id="thr_w02_03",
            case_id="case_beta",
            decision={"chosen": "0.85 mm"},
            # omit config — must still re-hash stored config_rel
            scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        )


def test_w02_04_duplicate_run_refuses_reset(make_workspace) -> None:
    ws = make_workspace(name="w02r04", seed_examples=False)
    _seed_case(ws, "case_alpha")

    def one_finish(_state):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "f1",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps({"reason": "done"}),
                    },
                }
            ],
        }

    first, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="once",
        mode="mock",
        thread_id="thr_w02_04",
        scripted_adapter=ScriptedModelAdapter(script=[one_finish]),
        enable_interrupt_on_conflict=False,
        max_model_requests=1,
    )
    assert first.get("model_requests") == 1
    second, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="once",
        mode="mock",
        thread_id="thr_w02_04",
        scripted_adapter=ScriptedModelAdapter(script=[one_finish]),
        enable_interrupt_on_conflict=False,
        max_model_requests=1,
    )
    assert code == 2
    assert second.get("stop_reason") == "duplicate_run_rejected"
    assert second.get("model_requests") == 1


def test_w02_05_conflict_before_finish_same_batch(make_workspace) -> None:
    ws = make_workspace(name="w02r05", seed_examples=False)
    _seed_case(ws, "case_beta")

    def search_and_finish(state):
        blocks = state.get("evidence_blocks") or []
        if not blocks:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "s1",
                        "type": "function",
                        "function": {
                            "name": "keyword_search",
                            "arguments": json.dumps(
                                {"query": "length_demo 0.85 0.90", "top_k": 5}
                            ),
                        },
                    },
                    {
                        "id": "f1",
                        "type": "function",
                        "function": {
                            "name": "finish_answer",
                            "arguments": json.dumps(
                                {
                                    "answer": "Use 0.85 mm",
                                    "citations": [{"evidence_id": "placeholder"}],
                                    "answer_status": "answered",
                                }
                            ),
                        },
                    },
                ],
            }
        eid = blocks[0]["evidence_id"]
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "f2",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": "Use 0.85 mm",
                                "citations": [{"evidence_id": eid}],
                                "answer_status": "answered",
                            }
                        ),
                    },
                }
            ],
        }

    # Same-batch: search then finish in one assistant message.
    report, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict batch",
        mode="mock",
        thread_id="thr_w02_05",
        scripted_adapter=ScriptedModelAdapter(
            script=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "s1",
                            "type": "function",
                            "function": {
                                "name": "keyword_search",
                                "arguments": json.dumps(
                                    {"query": "length_demo 0.85 0.90", "top_k": 5}
                                ),
                            },
                        },
                        {
                            "id": "f1",
                            "type": "function",
                            "function": {
                                "name": "finish_answer",
                                "arguments": json.dumps(
                                    {
                                        "answer": "Use 0.85 mm",
                                        "citations": [{"evidence_id": "will_be_checked"}],
                                        "answer_status": "answered",
                                    }
                                ),
                            },
                        },
                    ],
                }
            ]
        ),
        enable_interrupt_on_conflict=True,
    )
    assert report["status"] == "interrupted"
    assert report.get("interrupt_payload")
    assert report.get("answer_status") != "answered"


def test_w02_06_schema_rejects_bool_and_extra(make_workspace) -> None:
    with pytest.raises(ValueError, match="schema validation"):
        validate_tool_arguments("keyword_search", {"query": "x", "top_k": True, "undeclared": 1})
    ws = make_workspace(name="w02r06", seed_examples=False)
    _seed_case(ws, "case_alpha")
    ctx = ToolContext(workspace=ws, case_id="case_alpha")
    # execute_tool also validates
    result = execute_tool(
        name="keyword_search",
        arguments={"query": "length_demo", "top_k": True, "undeclared": 1},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert result["ok"] is False
    assert "schema" in (result.get("error") or "").lower() or result.get("error_type") == "execution"


def test_w02_07_decision_injected_into_model_messages(make_workspace) -> None:
    ws = make_workspace(name="w02r07", seed_examples=False)
    _seed_case(ws, "case_beta")
    marker = "UNIQUE_DECISION_MARKER_W02R07"
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        mode="mock",
        thread_id="thr_w02_07",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"

    seen_messages: list[list] = []

    def capture_finish(state):
        seen_messages.append(list(state.get("messages") or []))
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "fin",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps({"reason": "after decision"}),
                    },
                }
            ],
        }

    report, _ = resume_agent(
        workspace=ws,
        thread_id="thr_w02_07",
        case_id="case_beta",
        decision={"chosen": "0.85 mm", "note": marker},
        scripted_adapter=ScriptedModelAdapter(script=[capture_finish]),
    )
    assert report["status"] in {"finished", "needs_evidence"}
    flat = json.dumps(seen_messages, ensure_ascii=False)
    assert marker in flat
    assert "human_decision" in flat


def test_w02_08_null_id_and_length_finish_reason_rejected(make_workspace) -> None:
    ws = make_workspace(name="w02r08", seed_examples=False)
    _seed_case(ws, "case_alpha")
    body = _assistant_with_tools(
        [
            {
                "id": None,
                "type": "function",
                "function": {
                    "name": "finish_needs_evidence",
                    "arguments": json.dumps({"reason": "truncated"}),
                },
            }
        ],
        finish_reason="length",
    )
    transport = ScriptedTransport(
        responses=[
            TransportResponse(status_code=200, headers={}, body=json.dumps(body).encode("utf-8"))
        ]
    )
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="proto",
        mode="live",
        thread_id="thr_w02_08",
        transport=transport,
        api_key="test-key-not-real",
        max_model_requests=2,
        max_http_attempts=2,
        enable_interrupt_on_conflict=False,
    )
    assert report.get("stop_reason") == "protocol_rejected"
    assert report.get("status") == "failed"
    assert report.get("answer_status") != "needs_evidence" or report.get("answer") is None
    assert code == 2


def test_budget_rejects_bool_and_zero_swallowed(make_workspace) -> None:
    from antenna_agent.agent.budget import BudgetError, coalesce_budget, require_positive_int

    with pytest.raises(BudgetError):
        require_positive_int(True, name="max_model_requests")
    with pytest.raises(BudgetError):
        coalesce_budget(0, 8, name="max_model_requests")
