"""Offline regressions for Agent anti-waste hints and tool JSON recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import run_agent
from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    LEGACY_SCHEMAS,
    TOOL_SCHEMAS,
    parse_tool_arguments,
)
from antenna_agent.modeling.families import BUILDER_OPERATIONS
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]


def _seed_case(ws: Path) -> None:
    src = REPO / "config/examples/cases/case_alpha/paper_en.txt"
    rel = "config/examples/cases/case_alpha/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    pages = load_text_pages(ws, rel, case_id="case_alpha", doc_id="case_alpha_en")
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunk_pages(pages),
        registered_inputs=[dest],
        case_id="case_alpha",
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )


def _call(call_id: str, name: str, arguments: object) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


def _message(call: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def _finish_from_evidence(state: dict) -> dict:
    block = state["evidence_blocks"][0]
    return _message(
        _call(
            "call_recovered_finish",
            "finish_answer",
            {
                "answer": block["text"].splitlines()[0][:200],
                "citations": [
                    {
                        "evidence_id": block["evidence_id"],
                        "page": block["page"],
                        "case_id": block["case_id"],
                        "doc_id": block["doc_id"],
                    }
                ],
            },
        )
    )


def test_parse_tool_arguments_safe_unwrap_and_diagnostics() -> None:
    assert parse_tool_arguments("\ufeff  \n```json\n{\"query\": \"abc\"}\n```  ") == {
        "query": "abc"
    }
    assert parse_tool_arguments("```\n{\"query\": \"abc\"}\n```") == {"query": "abc"}
    with pytest.raises(ValueError, match="must be an object"):
        parse_tool_arguments("```json\n[1, 2]\n```")
    with pytest.raises(ValueError) as caught:
        parse_tool_arguments('{"query": "abc')
    message = str(caught.value)
    assert "invalid tool arguments JSON" in message
    assert "truncated" in message
    assert "resend a shorter valid JSON object" in message


def test_truncated_json_recovers_next_turn_and_finishes(make_workspace) -> None:
    ws = make_workspace(name="anti_waste_json_recovery", seed_examples=False)
    _seed_case(ws)
    observed: list[dict] = []

    def recover(state: dict) -> dict:
        payload = json.loads(state["messages"][-1]["content"])
        observed.append(payload)
        return _finish_from_evidence(state)

    script = [
        _message(_call("call_search", "search", {"query": "length_demo", "top_k": 3})),
        _message(_call("call_truncated", "finish_answer", '{"answer": "very long...')),
        recover,
    ]
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="Recover from truncated JSON",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=script),
        enable_interrupt_on_conflict=False,
        max_no_progress=2,
    )
    assert code == 0 and report["status"] == "finished"
    assert observed[0]["ok"] is False
    assert observed[0]["error_type"] == "invalid_arguments"
    assert observed[0]["truncated_json"] is True
    assert "Resend a shorter, complete JSON object" in observed[0]["recovery_hint"]
    assert "invalid tool arguments JSON" in observed[0]["error"]


def test_duplicate_and_zero_hit_nudges_preserve_no_progress(make_workspace) -> None:
    ws = make_workspace(name="anti_waste_nudges", seed_examples=False)
    _seed_case(ws)
    observed: list[dict] = []

    def same_search(state: dict) -> dict:
        for message in reversed(state.get("messages") or []):
            if message.get("role") == "tool":
                observed.append(json.loads(message["content"]))
                break
        return _message(
            _call(
                f"call_repeat_{state.get('model_requests')}",
                "search",
                {"query": "length_demo", "top_k": 3},
            )
        )

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="repeat",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[same_search] * 4),
        enable_interrupt_on_conflict=False,
        max_model_requests=5,
        max_no_progress=2,
        max_tool_calls=10,
        max_graph_steps=20,
    )
    assert report["stop_reason"] == "no_progress"
    assert report["status"] == "needs_evidence"
    assert report["no_progress_count"] >= 2
    replay = next(item for item in observed if item.get("idempotent_replay"))
    assert "No new evidence returned" in replay["nudge"]

    zero_observed: list[dict] = []

    def zero_hit(state: dict) -> dict:
        for message in reversed(state.get("messages") or []):
            if message.get("role") == "tool":
                zero_observed.append(json.loads(message["content"]))
                break
        return _message(_call("call_zero", "search", {"query": "zzzz_no_hit"}))

    zero, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="zero hit",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[zero_hit] * 3),
        enable_interrupt_on_conflict=False,
        max_no_progress=2,
    )
    assert zero["stop_reason"] == "no_progress"
    assert "No new evidence returned" in zero_observed[0]["nudge"]


def test_default_prompt_bilingual_hybrid_and_finish_guidance(make_workspace) -> None:
    ws = make_workspace(name="anti_waste_prompt", seed_examples=False)
    prompts: list[str] = []

    def capture(state: dict) -> dict:
        prompts.append(state["messages"][0]["content"])
        return _message(_call("call_stop", "finish_needs_evidence", {"reason": "prompt captured"}))

    run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="prompt",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[capture]),
        enable_interrupt_on_conflict=False,
    )
    prompt = prompts[0]
    assert "English IEEE papers" in prompt and "English technical keywords" in prompt
    assert "Chinese technical keywords" in prompt and "method='hybrid'" in prompt
    assert "Avoid repeating identical or zero-hit queries" in prompt
    assert "MUST call the finish_answer tool" in prompt
    assert "Never change case_id or execute code" in prompt


def test_frozen_tool_schema_and_builder_counts() -> None:
    assert len(TOOL_SCHEMAS) == 16
    assert len(LEGACY_SCHEMAS) == 16
    assert len(ALLOWED_TOOL_NAMES) == 32
    assert len(BUILDER_OPERATIONS) == 6
