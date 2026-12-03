"""Part-2 Agent loop compaction, search budgets, and tool profiles."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.graph import build_agent_graph, format_tool_message_for_llm
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import run_agent
from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    QA_READONLY_TOOL_NAMES,
    TOOL_SCHEMAS,
    select_tool_schemas,
)
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
from antenna_agent.modeling.families import ADVANCED_BUILDER_OPERATIONS, BUILDER_OPERATIONS
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]


def _seed_case(ws: Path) -> None:
    rel = "config/examples/cases/case_alpha/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text((REPO / rel).read_text(encoding="utf-8"), encoding="utf-8")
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


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _message(call: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def _block(evidence_id: str, text: str) -> dict:
    return {
        "evidence_id": evidence_id,
        "page": 7,
        "doc_id": "paper",
        "case_id": "case_alpha",
        "source_id": "source",
        "heading": "Dimensions",
        "score": 0.75,
        "text": text,
        "internal_debug": "not sent to the model",
    }


@pytest.mark.parametrize("name", ["search", "route_knowledge"])
def test_tool_message_projection_removes_duplicate_prose(name: str) -> None:
    blocks = [_block("ev:1", "A" * 3000), _block("ev:2", "B" * 3000)]
    result = {
        "ok": True,
        "tool": name,
        "query": "dimensions",
        "method": "hybrid",
        "mode": "route",
        "materials": [],
        "warning": "offline fixture",
        "context_blocks": copy.deepcopy(blocks),
        "hits": copy.deepcopy(blocks),
    }
    if name == "route_knowledge":
        result["result"] = {
            "context_blocks": copy.deepcopy(blocks),
            "hits": copy.deepcopy(blocks),
        }

    before = copy.deepcopy(result)
    projected = format_tool_message_for_llm(
        name, result, prior_evidence_ids=set(), max_block_chars=80
    )

    assert result == before
    assert "hits" not in projected and "result" not in projected
    assert len(projected["context_blocks"]) == 2
    assert [b["evidence_id"] for b in projected["context_blocks"]] == ["ev:1", "ev:2"]
    assert projected["context_blocks"][0]["text"] == "A" * 80 + "...[truncated]"
    assert "internal_debug" not in projected["context_blocks"][0]
    assert projected["query"] == "dimensions"
    assert projected["warning"] == "offline fixture"
    original_size = len(json.dumps(result, ensure_ascii=False))
    projected_size = len(json.dumps(projected, ensure_ascii=False))
    assert projected_size < original_size * 0.55


def test_tool_message_projection_stubs_seen_ids_and_preserves_other_tools() -> None:
    original = {"ok": True, "context_blocks": [_block("ev:seen", "full prose")]}
    projected = format_tool_message_for_llm(
        "search", original, prior_evidence_ids={"ev:seen"}
    )
    assert projected["context_blocks"] == [
        {
            "evidence_id": "ev:seen",
            "already_in_context": True,
            "page": 7,
            "doc_id": "paper",
        }
    ]
    assert original["context_blocks"][0]["text"] == "full prose"

    non_retrieval = {"ok": True, "modeling_spec": {"dimensions": {"d": 1}}}
    assert format_tool_message_for_llm(
        "read_case", non_retrieval, prior_evidence_ids=set()
    ) is non_retrieval


def test_second_turn_uses_stubs_without_mutating_internal_results(make_workspace) -> None:
    ws = make_workspace(name="part2_second_turn", seed_examples=False)
    _seed_case(ws)
    observed: list[dict] = []
    internal_evidence: list[dict] = []

    def finish(state: dict) -> dict:
        search_messages = [
            json.loads(m["content"])
            for m in state["messages"]
            if m.get("role") == "tool" and m.get("name") == "search"
        ]
        observed.extend(search_messages)
        internal_evidence.extend(copy.deepcopy(state["evidence_blocks"]))
        return _message(_call("finish", "finish_needs_evidence", {"reason": "done"}))

    script = [
        _message(_call("search_1", "search", {"query": "length_demo", "top_k": 1})),
        _message(_call("search_2", "search", {"query": "length_demo", "top_k": 1})),
        finish,
    ]
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="check repeated evidence",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=script),
        enable_interrupt_on_conflict=False,
        max_no_progress=5,
    )

    assert code == 3 and report["status"] == "needs_evidence"
    assert len(observed) == 2
    assert observed[0]["context_blocks"][0]["text"]
    assert "hits" not in observed[0]
    assert observed[1]["context_blocks"][0]["already_in_context"] is True
    assert "text" not in observed[1]["context_blocks"][0]
    assert internal_evidence and internal_evidence[0]["text"]
    stored = next(
        value for value in report["action_results"].values() if value.get("tool") == "search"
    )
    assert stored["hits"] and stored["context_blocks"][0]["text"]


def test_seen_evidence_stubs_are_compatible_with_ordinary_compaction(make_workspace) -> None:
    ws = make_workspace(name="part2_compaction", seed_examples=False)
    _seed_case(ws)
    seen_payloads: list[dict] = []

    def repeated_search(state: dict) -> dict:
        for message in reversed(state["messages"]):
            if message.get("role") == "tool":
                seen_payloads.append(json.loads(message["content"]))
                break
        index = len(seen_payloads)
        return _message(
            _call(f"repeat_{index}", "search", {"query": "length_demo", "top_k": 1})
        )

    def finish(state: dict) -> dict:
        seen_payloads.append(json.loads(state["messages"][-1]["content"]))
        return _message(_call("finish", "finish_needs_evidence", {"reason": "done"}))

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="repeat with compaction",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[repeated_search] * 3 + [finish]),
        enable_interrupt_on_conflict=False,
        context_compact_each_turn=True,
        max_no_progress=10,
        max_model_requests=6,
    )

    assert report["context_report"]["compaction_count"] >= 1
    assert not any("compaction needs evidence reconciliation" in e for e in report["errors"])
    assert any(
        block.get("already_in_context") is True
        for payload in seen_payloads
        for block in payload.get("context_blocks", [])
    )
    assert report["status"] == "needs_evidence"


def test_search_hard_cap_blocks_execution_and_nudges_convergence(
    make_workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = make_workspace(name="part2_search_cap", seed_examples=False)
    executed_queries: list[str] = []
    observed: list[dict] = []

    from antenna_agent.agent import graph as graph_module

    real_execute = graph_module.execute_tool

    def fake_execute(*, name, arguments, ctx, evidence_blocks):
        if name != "search":
            return real_execute(
                name=name, arguments=arguments, ctx=ctx, evidence_blocks=evidence_blocks
            )
        query = arguments["query"]
        executed_queries.append(query)
        block = _block(f"ev:{query}", f"unique evidence for {query}")
        return {
            "ok": True,
            "tool": name,
            "query": query,
            "method": "keyword",
            "hits": [copy.deepcopy(block)],
            "context_blocks": [block],
            "new_evidence_ids": [block["evidence_id"]],
        }

    monkeypatch.setattr(graph_module, "execute_tool", fake_execute)

    def search(index: int):
        def next_message(state: dict) -> dict:
            if state["messages"] and state["messages"][-1].get("role") == "tool":
                observed.append(json.loads(state["messages"][-1]["content"]))
            return _message(_call(f"search_{index}", "search", {"query": f"query_{index}"}))

        return next_message

    def finish(state: dict) -> dict:
        observed.append(json.loads(state["messages"][-1]["content"]))
        return _message(_call("finish", "finish_needs_evidence", {"reason": "cap reached"}))

    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="try five distinct searches",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(
            script=[search(i) for i in range(5)] + [finish]
        ),
        enable_interrupt_on_conflict=False,
        max_search_calls=3,
        max_no_progress=20,
        max_model_requests=8,
        max_tool_calls=10,
    )

    assert code == 3 and report["status"] == "needs_evidence"
    assert executed_queries == ["query_0", "query_1", "query_2"]
    assert report["search_calls"] == 3 and report["max_search_calls"] == 3
    assert report["tool_calls"] == 6
    soft = [p for p in observed if "Search budget:" in str(p.get("nudge") or "")]
    assert len(soft) == 1 and soft[0]["query"] == "query_2"
    capped = [p for p in observed if p.get("search_budget_reached") is True]
    assert len(capped) == 2
    assert all(p["search_calls"] == 3 and p["max_search_calls"] == 3 for p in capped)
    assert all("Do not search again" in p["nudge"] for p in capped)
    assert report["no_progress_count"] == 2


def test_prepare_prompt_points_to_structured_case_evidence() -> None:
    graph = build_agent_graph(tool_context_factory=lambda state: None)
    patch = graph.nodes["prepare"].runnable.invoke(
        initial_agent_state(case_id="case_alpha", question="dimensions")
    )
    prompt = patch["messages"][0]["content"]
    assert "read_case(kind='modeling_spec')" in prompt
    assert "read_case(kind='parameter_evidence')" in prompt
    assert "2-4 targeted queries" in prompt
    assert "finish_needs_evidence honestly instead of looping" in prompt


def test_tool_profiles_reduce_schema_payload_and_freeze_counts() -> None:
    full = select_tool_schemas("full")
    readonly = select_tool_schemas("qa_readonly")
    readonly_names = {schema["function"]["name"] for schema in readonly}

    assert len(full) == 16
    assert len(readonly) == 5
    assert readonly_names == QA_READONLY_TOOL_NAMES
    assert len(json.dumps(readonly)) < len(json.dumps(full)) * 0.40
    assert full is not TOOL_SCHEMAS
    assert len(TOOL_SCHEMAS) == 16 and len(ALLOWED_TOOL_NAMES) == 32
    assert len(BUILDER_OPERATIONS) == 6 and len(ADVANCED_BUILDER_OPERATIONS) == 13
    with pytest.raises(ValueError, match="unknown tool_profile"):
        select_tool_schemas("unexpected")


def test_qa_readonly_profile_reaches_live_request_and_cli(make_workspace) -> None:
    ws = make_workspace(name="part2_live_profile", seed_examples=False)
    finish = _message(_call("finish", "finish_needs_evidence", {"reason": "offline"}))
    response = {
        "choices": [{"message": finish, "finish_reason": "tool_calls"}],
        "usage": {"total_tokens": 1},
    }
    transport = ScriptedTransport(
        responses=[TransportResponse(200, {}, json.dumps(response).encode("utf-8"))]
    )

    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="readonly profile",
        mode="live",
        transport=transport,
        api_key="test-key-not-real",
        tool_profile="qa_readonly",
        enable_interrupt_on_conflict=False,
    )

    assert code == 3 and report["status"] == "needs_evidence"
    assert report["tool_profile"] == "qa_readonly"
    assert report["search_calls"] == 0
    body = json.loads(transport.calls[0]["body"])
    assert {tool["function"]["name"] for tool in body["tools"]} == QA_READONLY_TOOL_NAMES
    assert len(body["tools"]) == 5
    assert len(TOOL_SCHEMAS) == 16 and len(ALLOWED_TOOL_NAMES) == 32

    from antenna_agent.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["agent-run", "--case-id", "case_alpha", "--question", "q", "--tool-profile", "qa_readonly"]
    )
    assert args.tool_profile == "qa_readonly"
    default_args = parser.parse_args(["agent-run", "--case-id", "case_alpha", "--question", "q"])
    assert default_args.tool_profile == "full"
