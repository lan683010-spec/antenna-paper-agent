"""F1 overflow persist / F2 estimate honesty / F3 client transport gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.agent.budget import BudgetError
from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.token_budget import (
    TokenBudget,
    enforce_request_budget,
    lookup_archive,
    measure_request_body,
)
from antenna_agent.llm.client import DeepSeekClient
from antenna_agent.llm.config import load_deepseek_config
from antenna_agent.llm.token_meter import (
    ConservativeRequestEstimateMeter,
    InjectedTokenMeter,
)
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse


def _ok_body(content: str = "ok"):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_f2_estimate_not_exact_and_not_proven_ceiling():
    meter = ConservativeRequestEstimateMeter()
    samples = [
        "中文天线尺寸",
        "hello world " * 20,
        "def foo(x):\n  return x+1\n" * 5,
        "id_" + "a" * 64,
        "emoji 🙂🚀 " * 10,
        json.dumps({"tool": "keyword_search", "q": "28 GHz", "ids": ["e1", "e2"]}),
    ]
    for text in samples:
        n = meter.count_text(text)
        assert n >= len(text)
        assert meter.credibility == "request_estimate"
    report = meter.count_request(
        messages=[{"role": "user", "content": samples[0]}],
        tools=[{"type": "function", "function": {"name": "keyword_search"}}],
    )
    assert report.is_exact is False
    assert report.meter_version == "est-v2"
    assert any("NOT a proven ceiling" in n or "not a proven" in n.lower() for n in report.notes)
    assert any("no offline official" in n.lower() for n in report.notes)


def test_f3_direct_client_blocks_over_budget_never_hits_transport():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    transport = ScriptedTransport(
        responses=[
            TransportResponse(200, {}, json.dumps(_ok_body()).encode()),
        ]
    )
    cfg = load_deepseek_config(
        overrides={
            "model": "test-gate-model",
            "allow_unverified_limits": True,
            "context_window_tokens": 200,
            "max_output_tokens": 50,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "token_meter": "injected",
            "max_retries": 0,
        }
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk", token_meter=meter)
    with pytest.raises(BudgetError, match="token send gate refused"):
        client.chat_completions(messages=[{"role": "user", "content": "x" * 500}])
    assert transport.calls == []


def test_f3_tools_and_max_tokens_change_measurement():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    cfg = load_deepseek_config(
        overrides={
            "model": "test-gate-model",
            "allow_unverified_limits": True,
            "context_window_tokens": 50_000,
            "max_output_tokens": 100,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "max_retries": 0,
        }
    )
    client = DeepSeekClient(cfg, transport=ScriptedTransport(), api_key="sk", token_meter=meter)
    body1 = client.build_request_body(messages=[{"role": "user", "content": "hi"}])
    body2 = client.build_request_body(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "keyword_search", "parameters": {"x": 1}}}],
    )
    p1 = measure_request_body(meter, body1).prompt_tokens
    p2 = measure_request_body(meter, body2).prompt_tokens
    assert p2 > p1
    client2 = DeepSeekClient(
        load_deepseek_config(
            overrides={
                "model": "test-gate-model",
                "allow_unverified_limits": True,
                "context_window_tokens": 50_000,
                "max_output_tokens": 8000,
                "token_safety_margin": 0,
            }
        ),
        transport=ScriptedTransport(),
        api_key="sk",
        token_meter=meter,
    )
    assert client2.resolve_token_budget().input_budget_tokens < client.resolve_token_budget().input_budget_tokens


def test_f3_http_retry_still_gated_same_body():
    """429 retries reuse body; over-budget body never reaches transport even once."""
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    transport = ScriptedTransport(
        responses=[
            TransportResponse(429, {}, b'{"error":"rate"}'),
            TransportResponse(429, {}, b'{"error":"rate"}'),
        ]
    )
    cfg = load_deepseek_config(
        overrides={
            "model": "test-gate-model",
            "allow_unverified_limits": True,
            "context_window_tokens": 150,
            "max_output_tokens": 40,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "max_retries": 2,
        }
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk", token_meter=meter)
    with pytest.raises(BudgetError):
        client.chat_completions(messages=[{"role": "user", "content": "y" * 400}])
    assert transport.calls == []


def test_f3_ordinary_off_still_blocks_at_client():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    cfg = load_deepseek_config(
        overrides={
            "model": "test-gate-model",
            "allow_unverified_limits": True,
            "context_window_tokens": 200,
            "max_output_tokens": 50,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "context_compaction": False,
            "max_retries": 0,
        }
    )
    transport = ScriptedTransport(
        responses=[TransportResponse(200, {}, json.dumps(_ok_body()).encode())]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk", token_meter=meter)
    with pytest.raises(BudgetError):
        client.chat_completions(messages=[{"role": "user", "content": "z" * 500}])
    assert transport.calls == []


def test_f1_overflow_compact_persisted_in_checkpoint():
    from langgraph.checkpoint.memory import InMemorySaver
    from antenna_agent.agent.graph import build_agent_graph, compile_agent_graph
    from antenna_agent.agent.token_budget import lookup_archive

    meter = InjectedTokenMeter(tokens_per_char=1.0)
    # Local gate must allow the first send (simulating estimate under-count);
    # server then returns a documented context-length error.
    huge = "H" * 20_000
    window = 200_000
    messages = [
        {"role": "system", "content": "Keep constraints"},
        {"role": "user", "content": "current question stays"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t1",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps({"query": "antenna 28 GHz"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "name": "keyword_search",
            "content": json.dumps(
                {"ok": True, "context_blocks": [{"evidence_id": "e1", "text": huge}]}
            ),
        },
    ]
    # First response: context overflow; second: success after compact.
    transport = ScriptedTransport(
        responses=[
            TransportResponse(
                400,
                {},
                b'{"error":{"message":"This model\'s maximum context length was exceeded"}}',
            ),
            TransportResponse(200, {}, json.dumps(_ok_body("continued")).encode()),
        ]
    )
    cfg = load_deepseek_config(
        overrides={
            "model": "test-local-model",
            "allow_unverified_limits": True,
            "context_window_tokens": window,
            "max_output_tokens": 200,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "max_retries": 0,
        }
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk", token_meter=meter)
    graph = build_agent_graph(
        tool_context_factory=lambda s: None,
        deepseek_client=client,
        token_meter=meter,
    )
    compiled = compile_agent_graph(graph, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "f1_overflow"}}
    state = initial_agent_state(
        messages=messages,
        evidence_blocks=[{"evidence_id": "e1", "text": "orig"}],
        mode="live",
        token_budget_enabled=True,
        token_budget_model="test-local-model",
        allow_unverified_limits=True,
        context_window_tokens=window,
        max_output_tokens=200,
        token_safety_margin=0,
        max_http_attempts=4,
        max_model_requests=4,
        context_compaction=True,
    )
    # Drive model node via compiled update to persist checkpoint values.
    patch = graph.nodes["model"].runnable.invoke(state)
    assert len(transport.calls) == 2, patch
    sent1 = json.loads(transport.calls[0]["body"])
    sent2 = json.loads(transport.calls[1]["body"])
    assert len(json.dumps(sent2["messages"])) < len(json.dumps(sent1["messages"]))
    assert huge not in json.dumps(sent2["messages"])
    assert "current question stays" in json.dumps(sent2["messages"])

    compiled.update_state(config, {**state, **patch}, as_node="model")
    saved = compiled.get_state(config).values
    assert saved.get("context_archive"), "overflow archive must be checkpointed"
    assert saved.get("compaction_count", 0) >= 1
    assert any(
        t.get("node") in {"context", "token_budget"} for t in (saved.get("trace") or [])
    )
    # Moved tool body must be recoverable from archive.
    found = False
    for value in (saved.get("context_archive") or {}).values():
        if isinstance(value, str) and huge in value:
            found = True
        if isinstance(value, list):
            blob = json.dumps(value, ensure_ascii=False)
            if huge in blob:
                found = True
    assert found, "original huge tool text missing from checkpoint archive"


def test_f1_second_failure_still_keeps_archive():
    from antenna_agent.agent.graph import build_agent_graph

    meter = InjectedTokenMeter(tokens_per_char=1.0)
    huge = "Q" * 20_000
    window = 200_000
    messages = [
        {"role": "user", "content": "keep me"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t1",
                    "function": {"name": "keyword_search", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "name": "keyword_search",
            "content": json.dumps(
                {"ok": True, "context_blocks": [{"evidence_id": "e1", "text": huge}]}
            ),
        },
    ]
    transport = ScriptedTransport(
        responses=[
            TransportResponse(
                400,
                {},
                b'{"error":{"message":"maximum context length exceeded"}}',
            ),
            TransportResponse(
                400,
                {},
                b'{"error":{"message":"maximum context length exceeded"}}',
            ),
        ]
    )
    cfg = load_deepseek_config(
        overrides={
            "model": "test-local-model",
            "allow_unverified_limits": True,
            "context_window_tokens": window,
            "max_output_tokens": 200,
            "token_safety_margin": 0,
            "token_budget_enabled": True,
            "max_retries": 0,
        }
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk", token_meter=meter)
    graph = build_agent_graph(
        tool_context_factory=lambda s: None,
        deepseek_client=client,
        token_meter=meter,
    )
    state = initial_agent_state(
        messages=messages,
        evidence_blocks=[{"evidence_id": "e1"}],
        mode="live",
        token_budget_enabled=True,
        token_budget_model="test-local-model",
        allow_unverified_limits=True,
        context_window_tokens=window,
        max_output_tokens=200,
        token_safety_margin=0,
        max_http_attempts=4,
        max_model_requests=4,
    )
    patch = graph.nodes["model"].runnable.invoke(state)
    assert patch.get("status") == "failed"
    assert patch.get("context_archive"), patch
    assert any(huge in json.dumps(v, ensure_ascii=False) for v in patch["context_archive"].values())


def test_f3_enforce_matches_wire_max_tokens():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    budget = TokenBudget(
        context_window_tokens=1000,
        output_reserve_tokens=100,
        safety_margin_tokens=0,
        model="x",
    )
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 50,
        "stream": False,
        "thinking": {"type": "disabled"},
    }
    with pytest.raises(BudgetError, match="max_tokens"):
        enforce_request_budget(body=body, meter=meter, budget=budget)
