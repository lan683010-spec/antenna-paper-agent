"""Token budget metering, ordinary/emergency compact, and pre-send gates."""

from __future__ import annotations

import json

import pytest

from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.token_budget import (
    TokenBudget,
    build_token_budget,
    is_context_length_error,
    lookup_archive,
    measure_prompt,
    prepare_messages_for_send,
)
from antenna_agent.llm.errors import LLMConfigError, LLMHTTPError
from antenna_agent.llm.model_limits import CONTEXT_WINDOW_TOKENS, resolve_model_limits
from antenna_agent.llm.token_meter import (
    ConservativeRequestEstimateMeter,
    InjectedTokenMeter,
)


def _history(n=4, blob="antenna " * 50):
    messages = [
        {"role": "system", "content": "Keep all constraints"},
        {
            "role": "user",
            "content": "Check antenna; unresolved dimensions must remain unknown",
        },
    ]
    for i in range(n):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": str(i),
                            "function": {
                                "name": "retrieve",
                                "arguments": json.dumps({"query": f"antenna 28 GHz {i}"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": str(i),
                    "name": "retrieve",
                    "content": json.dumps(
                        {
                            "ok": True,
                            "context_blocks": [
                                {"evidence_id": "e1", "text": blob}
                            ],
                        }
                    ),
                },
            ]
        )
    return messages


def _budget(*, c=1000, o=100, s=0, ordinary=0.40, emergency=0.98):
    return TokenBudget(
        context_window_tokens=c,
        output_reserve_tokens=o,
        safety_margin_tokens=s,
        ordinary_ratio=ordinary,
        emergency_ratio=emergency,
        model="deepseek-flash",
    )


def test_official_limits_not_cursor_quota():
    limits = resolve_model_limits("deepseek-flash")
    assert limits is not None
    assert limits.context_window_tokens == CONTEXT_WINDOW_TOKENS == 1_000_000
    assert limits.max_output_tokens_cap == 393_216
    assert limits.default_max_output_tokens == 8192
    assert "api-docs.deepseek.com" in limits.sources[0]


def test_unknown_model_and_bad_output_reserve():
    with pytest.raises(ValueError, match="unknown DeepSeek model"):
        build_token_budget(model="not-a-model", max_output_tokens=100)
    with pytest.raises(Exception, match="exceeds model cap|token budget"):
        build_token_budget(model="deepseek-flash", max_output_tokens=10_000_000)


def test_estimate_never_marked_exact():
    meter = ConservativeRequestEstimateMeter()
    report = meter.count_request(
        messages=[{"role": "user", "content": "你好 hello JSON {\"a\":1}"}],
        tools=[{"type": "function", "function": {"name": "keyword_search"}}],
    )
    assert report.credibility == "request_estimate"
    assert report.is_exact is False
    assert report.meter_version.startswith("est-")
    assert "exact" not in report.public_dict()["credibility"]
    assert any("proven" in n.lower() or "not deepseek server-exact" in n.lower() for n in report.notes)


def test_boundary_ratios_ordinary_vs_emergency():
    meter = InjectedTokenMeter(tokens_per_char=1.0, per_message_overhead=0)
    budget = _budget(c=1100, o=100, s=0)  # B=1000

    def messages_for_exact_p(target: int):
        # Solve content length so measure_prompt == target (accounts for role text).
        content_len = max(0, target)
        for _ in range(8):
            msgs = [{"role": "user", "content": "x" * content_len}]
            got = measure_prompt(meter, messages=msgs, tools=None).prompt_tokens
            if got == target:
                return msgs
            content_len = max(0, content_len + (target - got))
        msgs = [{"role": "user", "content": "x" * max(0, target)}]
        assert measure_prompt(meter, messages=msgs, tools=None).prompt_tokens == target
        return msgs

    for target, expect_tier in [(399, "none"), (400, "ordinary"), (979, "ordinary"), (980, "emergency")]:
        st = initial_agent_state(
            messages=messages_for_exact_p(target),
            evidence_blocks=[],
            token_budget_enabled=True,
            context_compaction=True,
        )
        patch = prepare_messages_for_send(
            st, meter=meter, budget=budget, tools=None, enable_ordinary=True
        )
        trace = patch.get("token_budget_trace") or {}
        assert abs(trace["before_P"] - target) <= 0
        if expect_tier == "none":
            assert trace["before_ratio"] < 0.40
            assert patch.get("compaction_count", 0) == 0 or trace.get("strategy") == "none"
        elif expect_tier == "ordinary":
            assert 0.40 <= trace["before_ratio"] < 0.98
            assert trace["tier"] == "ordinary"
            assert trace["purpose"] == "reduce_input"
        else:
            assert trace["before_ratio"] >= 0.98
            assert trace["tier"] == "emergency"
            assert trace["purpose"] == "avoid_overflow"


def test_tools_schema_and_output_reserve_change_budget():
    meter = InjectedTokenMeter(tokens_per_char=1.0, tools_flat_tokens=0)
    messages = [{"role": "user", "content": "hello"}]
    base = measure_prompt(meter, messages=messages, tools=None)
    with_tools = measure_prompt(
        meter,
        messages=messages,
        tools=[{"type": "function", "function": {"name": "keyword_search", "parameters": {"a": 1}}}],
    )
    assert with_tools.prompt_tokens > base.prompt_tokens
    b1, _ = build_token_budget(model="deepseek-flash", max_output_tokens=1024, safety_margin_tokens=0)
    b2, _ = build_token_budget(model="deepseek-flash", max_output_tokens=8192, safety_margin_tokens=0)
    assert b2.input_budget_tokens < b1.input_budget_tokens


def test_ordinary_no_benefit_does_not_rewrite():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    # Tiny messages already under soft target after measure; force each-turn with
    # content that cannot shrink via fold (no complete tool groups).
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "short"},
    ]
    # Inflate to cross ordinary by repeating assistant text via meter: use long user.
    messages[1]["content"] = "u" * 500
    budget = _budget(c=700, o=100, s=0)  # B=600; P≈500+overheads → >=0.40
    state = initial_agent_state(messages=messages, evidence_blocks=[], model_requests=1)
    before = json.dumps(messages, ensure_ascii=False)
    patch = prepare_messages_for_send(
        state, meter=meter, budget=budget, tools=None, enable_ordinary=True
    )
    # Either no rewrite, or rewrite that reduces tokens; never grow.
    assert patch["prompt_tokens"] <= measure_prompt(
        meter, messages=messages, tools=None
    ).prompt_tokens
    if patch.get("compaction_count", 0) == 0:
        assert json.dumps(patch["messages"], ensure_ascii=False) == before


def test_invariants_i1_i2_i3_and_archive_lookup():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    messages = _history(3, blob=("body " * 200))
    evidence = [{"evidence_id": "e1", "text": "original"}]
    before = json.dumps(evidence, sort_keys=True)
    budget = _budget(c=500, o=50, s=0)
    state = initial_agent_state(
        messages=messages,
        evidence_blocks=evidence,
        model_requests=3,
        context_emergency_requested=True,
    )
    patch = prepare_messages_for_send(
        state, meter=meter, budget=budget, tools=None, enable_ordinary=True, force_emergency=True
    )
    assert json.dumps(state["evidence_blocks"], sort_keys=True) == before  # I1
    assert set(patch.get("compacted_evidence_ids") or []) <= {"e1"}  # I2
    events = [t for t in patch.get("trace") or [] if t.get("node") == "context"]
    if events:
        assert {
            "node",
            "strategy",
            "before_chars",
            "after_chars",
            "dropped_evidence_ids",
            "round",
        } <= events[0].keys()  # I3
    # Archive lookup for query_ref / snapshot
    archive = patch.get("context_archive") or {}
    assert archive
    # Full snapshot present
    assert any(isinstance(v, list) for v in archive.values())
    # query_ref from summary if folded
    for summary in patch.get("context_summary") or []:
        text = summary.get("text") or ""
        if "query_ref:" in text:
            ref = [p for p in text.split() if p.startswith("query_ref:")][0]
            assert lookup_archive(archive, ref) is not None


def test_disabled_ordinary_still_blocks_over_capacity():
    meter = InjectedTokenMeter(tokens_per_char=1.0)
    messages = [{"role": "user", "content": "x" * 2000}]
    budget = _budget(c=300, o=50, s=0)  # B=250; P=2000 cannot fit
    state = initial_agent_state(messages=messages, evidence_blocks=[])
    patch = prepare_messages_for_send(
        state,
        meter=meter,
        budget=budget,
        tools=None,
        enable_ordinary=False,
        force_emergency=True,
    )
    assert patch.get("token_send_blocked") is True
    assert patch.get("status") == "budget_exhausted"
    assert "P=" in patch["errors"][0]


def test_huge_tool_result_compressed_before_http_spy(make_workspace):
    from antenna_agent.agent.graph import build_agent_graph
    from antenna_agent.llm.client import DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config
    from antenna_agent.llm.transport import ScriptedTransport, TransportResponse

    meter = InjectedTokenMeter(tokens_per_char=1.0)
    # Window large enough for tools schema + system/user, but huge tool body overflows.
    budget_c, budget_o, budget_s = 20_000, 500, 0
    huge = "Z" * 30_000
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
                        "arguments": json.dumps({"query": "q"}),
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
    body_ok = {
        "id": "c",
        "model": "deepseek-flash",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }
    transport = ScriptedTransport(
        responses=[
            TransportResponse(
                200, {"content-type": "application/json"}, json.dumps(body_ok).encode()
            )
        ]
    )
    client = DeepSeekClient(
        load_deepseek_config(
            overrides={
                "max_output_tokens": budget_o,
                "token_safety_margin": budget_s,
                "max_retries": 0,
            }
        ),
        transport=transport,
        api_key="sk-test",
    )
    graph = build_agent_graph(
        tool_context_factory=lambda s: None,
        deepseek_client=client,
        token_meter=meter,
    )
    state = initial_agent_state(
        messages=messages,
        evidence_blocks=[{"evidence_id": "e1", "text": "orig"}],
        mode="live",
        token_budget_enabled=True,
        token_budget_model="test-local-model",
        max_output_tokens=budget_o,
        token_safety_margin=budget_s,
        context_window_tokens=budget_c,
        allow_unverified_limits=True,
        max_http_attempts=2,
        max_model_requests=2,
        context_compaction=True,
    )
    patch = graph.nodes["model"].runnable.invoke(state)
    assert transport.calls, patch
    sent = json.loads(transport.calls[0]["body"])
    assert sent["max_tokens"] == budget_o
    sent_text = json.dumps(sent["messages"], ensure_ascii=False)
    assert huge not in sent_text
    assert "current question stays" in sent_text
    assert patch.get("token_send_blocked") is not True
    pre = measure_prompt(meter, messages=sent["messages"], tools=sent.get("tools"))
    assert pre.prompt_tokens + budget_o + budget_s <= budget_c


def test_context_overflow_http_retries_once_only():
    from antenna_agent.agent.graph import build_agent_graph
    from antenna_agent.llm.client import DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config
    from antenna_agent.llm.transport import ScriptedTransport, TransportResponse

    meter = InjectedTokenMeter(tokens_per_char=0.01)  # keep under budget locally
    overflow = TransportResponse(
        400,
        {},
        b'{"error":{"message":"This model\'s maximum context length was exceeded"}}',
    )
    ok = TransportResponse(
        200,
        {"content-type": "application/json"},
        json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "done"},
                    }
                ],
                "usage": {},
            }
        ).encode(),
    )
    other = TransportResponse(400, {}, b'{"error":{"message":"invalid tool schema"}}')
    transport = ScriptedTransport(responses=[overflow, ok])
    client = DeepSeekClient(
        load_deepseek_config(overrides={"max_retries": 0, "max_output_tokens": 128}),
        transport=transport,
        api_key="sk-test",
    )
    graph = build_agent_graph(
        tool_context_factory=lambda s: None,
        deepseek_client=client,
        token_meter=meter,
    )
    state = initial_agent_state(
        messages=_history(2, blob="x" * 20),
        evidence_blocks=[{"evidence_id": "e1"}],
        mode="live",
        token_budget_enabled=True,
        token_budget_model="test-local-model",
        allow_unverified_limits=True,
        context_window_tokens=50_000,
        max_output_tokens=128,
        token_safety_margin=0,
        max_http_attempts=4,
        max_model_requests=4,
    )
    patch = graph.nodes["model"].runnable.invoke(state)
    assert len(transport.calls) == 2
    assert patch.get("status") != "failed" or patch.get("answer") or patch.get("messages")

    # Non-context 400 must not retry.
    transport2 = ScriptedTransport(responses=[other])
    client2 = DeepSeekClient(
        load_deepseek_config(overrides={"max_retries": 2, "max_output_tokens": 128}),
        transport=transport2,
        api_key="sk-test",
    )
    graph2 = build_agent_graph(
        tool_context_factory=lambda s: None,
        deepseek_client=client2,
        token_meter=meter,
    )
    patch2 = graph2.nodes["model"].runnable.invoke(state)
    assert len(transport2.calls) == 1
    assert patch2.get("status") == "failed"


def test_is_context_length_error_markers():
    assert is_context_length_error(LLMHTTPError("maximum context length", status_code=400))
    assert not is_context_length_error(LLMHTTPError("invalid api key format", status_code=400))


def test_config_loads_example_and_sends_max_tokens():
    from antenna_agent.llm.client import DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config
    from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
    from pathlib import Path

    cfg = load_deepseek_config(
        Path(__file__).resolve().parents[1] / "config" / "examples" / "deepseek.example.json"
    )
    assert cfg.token_budget_enabled is True
    assert cfg.max_output_tokens == 8192
    transport = ScriptedTransport(
        responses=[
            TransportResponse(
                200,
                {},
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "x"},
                            }
                        ]
                    }
                ).encode(),
            )
        ]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk")
    client.chat_completions(messages=[{"role": "user", "content": "hi"}])
    body = json.loads(transport.calls[0]["body"])
    assert body["max_tokens"] == 8192


def test_eight_rounds_with_token_budget_finish(make_workspace):
    from test_agent_w02 import _seed_case
    from antenna_agent.agent.mock_model import ScriptedModelAdapter, default_two_search_script
    from antenna_agent.agent.run import run_agent
    from antenna_agent.llm.token_meter import InjectedTokenMeter

    ws = make_workspace(name="token_budget_eight", seed_examples=False)
    _seed_case(ws, "case_alpha")
    script = []
    for i in range(8):
        script.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"search_{i}",
                        "type": "function",
                        "function": {
                            "name": "keyword_search",
                            "arguments": json.dumps(
                                {"query": f"length_demo port count {i}"}
                            ),
                        },
                    }
                ],
            }
        )
    script.append(default_two_search_script()[-1])
    meter = InjectedTokenMeter(tokens_per_char=0.05)
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="length_demo?",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=script),
        max_model_requests=12,
        max_http_attempts=12,
        max_graph_steps=40,
        max_tool_calls=12,
        max_no_progress=20,
        enable_interrupt_on_conflict=False,
        token_budget_enabled=True,
        token_meter=meter,
        context_compaction=True,
    )
    # Mock path with token meter: need state model for budget — inject via kwargs
    # Currently mock defaults token_budget_enabled False unless set; we set True but
    # token_budget_model missing → defaults deepseek-flash with huge C so ordinary may not fire.
    assert code == 0, report
    assert report["citations"]
    assert report["answer_status"] == "answered"
    assert report["context_report"]["mode"] == "token"
    assert report["context_report"]["limit"]["unit"] == "tokens"
    assert report["context_report"]["limit"]["window"] == 1_000_000


def test_compat_context_compaction_false_char_path():
    from antenna_agent.agent.context import compact_state

    state = initial_agent_state(messages=_history(1), context_compaction=False)
    assert compact_state(state) == {}


def test_review_emergency_remeasures_tokens_after_each_level():
    from dataclasses import replace

    class ToolHeavyMeter(InjectedTokenMeter):
        saw_skeleton = False

        def count_request(self, **kwargs):
            messages = kwargs["messages"]
            tools_in_history = [m for m in messages if m["role"] == "tool"]
            self.saw_skeleton |= any('"truncated":true' in m["content"] for m in tools_in_history)
            report = super().count_request(**kwargs)
            return replace(report, prompt_tokens=report.prompt_tokens + 600 * len(tools_in_history))

    meter = ToolHeavyMeter(tokens_per_char=0.4)
    budget = _budget(c=850, o=100, ordinary=0.40)
    messages = _history(1, blob="X" * 30_000)
    evidence = [{"evidence_id": "e1", "text": "literal evidence"}]
    state = initial_agent_state(messages=messages, evidence_blocks=evidence)
    patch = prepare_messages_for_send(state, meter=meter, budget=budget, tools=None)
    assert meter.saw_skeleton
    assert patch["context_report_extra"]["emergency_level"] == "L3"
    assert patch["token_budget_trace"]["target_reached"]
    assert patch["prompt_tokens"] <= int(budget.input_budget_tokens * budget.ordinary_ratio)
    assert patch["messages"][:2] == messages[:2]
    assert all(m["role"] != "tool" for m in patch["messages"])
    assert patch["compacted_evidence_ids"] == ["e1"]
    assert state["messages"] == messages and state["evidence_blocks"] == evidence


def test_review_server_overflow_blocks_unchanged_fixed_prompt():
    meter = InjectedTokenMeter(tokens_per_char=1)
    messages = [{"role": "user", "content": "Required user instructions"}]
    state = initial_agent_state(messages=messages, evidence_blocks=[])
    patch = prepare_messages_for_send(
        state, meter=meter, budget=_budget(c=1000), tools=None, force_emergency=True,
    )
    assert patch["token_send_blocked"] and patch["status"] == "budget_exhausted"
    assert patch["messages"] == messages
    assert not patch["token_budget_trace"]["continued"]
    assert any("no smaller prompt" in error for error in patch["errors"])


def test_review_token_path_refuses_unknown_id_hidden_in_old_memory():
    from antenna_agent.agent.context import summarize_round

    messages = _history(0)
    for index in range(15):
        group = _history(1)[2:]
        item = json.loads(group[1]["content"])
        item["context_blocks"][0]["evidence_id"] = f"missing_{index}"
        group[1]["content"] = json.dumps(item)
        messages.append(summarize_round(group, round_index=index))
    serialized = json.dumps(messages)
    patch = prepare_messages_for_send(
        initial_agent_state(messages=messages, evidence_blocks=[]),
        meter=InjectedTokenMeter(), budget=_budget(c=450, o=50), tools=None,
    )
    assert patch["token_send_blocked"] and patch["stop_reason"] == "context_exhausted"
    assert "messages" not in patch and "context_archive" not in patch
    assert patch["trace"][0]["node"] == "context"
    assert patch["trace"][0]["before_chars"] == patch["trace"][0]["after_chars"]
    assert json.dumps(messages) == serialized
