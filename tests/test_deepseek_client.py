"""W02 DeepSeek client protocol tests (scripted transport only)."""

from __future__ import annotations

import http.client
import json
import socket
import urllib.error

import pytest

from antenna_agent.llm.client import DeepSeekClient
from antenna_agent.llm.config import load_deepseek_config
from antenna_agent.llm.errors import (
    LLMAuthError,
    LLMConfigError,
    LLMHTTPError,
    LLMRateLimitError,
    LLMResponseError,
)
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse


def _ok_tool_body():
    return {
        "id": "chatcmpl_x",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "keyword_search",
                                "arguments": json.dumps({"query": "q"}),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "vector_search",
                                "arguments": json.dumps({"query": "q2"}),
                            },
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def test_config_rejects_non_https_and_thinking() -> None:
    with pytest.raises(LLMConfigError):
        load_deepseek_config(overrides={"base_url": "http://api.deepseek.com"})
    with pytest.raises(LLMConfigError):
        load_deepseek_config(overrides={"thinking": "enabled"})
    with pytest.raises(LLMConfigError):
        load_deepseek_config(overrides={"stream": True})


def test_scripted_tool_roundtrip_and_auth_header() -> None:
    cfg = load_deepseek_config()
    transport = ScriptedTransport(
        responses=[
            TransportResponse(200, {"content-type": "application/json"}, json.dumps(_ok_tool_body()).encode())
        ]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-secret-value-do-not-leak")
    result = client.chat_completions(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "keyword_search"}}],
    )
    assert result.transport_status == 200
    assert len(result.message["tool_calls"]) == 2
    assert result.message["tool_calls"][0]["id"] == "call_1"
    assert result.message["tool_calls"][1]["id"] == "call_2"
    assert transport.calls[0]["headers"]["Authorization"] == "<redacted>"
    body = json.loads(transport.calls[0]["body"])
    assert body["stream"] is False
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == 8192
    assert "api_key_env" not in body
    assert "sk-secret-value-do-not-leak" not in json.dumps(result.to_public_dict())


def test_reflected_api_key_is_rejected_before_it_becomes_a_message() -> None:
    key = "sk-review-reflected-key"
    response = _ok_tool_body()
    response["choices"][0]["message"]["content"] = f"reflected credential {key}"
    transport = ScriptedTransport(
        responses=[TransportResponse(200, {}, json.dumps(response).encode())]
    )
    client = DeepSeekClient(load_deepseek_config(), transport=transport, api_key=key)
    with pytest.raises(LLMResponseError, match="contained the API credential") as caught:
        client.chat_completions(messages=[{"role": "user", "content": "test"}])
    assert key not in str(caught.value)


def test_auth_error_no_retry_exhaustion_for_401() -> None:
    cfg = load_deepseek_config(overrides={"max_retries": 2})
    transport = ScriptedTransport(
        responses=[TransportResponse(401, {}, b'{"error":"no"}')]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-x")
    with pytest.raises(LLMAuthError):
        client.chat_completions(messages=[{"role": "user", "content": "x"}])
    assert len(transport.calls) == 1


def test_rate_limit_retries_count_toward_budget() -> None:
    cfg = load_deepseek_config(overrides={"max_retries": 2})
    transport = ScriptedTransport(
        responses=[
            TransportResponse(429, {}, b'{"error":"rate"}'),
            TransportResponse(429, {}, b'{"error":"rate"}'),
            TransportResponse(429, {}, b'{"error":"rate"}'),
        ]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-x")
    with pytest.raises(LLMRateLimitError):
        client.chat_completions(messages=[{"role": "user", "content": "x"}])
    assert len(transport.calls) == 3
    assert client.request_count == 3


@pytest.mark.parametrize("disconnect", [
    http.client.RemoteDisconnected("remote closed"),
    ConnectionResetError("connection reset"),
    urllib.error.URLError(http.client.RemoteDisconnected("wrapped remote close")),
])
def test_transport_disconnect_retries_then_succeeds(disconnect) -> None:
    cfg = load_deepseek_config(overrides={"max_retries": 1})
    transport = ScriptedTransport([
        disconnect,
        TransportResponse(200, {}, json.dumps(_ok_tool_body()).encode()),
    ])
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-x")
    result = client.chat_completions(messages=[{"role": "user", "content": "x"}])
    assert result.transport_status == 200
    assert result.request_count_delta == 2
    assert result.usage_unknown is True
    assert len(transport.calls) == 2


def test_transport_disconnect_respects_http_attempt_budget() -> None:
    cfg = load_deepseek_config(overrides={"max_retries": 3})
    transport = ScriptedTransport([ConnectionResetError("connection reset")])
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-x")
    with pytest.raises(LLMHTTPError, match="transport failure") as caught:
        client.chat_completions(
            messages=[{"role": "user", "content": "x"}],
            remaining_http_attempts=1,
        )
    assert caught.value.http_attempts == 1
    assert len(transport.calls) == 1
    assert client.request_count == 1


def test_rate_limit_message_is_provider_aware() -> None:
    cfg = load_deepseek_config(overrides={
        "provider": "openai_compatible",
        "base_url": "https://example.test/v1",
        "model": "test-model",
        "context_window_tokens": 32768,
        "allow_unverified_limits": True,
        "max_retries": 0,
    })
    transport = ScriptedTransport([TransportResponse(429, {}, b'{"error":"rate"}')])
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-x")
    with pytest.raises(LLMRateLimitError, match="openai_compatible rate limited") as caught:
        client.chat_completions(messages=[{"role": "user", "content": "x"}])
    assert "rate limit" in str(caught.value)


def test_timeout_marks_usage_unknown_not_zero_cost() -> None:
    cfg = load_deepseek_config(overrides={"max_retries": 0})

    class BoomTransport:
        def request(self, **kwargs):
            raise TimeoutError("slow")

    client = DeepSeekClient(cfg, transport=BoomTransport(), api_key="sk-x")
    result = client.chat_completions(messages=[{"role": "user", "content": "x"}])
    assert result.timed_out is True
    assert result.usage_unknown is True
    assert result.cost_unknown is True
    assert result.request_count_delta >= 1


def test_openai_compatible_config_and_wire_omits_thinking() -> None:
    from pathlib import Path

    example = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "examples"
        / "openai_compatible.example.json"
    )
    cfg = load_deepseek_config(example)
    assert cfg.provider == "openai_compatible"
    assert cfg.base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert cfg.chat_url() == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    assert cfg.model == "glm-4-flash"
    assert cfg.api_key_env == "ZHIPU_API_KEY"
    assert cfg.allow_unverified_limits is True

    transport = ScriptedTransport(
        responses=[
            TransportResponse(200, {"content-type": "application/json"}, json.dumps(_ok_tool_body()).encode())
        ]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-free-secret-xyz")
    result = client.chat_completions(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "search"}}],
    )
    assert result.transport_status == 200
    assert transport.calls[0]["url"] == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    body = json.loads(transport.calls[0]["body"])
    assert "thinking" not in body
    assert body["model"] == "glm-4-flash"
    assert body["max_tokens"] == 4096
    assert "sk-free-secret-xyz" not in json.dumps(result.to_public_dict())


def test_openai_compatible_url_and_secret_guards() -> None:
    # Loopback HTTP (e.g. local Ollama) is allowed; remote HTTP is refused.
    local_cfg = load_deepseek_config(
        overrides={
            "provider": "openai_compatible",
            "base_url": "http://127.0.0.1:11434/v1/",
            "api_key_env": "OLLAMA_API_KEY",
            "model": "qwen2.5:7b",
            "context_window_tokens": 32768,
            "max_output_tokens": 4096,
            "token_safety_margin": 2048,
            "allow_unverified_limits": True,
        }
    )
    assert local_cfg.chat_url() == "http://127.0.0.1:11434/v1/chat/completions"

    with pytest.raises(LLMConfigError):
        load_deepseek_config(
            overrides={
                "provider": "openai_compatible",
                "base_url": "http://api.example.com/v1",
                "model": "demo",
                "context_window_tokens": 32768,
                "allow_unverified_limits": True,
            }
        )
    with pytest.raises(LLMConfigError):
        load_deepseek_config(
            overrides={
                "provider": "openai_compatible",
                "base_url": "https://api.siliconflow.cn/v1/chat/completions",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "context_window_tokens": 32768,
                "allow_unverified_limits": True,
            }
        )
    with pytest.raises(LLMConfigError):
        load_deepseek_config(
            overrides={
                "provider": "openai_compatible",
                "base_url": "https://user:pass@api.siliconflow.cn/v1",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "context_window_tokens": 32768,
                "allow_unverified_limits": True,
            }
        )
    with pytest.raises(LLMConfigError):
        load_deepseek_config(
            overrides={
                "provider": "openai_compatible",
                "base_url": "https://api.siliconflow.cn/v1",
                "api_key_env": "sk-literal-secret-not-env",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "context_window_tokens": 32768,
                "allow_unverified_limits": True,
            }
        )
    with pytest.raises(LLMConfigError):
        load_deepseek_config(overrides={"provider": "openai_compatible"})
