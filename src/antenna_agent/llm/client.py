"""DeepSeek Chat Completions client with injectable transport."""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
from dataclasses import dataclass, field
from typing import Any

from antenna_agent.agent.budget import BudgetError, require_positive_int
from antenna_agent.llm.config import DeepSeekConfig
from antenna_agent.llm.errors import (
    LLMAuthError,
    LLMHTTPError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from antenna_agent.llm.transport import Transport, TransportResponse, UrllibTransport


def _redact_text(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "<REDACTED_API_KEY>")


# DeepSeek server-side built-in web tools (free tool-call fee since 2026-11-18,
# billed by model tokens only). Injected only for provider="deepseek" when the
# operator explicitly enables web search.
DEEPSEEK_BUILTIN_WEB_TOOLS = [
    {"type": "deepseek_web_search", "name": "deepseek_web_search"},
    {"type": "deepseek_read_url", "name": "deepseek_read_url"},
]


def _sanitize_schema_node_for_gemini(node: Any) -> Any:
    """Recursively strip JSON Schema fields unsupported by Google Gemini v1beta/openai."""
    if isinstance(node, list):
        return [_sanitize_schema_node_for_gemini(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in {"additionalProperties", "minLength", "maxLength"}:
            continue
        out[k] = _sanitize_schema_node_for_gemini(v)
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {"_note": {"type": "string"}}
    return out


def _sanitize_tools_for_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        t_copy = dict(tool)
        fn = t_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            if "parameters" in fn_copy:
                fn_copy["parameters"] = _sanitize_schema_node_for_gemini(fn_copy["parameters"])
            t_copy["function"] = fn_copy
        sanitized.append(t_copy)
    return sanitized


@dataclass
class ChatResult:
    message: dict[str, Any]
    raw_response: dict[str, Any]
    model: str | None
    usage: dict[str, Any]
    request_count_delta: int
    finish_reason: str | None
    transport_status: int
    timed_out: bool = False
    usage_unknown: bool = False
    cost_unknown: bool = True
    errors: list[str] = field(default_factory=list)
    budget_exhausted: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "model": self.model,
            "usage": self.usage,
            "request_count_delta": self.request_count_delta,
            "finish_reason": self.finish_reason,
            "transport_status": self.transport_status,
            "timed_out": self.timed_out,
            "usage_unknown": self.usage_unknown,
            "cost_unknown": self.cost_unknown,
            "errors": list(self.errors),
            "budget_exhausted": self.budget_exhausted,
        }


class DeepSeekClient:
    """Official DeepSeek Chat Completions client.

    Live network calls require an explicit transport default (UrllibTransport) and
    a present API key. Tests must inject ScriptedTransport — a successful scripted
    exchange does **not** prove the official service is available.
    """

    def __init__(
        self,
        config: DeepSeekConfig,
        *,
        transport: Transport | None = None,
        api_key: str | None = None,
        token_meter: Any | None = None,
        allow_web_search: bool = False,
    ) -> None:
        self.config = config
        self.transport = transport or UrllibTransport()
        self._api_key_override = api_key
        self._token_meter = token_meter
        self._token_budget_override = None
        self.allow_web_search = bool(allow_web_search)
        self.request_count = 0

    def _api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override
        return self.config.resolve_api_key()

    def readiness(self) -> dict[str, Any]:
        cfg = self.config.public_dict()
        live_transport = isinstance(self.transport, UrllibTransport)
        return {
            **cfg,
            "transport": type(self.transport).__name__,
            "ready_for_live_call": bool(cfg["api_key_present"] and live_transport),
            "implementation_status": "implemented",
            "model_api_executed": False,
            "note": (
                "Live DeepSeek verification requires credentials and budget; "
                "scripted transport success is not official-service proof."
            ),
        }

    def resolved_max_output_tokens(self) -> int:
        """Output reserve O that will be sent as max_tokens (never silent omit)."""
        return int(self.resolve_token_budget().output_reserve_tokens)

    def build_request_body(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        enable_builtin_web_search: bool | None = None,
    ) -> dict[str, Any]:
        is_gemini = "generativelanguage.googleapis.com" in self.config.base_url.lower()
        model_id = self.config.model
        if is_gemini and model_id.startswith("models/"):
            model_id = model_id[len("models/") :]
        body: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "stream": False,
        }
        if self.config.provider == "deepseek":
            body["thinking"] = {"type": "disabled"}
        use_web = (
            self.allow_web_search
            if enable_builtin_web_search is None
            else bool(enable_builtin_web_search)
        )
        if use_web and self.config.provider == "deepseek" and not is_gemini:
            # Merge into a NEW list; never mutate the caller's tools list.
            merged: list[dict[str, Any]] = list(tools or [])
            seen: set[tuple[Any, Any]] = set()
            for item in merged:
                if isinstance(item, dict):
                    fn = item.get("function")
                    fn_name = fn.get("name") if isinstance(fn, dict) else None
                    seen.add((item.get("type"), fn_name or item.get("name")))
            for builtin in DEEPSEEK_BUILTIN_WEB_TOOLS:
                key = (builtin["type"], builtin["name"])
                if key not in seen:
                    merged.append(dict(builtin))
                    seen.add(key)
            body["tools"] = merged
        elif tools is not None:
            body["tools"] = _sanitize_tools_for_gemini(tools) if is_gemini else tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        # Always send max_tokens so local O matches the wire request.
        body["max_tokens"] = int(self.resolved_max_output_tokens())
        return body

    def resolve_token_budget(self):
        if self._token_budget_override is not None:
            return self._token_budget_override
        from antenna_agent.agent.token_budget import build_token_budget

        return build_token_budget(
            model=self.config.model,
            max_output_tokens=getattr(self.config, "max_output_tokens", None),
            safety_margin_tokens=getattr(self.config, "token_safety_margin", None),
            context_window_tokens=getattr(self.config, "context_window_tokens", None),
            ordinary_ratio=float(
                getattr(self.config, "context_ordinary_ratio", 0.40) or 0.40
            ),
            emergency_ratio=float(
                getattr(self.config, "context_emergency_ratio", 0.98) or 0.98
            ),
            allow_unverified_limits=bool(
                getattr(self.config, "allow_unverified_limits", False)
            ),
            thinking_enabled=str(getattr(self.config, "thinking", "disabled"))
            != "disabled",
        )[0]

    def resolve_token_meter(self):
        if self._token_meter is not None:
            return self._token_meter
        from antenna_agent.llm.token_meter import build_meter

        return build_meter(str(getattr(self.config, "token_meter", None) or "conservative"))

    def enforce_body_token_budget(self, body: dict[str, Any]):
        """Shared pre-transport gate on the concrete request body."""
        if not bool(getattr(self.config, "token_budget_enabled", True)):
            return None
        from antenna_agent.agent.token_budget import enforce_request_budget

        return enforce_request_budget(
            body=body,
            meter=self.resolve_token_meter(),
            budget=self.resolve_token_budget(),
        )

    def chat_completions(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        allow_retries: bool = True,
        remaining_http_attempts: int | None = None,
        retry_timeouts: bool = False,
        before_attempt: Any | None = None,
    ) -> ChatResult:
        """Send chat completions under a hard remaining HTTP attempt budget.

        ``remaining_http_attempts`` is the shared ceiling for this call (including
        the first send). Cap=1 forbids a second send after 429. Timeouts are not
        retried by default because billing may already have occurred.

        ``before_attempt`` is invoked immediately before every transport send
        (including internal retries). It receives the 1-based attempt index. If it
        raises, the send does not occur and the exception propagates (or is wrapped).

        When ``token_budget_enabled``, the exact request body is measured and must
        satisfy P+O+S<=C before any transport call (including HTTP retries).
        """
        body = self.build_request_body(
            messages=messages, tools=tools, tool_choice=tool_choice
        )
        # Gate on the concrete body before any attempt (retries reuse this body).
        self.enforce_body_token_budget(body)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        secret = self._api_key()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret}",
            "Accept": "application/json",
        }
        url = self.config.chat_url()

        config_attempts = 1 + (self.config.max_retries if allow_retries else 0)
        if remaining_http_attempts is None:
            max_attempts = config_attempts
        else:
            remaining = require_positive_int(
                remaining_http_attempts, name="remaining_http_attempts", allow_zero=True
            )
            if remaining < 1:
                return ChatResult(
                    message={},
                    raw_response={},
                    model=self.config.model,
                    usage={},
                    request_count_delta=0,
                    finish_reason=None,
                    transport_status=0,
                    timed_out=False,
                    usage_unknown=True,
                    cost_unknown=True,
                    budget_exhausted=True,
                    errors=["HTTP attempt budget exhausted before send"],
                )
            max_attempts = min(config_attempts, remaining)

        attempts = 0
        last_error: Exception | None = None
        timed_out = False
        usage_unknown_history = False

        while attempts < max_attempts:
            # Persist/reserve BEFORE incrementing as a completed attempt count on errors
            # that happen prior to send. Attempt index is 1-based for the callback.
            next_attempt = attempts + 1
            if before_attempt is not None:
                try:
                    before_attempt(next_attempt)
                except Exception as exc:  # noqa: BLE001
                    # Reservation failed: do not send. Count zero new transport calls.
                    if isinstance(
                        exc,
                        (LLMTimeoutError, LLMAuthError, LLMRateLimitError, LLMHTTPError, BudgetError),
                    ):
                        raise
                    raise LLMHTTPError(
                        _redact_text(
                            f"before_attempt reservation failed: {type(exc).__name__}: {exc}",
                            secret,
                        ),
                        http_attempts=attempts,
                    ) from exc
            attempts = next_attempt
            self.request_count += 1
            try:
                resp = self.transport.request(
                    method="POST",
                    url=url,
                    headers=headers,
                    body=payload,
                    timeout=self.config.request_timeout_seconds,
                )
            except (TimeoutError, socket.timeout) as exc:
                timed_out = True
                usage_unknown_history = True
                last_error = LLMTimeoutError(
                    _redact_text(
                        f"DeepSeek request timed out after attempt {attempts}",
                        secret,
                    ),
                    request_attempted=True,
                    http_attempts=attempts,
                )
                # Timeout may already be billed — do not auto-retry unless explicit.
                if not retry_timeouts or attempts >= max_attempts:
                    break
                time.sleep(min(0.05 * attempts, 0.2))
                continue
            except (http.client.RemoteDisconnected, ConnectionResetError) as exc:
                usage_unknown_history = True
                last_error = LLMHTTPError(
                    _redact_text(f"transport failure: {type(exc).__name__}", secret),
                    http_attempts=attempts,
                )
                if attempts >= max_attempts:
                    break
                time.sleep(min(0.05 * attempts, 0.2))
                continue
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    timed_out = True
                    usage_unknown_history = True
                    last_error = LLMTimeoutError(
                        "DeepSeek request timed out (URLError)",
                        request_attempted=True,
                        http_attempts=attempts,
                    )
                    if not retry_timeouts or attempts >= max_attempts:
                        break
                    continue
                if isinstance(reason, (http.client.RemoteDisconnected, ConnectionResetError)):
                    usage_unknown_history = True
                    last_error = LLMHTTPError(
                        _redact_text(f"transport failure: {type(reason).__name__}", secret),
                        http_attempts=attempts,
                    )
                    if attempts >= max_attempts:
                        break
                    time.sleep(min(0.05 * attempts, 0.2))
                    continue
                raise LLMHTTPError(
                    _redact_text(f"transport error: {type(exc).__name__}", secret),
                    http_attempts=attempts,
                ) from exc
            except Exception as exc:  # noqa: BLE001
                if isinstance(
                    exc, (LLMTimeoutError, LLMAuthError, LLMRateLimitError, LLMHTTPError, BudgetError)
                ):
                    if getattr(exc, "http_attempts", None) is None:
                        exc.http_attempts = attempts  # type: ignore[attr-defined]
                    raise
                raise LLMHTTPError(
                    _redact_text(f"transport failure: {type(exc).__name__}", secret),
                    http_attempts=attempts,
                ) from exc

            assert isinstance(resp, TransportResponse)
            if resp.status_code in {429, 503, 502}:
                last_error = (
                    LLMRateLimitError(
                        f"{self.config.provider} rate limited or temporarily unavailable",
                        http_attempts=attempts,
                    )
                    if resp.status_code == 429
                    else LLMHTTPError(
                        f"DeepSeek temporary HTTP {resp.status_code}",
                        status_code=resp.status_code,
                        http_attempts=attempts,
                    )
                )
                # Shared budget: with remaining=1 / max_attempts=1, stop after first 429.
                if attempts >= max_attempts:
                    break
                time.sleep(min(0.05 * attempts, 0.2))
                continue
            if resp.status_code in {401, 403}:
                raise LLMAuthError(
                    f"DeepSeek authentication/authorization failed (HTTP {resp.status_code})",
                    http_attempts=attempts,
                )
            if resp.status_code == 402:
                raise LLMAuthError(
                    "DeepSeek payment/balance error (HTTP 402)",
                    http_attempts=attempts,
                )
            if resp.status_code >= 400:
                detail = ""
                try:
                    err_obj = resp.json()
                    if isinstance(err_obj, list) and err_obj and isinstance(err_obj[0], dict):
                        err_obj = err_obj[0]
                    if isinstance(err_obj, dict):
                        err = err_obj.get("error")
                        if isinstance(err, dict):
                            detail = str(err.get("message") or err.get("code") or "")
                        elif isinstance(err, str):
                            detail = err
                        else:
                            detail = str(err_obj.get("message") or "")[:300]
                except Exception:  # noqa: BLE001
                    detail = (resp.body or b"")[:300].decode("utf-8", "replace")
                detail = _redact_text(detail, secret)
                raise LLMHTTPError(
                    f"DeepSeek HTTP {resp.status_code}"
                    + (f": {detail}" if detail else ""),
                    status_code=resp.status_code,
                    http_attempts=attempts,
                )
            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                raise LLMResponseError(
                    "DeepSeek response is not valid JSON",
                    http_attempts=attempts,
                ) from exc
            if not isinstance(data, dict):
                raise LLMResponseError(
                    "DeepSeek response JSON must be an object",
                    http_attempts=attempts,
                )
            # Reflected credentials must never enter a model message or an Agent checkpoint.
            if secret and json.dumps(secret, ensure_ascii=False)[1:-1] in json.dumps(
                data, ensure_ascii=False
            ):
                raise LLMResponseError(
                    "Model response contained the API credential",
                    http_attempts=attempts,
                )
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LLMResponseError(
                    "DeepSeek response missing choices",
                    http_attempts=attempts,
                )
            choice0 = choices[0]
            if not isinstance(choice0, dict):
                raise LLMResponseError(
                    "DeepSeek choice is not an object",
                    http_attempts=attempts,
                )
            message = choice0.get("message")
            if not isinstance(message, dict):
                raise LLMResponseError(
                    "DeepSeek message missing",
                    http_attempts=attempts,
                )
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            usage_unknown = not bool(usage) or usage_unknown_history
            return ChatResult(
                message=message,
                raw_response=data,
                model=data.get("model") or self.config.model,
                usage=usage,
                request_count_delta=attempts,
                finish_reason=choice0.get("finish_reason"),
                transport_status=resp.status_code,
                timed_out=False,
                usage_unknown=usage_unknown,
                cost_unknown=True,
            )

        if timed_out and isinstance(last_error, LLMTimeoutError):
            return ChatResult(
                message={},
                raw_response={},
                model=self.config.model,
                usage={},
                request_count_delta=attempts,
                finish_reason=None,
                transport_status=0,
                timed_out=True,
                usage_unknown=True,
                cost_unknown=True,
                errors=[str(last_error)],
            )
        if last_error:
            # Exact attempt count on the exception object (not guessed by callers).
            last_error.http_attempts = attempts
            if isinstance(last_error, LLMRateLimitError):
                raise LLMRateLimitError(
                    f"{last_error}; http_attempts={attempts}; budget_cap={max_attempts}",
                    http_attempts=attempts,
                ) from last_error
            if isinstance(last_error, LLMHTTPError):
                raise LLMHTTPError(
                    str(last_error),
                    status_code=last_error.status_code,
                    http_attempts=attempts,
                ) from last_error
            raise last_error
        raise LLMHTTPError(
            "DeepSeek request failed with no response",
            http_attempts=attempts,
        )
