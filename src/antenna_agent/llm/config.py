"""DeepSeek application config (not raw HTTP body)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from antenna_agent.agent.budget import (
    coalesce_budget,
    require_positive_finite_float,
    require_positive_int,
)
from antenna_agent.llm.errors import LLMConfigError

ALLOWED_BASE_URLS = {
    "https://api.deepseek.com",
    "https://api.deepseek.com/",
}
SUPPORTED_PROVIDERS = frozenset({"deepseek", "openai_compatible"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_API_KEY_ENV = "DEEPSEEK_API_KEY"


@dataclass(frozen=True)
class DeepSeekConfig:
    provider: str
    base_url: str
    api_key_env: str
    model: str
    thinking: str
    stream: bool
    request_timeout_seconds: float
    max_retries: int
    max_model_requests: int
    max_tool_calls: int
    max_http_attempts: int
    max_output_tokens: int | None = None
    context_window_tokens: int | None = None
    token_safety_margin: int | None = None
    token_budget_enabled: bool = True
    token_meter: str = "conservative"
    allow_unverified_limits: bool = False
    context_ordinary_ratio: float = 0.40
    context_emergency_ratio: float = 0.98
    context_compaction: bool = True
    context_compact_each_turn: bool = False
    source_path: str | None = None

    def chat_url(self) -> str:
        base = self.base_url.rstrip("/")
        return f"{base}/chat/completions"

    def api_key_present(self) -> bool:
        return bool(os.environ.get(self.api_key_env))

    def resolve_api_key(self) -> str:
        value = os.environ.get(self.api_key_env)
        if not value:
            raise LLMConfigError(
                f"API key environment variable {self.api_key_env!r} is missing or empty"
            )
        return value

    def public_dict(self) -> dict[str, Any]:
        """Desensitized config for reports (never includes key material)."""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "api_key_present": self.api_key_present(),
            "model": self.model,
            "thinking": self.thinking,
            "stream": self.stream,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_retries": self.max_retries,
            "max_model_requests": self.max_model_requests,
            "max_tool_calls": self.max_tool_calls,
            "max_http_attempts": self.max_http_attempts,
            "max_output_tokens": self.max_output_tokens,
            "context_window_tokens": self.context_window_tokens,
            "token_safety_margin": self.token_safety_margin,
            "token_budget_enabled": self.token_budget_enabled,
            "token_meter": self.token_meter,
            "allow_unverified_limits": self.allow_unverified_limits,
            "context_ordinary_ratio": self.context_ordinary_ratio,
            "context_emergency_ratio": self.context_emergency_ratio,
            "context_compaction": self.context_compaction,
            "context_compact_each_turn": self.context_compact_each_turn,
            "source_path": self.source_path,
        }


def _require_https_official(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme != "https":
        raise LLMConfigError("DeepSeek base_url must use https")
    normalized = f"{parsed.scheme}://{parsed.netloc}"
    if parsed.path not in ("", "/"):
        # Allow only host root; chat path is appended by client.
        raise LLMConfigError(
            "base_url must be the API host root (e.g. https://api.deepseek.com), "
            "not a full /chat/completions path"
        )
    if normalized.rstrip("/") + "/" not in {
        u if u.endswith("/") else u + "/" for u in ALLOWED_BASE_URLS
    } and normalized not in {u.rstrip("/") for u in ALLOWED_BASE_URLS}:
        raise LLMConfigError(
            f"base_url {base_url!r} is not an allowed official DeepSeek endpoint"
        )
    return normalized


def _require_openai_compatible_base_url(base_url: str) -> str:
    """Validate user-configured OpenAI-compatible API root (HTTPS, or loopback HTTP)."""
    text = str(base_url or "").strip()
    if not text:
        raise LLMConfigError("openai_compatible requires an explicit base_url")
    parsed = urlparse(text)
    if not parsed.netloc or not parsed.hostname:
        raise LLMConfigError(f"invalid openai_compatible base_url: {base_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise LLMConfigError("base_url must not embed credentials")
    if parsed.query or parsed.fragment:
        raise LLMConfigError("base_url must not contain query parameters or fragments")
    host = parsed.hostname.lower()
    if parsed.scheme == "http":
        if host not in _LOOPBACK_HOSTS:
            raise LLMConfigError(
                "openai_compatible base_url must use https (http is allowed only for loopback 127.0.0.1/localhost)"
            )
    elif parsed.scheme != "https":
        raise LLMConfigError(f"unsupported base_url scheme: {parsed.scheme!r}")
    path = parsed.path.rstrip("/")
    if path.lower().endswith("/chat/completions"):
        raise LLMConfigError(
            "base_url must be the API root (e.g. https://open.bigmodel.cn/api/paas/v4 or https://api.siliconflow.cn/v1), "
            "not a full /chat/completions path"
        )
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def load_deepseek_config(path: Path | None = None, *, overrides: dict[str, Any] | None = None) -> DeepSeekConfig:
    raw: dict[str, Any]
    source = None
    if path is None:
        raw = {
            "schema_version": 1,
            "provider": "deepseek",
            "thinking": "disabled",
            "stream": False,
            "request_timeout_seconds": 60,
            "max_retries": 2,
            "max_model_requests": 8,
            "max_tool_calls": 12,
        }
    else:
        source = str(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise LLMConfigError("DeepSeek config must be a JSON object")
    if overrides:
        raw = {**raw, **overrides}

    provider = str(raw.get("provider") or "deepseek").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMConfigError(
            f"unsupported provider {provider!r}; allowed: {', '.join(sorted(SUPPORTED_PROVIDERS))}"
        )
    if provider == "deepseek":
        base_url = _require_https_official(str(raw.get("base_url") or DEFAULT_BASE_URL))
        model = str(raw.get("model") or DEFAULT_MODEL).strip()
        api_key_env = str(raw.get("api_key_env") or DEFAULT_API_KEY_ENV).strip()
    else:
        raw_url = raw.get("base_url")
        if raw_url is None or not str(raw_url).strip():
            raise LLMConfigError("openai_compatible requires an explicit base_url")
        base_url = _require_openai_compatible_base_url(str(raw_url))
        raw_model = raw.get("model")
        if raw_model is None or not str(raw_model).strip():
            raise LLMConfigError("openai_compatible requires an explicit model")
        model = str(raw_model).strip()
        api_key_env = str(raw.get("api_key_env") or "OPENAI_API_KEY").strip()
    if (
        not api_key_env
        or api_key_env.upper() in {"API_KEY", "KEY", "TOKEN"}
        or not _ENV_NAME_RE.match(api_key_env)
    ):
        raise LLMConfigError("api_key_env must name an environment variable, not hold a secret")
    if not model:
        raise LLMConfigError("model must be non-empty")
    thinking = str(raw.get("thinking") or "disabled")
    if thinking != "disabled":
        raise LLMConfigError("W02 only supports thinking=disabled")
    stream = bool(raw.get("stream", False))
    if stream:
        raise LLMConfigError("W02 only supports stream=false")
    try:
        timeout = require_positive_finite_float(
            raw["request_timeout_seconds"]
            if "request_timeout_seconds" in raw and raw["request_timeout_seconds"] is not None
            else 60.0,
            name="request_timeout_seconds",
        )
        max_retries = require_positive_int(
            raw["max_retries"] if "max_retries" in raw and raw["max_retries"] is not None else 0,
            name="max_retries",
            allow_zero=True,
        )
        max_model_requests = coalesce_budget(
            raw.get("max_model_requests"), 8, name="max_model_requests"
        )
        max_tool_calls = coalesce_budget(raw.get("max_tool_calls"), 12, name="max_tool_calls")
        # Shared HTTP attempt ceiling across model rounds (includes retries).
        # Default: one attempt per model round when max_retries=0, else model* (1+retries).
        default_http = max_model_requests * (1 + max_retries)
        max_http_attempts = coalesce_budget(
            raw.get("max_http_attempts"), default_http, name="max_http_attempts"
        )
        max_output_tokens = raw.get("max_output_tokens")
        if max_output_tokens is not None:
            max_output_tokens = require_positive_int(
                max_output_tokens, name="max_output_tokens"
            )
        context_window_tokens = raw.get("context_window_tokens")
        if context_window_tokens is not None:
            context_window_tokens = require_positive_int(
                context_window_tokens, name="context_window_tokens"
            )
        token_safety_margin = raw.get("token_safety_margin")
        if token_safety_margin is not None:
            token_safety_margin = require_positive_int(
                token_safety_margin, name="token_safety_margin", allow_zero=True
            )
        token_budget_enabled = bool(raw.get("token_budget_enabled", True))
        token_meter = str(raw.get("token_meter") or "conservative").strip()
        allow_unverified_limits = bool(raw.get("allow_unverified_limits", False))
        context_ordinary_ratio = float(raw.get("context_ordinary_ratio", 0.40))
        context_emergency_ratio = float(raw.get("context_emergency_ratio", 0.98))
        if not 0 < context_ordinary_ratio < context_emergency_ratio < 1:
            raise LLMConfigError(
                "context_ordinary_ratio / context_emergency_ratio must satisfy "
                "0 < ordinary < emergency < 1"
            )
        context_compaction = bool(raw.get("context_compaction", True))
        context_compact_each_turn = bool(raw.get("context_compact_each_turn", False))
    except Exception as exc:  # noqa: BLE001
        raise LLMConfigError(str(exc)) from exc

    # Validate model window / output reserve before any live call.
    try:
        from antenna_agent.agent.token_budget import build_token_budget

        build_token_budget(
            model=model,
            max_output_tokens=max_output_tokens,
            safety_margin_tokens=token_safety_margin,
            context_window_tokens=context_window_tokens,
            ordinary_ratio=context_ordinary_ratio,
            emergency_ratio=context_emergency_ratio,
            allow_unverified_limits=allow_unverified_limits,
            thinking_enabled=(thinking != "disabled"),
        )
    except Exception as exc:  # noqa: BLE001
        raise LLMConfigError(f"token budget config invalid: {exc}") from exc

    return DeepSeekConfig(
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        model=model,
        thinking=thinking,
        stream=stream,
        request_timeout_seconds=timeout,
        max_retries=max_retries,
        max_model_requests=max_model_requests,
        max_tool_calls=max_tool_calls,
        max_http_attempts=max_http_attempts,
        max_output_tokens=max_output_tokens,
        context_window_tokens=context_window_tokens,
        token_safety_margin=token_safety_margin,
        token_budget_enabled=token_budget_enabled,
        token_meter=token_meter,
        allow_unverified_limits=allow_unverified_limits,
        context_ordinary_ratio=context_ordinary_ratio,
        context_emergency_ratio=context_emergency_ratio,
        context_compaction=context_compaction,
        context_compact_each_turn=context_compact_each_turn,
        source_path=source,
    )
