"""Injectable token meters. Never claim DeepSeek-server equivalence for estimates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from antenna_agent.hashing import canonical_json

MeterCredibility = Literal[
    "injected",  # test/double; exact for the injected rule only
    "exact_local_text",  # local encoder for raw text spans only
    "request_estimate",  # full chat+tools request estimate; NOT server-exact
]


def _json(value: Any) -> str:
    return canonical_json(value)


@runtime_checkable
class TokenMeter(Protocol):
    meter_id: str
    meter_version: str
    credibility: MeterCredibility

    def count_text(self, text: str) -> int: ...

    def count_request(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> "RequestTokenReport": ...


@dataclass(frozen=True)
class RequestTokenReport:
    prompt_tokens: int
    credibility: MeterCredibility
    meter_id: str
    meter_version: str
    components: dict[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def is_exact(self) -> bool:
        return self.credibility in {"injected", "exact_local_text"} and not any(
            "estimate" in n.lower() for n in self.notes
        )

    def public_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "credibility": self.credibility,
            "meter_id": self.meter_id,
            "meter_version": self.meter_version,
            "components": dict(self.components),
            "notes": list(self.notes),
            "is_exact": self.is_exact and self.credibility == "injected",
        }


@dataclass
class InjectedTokenMeter:
    """Deterministic meter for offline tests. Does not claim DeepSeek equivalence."""

    tokens_per_char: float = 1.0
    tools_flat_tokens: int = 0
    per_message_overhead: int = 0
    meter_id: str = "injected"
    meter_version: str = "test-v1"
    credibility: MeterCredibility = "injected"

    def count_text(self, text: str) -> int:
        return max(0, int(len(text) * self.tokens_per_char))

    def count_request(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> RequestTokenReport:
        msg_tokens = 0
        for msg in messages:
            msg_tokens += self.per_message_overhead
            content = msg.get("content")
            if isinstance(content, str):
                msg_tokens += self.count_text(content)
            elif content is not None:
                msg_tokens += self.count_text(_json(content))
            if msg.get("tool_calls"):
                msg_tokens += self.count_text(_json(msg.get("tool_calls")))
            for key in ("name", "tool_call_id", "role"):
                val = msg.get(key)
                if isinstance(val, str):
                    msg_tokens += self.count_text(val)
        tools_tokens = self.tools_flat_tokens
        if tools:
            tools_tokens += self.count_text(_json(tools))
        choice_tokens = self.count_text(_json(tool_choice)) if tool_choice is not None else 0
        extra_tokens = self.count_text(_json(extra_fields)) if extra_fields else 0
        total = msg_tokens + tools_tokens + choice_tokens + extra_tokens
        return RequestTokenReport(
            prompt_tokens=total,
            credibility=self.credibility,
            meter_id=self.meter_id,
            meter_version=self.meter_version,
            components={
                "messages": msg_tokens,
                "tools": tools_tokens,
                "tool_choice": choice_tokens,
                "extra_fields": extra_tokens,
            },
            notes=("injected meter: exact only under the injected counting rule",),
        )


@dataclass
class ConservativeRequestEstimateMeter:
    """Cautious *estimate* of full-request tokens — NOT a proven DeepSeek upper bound.

    Retrieval note (2026-11-17):
    - https://api-docs.deepseek.com/guides/counting_tokens currently serves the
      generic first-API-call page (no offline official tokenizer procedure).
    - HuggingFace ``deepseek-ai/DeepSeek-V3`` tokenizer_config was intermittently
      unreachable from this environment; no pinned offline tokenizer is shipped.

    Therefore this meter remains ``request_estimate``. Heuristic (est-v2):
    - ≥1 token per Unicode codepoint (avoids under-counting CJK / emoji / IDs
      relative to the prior 0.4×ASCII rule).
    - +8 framing tokens per message; ×``template_fudge_ratio`` (default 1.20)
      for unknown chat templates / tool wrappers.
    Class name ``Conservative`` means "biased upward vs est-v1", **not**
    "mathematically guarantees server acceptance at r=0.98". Pair with a large
    configured ``token_safety_margin``.
    """

    meter_id: str = "conservative_utf_estimate"
    meter_version: str = "est-v2"
    credibility: MeterCredibility = "request_estimate"
    per_message_overhead: int = 8
    template_fudge_ratio: float = 1.20

    def count_text(self, text: str) -> int:
        # One token per codepoint lower bound for local estimate; never exact.
        return len(text) if text else 0

    def count_request(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> RequestTokenReport:
        msg_tokens = 0
        for msg in messages:
            msg_tokens += self.per_message_overhead
            content = msg.get("content")
            if isinstance(content, str):
                msg_tokens += self.count_text(content)
            elif content is not None:
                msg_tokens += self.count_text(_json(content))
            if msg.get("tool_calls"):
                msg_tokens += self.count_text(_json(msg["tool_calls"]))
            for key in ("name", "tool_call_id", "role"):
                val = msg.get(key)
                if isinstance(val, str) and key != "role":
                    msg_tokens += self.count_text(val)
        tools_tokens = self.count_text(_json(tools)) if tools else 0
        choice_tokens = self.count_text(_json(tool_choice)) if tool_choice is not None else 0
        extra_tokens = self.count_text(_json(extra_fields)) if extra_fields else 0
        raw = msg_tokens + tools_tokens + choice_tokens + extra_tokens
        total = int(raw * self.template_fudge_ratio + 0.999)
        return RequestTokenReport(
            prompt_tokens=total,
            credibility=self.credibility,
            meter_id=self.meter_id,
            meter_version=self.meter_version,
            components={
                "messages_raw": msg_tokens,
                "tools": tools_tokens,
                "tool_choice": choice_tokens,
                "extra_fields": extra_tokens,
                "after_template_fudge": total,
            },
            notes=(
                "request_estimate only; not DeepSeek server-exact",
                "no offline official DeepSeek tokenizer bound available in this build",
                "est-v2 uses >=1 token/codepoint + template fudge; NOT a proven ceiling",
                "must not be labeled exact; cannot promise absolute non-overflow at r=0.98",
            ),
        )


def build_meter(kind: str, **kwargs: Any) -> TokenMeter:
    key = (kind or "").strip().lower()
    if key in {"injected", "test", "fixed"}:
        return InjectedTokenMeter(**kwargs)
    if key in {"conservative", "conservative_utf_estimate", "estimate"}:
        return ConservativeRequestEstimateMeter(**kwargs)
    raise ValueError(
        f"unknown token meter {kind!r}; expected injected|conservative "
        "(no silent tiktoken/DeepSeek-equivalence fallback)"
    )
