"""Verified DeepSeek model context/output limits (not Cursor account quotas)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# Official docs checked 2026-11-17 (UTC+8 session):
# - https://api-docs.deepseek.com/quick_start/pricing
# - https://api-docs.deepseek.com/api/create-chat-completion
# CONTEXT LENGTH column: 1M for deepseek-flash and deepseek-v4-pro.
# MAX OUTPUT: 384K (393216). max_tokens default when unset: 8K non-thinking, 64K thinking.
# This project only allows thinking=disabled, so default output reserve is 8192.
# Do not treat Cursor/editor quotas as API capacity.

VERIFIED_AT = "2026-11-17"
PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing"
CHAT_COMPLETIONS_URL = "https://api-docs.deepseek.com/api/create-chat-completion"

CONTEXT_WINDOW_TOKENS = 1_000_000
MAX_OUTPUT_TOKENS_CAP = 393_216  # 384K
DEFAULT_MAX_OUTPUT_NON_THINKING = 8_192  # API default when max_tokens omitted
DEFAULT_MAX_OUTPUT_THINKING = 65_536
# Larger default S for request_estimate meters (no proven tokenizer ceiling).
# Does not claim 98% usage is server-safe; see token_meter notes / doc 50.
DEFAULT_TOKEN_SAFETY_MARGIN = 16_384

# Alias / legacy names still accepted by DeepSeek and billed as Flash.
FLASH_ALIASES = frozenset(
    {
        "deepseek-flash",
        "deepseek-v4-flash",
        "deepseek-v4-flash-vision-exp",
        "DeepSeek-V4.1-Flash-1017",
    }
)
PRO_ALIASES = frozenset({"deepseek-v4-pro"})


@dataclass(frozen=True)
class ModelLimits:
    model_id: str
    served_as: str
    context_window_tokens: int
    max_output_tokens_cap: int
    default_max_output_tokens: int
    thinking_default_max_output_tokens: int
    sources: tuple[str, ...]
    verified_at: str
    notes: str

    def public_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "served_as": self.served_as,
            "context_window_tokens": self.context_window_tokens,
            "max_output_tokens_cap": self.max_output_tokens_cap,
            "default_max_output_tokens": self.default_max_output_tokens,
            "thinking_default_max_output_tokens": self.thinking_default_max_output_tokens,
            "sources": list(self.sources),
            "verified_at": self.verified_at,
            "notes": self.notes,
            "reasoning_tokens": (
                "With thinking enabled, reasoning/output share the output budget; "
                "this codebase only permits thinking=disabled so reasoning is not "
                "expected in live requests."
            ),
        }


_FLASH = ModelLimits(
    model_id="deepseek-flash",
    served_as="DeepSeek-V4.1-Flash-1017",
    context_window_tokens=CONTEXT_WINDOW_TOKENS,
    max_output_tokens_cap=MAX_OUTPUT_TOKENS_CAP,
    default_max_output_tokens=DEFAULT_MAX_OUTPUT_NON_THINKING,
    thinking_default_max_output_tokens=DEFAULT_MAX_OUTPUT_THINKING,
    sources=(PRICING_URL, CHAT_COMPLETIONS_URL),
    verified_at=VERIFIED_AT,
    notes=(
        "Official pricing lists CONTEXT LENGTH 1M and MAX OUTPUT 384K. "
        "API docs: max_tokens 1..393216; default 8K when thinking disabled."
    ),
)

_PRO = ModelLimits(
    model_id="deepseek-v4-pro",
    served_as="deepseek-v4-pro",
    context_window_tokens=CONTEXT_WINDOW_TOKENS,
    max_output_tokens_cap=MAX_OUTPUT_TOKENS_CAP,
    default_max_output_tokens=DEFAULT_MAX_OUTPUT_NON_THINKING,
    thinking_default_max_output_tokens=DEFAULT_MAX_OUTPUT_THINKING,
    sources=(PRICING_URL, CHAT_COMPLETIONS_URL),
    verified_at=VERIFIED_AT,
    notes=_FLASH.notes,
)


def resolve_model_limits(model: str) -> ModelLimits | None:
    name = (model or "").strip()
    if not name:
        return None
    if name in FLASH_ALIASES or name.lower() in {a.lower() for a in FLASH_ALIASES}:
        return _FLASH
    if name in PRO_ALIASES or name.lower() in {a.lower() for a in PRO_ALIASES}:
        return _PRO
    return None


def require_model_limits(model: str) -> ModelLimits:
    limits = resolve_model_limits(model)
    if limits is None:
        raise ValueError(
            f"unknown DeepSeek model {model!r}: no verified context/output limits; "
            f"configure an explicit context_window_tokens only with allow_unverified_limits, "
            f"or use a known model id from {PRICING_URL} (verified {VERIFIED_AT})"
        )
    return limits
