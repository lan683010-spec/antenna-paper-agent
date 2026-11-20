"""Token context budget: C/O/S/B, usage ratio, send gate, ordinary/emergency compact."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from antenna_agent.agent.budget import BudgetError, require_positive_int
from antenna_agent.agent.context import (
    CompactionLimits,
    estimate_chars,
    evidence_blocks_hash,
    plan_compaction,
)
from antenna_agent.llm.model_limits import (
    DEFAULT_TOKEN_SAFETY_MARGIN,
    ModelLimits,
    require_model_limits,
    resolve_model_limits,
)
from antenna_agent.llm.token_meter import RequestTokenReport, TokenMeter


@dataclass(frozen=True)
class TokenBudget:
    """B = C - O - S must be positive. Send requires P + O + S <= C."""

    context_window_tokens: int  # C
    output_reserve_tokens: int  # O (must match max_tokens actually sent)
    safety_margin_tokens: int  # S
    ordinary_ratio: float = 0.40
    emergency_ratio: float = 0.98
    model: str = ""
    limits_verified: bool = True
    config_version: str = "token-budget-v1"

    def __post_init__(self) -> None:
        require_positive_int(self.context_window_tokens, name="context_window_tokens")
        require_positive_int(self.output_reserve_tokens, name="output_reserve_tokens")
        require_positive_int(
            self.safety_margin_tokens, name="safety_margin_tokens", allow_zero=True
        )
        if not 0 < self.ordinary_ratio < self.emergency_ratio < 1:
            raise BudgetError("token ratios must satisfy 0 < ordinary < emergency < 1")
        if self.input_budget_tokens <= 0:
            raise BudgetError(
                f"input budget B=C-O-S must be positive; got C={self.context_window_tokens}, "
                f"O={self.output_reserve_tokens}, S={self.safety_margin_tokens}"
            )

    @property
    def input_budget_tokens(self) -> int:
        return (
            self.context_window_tokens
            - self.output_reserve_tokens
            - self.safety_margin_tokens
        )

    def fits(self, prompt_tokens: int) -> bool:
        return (
            prompt_tokens + self.output_reserve_tokens + self.safety_margin_tokens
            <= self.context_window_tokens
        )

    def usage_ratio(self, prompt_tokens: int) -> float:
        b = self.input_budget_tokens
        return float(prompt_tokens) / float(b) if b else float("inf")

    def public_dict(self) -> dict[str, Any]:
        return {
            "C": self.context_window_tokens,
            "O": self.output_reserve_tokens,
            "S": self.safety_margin_tokens,
            "B": self.input_budget_tokens,
            "ordinary_ratio": self.ordinary_ratio,
            "emergency_ratio": self.emergency_ratio,
            "model": self.model,
            "limits_verified": self.limits_verified,
            "config_version": self.config_version,
        }


@dataclass
class TokenBudgetTrace:
    meter_id: str
    meter_version: str
    credibility: str
    model: str
    before_P: int
    after_P: int
    before_ratio: float
    after_ratio: float
    C: int
    O: int
    S: int
    B: int
    tier: str
    purpose: str
    strategy: str
    continued: bool
    target_reached: bool
    notes: list[str] = field(default_factory=list)
    components: dict[str, int] = field(default_factory=dict)
    dropped_evidence_ids: list[str] = field(default_factory=list)

    def public_dict(self) -> dict[str, Any]:
        return {
            "node": "token_budget",
            "meter_id": self.meter_id,
            "meter_version": self.meter_version,
            "credibility": self.credibility,
            "model": self.model,
            "before_P": self.before_P,
            "after_P": self.after_P,
            "before_ratio": self.before_ratio,
            "after_ratio": self.after_ratio,
            "C": self.C,
            "O": self.O,
            "S": self.S,
            "B": self.B,
            "tier": self.tier,
            "purpose": self.purpose,
            "strategy": self.strategy,
            "continued": self.continued,
            "target_reached": self.target_reached,
            "notes": list(self.notes),
            "components": dict(self.components),
            "dropped_evidence_ids": list(self.dropped_evidence_ids),
            "budget_unit": "tokens",
        }


def resolve_output_reserve(
    *,
    configured: int | None,
    default_non_thinking: int,
    default_thinking: int,
    max_output_cap: int,
    model_id: str,
    thinking_enabled: bool = False,
) -> int:
    if configured is None:
        value = default_thinking if thinking_enabled else default_non_thinking
    else:
        value = require_positive_int(configured, name="max_output_tokens")
    if value > max_output_cap:
        raise BudgetError(
            f"max_output_tokens={value} exceeds model cap {max_output_cap} for {model_id}"
        )
    return value


def build_token_budget(
    *,
    model: str,
    max_output_tokens: int | None,
    safety_margin_tokens: int | None = None,
    context_window_tokens: int | None = None,
    ordinary_ratio: float = 0.40,
    emergency_ratio: float = 0.98,
    allow_unverified_limits: bool = False,
    thinking_enabled: bool = False,
) -> tuple[TokenBudget, ModelLimits | None]:
    from antenna_agent.llm.model_limits import (
        DEFAULT_MAX_OUTPUT_NON_THINKING,
        DEFAULT_MAX_OUTPUT_THINKING,
        MAX_OUTPUT_TOKENS_CAP,
    )

    limits = resolve_model_limits(model)
    if limits is None:
        if not allow_unverified_limits or context_window_tokens is None:
            require_model_limits(model)  # raises
        c = require_positive_int(context_window_tokens, name="context_window_tokens")
        o = resolve_output_reserve(
            configured=max_output_tokens,
            default_non_thinking=DEFAULT_MAX_OUTPUT_NON_THINKING,
            default_thinking=DEFAULT_MAX_OUTPUT_THINKING,
            max_output_cap=min(MAX_OUTPUT_TOKENS_CAP, c - 1),
            model_id=model,
            thinking_enabled=thinking_enabled,
        )
        if o >= c:
            raise BudgetError("output reserve must be smaller than context window")
        s = (
            DEFAULT_TOKEN_SAFETY_MARGIN
            if safety_margin_tokens is None
            else require_positive_int(
                safety_margin_tokens, name="token_safety_margin", allow_zero=True
            )
        )
        return (
            TokenBudget(
                context_window_tokens=c,
                output_reserve_tokens=o,
                safety_margin_tokens=s,
                ordinary_ratio=ordinary_ratio,
                emergency_ratio=emergency_ratio,
                model=model,
                limits_verified=False,
            ),
            None,
        )

    o = resolve_output_reserve(
        configured=max_output_tokens,
        default_non_thinking=limits.default_max_output_tokens,
        default_thinking=limits.thinking_default_max_output_tokens,
        max_output_cap=limits.max_output_tokens_cap,
        model_id=limits.model_id,
        thinking_enabled=thinking_enabled,
    )
    c = (
        require_positive_int(context_window_tokens, name="context_window_tokens")
        if context_window_tokens is not None
        else limits.context_window_tokens
    )
    if context_window_tokens is not None and context_window_tokens != limits.context_window_tokens:
        raise BudgetError(
            f"context_window_tokens={context_window_tokens} conflicts with verified "
            f"{limits.context_window_tokens} for {limits.model_id} "
            f"(sources={list(limits.sources)}); omit override or fix config"
        )
    s = (
        DEFAULT_TOKEN_SAFETY_MARGIN
        if safety_margin_tokens is None
        else require_positive_int(
            safety_margin_tokens, name="token_safety_margin", allow_zero=True
        )
    )
    return (
        TokenBudget(
            context_window_tokens=c,
            output_reserve_tokens=o,
            safety_margin_tokens=s,
            ordinary_ratio=ordinary_ratio,
            emergency_ratio=emergency_ratio,
            model=limits.model_id,
            limits_verified=True,
        ),
        limits,
    )


def measure_prompt(
    meter: TokenMeter,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    extra_fields: dict[str, Any] | None = None,
) -> RequestTokenReport:
    return meter.count_request(
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        extra_fields=extra_fields,
    )


# Fields that affect prompt tokenization on the wire (excluding max_tokens / model).
_INPUT_BODY_KEYS = (
    "messages",
    "tools",
    "tool_choice",
    "response_format",
    "stop",
    "functions",
    "function_call",
)


def input_fields_from_body(body: dict[str, Any]) -> dict[str, Any]:
    """Extract input-affecting extras from a chat-completions body (not max_tokens)."""
    extra: dict[str, Any] = {}
    for key in _INPUT_BODY_KEYS:
        if key in {"messages", "tools", "tool_choice"}:
            continue
        if key in body and body[key] is not None:
            extra[key] = body[key]
    # thinking / stream are small but affect the request the server sees.
    for key in ("thinking", "stream", "reasoning_effort"):
        if key in body and body[key] is not None:
            extra[key] = body[key]
    return extra


def measure_request_body(
    meter: TokenMeter,
    body: dict[str, Any],
) -> RequestTokenReport:
    """Measure P from the exact JSON body that would be sent on the wire."""
    if not isinstance(body, dict):
        raise BudgetError("request body must be an object")
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise BudgetError("request body.messages must be a list")
    tools = body.get("tools") if isinstance(body.get("tools"), list) else None
    tool_choice = body.get("tool_choice")
    return measure_prompt(
        meter,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        extra_fields=input_fields_from_body(body) or None,
    )


def enforce_request_budget(
    *,
    body: dict[str, Any],
    meter: TokenMeter,
    budget: TokenBudget,
) -> RequestTokenReport:
    """Refuse transport when the concrete body violates P+O+S<=C.

    ``body['max_tokens']`` must equal ``budget.output_reserve_tokens`` so local O
    matches the wire request. Single shared formula for graph and client.
    """
    if "max_tokens" not in body:
        raise BudgetError("request body missing max_tokens (output reserve O)")
    try:
        wire_o = int(body["max_tokens"])
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"request body max_tokens is not an int: {body.get('max_tokens')!r}") from exc
    if wire_o != budget.output_reserve_tokens:
        raise BudgetError(
            f"wire max_tokens={wire_o} != budget O={budget.output_reserve_tokens}"
        )
    report = measure_request_body(meter, body)
    if not budget.fits(report.prompt_tokens):
        raise BudgetError(
            "token send gate refused transport: "
            f"P={report.prompt_tokens} O={budget.output_reserve_tokens} "
            f"S={budget.safety_margin_tokens} C={budget.context_window_tokens} "
            f"credibility={report.credibility}"
        )
    return report


def _char_soft_for_token_target(
    *,
    messages: list[dict[str, Any]],
    current_tokens: int,
    target_tokens: int,
) -> int:
    chars = max(1, estimate_chars(messages))
    if current_tokens <= 0:
        return max(1, chars // 2)
    scaled = int(chars * max(1, target_tokens) / max(1, current_tokens))
    return max(1, min(chars, scaled))


def _run_compaction(
    messages: list[dict[str, Any]],
    *,
    soft_chars: int,
    hard_chars: int,
    round_index: int,
    emergency: bool,
    tool_result_max_chars: int,
    tool_result_head_chars: int,
    compact_after_rounds: int,
    keep_recent_tool_groups: int,
    measure=None,
    target: int | None = None,
):
    limits = CompactionLimits(
        soft_limit_chars=soft_chars,
        hard_limit_chars=hard_chars,
        compact_after_rounds=1 if emergency else compact_after_rounds,
        tool_result_max_chars=tool_result_max_chars,
        tool_result_head_chars=tool_result_head_chars,
        emergency=emergency,
        keep_recent_tool_groups=keep_recent_tool_groups,
    )
    return plan_compaction(
        messages, limits=limits, round_index=round_index, measure=measure, target=target,
    )


def prepare_messages_for_send(
    state: dict[str, Any],
    *,
    meter: TokenMeter,
    budget: TokenBudget,
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    enable_ordinary: bool = True,
    force_emergency: bool = False,
    max_compact_passes: int = 3,
) -> dict[str, Any]:
    """Compact (optional ordinary / required emergency) then enforce send gate.

    Disabling ordinary savings must not disable the P+O+S<=C send protection.
    """
    before_hash = evidence_blocks_hash(state.get("evidence_blocks", []))
    messages = copy.deepcopy(list(state.get("messages") or []))
    tools_list = tools
    report0 = measure_prompt(
        meter, messages=messages, tools=tools_list, tool_choice=tool_choice
    )
    p0 = report0.prompt_tokens
    r0 = budget.usage_ratio(p0)
    ordinary_floor = budget.ordinary_ratio
    emergency_floor = budget.emergency_ratio
    each_turn = bool(state.get("context_compact_each_turn")) and int(
        state.get("model_requests") or 0
    ) > 0
    want_ordinary = bool(enable_ordinary) and (
        r0 >= ordinary_floor or each_turn or force_emergency
    )
    want_emergency = force_emergency or r0 >= emergency_floor or not budget.fits(p0)

    archive: dict[str, Any] = {}
    summaries: list[dict] = []
    dropped: set[str] = set()
    strategy = "none"
    tier = "none"
    purpose = "none"
    passes = 0
    work = messages
    last_report = report0
    last_emergency_level: str | None = None

    def _apply(plan, *, emergency: bool) -> None:
        nonlocal work, strategy, archive, summaries, dropped, passes, last_emergency_level
        if plan.strategy == "none":
            return
        if emergency and plan.emergency_level:
            last_emergency_level = plan.emergency_level
        if plan.after_chars >= plan.before_chars and not emergency:
            # No token-saving rewrite when char plan has no benefit; re-check tokens below.
            return
        work = plan.messages
        strategy = plan.strategy
        archive.update(plan.archive)
        summaries.extend(plan.summaries)
        dropped.update(plan.dropped_evidence_ids)
        passes += 1

    round_index = int(state.get("model_requests") or 0)
    soft_chars_cfg = int(state.get("context_soft_limit_chars") or 200_000)
    hard_chars_cfg = int(state.get("context_hard_limit_chars") or 600_000)
    tool_max = int(state.get("tool_result_max_chars") or 6000)
    tool_head = int(state.get("tool_result_head_chars") or 600)
    compact_after = int(state.get("compact_after_rounds") or 6)
    keep_recent = int(state.get("context_keep_recent_tool_groups", 1))

    if want_ordinary and not want_emergency:
        tier = "ordinary"
        purpose = "reduce_input"
        target = max(1, int(budget.input_budget_tokens * ordinary_floor))
        soft = min(
            soft_chars_cfg,
            _char_soft_for_token_target(
                messages=work, current_tokens=p0, target_tokens=target
            ),
        )
        if each_turn:
            soft = min(soft, max(1, estimate_chars(work) - 1))
        plan = _run_compaction(
            work,
            soft_chars=soft,
            hard_chars=hard_chars_cfg,
            round_index=round_index,
            emergency=False,
            tool_result_max_chars=tool_max,
            tool_result_head_chars=tool_head,
            compact_after_rounds=compact_after,
            keep_recent_tool_groups=keep_recent,
        )
        before_plan = work
        _apply(plan, emergency=False)
        rem = measure_prompt(
            meter, messages=work, tools=tools_list, tool_choice=tool_choice
        )
        if rem.prompt_tokens >= p0 and work != before_plan:
            # No token benefit → revert rewrite.
            work = before_plan
            strategy = "none"
            archive = {}
            summaries = []
            dropped = set()
            passes = 0
        last_report = measure_prompt(
            meter, messages=work, tools=tools_list, tool_choice=tool_choice
        )

    # Re-evaluate emergency after ordinary pass.
    p_mid = last_report.prompt_tokens
    r_mid = budget.usage_ratio(p_mid)
    if force_emergency or r_mid >= emergency_floor or not budget.fits(p_mid):
        want_emergency = True

    target_reached = True
    if want_emergency:
        tier = "emergency"
        purpose = "avoid_overflow"
        target = max(1, int(budget.input_budget_tokens * ordinary_floor))
        if force_emergency:
            # Server-reported overflow: shrink vs current P even if local r is low.
            cur0 = measure_prompt(
                meter, messages=work, tools=tools_list, tool_choice=tool_choice
            )
            target = min(target, max(1, int(cur0.prompt_tokens * 0.5)))
        if passes < max_compact_passes:
            soft = min(
                soft_chars_cfg,
                _char_soft_for_token_target(messages=work, current_tokens=p_mid, target_tokens=target),
            )
            tmax = min(tool_max, max(64, soft // (20 if force_emergency else 4)))

            def count_tokens(candidate):
                return measure_prompt(
                    meter, messages=candidate, tools=tools_list, tool_choice=tool_choice,
                ).prompt_tokens

            plan = _run_compaction(
                work,
                soft_chars=soft,
                hard_chars=hard_chars_cfg,
                round_index=round_index,
                emergency=True,
                tool_result_max_chars=tmax,
                tool_result_head_chars=tool_head,
                compact_after_rounds=1,
                keep_recent_tool_groups=keep_recent,
                measure=count_tokens,
                target=target,
            )
            last_emergency_level = plan.emergency_level
            _apply(plan, emergency=True)
            last_report = measure_prompt(
                meter, messages=work, tools=tools_list, tool_choice=tool_choice,
            )
        target_reached = last_report.prompt_tokens <= target

    known = {b.get("evidence_id") for b in state.get("evidence_blocks", []) if isinstance(b, dict)}
    if dropped and not dropped <= known:
        return {
            "status": "budget_exhausted",
            "stop_reason": "context_exhausted",
            "answer_status": "budget_exhausted",
            "errors": ["compaction needs evidence reconciliation"],
            "token_send_blocked": True,
            "trace": [{
                "node": "context",
                "strategy": "hard_stop",
                "before_chars": estimate_chars(messages),
                "after_chars": estimate_chars(messages),
                "dropped_evidence_ids": [],
                "round": round_index,
                "tier": tier,
                "purpose": purpose,
                "budget_unit": "tokens",
            }],
            "token_budget_trace": TokenBudgetTrace(
                meter_id=meter.meter_id,
                meter_version=meter.meter_version,
                credibility=str(getattr(meter, "credibility", "unknown")),
                model=budget.model,
                before_P=p0,
                after_P=p0,
                before_ratio=r0,
                after_ratio=r0,
                C=budget.context_window_tokens,
                O=budget.output_reserve_tokens,
                S=budget.safety_margin_tokens,
                B=budget.input_budget_tokens,
                tier=tier,
                purpose=purpose,
                strategy="hard_stop",
                continued=False,
                target_reached=False,
                notes=["unknown evidence ids in compaction"],
            ).public_dict(),
        }

    p_final = last_report.prompt_tokens
    r_final = budget.usage_ratio(p_final)
    unchanged_overflow = force_emergency and p_final >= p0 and work == messages
    continued = budget.fits(p_final) and not unchanged_overflow
    notes = list(last_report.notes)
    if want_emergency and not target_reached and continued:
        notes.append(
            "emergency compacted under B but did not reach ordinary target ratio; continuing"
        )
    if unchanged_overflow:
        notes.append("server rejected the original prompt and compaction could not reduce it")
    if not budget.fits(p_final):
        # Fixed overhead breakdown for recovery.
        fixed_msgs = [
            m
            for m in work
            if m.get("role") in {"system", "user"}
            or (m.get("role") == "assistant" and not m.get("tool_calls"))
        ]
        fixed_report = measure_prompt(
            meter, messages=fixed_msgs, tools=tools_list, tool_choice=tool_choice
        )
        notes.append(
            f"uncompressible_or_remaining P={p_final} exceeds B={budget.input_budget_tokens}; "
            f"fixed_like_P≈{fixed_report.prompt_tokens}; tools_P≈{last_report.components.get('tools', 0)}"
        )

    tb_trace = TokenBudgetTrace(
        meter_id=meter.meter_id,
        meter_version=meter.meter_version,
        credibility=str(last_report.credibility),
        model=budget.model,
        before_P=p0,
        after_P=p_final,
        before_ratio=r0,
        after_ratio=r_final,
        C=budget.context_window_tokens,
        O=budget.output_reserve_tokens,
        S=budget.safety_margin_tokens,
        B=budget.input_budget_tokens,
        tier=tier if tier != "none" else ("guard" if not enable_ordinary else "none"),
        purpose=purpose if purpose != "none" else "send_guard",
        strategy=strategy,
        continued=continued,
        target_reached=target_reached if want_emergency else (strategy == "none" or p_final < p0),
        notes=notes,
        components=dict(last_report.components),
        dropped_evidence_ids=sorted(dropped),
    )

    patch: dict[str, Any] = {
        "messages": work,
        "context_chars": estimate_chars(work),
        "prompt_tokens": p_final,
        "token_budget": budget.public_dict(),
        "token_meter_info": {
            "meter_id": meter.meter_id,
            "meter_version": meter.meter_version,
            "credibility": last_report.credibility,
        },
        "token_budget_trace": tb_trace.public_dict(),
        "trace": [tb_trace.public_dict()] if (strategy != "none" or want_emergency or not continued) else [],
    }
    if strategy != "none":
        # Keep legacy context trace fields for I3-compatible consumers.
        event = {
            "node": "context",
            "strategy": strategy,
            "before_chars": estimate_chars(messages),
            "after_chars": estimate_chars(work),
            "dropped_evidence_ids": sorted(dropped),
            "round": round_index,
            "tier": "emergency" if want_emergency else "ordinary",
            "purpose": "avoid_overflow" if want_emergency else "reduce_input",
            "budget_unit": "tokens",
            "capacity": budget.input_budget_tokens,
            "before_P": p0,
            "after_P": p_final,
        }
        patch["trace"] = [event, *patch.get("trace", [])]
        patch["context_archive"] = {**state.get("context_archive", {}), **archive}
        patch["context_summary"] = list(state.get("context_summary") or []) + summaries
        patch["compacted_evidence_ids"] = sorted(
            set(state.get("compacted_evidence_ids") or []) | set(dropped)
        )
        patch["compaction_count"] = int(state.get("compaction_count") or 0) + 1
    else:
        patch["compaction_count"] = int(state.get("compaction_count") or 0)
        patch["context_archive"] = dict(state.get("context_archive") or {})
        patch["context_summary"] = list(state.get("context_summary") or [])
        patch["compacted_evidence_ids"] = list(state.get("compacted_evidence_ids") or [])

    if last_emergency_level:
        patch["context_report_extra"] = {"emergency_level": last_emergency_level}
    patch["context_emergency_requested"] = False

    if not continued:
        patch.update(
            status="budget_exhausted",
            answer_status="budget_exhausted",
            stop_reason="token_context_exhausted",
            errors=[
                ("server rejected the original prompt and no smaller prompt is available; "
                 if unchanged_overflow else "token budget cannot fit request after bounded compaction; ") +
                f"P={p_final} O={budget.output_reserve_tokens} S={budget.safety_margin_tokens} "
                f"C={budget.context_window_tokens} B={budget.input_budget_tokens}"
            ],
        )
        # Ensure overflow never looks sendable.
        patch["token_send_blocked"] = True

    assert evidence_blocks_hash(state.get("evidence_blocks", [])) == before_hash
    return patch


def is_context_length_error(exc: BaseException) -> bool:
    """Only treat documented context-overflow style errors as retryable."""
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    markers = (
        "context length",
        "context_length",
        "maximum context",
        "max context",
        "prompt is too long",
        "token limit",
        "too many tokens",
        "string_above_max_length",
    )
    if status in {400, 413} and any(m in text for m in markers):
        return True
    if any(m in text for m in markers) and status is None:
        # Some transports wrap without status; still require a marker phrase.
        return True
    return False


def lookup_archive(context_archive: dict[str, Any], ref: str) -> Any | None:
    """Resolve archive_ref / content-addressed snapshot keys."""
    if not isinstance(context_archive, dict):
        return None
    if ref in context_archive:
        return context_archive[ref]
    if ref.startswith("query_ref:"):
        digest = ref.split(":", 1)[1]
        # Scan archived original message snapshots for matching argument hashes.
        from antenna_agent.agent.context import evidence_blocks_hash

        for value in context_archive.values():
            if not isinstance(value, list):
                continue
            for msg in value:
                if not isinstance(msg, dict):
                    continue
                for call in msg.get("tool_calls") or []:
                    fn = (call or {}).get("function") or {}
                    if evidence_blocks_hash(fn.get("arguments", "")) == digest:
                        return {"query_arguments": fn.get("arguments"), "tool_call": call}
        return None
    return context_archive.get(ref)
