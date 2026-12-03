"""LangGraph Agentic RAG: model decides tools under program budgets."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable

from antenna_agent.agent.budget import BudgetError, coalesce_budget
from antenna_agent.hashing import canonical_json, sha256_text
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.state import AgentState
from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    ToolContext,
    action_idempotency_key,
    execute_tool,
    parse_tool_arguments,
    select_tool_schemas,
)
from antenna_agent.llm.errors import LLMAuthError, LLMHTTPError, LLMRateLimitError, LLMResponseError
from antenna_agent.optional_deps import require_langgraph
from antenna_agent.agent.finish_revalidate import revalidate_finish_payload as _revalidate_finish_payload
from antenna_agent.rag.generate import verify_citations


def _trace(node: str, status: str, **detail: Any) -> dict[str, Any]:
    event = {"node": node, "status": status}
    if detail:
        event["detail"] = detail
    return event


_RETRIEVAL_TOOL_NAMES = frozenset(
    {"search", "route_knowledge", "retrieve", "keyword_search", "vector_search", "hybrid_search"}
)
_TOOL_MESSAGE_METADATA_KEYS = (
    "ok",
    "tool",
    "method",
    "query",
    "mode",
    "materials",
    "idempotent_replay",
    "nudge",
    "search_budget_reached",
    "error",
    "error_type",
    "recovery_hint",
    "truncated_json",
    "degraded",
    "warning",
)
_CONTEXT_BLOCK_KEYS = (
    "evidence_id",
    "page",
    "doc_id",
    "case_id",
    "source_id",
    "heading",
    "score",
)


def format_tool_message_for_llm(
    name: str,
    result: dict[str, Any],
    *,
    prior_evidence_ids: set[str],
    max_block_chars: int = 1600,
) -> dict[str, Any]:
    if name not in _RETRIEVAL_TOOL_NAMES:
        return result
    projected = {
        key: result[key] for key in _TOOL_MESSAGE_METADATA_KEYS if key in result
    }
    blocks = result.get("context_blocks")
    projected_blocks: list[dict[str, Any]] = []
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, dict):
            continue
        evidence_id = block.get("evidence_id")
        if evidence_id is not None and evidence_id in prior_evidence_ids:
            stub = {"evidence_id": evidence_id, "already_in_context": True}
            for key in ("page", "doc_id"):
                if key in block:
                    stub[key] = block[key]
            projected_blocks.append(stub)
            continue
        compact = {key: block[key] for key in _CONTEXT_BLOCK_KEYS if key in block}
        compact.setdefault("evidence_id", evidence_id)
        if "text" in block:
            text = str(block.get("text") or "")
            compact["text"] = (
                text[:max_block_chars] + "...[truncated]"
                if len(text) > max_block_chars
                else text
            )
        projected_blocks.append(compact)
    projected["context_blocks"] = projected_blocks
    return projected


def _deadline_stop(state: AgentState, *, node: str, steps: int) -> dict[str, Any] | None:
    """Refuse the next action when wall/unix deadline already elapsed."""
    deadline_mono = state.get("deadline_monotonic")
    if isinstance(deadline_mono, (int, float)) and time.monotonic() > float(deadline_mono):
        return {
            "status": "budget_exhausted",
            "stop_reason": "max_wall_seconds",
            "answer_status": "budget_exhausted",
            "graph_steps": steps,
            "trace": [_trace(node, "budget_exhausted", reason="deadline_monotonic")],
        }
    deadline_unix = state.get("deadline_unix")
    if isinstance(deadline_unix, (int, float)) and time.time() > float(deadline_unix):
        return {
            "status": "budget_exhausted",
            "stop_reason": "max_wall_seconds",
            "answer_status": "budget_exhausted",
            "graph_steps": steps,
            "trace": [_trace(node, "budget_exhausted", reason="deadline_unix")],
        }
    return None


def _detect_conflict(
    blocks: list[dict[str, Any]],
    *,
    conflict_id: str = "length_demo_085_090",
    parameter_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Structured parameter conflicts first; keep the 0.85/0.90 demo detector."""
    rows: list[dict[str, Any]] = list(parameter_rows or [])
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("status") == "conflict":
            rows.append(block)
        for key in ("rows", "parameters"):
            nested = block.get(key)
            if isinstance(nested, list):
                rows.extend(item for item in nested if isinstance(item, dict))
    structured = [row for row in rows if row.get("status") == "conflict"]
    if structured:
        row = structured[0]
        symbol = str(row.get("symbol") or "parameter")
        candidates = []
        for cand in row.get("candidates") or []:
            if isinstance(cand, dict):
                candidates.append(
                    {
                        "value": cand.get("raw_expression") or cand.get("value"),
                        "unit": cand.get("unit"),
                        "page": cand.get("page") or cand.get("source_page"),
                        "evidence_id": (cand.get("evidence_ids") or [None])[0]
                        if isinstance(cand.get("evidence_ids"), list)
                        else cand.get("evidence_id"),
                    }
                )
        if not candidates:
            candidates = []
        sources = []
        for cand in row.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            for occ in cand.get("occurrences") or cand.get("supports") or []:
                if isinstance(occ, dict):
                    sources.append(
                        {
                            "evidence_id": occ.get("evidence_id"),
                            "page": occ.get("page"),
                            "doc_id": occ.get("doc_id"),
                        }
                    )
        return {
            "kind": "evidence_conflict",
            "conflict_id": f"param_conflict_{symbol}",
            "interrupt_id": f"intr_{uuid.uuid4().hex[:12]}",
            "summary": f"Parameter {symbol} has conflicting paper values.",
            "symbol": symbol,
            "candidates": candidates,
            "evidence_version": sha256_text(
                canonical_json(
                    [row.get("symbol"), row.get("candidates")],
                    ensure_ascii=True,
                )
            )[:16],
            "sources": sources[:8],
            "question_for_user": f"Which {symbol} value should be used for this case?",
            "detector_scope": "parameter_evidence_status_conflict",
        }
    texts = " || ".join(b.get("text") or "" for b in blocks if isinstance(b, dict))
    if "0.85" in texts and "0.90" in texts:
        return {
            "kind": "evidence_conflict",
            "conflict_id": conflict_id,
            "interrupt_id": f"intr_{uuid.uuid4().hex[:12]}",
            "summary": "Retrieved evidence mentions conflicting length_demo values (0.85 vs 0.90).",
            "candidates": [
                {"value": "0.85 mm", "note": "appears in retrieved text"},
                {"value": "0.90 mm", "note": "appears in retrieved text"},
            ],
            "evidence_version": sha256_text(
                canonical_json(
                    sorted(b.get("evidence_id") or "" for b in blocks),
                    ensure_ascii=True,
                )
            )[:16],
            "sources": [
                {
                    "evidence_id": b.get("evidence_id"),
                    "page": b.get("page"),
                    "doc_id": b.get("doc_id"),
                }
                for b in blocks[:5]
                if isinstance(b, dict)
            ],
            "question_for_user": "Which length_demo value should be used for this case?",
            "detector_scope": "demo_length_demo_numeric_literal",
        }
    return None


def _validate_user_decision(decision: Any, payload: dict[str, Any] | None) -> dict[str, Any]:
    """Structured decision must bind to interrupt_id / conflict_id / candidate when present."""
    if isinstance(decision, str):
        decision = {"chosen": decision}
    if not isinstance(decision, dict):
        raise ValueError("user decision must be an object or string")
    if not decision:
        raise ValueError("user decision must not be empty")
    # Truthy arbitrary objects are rejected: require chosen or selected_candidate.
    chosen = decision.get("chosen") or decision.get("selected_candidate") or decision.get("value")
    if not isinstance(chosen, str) or not chosen.strip():
        raise ValueError("user decision must include a non-empty chosen/selected_candidate string")
    if payload:
        if "interrupt_id" in decision and decision["interrupt_id"] != payload.get("interrupt_id"):
            raise ValueError("decision interrupt_id does not match pending interrupt")
        if "conflict_id" in decision and decision["conflict_id"] != payload.get("conflict_id"):
            raise ValueError("decision conflict_id does not match pending conflict")
        candidates = [c.get("value") for c in (payload.get("candidates") or []) if isinstance(c, dict)]
        if candidates and chosen not in candidates and chosen not in {str(c) for c in candidates}:
            # Allow free-text experimental hypothesis marked explicitly.
            if not decision.get("experimental_hypothesis"):
                raise ValueError(
                    f"chosen {chosen!r} is not among conflict candidates; "
                    "set experimental_hypothesis=true to record a non-candidate hypothesis"
                )
    out = dict(decision)
    out["chosen"] = chosen.strip()
    out["validated"] = True
    return out


def _validate_tool_call_batch(
    pending: list[Any],
    *,
    finish_reason: str | None,
    assistant_role: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate whole assistant tool-call batch before any execution."""
    errors: list[str] = []
    if assistant_role is not None and assistant_role != "assistant":
        errors.append(f"tool_calls require assistant role, got {assistant_role!r}")
    if finish_reason == "length":
        errors.append("finish_reason=length: truncated response cannot execute tools")
    if finish_reason not in (None, "tool_calls", "stop") and finish_reason != "length":
        # length already recorded; other unexpected reasons with tools are suspicious.
        if pending:
            errors.append(
                f"finish_reason={finish_reason!r} is inconsistent with non-empty tool_calls"
            )
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, call in enumerate(pending):
        if not isinstance(call, dict):
            errors.append(f"tool_call[{idx}] is not an object")
            continue
        if call.get("type") not in (None, "function"):
            errors.append(f"tool_call[{idx}] has unsupported type {call.get('type')!r}")
        call_id = call.get("id")
        if call_id is None or (isinstance(call_id, str) and not call_id.strip()):
            errors.append(f"tool_call[{idx}] missing non-empty id")
            continue
        if not isinstance(call_id, str):
            errors.append(f"tool_call[{idx}] id must be a string")
            continue
        if call_id in seen_ids:
            errors.append(f"duplicate tool_call id {call_id!r}")
            continue
        seen_ids.add(call_id)
        fn = call.get("function")
        if not isinstance(fn, dict):
            errors.append(f"tool_call[{idx}] function must be an object")
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"tool_call[{idx}] function.name missing")
            continue
        if "arguments" not in fn:
            errors.append(f"tool_call[{idx}] function.arguments missing")
            continue
        validated.append(call)
    return validated, errors


def build_agent_graph(
    *,
    tool_context_factory: Callable[[AgentState], ToolContext],
    model_adapter: ScriptedModelAdapter | None = None,
    deepseek_client: Any | None = None,
    enable_interrupt_on_conflict: bool = True,
    request_ledger_factory: Callable[[], Any] | None = None,
    token_meter: Any | None = None,
):
    """Compile Agentic RAG graph. Model object is closed over (not checkpointed)."""
    START, END, StateGraph = require_langgraph()
    from langgraph.types import interrupt

    adapter = model_adapter
    client = deepseek_client
    injected_meter = token_meter

    def node_prepare(state: AgentState) -> dict[str, Any]:
        question = state.get("question") or ""
        messages = list(state.get("messages") or [])
        if not messages:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a retrieval assistant for one trusted antenna case. "
                        "Use only provided tools. Never change case_id or execute code. "
                        "For English IEEE papers use English technical keywords with method='hybrid'; "
                        "for Chinese sources use Chinese technical keywords as appropriate. "
                        "Avoid repeating identical or zero-hit queries. "
                        "For numerical tables, dimensions, stackups, or material parameters "
                        "(including tables embedded as PDF images), check "
                        "read_case(kind='modeling_spec') or read_case(kind='parameter_evidence') "
                        "FIRST before repeating text searches. Keep searches focused, typically "
                        "2-4 targeted queries; if evidence is absent from retrieved text and case "
                        "reports, call finish_needs_evidence honestly instead of looping. "
                        "After retrieving evidence, you MUST call the finish_answer tool "
                        "with a non-empty answer and citations[].evidence_id from retrieved "
                        "evidence; never end with plain assistant text alone. "
                        "Call finish_answer concisely once sufficient cited evidence is gathered."
                    ),
                },
                {"role": "user", "content": question},
            ]
        return {
            "messages": messages,
            "status": "prepared",
            "graph_steps": int(state.get("graph_steps") or 0) + 1,
            "trace": [_trace("prepare", "ok")],
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
        }

    def _resolve_meter_and_budget(state: AgentState):
        from antenna_agent.agent.token_budget import build_token_budget
        from antenna_agent.llm.token_meter import build_meter

        if not state.get("token_budget_enabled", False) and injected_meter is None:
            return None, None
        meter = injected_meter
        if meter is None:
            kind = state.get("token_meter") or "conservative"
            if not isinstance(kind, str):
                kind = "conservative"
            meter = build_meter(kind)
        model = str(
            state.get("token_budget_model")
            or (getattr(getattr(client, "config", None), "model", None) if client else None)
            or "deepseek-flash"
        )
        budget, _limits = build_token_budget(
            model=model,
            max_output_tokens=state.get("max_output_tokens"),
            safety_margin_tokens=state.get("token_safety_margin"),
            context_window_tokens=state.get("context_window_tokens"),
            ordinary_ratio=float(state.get("context_ordinary_ratio", 0.40)),
            emergency_ratio=float(state.get("context_emergency_ratio", 0.98)),
            allow_unverified_limits=bool(state.get("allow_unverified_limits", False)),
            thinking_enabled=False,
        )
        # Resume safety: refuse silently reusing another model's prior metering snapshot.
        prior = state.get("token_budget") or {}
        if (
            isinstance(prior, dict)
            and prior.get("model")
            and prior.get("model") != budget.model
            and prior.get("config_version")
        ):
            raise BudgetError(
                f"token budget model mismatch on resume: saved={prior.get('model')!r} "
                f"current={budget.model!r}; recompute required"
            )
        return meter, budget

    def node_model(state: AgentState) -> dict[str, Any]:
        from antenna_agent.agent.context import compact_state
        from antenna_agent.agent.token_budget import prepare_messages_for_send

        meter, budget = _resolve_meter_and_budget(state)
        active_tools = select_tool_schemas(state.get("tool_profile") or "full")
        if meter is not None and budget is not None:
            patch = prepare_messages_for_send(
                state,
                meter=meter,
                budget=budget,
                tools=active_tools,
                enable_ordinary=bool(state.get("context_compaction", True)),
                force_emergency=bool(state.get("context_emergency_requested", False)),
            )
            if patch.get("status") == "budget_exhausted" or patch.get("token_send_blocked"):
                return patch
            # Char ceiling remains an independent user constraint after token compact.
            merged = {**state, **patch}
            result = node_model_uncompacted(merged)
            return {
                **patch,
                **result,
                "trace": list(patch.get("trace") or []) + list(result.get("trace") or []),
                "max_output_tokens": budget.output_reserve_tokens,
            }

        # Legacy character compaction path (token budget disabled).
        patch = compact_state(state)
        if patch.get("status") == "budget_exhausted":
            return patch
        result = node_model_uncompacted({**state, **patch})
        return {**patch, **result, "trace": patch.get("trace", []) + result.get("trace", [])}

    def node_model_uncompacted(state: AgentState) -> dict[str, Any]:
        steps = int(state.get("graph_steps") or 0) + 1
        active_tools = select_tool_schemas(state.get("tool_profile") or "full")
        max_steps = coalesce_budget(state.get("max_graph_steps"), 24, name="max_graph_steps")
        max_req = coalesce_budget(state.get("max_model_requests"), 8, name="max_model_requests")
        max_http = coalesce_budget(state.get("max_http_attempts"), max_req, name="max_http_attempts")
        reqs = int(state.get("model_requests") or 0)
        http_so_far = int(state.get("http_attempts") or 0)
        dead = _deadline_stop(state, node="model", steps=steps)
        if dead is not None:
            return dead
        max_ctx = state.get("max_context_chars")
        if max_ctx is not None:
            max_ctx_i = coalesce_budget(max_ctx, 1, name="max_context_chars")
            ctx_len = 0
            for msg in state.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    ctx_len += len(content)
                elif content is not None:
                    ctx_len += len(json.dumps(content, ensure_ascii=False))
            if ctx_len > max_ctx_i:
                return {
                    "status": "budget_exhausted",
                    "stop_reason": "max_context_chars",
                    "answer_status": "budget_exhausted",
                    "graph_steps": steps,
                    "trace": [
                        _trace(
                            "model",
                            "budget_exhausted",
                            reason="max_context_chars",
                            context_chars=ctx_len,
                            max_context_chars=max_ctx_i,
                        )
                    ],
                }
        if steps > max_steps:
            return {
                "status": "budget_exhausted",
                "stop_reason": "max_graph_steps",
                "graph_steps": steps,
                "trace": [_trace("model", "budget_exhausted", reason="max_graph_steps")],
            }
        if reqs >= max_req:
            return {
                "status": "budget_exhausted",
                "stop_reason": "max_model_requests",
                "graph_steps": steps,
                "trace": [_trace("model", "budget_exhausted", reason="max_model_requests")],
            }
        if http_so_far >= max_http and (state.get("mode") or "mock") == "live":
            return {
                "status": "budget_exhausted",
                "stop_reason": "max_http_attempts",
                "graph_steps": steps,
                "http_attempts": http_so_far,
                "trace": [_trace("model", "budget_exhausted", reason="max_http_attempts")],
            }
        if int(state.get("no_progress_count") or 0) >= coalesce_budget(
            state.get("max_no_progress"), 2, name="max_no_progress"
        ):
            return {
                "status": "needs_evidence",
                "answer_status": "needs_evidence",
                "stop_reason": "no_progress",
                "graph_steps": steps,
                "trace": [_trace("model", "stopped", reason="no_progress")],
            }

        mode = state.get("mode") or "mock"
        errors: list[str] = []
        message: dict[str, Any]
        model_api_executed = False
        usage = dict(state.get("token_usage") or {})
        usage_unknown = bool(state.get("usage_unknown"))
        total_req = int(state.get("model_request_count_total") or 0)
        finish_reason: str | None = None
        http_delta = 0

        if mode == "mock":
            if adapter is None:
                return {
                    "status": "failed",
                    "errors": ["mock mode requires ScriptedModelAdapter"],
                    "graph_steps": steps,
                    "trace": [_trace("model", "failed")],
                }
            message = adapter.next_message(state=dict(state))
            model_api_executed = False
            finish_reason = message.get("finish_reason") if isinstance(message, dict) else None
        else:
            if client is None:
                return {
                    "status": "failed",
                    "errors": ["live mode requires DeepSeekClient"],
                    "graph_steps": steps,
                    "trace": [_trace("model", "failed")],
                }
            remaining = max_http - http_so_far
            ledger = request_ledger_factory() if request_ledger_factory else None
            op_id = None
            reserved = 0
            try:
                if ledger is not None:
                    op_id = ledger.begin_operation(
                        kind="chat_completions",
                        summary={"remaining_http_attempts": remaining, "model_round": reqs + 1},
                    )
                if remaining < 1:
                    if ledger is not None and op_id:
                        ledger.mark_unknown(op_id, reason="budget_exhausted_before_send")
                    return {
                        "status": "budget_exhausted",
                        "stop_reason": "max_http_attempts",
                        "answer_status": "budget_exhausted",
                        "graph_steps": steps,
                        "http_attempts": http_so_far,
                        "trace": [_trace("model", "budget_exhausted", reason="max_http_attempts")],
                    }

                def _before_attempt(attempt_index: int) -> None:
                    nonlocal reserved
                    # Every transport send (including internal retries) must persist first.
                    if ledger is None or op_id is None:
                        return
                    if ledger.http_attempts() >= max_http:
                        raise BudgetError(
                            f"HTTP attempt budget exhausted before send "
                            f"(ledger={ledger.http_attempts()}, max={max_http})"
                        )
                    ledger.reserve_attempt(op_id, count=1)
                    reserved = attempt_index

                # Pre-send: client owns the concrete-body gate (shared formula).
                send_messages = list(state.get("messages") or [])
                overflow_hold: dict[str, Any] = {}

                def _with_overflow_persist(ret: dict[str, Any]) -> dict[str, Any]:
                    """Merge second-chance emergency compact into every exit path."""
                    patch = overflow_hold.get("patch") or {}
                    if not patch:
                        return ret
                    out = dict(ret)
                    for key in (
                        "context_archive",
                        "context_summary",
                        "compacted_evidence_ids",
                        "compaction_count",
                        "context_chars",
                        "prompt_tokens",
                        "token_budget",
                        "token_meter_info",
                        "token_budget_trace",
                        "token_send_blocked",
                        "context_report_extra",
                    ):
                        if key not in patch:
                            continue
                        if key == "context_archive":
                            out[key] = {
                                **(out.get(key) or {}),
                                **(patch.get(key) or {}),
                            }
                        elif key == "compacted_evidence_ids":
                            out[key] = sorted(
                                set(out.get(key) or []) | set(patch.get(key) or [])
                            )
                        else:
                            out[key] = patch[key]
                    # Prefer compacted messages on failure paths that did not append
                    # a new assistant turn yet.
                    if "messages" not in ret and isinstance(patch.get("messages"), list):
                        out["messages"] = patch["messages"]
                    elif ret.get("status") in {
                        "budget_exhausted",
                        "failed",
                        "model_unknown",
                    } and isinstance(patch.get("messages"), list):
                        # Keep compacted history even when the model call failed.
                        if not ret.get("pending_tool_calls") and ret.get("status") != "model_text":
                            # If ret already rebuilt messages with an assistant append,
                            # leave them; otherwise restore compacted base.
                            if len(ret.get("messages") or []) <= len(patch["messages"]):
                                out["messages"] = list(patch["messages"]) + list(
                                    (ret.get("messages") or [])[len(patch["messages"]) :]
                                )
                    overflow_traces = list(patch.get("trace") or [])
                    if overflow_traces:
                        # Append once under reducer semantics (caller may concat again).
                        out["trace"] = overflow_traces + list(ret.get("trace") or [])
                    return out

                if state.get("token_send_blocked"):
                    return {
                        "status": "budget_exhausted",
                        "stop_reason": "token_context_exhausted",
                        "answer_status": "budget_exhausted",
                        "errors": list(state.get("errors") or ["token send blocked"]),
                        "graph_steps": steps,
                        "trace": [_trace("model", "budget_exhausted", reason="token_send_blocked")],
                    }

                from antenna_agent.agent.token_budget import (
                    is_context_length_error,
                    prepare_messages_for_send,
                )

                # Align meter/budget with client so graph preview and transport share one gate.
                meter_live, budget_live = _resolve_meter_and_budget(state)
                if meter_live is not None:
                    client._token_meter = meter_live  # type: ignore[attr-defined]
                if budget_live is not None:
                    client._token_budget_override = budget_live  # type: ignore[attr-defined]

                overflow_retried = False
                result = None
                while True:
                    try:
                        # Same body the client will send; gate uses shared enforce.
                        preview = client.build_request_body(
                            messages=send_messages, tools=active_tools
                        )
                        client.enforce_body_token_budget(preview)
                        result = client.chat_completions(
                            messages=send_messages,
                            tools=active_tools,
                            remaining_http_attempts=remaining,
                            before_attempt=_before_attempt if ledger is not None else None,
                        )
                        break
                    except LLMHTTPError as overflow_exc:
                        if overflow_retried or not is_context_length_error(overflow_exc):
                            raise
                        # At most one documented context-overflow emergency compact + retry.
                        overflow_retried = True
                        exact = getattr(overflow_exc, "http_attempts", None)
                        if isinstance(exact, int) and exact > 0:
                            remaining = max(0, remaining - exact)
                            http_so_far = http_so_far + exact
                            if ledger is not None and op_id:
                                ledger.mark_attempted(op_id, http_attempts_delta=exact)
                        if remaining < 1:
                            raise
                        meter2, budget2 = _resolve_meter_and_budget(state)
                        if meter2 is None or budget2 is None:
                            raise
                        emergency_state = {
                            **state,
                            "messages": send_messages,
                            "context_emergency_requested": True,
                        }
                        overflow_patch = prepare_messages_for_send(
                            emergency_state,
                            meter=meter2,
                            budget=budget2,
                            tools=active_tools,
                            enable_ordinary=False,
                            force_emergency=True,
                        )
                        overflow_hold["patch"] = overflow_patch
                        if overflow_patch.get("token_send_blocked"):
                            return _with_overflow_persist(
                                {
                                    "status": "budget_exhausted",
                                    "stop_reason": "token_context_exhausted",
                                    "answer_status": "budget_exhausted",
                                    "errors": list(
                                        overflow_patch.get("errors")
                                        or ["overflow compact still exceeds budget"]
                                    ),
                                    "model_requests": reqs + 1,
                                    "http_attempts": http_so_far,
                                    "graph_steps": steps,
                                    "messages": overflow_patch.get("messages", send_messages),
                                    "trace": [
                                        _trace(
                                            "model",
                                            "budget_exhausted",
                                            reason="overflow_compact_still_blocked",
                                        )
                                    ],
                                }
                            )
                        send_messages = list(
                            overflow_patch.get("messages") or send_messages
                        )
                        state = {**state, **overflow_patch}
                assert result is not None
                http_delta = int(result.request_count_delta or 0)
                if ledger is not None and op_id:
                    # Reservations already counted each send; sync totals only if needed.
                    if http_delta:
                        ledger.mark_attempted(op_id, http_attempts_delta=http_delta)
                    if result.timed_out or result.budget_exhausted:
                        ledger.mark_unknown(
                            op_id,
                            reason="timeout" if result.timed_out else "budget_exhausted",
                        )
                    else:
                        ledger.mark_completed(
                            op_id,
                            result_summary={
                                "finish_reason": result.finish_reason,
                                "transport_status": result.transport_status,
                                "usage_unknown": result.usage_unknown,
                            },
                        )
                        ledger.bump_model_rounds(1)
            except BudgetError as exc:
                http_delta = reserved if reserved >= 1 else 0
                if ledger is not None and op_id:
                    if http_delta:
                        ledger.mark_attempted(op_id, http_attempts_delta=http_delta)
                    ledger.mark_unknown(op_id, reason="BudgetError")
                reason = (
                    "token_send_gate"
                    if "token send gate" in str(exc).lower()
                    or "p=" in str(exc).lower()
                    else "before_attempt_BudgetError"
                )
                stop = (
                    "token_context_exhausted"
                    if reason == "token_send_gate"
                    else "max_http_attempts"
                )
                return _with_overflow_persist(
                    {
                        "status": "budget_exhausted",
                        "stop_reason": stop,
                        "answer_status": "budget_exhausted",
                        "errors": [str(exc)],
                        "model_requests": reqs,
                        "http_attempts": http_so_far + http_delta,
                        "model_request_count_total": total_req + http_delta,
                        "usage_unknown": True,
                        "cost_unknown": True,
                        "graph_steps": steps,
                        "trace": [
                            _trace(
                                "model",
                                "budget_exhausted",
                                reason=reason,
                                http_attempts_delta=http_delta,
                            )
                        ],
                    }
                )
            except (LLMRateLimitError, LLMAuthError, LLMHTTPError, LLMResponseError) as exc:
                # Prefer exact count from the client exception; never invent a lower number.
                exact = getattr(exc, "http_attempts", None)
                if isinstance(exact, int) and exact >= 0:
                    http_delta = exact
                elif reserved >= 1:
                    http_delta = reserved
                else:
                    http_delta = 0  # request never left; do not claim execution
                if ledger is not None and op_id:
                    if http_delta:
                        ledger.mark_attempted(op_id, http_attempts_delta=http_delta)
                    ledger.mark_unknown(op_id, reason=type(exc).__name__)
                return _with_overflow_persist(
                    {
                        "status": "failed",
                        "errors": [str(exc)],
                        "model_requests": reqs + 1,
                        "http_attempts": http_so_far + http_delta,
                        "model_request_count_total": total_req + http_delta,
                        "usage_unknown": True,
                        "cost_unknown": True,
                        "graph_steps": steps,
                        "stop_reason": type(exc).__name__,
                        "trace": [
                            _trace(
                                "model",
                                "error",
                                error_type=type(exc).__name__,
                                http_attempts_delta=http_delta,
                            )
                        ],
                    }
                )
            finally:
                close = getattr(ledger, "close", None) if ledger is not None else None
                if callable(close):
                    close()

            model_api_executed = not result.timed_out
            total_req += result.request_count_delta
            if result.budget_exhausted:
                return _with_overflow_persist(
                    {
                        "status": "budget_exhausted",
                        "stop_reason": "max_http_attempts",
                        "errors": result.errors,
                        "model_requests": reqs,
                        "http_attempts": http_so_far,
                        "graph_steps": steps,
                        "trace": [
                            _trace("model", "budget_exhausted", reason="remaining_http")
                        ],
                    }
                )
            if result.timed_out:
                return _with_overflow_persist(
                    {
                        "status": "model_unknown",
                        "stop_reason": "timeout_unknown",
                        "errors": result.errors
                        or [
                            "model request timed out; usage may be billed but is unknown"
                        ],
                        "model_requests": reqs + 1,
                        "http_attempts": http_so_far + http_delta,
                        "model_request_count_total": total_req,
                        "usage_unknown": True,
                        "cost_unknown": True,
                        "model_api_executed": True,
                        "graph_steps": steps,
                        "trace": [_trace("model", "timeout_unknown")],
                    }
                )
            if result.errors and not result.message:
                return _with_overflow_persist(
                    {
                        "status": "failed",
                        "errors": result.errors,
                        "model_requests": reqs + 1,
                        "http_attempts": http_so_far + http_delta,
                        "model_request_count_total": total_req,
                        "graph_steps": steps,
                        "trace": [_trace("model", "error")],
                    }
                )
            message = result.message
            finish_reason = result.finish_reason
            if result.usage:
                for k, v in result.usage.items():
                    if isinstance(v, (int, float)):
                        usage[k] = float(usage.get(k) or 0) + float(v)
            # Prior unknown history must survive a later success.
            usage_unknown = usage_unknown or result.usage_unknown
            model_api_executed = True

        if not isinstance(message, dict):
            return {
                "status": "failed",
                "errors": ["model message is not an object"],
                "graph_steps": steps,
                "trace": [_trace("model", "failed")],
            }
        # Normalize role for protocol checks.
        if "role" not in message:
            message = {**message, "role": "assistant"}
        tool_calls = message.get("tool_calls")
        messages = list(state.get("messages") or [])
        messages.append(message)
        pending = list(tool_calls) if isinstance(tool_calls, list) else []
        success_ret = {
            "messages": messages,
            "pending_tool_calls": pending,
            "pending_finish_reason": finish_reason,
            "model_requests": reqs + 1,
            "http_attempts": http_so_far + http_delta,
            "model_request_count_total": (
                int(state.get("model_request_count_total") or 0)
                if mode == "mock"
                else total_req
            ),
            "token_usage": usage,
            "usage_unknown": usage_unknown,
            "cost_unknown": True,
            "model_api_executed": bool(state.get("model_api_executed")) or model_api_executed,
            "status": "awaiting_tools" if pending else "model_text",
            "graph_steps": steps,
            "errors": errors,
            "trace": [
                _trace(
                    "model",
                    "ok",
                    mode=mode,
                    tool_call_count=len(pending),
                    model_api_executed=model_api_executed,
                    http_attempts_delta=http_delta,
                    finish_reason=finish_reason,
                )
            ],
        }
        if mode == "live":
            return _with_overflow_persist(success_ret)
        return success_ret


    def node_tools(state: AgentState) -> dict[str, Any]:
        steps = int(state.get("graph_steps") or 0) + 1
        dead = _deadline_stop(state, node="tools", steps=steps)
        if dead is not None:
            return dead
        max_tools = coalesce_budget(state.get("max_tool_calls"), 12, name="max_tool_calls")
        tool_count = int(state.get("tool_calls") or 0)
        search_calls = int(state.get("search_calls") or 0)
        max_search_raw = state.get("max_search_calls")
        max_searches = (
            coalesce_budget(max_search_raw, 6, name="max_search_calls")
            if max_search_raw is not None
            else None
        )
        parameter_rows = [
            row for row in (state.get("parameter_rows") or []) if isinstance(row, dict)
        ]
        pending_raw = list(state.get("pending_tool_calls") or [])
        finish_reason = state.get("pending_finish_reason")
        if not pending_raw:
            return {
                "status": "needs_evidence",
                "answer_status": "needs_evidence",
                "stop_reason": "empty_tool_calls",
                "graph_steps": steps,
                "search_calls": search_calls,
                "pending_finish_reason": None,
                "trace": [_trace("tools", "empty")],
            }

        messages_for_role = list(state.get("messages") or [])
        last_assistant_role = None
        for msg in reversed(messages_for_role):
            if isinstance(msg, dict) and msg.get("tool_calls"):
                last_assistant_role = msg.get("role")
                break
        validated, protocol_errors = _validate_tool_call_batch(
            pending_raw,
            finish_reason=finish_reason,
            assistant_role=last_assistant_role,
        )
        if protocol_errors:
            # Protocol failure: do not execute any tools (including finish).
            messages = list(state.get("messages") or [])
            # Still attach error tool messages for any calls that had usable ids.
            for call in pending_raw:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id.strip():
                    continue
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(
                            {
                                "ok": False,
                                "error": "protocol_rejected",
                                "errors": protocol_errors,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            return {
                "messages": messages,
                "pending_tool_calls": [],
                "pending_finish_reason": None,
                "status": "failed",
                "answer_status": "failed",
                "stop_reason": "protocol_rejected",
                "errors": protocol_errors,
                "graph_steps": steps,
                "tool_calls": tool_count,
                "search_calls": search_calls,
                "trace": [_trace("tools", "protocol_rejected", errors=protocol_errors)],
            }

        ctx = tool_context_factory(state)
        evidence = list(state.get("evidence_blocks") or [])
        evidence_ids = list(state.get("evidence_ids") or [])
        prior_id_set = set(evidence_ids)
        seen = list(state.get("seen_queries") or [])
        action_results = dict(state.get("action_results") or {})
        messages = list(state.get("messages") or [])
        truly_new_ids: list[str] = []
        finished_payload: dict[str, Any] | None = None
        errors: list[str] = []
        illegal = False
        retrieval_ran = False

        profile = state.get("tool_profile") or "full"
        allowed_names = ALLOWED_TOOL_NAMES if profile == "full" else {
            schema["function"]["name"] for schema in select_tool_schemas(profile)
        }
        for call in validated:
            if tool_count >= max_tools:
                return {
                    "status": "budget_exhausted",
                    "stop_reason": "max_tool_calls",
                    "tool_calls": tool_count,
                    "search_calls": search_calls,
                    "graph_steps": steps,
                    "messages": messages,
                    "evidence_blocks": evidence,
                    "evidence_ids": evidence_ids,
                    "action_results": action_results,
                    "seen_queries": seen,
                    "pending_tool_calls": [],
                    "pending_finish_reason": None,
                    "trace": [_trace("tools", "budget_exhausted")],
                }
            call_id = call["id"]
            fn = call["function"]
            name = str(fn.get("name") or "")
            if name not in allowed_names:
                illegal = True
                result = {
                    "ok": False,
                    "tool": name,
                    "error": f"tool not allowed: {name}",
                    "error_type": "illegal_tool",
                }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                errors.append(result["error"])
                tool_count += 1
                continue
            try:
                args = parse_tool_arguments(fn.get("arguments"))
            except ValueError as exc:
                result = {
                    "ok": False,
                    "tool": name,
                    "error": str(exc),
                    "error_type": "invalid_arguments",
                    "recovery_hint": (
                        "Resend a shorter, complete JSON object for this tool or call "
                        "finish_answer concisely with already-retrieved evidence."
                    ),
                }
                if "truncated" in str(exc).lower():
                    result["truncated_json"] = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                errors.append(str(exc))
                tool_count += 1
                continue

            if (
                name in _RETRIEVAL_TOOL_NAMES
                and max_searches is not None
                and search_calls >= max_searches
            ):
                result = {
                    "ok": False,
                    "tool": name,
                    "error_type": "search_budget_reached",
                    "search_budget_reached": True,
                    "search_calls": search_calls,
                    "max_search_calls": max_searches,
                    "nudge": (
                        "Search call cap reached. Do not search again; call "
                        "read_case(kind='modeling_spec') if needed or call finish_answer / "
                        "finish_needs_evidence immediately using already-retrieved evidence_ids."
                    ),
                }
                tool_count += 1
                retrieval_ran = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                continue

            key = action_idempotency_key(
                name,
                args,
                case_id=str(state.get("case_id") or ""),
                retrieval_identity=state.get("retrieval_identity"),
            )
            if key in action_results:
                result = dict(action_results[key])
                result["idempotent_replay"] = True
                # Replay may reuse computation; finish validity is re-judged now.
                if name == "finish_answer":
                    result = _revalidate_finish_payload(
                        result, ctx=ctx, evidence_blocks=evidence
                    )
            else:
                result = execute_tool(
                    name=name,
                    arguments=args,
                    ctx=ctx,
                    evidence_blocks=evidence,
                )
                action_results[key] = dict(result)
            tool_count += 1
            if name in _RETRIEVAL_TOOL_NAMES:
                search_calls += 1
            new_only = []
            if result.get("ok") and result.get("context_blocks"):
                batch_ids = [
                    b["evidence_id"] for b in result["context_blocks"] if b.get("evidence_id")
                ]
                new_only = [eid for eid in batch_ids if eid not in prior_id_set]
            if result.get("idempotent_replay") or (
                not new_only and name in {"search", "route_knowledge", "retrieve"}
            ):
                result["nudge"] = (
                    "No new evidence returned (or duplicate query). Switch to English keywords "
                    "/ hybrid search, or call finish_answer using already-retrieved evidence_ids."
                )
            if (
                name in _RETRIEVAL_TOOL_NAMES
                and max_searches is not None
                and search_calls >= max(3, max_searches - 2)
                and not result.get("nudge")
            ):
                remaining = max(0, max_searches - search_calls)
                result["nudge"] = (
                    f"Search budget: {search_calls}/{max_searches} used; {remaining} remaining. "
                    "Converge now: call read_case(kind='modeling_spec') if needed, or call "
                    "finish_answer / finish_needs_evidence using already-retrieved evidence_ids."
                )
            llm_result = format_tool_message_for_llm(
                name, result, prior_evidence_ids=prior_id_set
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(llm_result, ensure_ascii=False),
                }
            )

            if result.get("finished"):
                # Do not break early: finish is accepted only after conflict check below.
                # Fresh execute_tool already revalidated; replay path did above.
                if name == "finish_answer" and not result.get("validity_rechecked"):
                    result = _revalidate_finish_payload(
                        result, ctx=ctx, evidence_blocks=evidence
                    )
                finished_payload = result
                continue

            if (
                result.get("ok")
                and name == "submit_structured_proposal"
                and isinstance(result.get("structured_proposal"), dict)
            ):
                # Keep latest validated proposal on graph state for public result / resume.
                out_proposal = dict(result["structured_proposal"])
                action_results[key] = dict(result)
                # Stash under a stable side channel consumed by _public_result.
                action_results["__structured_proposal__"] = {
                    "tool": name,
                    "structured_proposal": out_proposal,
                    "proposal": out_proposal,
                }

            if result.get("ok") and isinstance(result.get("rows"), list):
                parameter_rows.extend(
                    row for row in result["rows"] if isinstance(row, dict)
                )

            if result.get("ok") and result.get("context_blocks"):
                retrieval_ran = True
                blocks = result["context_blocks"]
                evidence.extend(blocks)
                seen_e = set()
                deduped = []
                for b in evidence:
                    eid = b.get("evidence_id")
                    if eid in seen_e:
                        continue
                    seen_e.add(eid)
                    deduped.append(b)
                evidence = deduped
                batch_ids = [b["evidence_id"] for b in blocks if b.get("evidence_id")]
                # Progress = set difference vs prior evidence IDs (not replay/cache hits).
                new_only = [eid for eid in batch_ids if eid not in prior_id_set]
                truly_new_ids.extend(new_only)
                prior_id_set.update(batch_ids)
                evidence_ids = list(dict.fromkeys(evidence_ids + batch_ids))
                qkey = f"{result.get('method')}:{result.get('query')}"
                seen.append(qkey)

        no_progress = int(state.get("no_progress_count") or 0)
        if truly_new_ids:
            no_progress = 0
        else:
            # Only count no-progress when a retrieval tool ran (or finish without new ids).
            if retrieval_ran or finished_payload is None:
                no_progress += 1

        out: dict[str, Any] = {
            "messages": messages,
            "pending_tool_calls": [],
            "pending_finish_reason": None,
            "evidence_blocks": evidence,
            "evidence_ids": evidence_ids,
            "parameter_rows": parameter_rows,
            "action_results": action_results,
            "tool_calls": tool_count,
            "search_calls": search_calls,
            "seen_queries": seen,
            "no_progress_count": no_progress,
            "graph_steps": steps,
            "errors": errors,
            "trace": [
                _trace(
                    "tools",
                    "ok",
                    tool_calls=tool_count,
                    new_evidence=len(set(truly_new_ids)),
                    illegal=illegal,
                )
            ],
        }
        stash = action_results.get("__structured_proposal__")
        if isinstance(stash, dict) and isinstance(stash.get("structured_proposal"), dict):
            out["structured_proposal"] = dict(stash["structured_proposal"])
        elif isinstance(state.get("structured_proposal"), dict):
            out["structured_proposal"] = dict(state["structured_proposal"])
        # Priority: illegal > conflict interrupt (before accepting finish) > finish > continue
        if illegal and finished_payload is None:
            out["status"] = "failed"
            out["stop_reason"] = "illegal_tool"
            out["answer_status"] = "failed"
            return out

        conflict = _detect_conflict(
            evidence,
            parameter_rows=parameter_rows,
        ) if enable_interrupt_on_conflict else None
        decision = state.get("user_decision")

        def _conflict_resolved(dec: Any, conf: dict[str, Any]) -> bool:
            if not isinstance(dec, dict) or not dec.get("validated"):
                return False
            if dec.get("conflict_id") and dec["conflict_id"] != conf.get("conflict_id"):
                return False
            # Prior decision for a different evidence_version cannot clear a new conflict.
            if dec.get("evidence_version") and dec["evidence_version"] != conf.get("evidence_version"):
                return False
            return bool(dec.get("chosen"))

        if conflict and not _conflict_resolved(decision, conflict):
            out["status"] = "interrupted"
            out["interrupt_payload"] = conflict
            # Never accept finish while conflict is unresolved.
            return out

        if illegal:
            out["status"] = "failed"
            out["stop_reason"] = "illegal_tool"
            out["answer_status"] = "failed"
            return out

        if finished_payload is not None:
            # Accept needs_evidence / citation_rejected as terminal tool outcomes.
            ans_status = finished_payload.get("answer_status")
            if ans_status in {"needs_evidence", "citation_rejected"}:
                out["status"] = "needs_evidence"
                out["answer"] = None
                out["answer_status"] = ans_status
                out["citations"] = []
                out["stop_reason"] = ans_status
                if finished_payload.get("errors"):
                    out["errors"] = errors + list(finished_payload.get("errors") or [])
                return out
            out["status"] = "finished"
            out["answer"] = finished_payload.get("answer")
            out["answer_status"] = ans_status
            out["citations"] = finished_payload.get("citations") or []
            out["stop_reason"] = ans_status
            if finished_payload.get("errors"):
                out["errors"] = errors + list(finished_payload.get("errors") or [])
            return out

        out["status"] = "continue"
        return out

    def node_interrupt(state: AgentState) -> dict[str, Any]:
        payload = state.get("interrupt_payload") or {
            "kind": "generic",
            "question_for_user": "Provide a decision to continue.",
        }
        from antenna_agent.agent.persistence import normalize_decision_for_digest, raw_decision_digest

        raw_decision = interrupt(payload)
        raw_digest = raw_decision_digest(raw_decision)
        try:
            decision = _validate_user_decision(raw_decision, payload if isinstance(payload, dict) else None)
            if isinstance(payload, dict):
                decision.setdefault("interrupt_id", payload.get("interrupt_id"))
                decision.setdefault("conflict_id", payload.get("conflict_id"))
                decision.setdefault("evidence_version", payload.get("evidence_version"))
            # Keep original confirmation separate from derived/validated fields.
            decision["raw_decision"] = normalize_decision_for_digest(raw_decision)
            decision["raw_decision_digest"] = raw_digest
        except ValueError as exc:
            decision = {
                "validated": False,
                "error": str(exc),
                "raw_decision": normalize_decision_for_digest(raw_decision),
                "raw_decision_digest": raw_digest,
            }
            messages = list(state.get("messages") or [])
            return {
                "user_decision": decision,
                "messages": messages,
                "status": "failed",
                "answer_status": "failed",
                "stop_reason": "invalid_decision",
                "errors": [str(exc)],
                "interrupt_payload": None,
                "graph_steps": int(state.get("graph_steps") or 0) + 1,
                "trace": [_trace("interrupt", "invalid_decision")],
            }
        messages = list(state.get("messages") or [])
        # Inject validated decision into model-visible messages (not only Python state).
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "type": "human_decision",
                        "decision": {
                            k: v
                            for k, v in decision.items()
                            if k not in {"raw_decision"}
                        },
                        "interrupt_id": payload.get("interrupt_id") if isinstance(payload, dict) else None,
                        "conflict_id": payload.get("conflict_id") if isinstance(payload, dict) else None,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        return {
            "user_decision": decision,
            "messages": messages,
            "status": "resumed",
            "interrupt_payload": None,
            "graph_steps": int(state.get("graph_steps") or 0) + 1,
            "trace": [
                _trace(
                    "interrupt",
                    "resumed",
                    decision_type=type(decision).__name__,
                    validated=True,
                    raw_decision_digest=raw_digest,
                )
            ],
        }

    def node_finalize(state: AgentState) -> dict[str, Any]:
        status = state.get("status") or "finished"
        answer = state.get("answer")
        answer_status = state.get("answer_status")
        citations = list(state.get("citations") or [])
        blocks = list(state.get("evidence_blocks") or [])
        # Live knowledge validity at finalize — same entry as tool finish path.
        kb_present = any(
            isinstance(b.get("evidence_id"), str) and str(b["evidence_id"]).startswith("kb|")
            for b in blocks
        ) or any(
            isinstance(c, dict)
            and isinstance(c.get("evidence_id"), str)
            and str(c["evidence_id"]).startswith("kb|")
            for c in citations
        )
        if kb_present and answer not in (None, "") and citations:
            try:
                ctx = tool_context_factory(state)
                checked = _revalidate_finish_payload(
                    {
                        "finished": True,
                        "answer": answer,
                        "answer_status": answer_status or "answered",
                        "citations": citations,
                        "citation_ok": True,
                    },
                    ctx=ctx,
                    evidence_blocks=blocks,
                )
                if checked.get("answer_status") in {"needs_evidence", "citation_rejected"}:
                    answer = None
                    answer_status = checked.get("answer_status")
                    citations = []
                    status = "needs_evidence"
                else:
                    citations = list(checked.get("citations") or citations)
            except Exception as exc:  # noqa: BLE001
                answer = None
                answer_status = "needs_evidence"
                citations = []
                status = "needs_evidence"
                return {
                    "status": status,
                    "answer": None,
                    "answer_status": answer_status,
                    "citations": [],
                    "graph_steps": int(state.get("graph_steps") or 0) + 1,
                    "evidence_verified": False,
                    "solve_authorized": False,
                    "hfss_executed": False,
                    "errors": [f"finalize revalidate failed: {type(exc).__name__}: {exc}"],
                    "trace": [_trace("finalize", "revalidate_error")],
                }
        elif answer not in (None, "") and citations:
            verification = verify_citations(citations, blocks)
            if not verification["ok"]:
                answer = None
                answer_status = "citation_rejected"
                citations = []
            else:
                citations = verification["accepted"]
        if status == "continue":
            status = "needs_evidence"
            answer_status = answer_status or "needs_evidence"
        if status == "model_text":
            # Plain assistant text without tools is not a finished answer.
            status = "needs_evidence"
            answer_status = "needs_evidence"
            answer = None
        if status in {"budget_exhausted", "model_unknown", "failed"}:
            answer_status = answer_status or status
        return {
            "status": status if status != "prepared" else "finished",
            "answer": answer,
            "answer_status": answer_status,
            "citations": citations,
            "graph_steps": int(state.get("graph_steps") or 0) + 1,
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
            "trace": [
                _trace(
                    "finalize",
                    "ok",
                    result_status=status,
                    answer_status=answer_status,
                )
            ],
        }

    def route_after_model(state: AgentState) -> str:
        st = state.get("status")
        if st in {"budget_exhausted", "needs_evidence", "failed", "model_unknown"}:
            return "finalize"
        if state.get("pending_tool_calls"):
            return "tools"
        return "finalize"

    def route_after_tools(state: AgentState) -> str:
        st = state.get("status")
        if st == "interrupted":
            return "interrupt"
        if st in {"finished", "budget_exhausted", "failed", "needs_evidence"}:
            return "finalize"
        if st == "continue":
            return "model"
        return "finalize"

    def route_after_interrupt(state: AgentState) -> str:
        decision = state.get("user_decision")
        if isinstance(decision, dict) and decision.get("validated") is False:
            return "finalize"
        return "model"

    graph = StateGraph(AgentState)
    graph.add_node("prepare", node_prepare)
    graph.add_node("model", node_model)
    graph.add_node("tools", node_tools)
    graph.add_node("interrupt", node_interrupt)
    graph.add_node("finalize", node_finalize)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "model")
    graph.add_conditional_edges(
        "model",
        route_after_model,
        {"tools": "tools", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"interrupt": "interrupt", "model": "model", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "interrupt",
        route_after_interrupt,
        {"model": "model", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph


def compile_agent_graph(graph, *, checkpointer=None):
    if checkpointer is None:
        return graph.compile()
    return graph.compile(checkpointer=checkpointer)


def agent_mermaid(compiled) -> str:
    return compiled.get_graph().draw_mermaid()
