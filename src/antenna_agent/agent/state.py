"""Agentic RAG graph state."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_list(left: list | None, right: list | None) -> list:
    return list(left or []) + list(right or [])


def _merge_dict(left: dict | None, right: dict | None) -> dict:
    out = dict(left or {})
    out.update(right or {})
    return out


class AgentState(TypedDict, total=False):
    workspace: str
    case_id: str
    question: str
    config_path: str | None
    config_hash: str | None
    config_summary: dict[str, Any]
    retrieval_identity: str | None
    mode: str  # mock | live
    tool_profile: str  # full | qa_readonly
    persist_rel: str
    chunks_json: str | None
    thread_id: str

    context_compaction: bool
    context_ordinary_ratio: float
    context_emergency_ratio: float
    context_compact_each_turn: bool
    context_soft_limit_chars: int
    context_hard_limit_chars: int
    compact_after_rounds: int
    tool_result_max_chars: int
    tool_result_head_chars: int
    context_emergency_requested: bool
    context_chars: int
    compaction_count: int
    compacted_evidence_ids: list[str]
    context_summary: list[dict]
    context_archive: dict[str, Any]
    token_budget_enabled: bool
    token_meter: str
    token_budget_model: str | None
    token_safety_margin: int | None
    context_window_tokens: int | None
    allow_unverified_limits: bool
    prompt_tokens: int | None
    token_budget: dict[str, Any]
    token_meter_info: dict[str, Any]
    token_budget_trace: dict[str, Any]
    token_send_blocked: bool
    messages: list[dict[str, Any]]
    evidence_blocks: list[dict[str, Any]]
    evidence_ids: list[str]
    parameter_rows: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    pending_finish_reason: str | None
    action_results: dict[str, Any]
    structured_proposal: dict[str, Any] | None

    model_requests: int
    http_attempts: int
    tool_calls: int
    graph_steps: int
    no_progress_count: int
    search_calls: int
    seen_queries: list[str]

    max_model_requests: int
    max_http_attempts: int
    max_tool_calls: int
    max_graph_steps: int
    max_no_progress: int
    max_search_calls: int | None
    # Bounded execution channels (must be checked by graph nodes, not report-only).
    max_context_chars: int | None
    max_output_tokens: int | None
    deadline_unix: float | None  # wall-clock; survives process restart
    deadline_monotonic: float | None  # same-process only; optional

    status: str
    answer: str | None
    answer_status: str | None
    citations: list[dict[str, Any]]
    errors: Annotated[list[str], _merge_list]
    trace: Annotated[list[dict[str, Any]], _merge_list]
    interrupt_payload: dict[str, Any] | None
    user_decision: Any
    stop_reason: str | None

    model_api_executed: bool
    model_request_count_total: int
    token_usage: dict[str, Any]
    usage_unknown: bool
    cost_unknown: bool

    evidence_verified: bool
    solve_authorized: bool
    hfss_executed: bool
    validation_scope: str


def initial_agent_state(**kwargs: Any) -> AgentState:
    base: AgentState = {
        "context_compaction": True,
        "context_ordinary_ratio": 0.40,
        "context_emergency_ratio": 0.98,
        "context_compact_each_turn": False,
        "context_emergency_requested": False,
        "context_chars": 0,
        "compaction_count": 0,
        "compacted_evidence_ids": [],
        "context_summary": [],
        "context_archive": {},
        "token_budget_enabled": False,
        "token_meter": "conservative",
        "token_budget_model": None,
        "token_safety_margin": None,
        "context_window_tokens": None,
        "allow_unverified_limits": False,
        "prompt_tokens": None,
        "token_budget": {},
        "token_meter_info": {},
        "token_budget_trace": {},
        "token_send_blocked": False,
        "messages": [],
        "evidence_blocks": [],
        "evidence_ids": [],
        "pending_tool_calls": [],
        "pending_finish_reason": None,
        "action_results": {},
        "structured_proposal": None,
        "model_requests": 0,
        "http_attempts": 0,
        "tool_calls": 0,
        "graph_steps": 0,
        "no_progress_count": 0,
        "search_calls": 0,
        "seen_queries": [],
        "max_model_requests": 8,
        "max_http_attempts": 8,
        "max_tool_calls": 12,
        "max_graph_steps": 24,
        "max_no_progress": 2,
        "max_search_calls": 6,
        "max_context_chars": None,
        "max_output_tokens": None,
        "deadline_unix": None,
        "deadline_monotonic": None,
        "status": "starting",
        "answer": None,
        "answer_status": None,
        "citations": [],
        "errors": [],
        "trace": [],
        "interrupt_payload": None,
        "user_decision": None,
        "stop_reason": None,
        "model_api_executed": False,
        "model_request_count_total": 0,
        "token_usage": {},
        "usage_unknown": False,
        "cost_unknown": True,
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "validation_scope": "retrieval_context_only",
        "mode": "mock",
        "tool_profile": "full",
        "persist_rel": "indexes/chroma",
        "chunks_json": None,
        "retrieval_identity": None,
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base
