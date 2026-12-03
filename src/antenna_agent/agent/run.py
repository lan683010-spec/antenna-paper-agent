"""Agent run / resume / status entrypoints."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from antenna_agent.agent.budget import coalesce_budget, require_positive_finite_float
from antenna_agent.hashing import sha256_file
from antenna_agent.agent.graph import agent_mermaid, build_agent_graph, compile_agent_graph
from antenna_agent.agent.mock_model import ScriptedModelAdapter, default_two_search_script
from antenna_agent.agent.persistence import (
    ThreadIdentity,
    ThreadWriteGuard,
    assert_resume_identity,
    config_summary_hash,
    decisions_equivalent,
    default_checkpoint_rel,
    load_thread_meta,
    open_sqlite_checkpointer,
    thread_meta_exists,
    write_thread_meta,
)
from antenna_agent.agent.request_ledger import (
    RequestLedgerSession,
    load_ledger,
    pending_operations,
    reconcile_http_attempts,
)
from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    ToolContext,
    select_tool_schemas,
)
from antenna_agent.json_util import load_json_object
from antenna_agent.llm.client import DeepSeekClient
from antenna_agent.llm.config import load_deepseek_config
from antenna_agent.paths import PathSafetyError, resolve_under_workspace


def _file_sha256(path: Path) -> str:
    return sha256_file(path)


def _config_summary(workspace: Path, config: str | None) -> tuple[str | None, dict[str, Any]]:
    if not config:
        return None, {}
    path = resolve_under_workspace(workspace, config)
    raw = load_json_object(path)
    summary = {
        "config_rel": config.replace("\\", "/"),
        "case_id": raw.get("case_id"),
        "design_name": raw.get("design_name"),
        "port_count": raw.get("port_count"),
        "sha256": _file_sha256(path),
    }
    return config_summary_hash(summary), summary


def _retrieval_identity(
    *,
    persist_rel: str,
    chunks_json: str | None,
    collection_name: str | None,
    expected_identity_key: str | None,
    workspace: Path,
    case_id: str,
    require_manifest: bool = False,
) -> dict[str, Any]:
    source_manifest_sha256 = None
    errors: list[str] = []
    try:
        if chunks_json:
            path = resolve_under_workspace(workspace, chunks_json)
            if not path.is_file():
                errors.append(f"chunks_json missing: {chunks_json}")
            else:
                source_manifest_sha256 = _file_sha256(path)
        else:
            from antenna_agent.rag.documents import current_pointer_relative

            pointer = resolve_under_workspace(workspace, current_pointer_relative(case_id))
            if not pointer.is_file():
                errors.append(f"chunk pointer missing for case {case_id!r}")
            else:
                meta = json.loads(pointer.read_text(encoding="utf-8"))
                man = meta.get("manifest_rel")
                if not man:
                    errors.append("chunk pointer missing manifest_rel")
                else:
                    mpath = resolve_under_workspace(workspace, man)
                    if not mpath.is_file():
                        errors.append(f"manifest missing: {man}")
                    else:
                        source_manifest_sha256 = _file_sha256(mpath)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"retrieval identity read failed: {type(exc).__name__}: {exc}")
    if require_manifest and source_manifest_sha256 is None:
        raise PathSafetyError(
            "cannot compute source_manifest_sha256: " + "; ".join(errors or ["unknown"])
        )
    return {
        "persist_rel": persist_rel,
        "chunks_json": chunks_json,
        "collection_name": collection_name,
        "expected_identity_key": expected_identity_key,
        "source_manifest_sha256": source_manifest_sha256,
        "identity_read_errors": errors,
    }


def _normalize_knowledge_grant(
    *,
    workspace: Path,
    case_id: str,
    knowledge_allow_shared: bool = False,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None = None,
    knowledge_allowed_private_sources: list[str] | tuple[str, ...] | None = None,
    knowledge_aedt_version: str | None = None,
    knowledge_pyaedt_version: str | None = None,
    knowledge_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Trusted knowledge grant for run/resume. Default keeps shared closed."""
    from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, policy_snapshot

    libs = tuple(str(x).lower() for x in (knowledge_allowed_libraries or ()))
    private = tuple(str(x) for x in (knowledge_allowed_private_sources or ()))
    allow = bool(knowledge_allow_shared) and bool(libs)
    policy = KnowledgeAccessPolicy(
        case_id=case_id,
        allow_shared=allow,
        allowed_libraries=frozenset(libs),
        allowed_private_sources=frozenset(private),
        aedt_version=knowledge_aedt_version,
        pyaedt_version=knowledge_pyaedt_version,
    )
    snap = policy_snapshot(policy, workspace)
    if knowledge_snapshot is not None and knowledge_snapshot != snap:
        raise PathSafetyError("knowledge snapshot differs from current authorization")
    return {
        "policy": policy,
        "snapshot": snap,
        "allow_shared": allow,
        "allowed_libraries": libs,
        "allowed_private_sources": private,
        "aedt_version": knowledge_aedt_version,
        "pyaedt_version": knowledge_pyaedt_version,
    }


def _tool_context_factory(
    workspace: Path,
    *,
    persist_rel: str,
    chunks_json: str | None,
    allow_vector: bool,
    collection_name: str | None,
    expected_identity_key: str | None,
    embedder: Any | None,
    knowledge_grant: dict[str, Any] | None = None,
    knowledge_embedder: Any | None = None,
    allow_web_search: bool = False,
    web_search_transport: Any | None = None,
):
    grant = knowledge_grant or {}

    def factory(state) -> ToolContext:
        ctx = ToolContext(
            workspace=workspace,
            case_id=str(state.get("case_id")),
            persist_rel=persist_rel,
            chunks_json=chunks_json,
            allow_vector=allow_vector,
            collection_name=collection_name,
            expected_identity_key=expected_identity_key,
            embedder=embedder,
            knowledge_allow_shared=bool(grant.get("allow_shared", False)),
            knowledge_allowed_libraries=tuple(grant.get("allowed_libraries") or ()),
            knowledge_allowed_private_sources=tuple(
                grant.get("allowed_private_sources") or ()
            ),
            knowledge_aedt_version=grant.get("aedt_version"),
            knowledge_pyaedt_version=grant.get("pyaedt_version"),
            knowledge_snapshot=grant.get("snapshot"),
            knowledge_embedder=knowledge_embedder,
            allow_web_search=bool(allow_web_search),
            web_search_transport=web_search_transport,
        )
        if allow_vector and embedder is not None and collection_name:
            from antenna_agent.rag.index import vector_search

            ctx.vector_search_fn = vector_search
        return ctx

    return factory


def _live_ledger_factory(workspace: Path, thread_id: str):
    class _Proxy:
        def __init__(self) -> None:
            self._sess = RequestLedgerSession(workspace, thread_id)
            self._sess.__enter__()

        def begin_operation(self, **kw):
            return self._sess.begin_operation(**kw)

        def reserve_attempt(self, *a, **k):
            return self._sess.reserve_attempt(*a, **k)

        def mark_attempted(self, *a, **k):
            return self._sess.mark_attempted(*a, **k)

        def mark_completed(self, *a, **k):
            return self._sess.mark_completed(*a, **k)

        def mark_unknown(self, *a, **k):
            return self._sess.mark_unknown(*a, **k)

        def bump_model_rounds(self, *a, **k):
            return self._sess.bump_model_rounds(*a, **k)

        def http_attempts(self) -> int:
            return self._sess.http_attempts()

        def close(self) -> None:
            self._sess.__exit__(None, None, None)

    return _Proxy


def _extract_proposal_from_answer(answer: Any) -> dict[str, Any] | None:
    """Parse structured_proposal from answer object or JSON string."""
    if isinstance(answer, dict):
        for key in ("structured_proposal", "proposal", "experiment_proposal"):
            if isinstance(answer.get(key), dict):
                return dict(answer[key])
        return None
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if not text:
        return None
    # Prefer fenced JSON, else whole string.
    if "```" in text:
        parts = text.split("```")
        for chunk in parts:
            chunk = chunk.strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                text = chunk
                break
    try:
        import json as _json

        data = _json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    for key in ("structured_proposal", "proposal", "experiment_proposal"):
        if isinstance(data.get(key), dict):
            return dict(data[key])
    # Bare proposal object (has variants / modeling_plan)
    if "variants" in data or "modeling_plan" in data:
        return dict(data)
    return None


def _public_result(final: dict[str, Any], *, thread_id: str, interrupted: bool = False) -> dict[str, Any]:
    # Observation only: probe the local meter factory; never count or change budgets.
    meter_info = final.get("token_meter_info") or {}
    meter_available = bool(isinstance(meter_info, dict) and meter_info.get("meter_id"))
    token_enabled = bool(final.get("token_budget_enabled"))
    if token_enabled and not meter_available and isinstance(final.get("token_meter"), str):
        from antenna_agent.llm.token_meter import build_meter

        try:
            build_meter(final["token_meter"])
        except ValueError:
            pass
        else:
            meter_available = True
    if token_enabled and meter_available:
        context_mode = "token"
    elif final.get("context_compaction", True):
        context_mode = "char"
    else:
        context_mode = "disabled"

    last_context = next(
        (event for event in reversed(final.get("trace") or [])
         if isinstance(event, dict) and event.get("node") == "context"),
        {},
    )
    warnings = []
    if context_mode == "token":
        budget = final.get("token_budget") or {}
        limit = {
            "unit": "tokens",
            "window": budget.get("C") or 0,
            "input_budget": budget.get("B") or 0,
            "ordinary_ratio": budget.get("ordinary_ratio") or 0,
            "emergency_ratio": budget.get("emergency_ratio") or 0,
        }
        if final.get("max_context_chars") is not None:
            warnings.append(
                f"max_context_chars={final['max_context_chars']} also set while token budget active "
                "(units differ: chars vs tokens)"
            )
    else:
        limit = {
            "unit": "chars",
            "soft": final.get("context_soft_limit_chars") or 0,
            "hard": final.get("context_hard_limit_chars") or 0,
        }
    context_report = {
        "mode": context_mode,
        "enabled": context_mode != "disabled",
        "compaction_count": final.get("compaction_count") or 0,
        "last_strategy": last_context.get("strategy") or "none",
        "before_chars": last_context.get("before_chars") or 0,
        "after_chars": last_context.get("after_chars") or 0,
        "limit": limit,
        "warnings": warnings,
    }
    proposal = None
    for key in ("structured_proposal", "proposal", "experiment_proposal"):
        if isinstance(final.get(key), dict):
            proposal = dict(final[key])
            break
    if proposal is None:
        # Tool action results may stash the last proposal.
        actions = final.get("action_results") or {}
        if isinstance(actions, dict):
            for _aid, payload in actions.items():
                if isinstance(payload, dict) and isinstance(payload.get("structured_proposal"), dict):
                    proposal = dict(payload["structured_proposal"])
                    break
                if isinstance(payload, dict) and payload.get("tool") == "submit_structured_proposal":
                    if isinstance(payload.get("proposal"), dict):
                        proposal = dict(payload["proposal"])
                        break
    if proposal is None:
        proposal = _extract_proposal_from_answer(final.get("answer"))

    out = {
        "context_report": context_report,
        "status": "interrupted" if interrupted else final.get("status"),
        "thread_id": thread_id,
        "case_id": final.get("case_id"),
        "question": final.get("question"),
        "answer": final.get("answer"),
        "answer_status": final.get("answer_status"),
        "citations": final.get("citations") or [],
        "evidence_ids": final.get("evidence_ids") or [],
        "stop_reason": final.get("stop_reason"),
        "model_requests": final.get("model_requests"),
        "http_attempts": final.get("http_attempts"),
        "tool_calls": final.get("tool_calls"),
        "search_calls": final.get("search_calls"),
        "max_search_calls": final.get("max_search_calls"),
        "tool_profile": final.get("tool_profile") or "full",
        "graph_steps": final.get("graph_steps"),
        "no_progress_count": final.get("no_progress_count"),
        "model_api_executed": bool(final.get("model_api_executed")),
        "model_request_count_total": final.get("model_request_count_total"),
        "token_usage": final.get("token_usage") or {},
        "usage_unknown": bool(final.get("usage_unknown")),
        "cost_unknown": True,
        "mode": final.get("mode"),
        "trace": final.get("trace") or [],
        "errors": final.get("errors") or [],
        "interrupt_payload": final.get("interrupt_payload"),
        "action_results": final.get("action_results") or {},
        "seen_queries": final.get("seen_queries") or [],
        "max_context_chars": final.get("max_context_chars"),
        "max_output_tokens": final.get("max_output_tokens"),
        "deadline_unix": final.get("deadline_unix"),
        "prompt_tokens": final.get("prompt_tokens"),
        "token_budget": final.get("token_budget") or {},
        "token_budget_trace": final.get("token_budget_trace") or {},
        "token_meter": (final.get("token_meter_info") or final.get("token_meter")),
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "validation_scope": "retrieval_context_only",
        "note_mock": (
            "mock/scripted model results are contract checks only; "
            "not real DeepSeek reasoning accuracy"
            if final.get("mode") == "mock"
            else None
        ),
    }
    if proposal is not None:
        out["structured_proposal"] = proposal
        out["proposal"] = proposal
    return out


def run_agent(
    *,
    workspace: Path,
    case_id: str,
    question: str,
    config: str | None = None,
    mode: str = "mock",
    thread_id: str | None = None,
    persist_rel: str = "indexes/chroma",
    chunks_json: str | None = None,
    deepseek_config: str | None = None,
    scripted_adapter: ScriptedModelAdapter | None = None,
    allow_vector: bool = False,
    collection_name: str | None = None,
    expected_identity_key: str | None = None,
    embedder: Any | None = None,
    max_model_requests: int | None = None,
    max_http_attempts: int | None = None,
    max_tool_calls: int | None = None,
    max_graph_steps: int | None = None,
    max_no_progress: int | None = None,
    max_search_calls: int | None = None,
    tool_profile: str = "full",
    max_wall_seconds: float | None = None,
    max_context_chars: int | None = None,
    enable_interrupt_on_conflict: bool = True,
    transport: Any | None = None,
    api_key: str | None = None,
    knowledge_allow_shared: bool = False,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None = None,
    knowledge_allowed_private_sources: list[str] | tuple[str, ...] | None = None,
    knowledge_aedt_version: str | None = None,
    knowledge_pyaedt_version: str | None = None,
    knowledge_snapshot: dict[str, Any] | None = None,
    knowledge_embedder: Any | None = None,
    context_compaction: bool | None = None,
    context_compact_each_turn: bool | None = None,
    token_budget_enabled: bool | None = None,
    token_meter: Any | None = None,
    parameter_rows: list[dict[str, Any]] | None = None,
    allow_web_search: bool = False,
    web_search_transport: Any | None = None,
) -> tuple[dict[str, Any], int]:
    if mode not in {"mock", "live"}:
        return {"status": "failed", "errors": ["mode must be mock or live"]}, 2
    select_tool_schemas(tool_profile)
    tid = thread_id or f"thr_{uuid.uuid4().hex[:12]}"

    # Existence check + write under the same thread lock (W02-R2).
    with ThreadWriteGuard(workspace, tid):
        if thread_meta_exists(workspace, tid):
            try:
                existing, _code = status_agent(workspace=workspace, thread_id=tid, _locked=True)
            except Exception as exc:  # noqa: BLE001
                return {
                    "status": "failed",
                    "thread_id": tid,
                    "errors": [
                        f"thread {tid!r} already exists but status could not be loaded: {exc}"
                    ],
                    "stop_reason": "duplicate_run_rejected",
                }, 2
            return {
                "status": "failed",
                "thread_id": tid,
                "errors": [
                    f"thread {tid!r} already exists; refuse to re-initialize budgets/identity. "
                    "Use resume_agent or a new thread_id."
                ],
                "stop_reason": "duplicate_run_rejected",
                "existing": existing,
                "model_requests": existing.get("model_requests"),
                "http_attempts": existing.get("http_attempts"),
                "trace": [],
            }, 2

        cfg_hash, cfg_summary = _config_summary(workspace, config)
        checkpoint_rel = default_checkpoint_rel(tid)
        retrieval = _retrieval_identity(
            persist_rel=persist_rel,
            chunks_json=chunks_json,
            collection_name=collection_name,
            expected_identity_key=expected_identity_key,
            workspace=workspace,
            case_id=case_id,
        )

        adapter = scripted_adapter
        client = None
        model_public: dict[str, Any] = {}
        deepseek_rel = deepseek_config
        token_budget_kwargs: dict[str, Any] = {
            "token_budget_enabled": False,
            "token_meter": "conservative",
            "token_budget_model": None,
            "token_safety_margin": None,
            "context_window_tokens": None,
            "allow_unverified_limits": False,
            "context_compaction": True,
            "context_compact_each_turn": False,
            "context_ordinary_ratio": 0.40,
            "context_emergency_ratio": 0.98,
        }
        if mode == "mock":
            adapter = adapter or ScriptedModelAdapter(script=default_two_search_script())
        else:
            cfg_path = (
                resolve_under_workspace(workspace, deepseek_config)
                if deepseek_config
                else None
            )
            if cfg_path is None:
                example = (
                    Path(__file__).resolve().parents[3]
                    / "config"
                    / "examples"
                    / "deepseek.example.json"
                )
                cfg_path = example if example.is_file() else None
            ds_cfg = load_deepseek_config(cfg_path)
            client = DeepSeekClient(
                ds_cfg,
                transport=transport,
                api_key=api_key,
                allow_web_search=bool(allow_web_search),
            )
            model_public = ds_cfg.public_dict()
            token_budget_kwargs = {
                "token_budget_enabled": bool(ds_cfg.token_budget_enabled),
                "token_meter": ds_cfg.token_meter,
                "token_budget_model": ds_cfg.model,
                "token_safety_margin": ds_cfg.token_safety_margin,
                "context_window_tokens": ds_cfg.context_window_tokens,
                "allow_unverified_limits": bool(ds_cfg.allow_unverified_limits),
                "context_compaction": bool(ds_cfg.context_compaction),
                "context_compact_each_turn": bool(ds_cfg.context_compact_each_turn),
                "context_ordinary_ratio": float(ds_cfg.context_ordinary_ratio),
                "context_emergency_ratio": float(ds_cfg.context_emergency_ratio),
                "max_output_tokens": client.resolved_max_output_tokens(),
            }
        if context_compaction is not None:
            token_budget_kwargs["context_compaction"] = bool(context_compaction)
        if context_compact_each_turn is not None:
            token_budget_kwargs["context_compact_each_turn"] = bool(
                context_compact_each_turn
            )
        if token_budget_enabled is not None:
            token_budget_kwargs["token_budget_enabled"] = bool(token_budget_enabled)

        max_req = coalesce_budget(
            max_model_requests,
            client.config.max_model_requests if client else 8,
            name="max_model_requests",
        )
        http_default = (
            max_http_attempts
            if max_http_attempts is not None
            else (
                client.config.max_http_attempts
                if client and max_model_requests is None
                else max_req
            )
        )
        max_http = coalesce_budget(http_default, max_req, name="max_http_attempts")
        max_tools = coalesce_budget(
            max_tool_calls,
            client.config.max_tool_calls if client else 12,
            name="max_tool_calls",
        )
        max_steps = coalesce_budget(max_graph_steps, 24, name="max_graph_steps")
        max_np = coalesce_budget(max_no_progress, 2, name="max_no_progress")
        max_searches = coalesce_budget(max_search_calls, 6, name="max_search_calls")
        wall = None
        if max_wall_seconds is not None:
            wall = require_positive_finite_float(max_wall_seconds, name="max_wall_seconds")
        ctx_chars = None
        if max_context_chars is not None:
            from antenna_agent.agent.budget import require_positive_int

            ctx_chars = require_positive_int(max_context_chars, name="max_context_chars")

        knowledge_grant = _normalize_knowledge_grant(
            workspace=workspace,
            case_id=case_id,
            knowledge_allow_shared=knowledge_allow_shared,
            knowledge_allowed_libraries=knowledge_allowed_libraries,
            knowledge_allowed_private_sources=knowledge_allowed_private_sources,
            knowledge_aedt_version=knowledge_aedt_version,
            knowledge_pyaedt_version=knowledge_pyaedt_version,
            knowledge_snapshot=knowledge_snapshot,
        )

        identity = ThreadIdentity(
            thread_id=tid,
            case_id=case_id,
            question=question,
            config_hash=cfg_hash,
            config_summary=cfg_summary,
            checkpoint_rel=checkpoint_rel,
            mode=mode,
            retrieval_identity=retrieval,
            allowed_tools=sorted(ALLOWED_TOOL_NAMES),
            model_public=model_public,
            enable_interrupt_on_conflict=enable_interrupt_on_conflict,
            allow_vector=allow_vector,
            deepseek_config_rel=deepseek_rel,
            knowledge_policy=dict(knowledge_grant.get("snapshot") or {}),
            knowledge_revisions={},
        )

        factory = _tool_context_factory(
            workspace,
            persist_rel=persist_rel,
            chunks_json=chunks_json,
            allow_vector=allow_vector,
            collection_name=collection_name,
            expected_identity_key=expected_identity_key,
            embedder=embedder,
            knowledge_grant=knowledge_grant,
            knowledge_embedder=knowledge_embedder,
            allow_web_search=allow_web_search,
            web_search_transport=web_search_transport,
        )

        checkpointer, conn, _cp_path = open_sqlite_checkpointer(workspace, checkpoint_rel)
        try:
            write_thread_meta(workspace, identity)
            with RequestLedgerSession(workspace, tid):
                pass

            proxy_cls = _live_ledger_factory(workspace, tid)
            graph = build_agent_graph(
                tool_context_factory=factory,
                model_adapter=adapter,
                deepseek_client=client,
                enable_interrupt_on_conflict=enable_interrupt_on_conflict,
                request_ledger_factory=(lambda: proxy_cls()) if mode == "live" else None,
                token_meter=token_meter,
            )
            compiled = compile_agent_graph(graph, checkpointer=checkpointer)
            deadline_mono = (time.monotonic() + wall) if wall is not None else None
            deadline_unix = (time.time() + wall) if wall is not None else None
            state = initial_agent_state(
                workspace=str(workspace),
                case_id=case_id,
                question=question,
                config_path=config,
                config_hash=cfg_hash,
                config_summary=cfg_summary,
                retrieval_identity=config_summary_hash(
                    {k: v for k, v in retrieval.items() if k != "identity_read_errors"}
                ),
                mode=mode,
                persist_rel=persist_rel,
                chunks_json=chunks_json,
                thread_id=tid,
                max_model_requests=max_req,
                max_http_attempts=max_http,
                max_tool_calls=max_tools,
                max_graph_steps=max_steps,
                max_no_progress=max_np,
                max_search_calls=max_searches,
                tool_profile=tool_profile,
                max_context_chars=ctx_chars,
                deadline_monotonic=deadline_mono,
                deadline_unix=deadline_unix,
                parameter_rows=list(parameter_rows or []),
                **token_budget_kwargs,
            )
            config_run = {"configurable": {"thread_id": tid}}
            try:
                final = compiled.invoke(state, config_run)
            except Exception as exc:  # noqa: BLE001
                from langgraph.errors import GraphInterrupt

                if isinstance(exc, GraphInterrupt):
                    snap = compiled.get_state(config_run)
                    values = dict(snap.values) if snap and snap.values else dict(state)
                    report = _public_result(values, thread_id=tid, interrupted=True)
                    report["mermaid"] = agent_mermaid(compiled)
                    report["checkpoint_rel"] = checkpoint_rel
                    return report, 0
                raise

            snap = compiled.get_state(config_run)
            if snap and snap.next:
                values = dict(snap.values)
                report = _public_result(values, thread_id=tid, interrupted=True)
                report["mermaid"] = agent_mermaid(compiled)
                report["checkpoint_rel"] = checkpoint_rel
                report["next_nodes"] = list(snap.next)
                return report, 0

            report = _public_result(dict(final), thread_id=tid)
            report["mermaid"] = agent_mermaid(compiled)
            report["checkpoint_rel"] = checkpoint_rel
            code = 0
            if report.get("status") in {"failed"}:
                code = 2
            elif report.get("answer_status") in {"needs_evidence", "budget_exhausted"}:
                code = 3
            return report, code
        finally:
            conn.close()


def resume_agent(
    *,
    workspace: Path,
    thread_id: str,
    case_id: str,
    decision: Any,
    question: str | None = None,
    config: str | None = None,
    mode: str | None = None,
    scripted_adapter: ScriptedModelAdapter | None = None,
    allow_vector: bool | None = None,
    chunks_json: str | None = None,
    persist_rel: str | None = None,
    collection_name: str | None = None,
    expected_identity_key: str | None = None,
    embedder: Any | None = None,
    deepseek_config: str | None = None,
    transport: Any | None = None,
    api_key: str | None = None,
    enable_interrupt_on_conflict: bool | None = None,
    knowledge_allow_shared: bool | None = None,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None = None,
    knowledge_allowed_private_sources: list[str] | tuple[str, ...] | None = None,
    knowledge_aedt_version: str | None = None,
    knowledge_pyaedt_version: str | None = None,
    knowledge_embedder: Any | None = None,
) -> tuple[dict[str, Any], int]:
    from langgraph.types import Command

    with ThreadWriteGuard(workspace, thread_id):
        meta = load_thread_meta(workspace, thread_id)
        stored_rel = meta.get("config_rel") or (meta.get("config_summary") or {}).get("config_rel")
        config_to_check = config or stored_rel
        try:
            cfg_hash, _summary = (
                _config_summary(workspace, config_to_check) if config_to_check else (None, {})
            )
        except Exception as exc:  # noqa: BLE001
            raise PathSafetyError(
                f"failed to re-hash stored config for resume: {exc}"
            ) from exc

        stored_retrieval = dict(meta.get("retrieval_identity") or {})
        if not stored_retrieval:
            raise PathSafetyError(
                "thread meta missing retrieval_identity; refuse resume on incomplete identity"
            )

        # Resume must use stored retrieval identity; replacements are rejected by assert.
        use_persist = (
            persist_rel if persist_rel is not None else stored_retrieval.get("persist_rel", "indexes/chroma")
        )
        use_chunks = chunks_json if chunks_json is not None else stored_retrieval.get("chunks_json")
        use_collection = (
            collection_name if collection_name is not None else stored_retrieval.get("collection_name")
        )
        use_identity_key = (
            expected_identity_key
            if expected_identity_key is not None
            else stored_retrieval.get("expected_identity_key")
        )
        requested_retrieval = _retrieval_identity(
            persist_rel=use_persist,
            chunks_json=use_chunks,
            collection_name=use_collection,
            expected_identity_key=use_identity_key,
            workspace=workspace,
            case_id=case_id,
        )
        use_allow_vector = (
            bool(allow_vector) if allow_vector is not None else bool(meta.get("allow_vector", False))
        )
        conflict_flag = (
            enable_interrupt_on_conflict
            if enable_interrupt_on_conflict is not None
            else bool(meta.get("enable_interrupt_on_conflict", True))
        )
        run_mode = mode or str(meta.get("mode") or "mock")
        if mode is not None and mode != meta.get("mode"):
            raise PathSafetyError("cannot change mode on resume; fork a new thread")

        model_public = None
        client = None
        adapter = scripted_adapter
        resume_token_patch: dict[str, Any] = {}
        if run_mode == "mock":
            adapter = adapter or ScriptedModelAdapter(script=default_two_search_script())
        else:
            # Prefer original deepseek config path stored on the thread.
            cfg_path = None
            stored_ds = meta.get("deepseek_config_rel")
            ds_rel = deepseek_config or stored_ds
            if ds_rel:
                cfg_path = resolve_under_workspace(workspace, ds_rel)
            ds_cfg = load_deepseek_config(cfg_path)
            client = DeepSeekClient(ds_cfg, transport=transport, api_key=api_key)
            model_public = ds_cfg.public_dict()
            # Rebuild token budget from current model config; never reuse another
            # model's prior prompt_tokens as the next input estimate.
            resume_token_patch = {
                "token_budget_enabled": bool(ds_cfg.token_budget_enabled),
                "token_meter": ds_cfg.token_meter,
                "token_budget_model": ds_cfg.model,
                "token_safety_margin": ds_cfg.token_safety_margin,
                "context_window_tokens": ds_cfg.context_window_tokens,
                "allow_unverified_limits": bool(ds_cfg.allow_unverified_limits),
                "context_compaction": bool(ds_cfg.context_compaction),
                "context_compact_each_turn": bool(ds_cfg.context_compact_each_turn),
                "context_ordinary_ratio": float(ds_cfg.context_ordinary_ratio),
                "context_emergency_ratio": float(ds_cfg.context_emergency_ratio),
                "max_output_tokens": client.resolved_max_output_tokens(),
                "prompt_tokens": None,
                "token_budget": {},
                "token_budget_trace": {},
                "token_send_blocked": False,
            }

        assert_resume_identity(
            meta,
            case_id=case_id,
            question=question,
            config_hash=cfg_hash,
            mode=mode,
            retrieval_identity=requested_retrieval,
            allow_vector=use_allow_vector if allow_vector is not None else None,
            enable_interrupt_on_conflict=(
                conflict_flag if enable_interrupt_on_conflict is not None else None
            ),
            model_public=model_public,
        )

        # Ledger is authoritative for HTTP attempts / pending ops.
        ledger = load_ledger(workspace, thread_id)
        if ledger is not None:
            pending = pending_operations(ledger)
            if pending:
                return {
                    "status": "failed",
                    "thread_id": thread_id,
                    "errors": [
                        "ledger has unresolved prepared/attempted operations; "
                        "refuse to continue until coordinated "
                        f"(pending={ [p.get('operation_id') for p in pending] })"
                    ],
                    "stop_reason": "ledger_pending_operation",
                    "ledger_http_attempts": ledger.get("http_attempts"),
                    "usage_unknown_history": bool(ledger.get("usage_unknown_history")),
                }, 2

        checkpoint_rel = str(meta["checkpoint_rel"])
        stored_kp = dict(meta.get("knowledge_policy") or {})
        # Resume uses stored grant unless caller re-supplies the same trusted fields.
        # Cached evidence can be reused only under the same effective grant.
        resume_allow = (
            bool(knowledge_allow_shared)
            if knowledge_allow_shared is not None
            else bool(stored_kp.get("allow_shared", False))
        )
        resume_libs = (
            list(knowledge_allowed_libraries)
            if knowledge_allowed_libraries is not None
            else list(stored_kp.get("allowed_libraries") or [])
        )
        resume_private = (
            list(knowledge_allowed_private_sources)
            if knowledge_allowed_private_sources is not None
            else list(stored_kp.get("allowed_private_sources") or [])
        )
        resume_aedt = (
            knowledge_aedt_version
            if knowledge_aedt_version is not None
            else stored_kp.get("aedt_version")
        )
        resume_pyaedt = (
            knowledge_pyaedt_version
            if knowledge_pyaedt_version is not None
            else stored_kp.get("pyaedt_version")
        )
        knowledge_grant = _normalize_knowledge_grant(
            workspace=workspace,
            case_id=case_id,
            knowledge_allow_shared=resume_allow,
            knowledge_allowed_libraries=resume_libs,
            knowledge_allowed_private_sources=resume_private,
            knowledge_aedt_version=resume_aedt,
            knowledge_pyaedt_version=resume_pyaedt,
        )
        baseline = stored_kp or _normalize_knowledge_grant(
            workspace=workspace, case_id=case_id,
        )["snapshot"]
        if knowledge_grant["snapshot"] != baseline:
            return {
                "status": "failed", "thread_id": thread_id,
                "errors": ["knowledge authorization differs from the checkpoint; start a new thread"],
                "stop_reason": "knowledge_auth_widen_refused",
            }, 2

        # Do not create a missing checkpoint DB on resume/status paths.
        checkpointer, conn, _ = open_sqlite_checkpointer(
            workspace, checkpoint_rel, create=False
        )
        try:
            # If caller did not supply embedder but thread allowed vector, keep capability
            # only when embedder is provided; otherwise vector stays configured-identity-bound
            # but disabled until embedder is injected (honest, not silent pretend).
            factory = _tool_context_factory(
                workspace,
                persist_rel=use_persist,
                chunks_json=use_chunks,
                allow_vector=use_allow_vector,
                collection_name=use_collection,
                expected_identity_key=use_identity_key,
                embedder=embedder,
                knowledge_grant=knowledge_grant,
                knowledge_embedder=knowledge_embedder,
            )
            proxy_cls = _live_ledger_factory(workspace, thread_id)
            graph = build_agent_graph(
                tool_context_factory=factory,
                model_adapter=adapter,
                deepseek_client=client,
                enable_interrupt_on_conflict=conflict_flag,
                request_ledger_factory=(lambda: proxy_cls()) if run_mode == "live" else None,
            )
            compiled = compile_agent_graph(graph, checkpointer=checkpointer)
            config_run = {"configurable": {"thread_id": thread_id}}
            snap = compiled.get_state(config_run)
            values = dict(snap.values) if snap and snap.values else {}

            # Reconcile durable ledger over checkpoint counters and APPLY to graph state.
            # Updating a local dict alone does not constrain the next model send.
            recon = reconcile_http_attempts(
                checkpoint_http=values.get("http_attempts"),
                ledger=ledger,
            )
            patch: dict[str, Any] = {}
            if recon["http_attempts"] != values.get("http_attempts"):
                patch["http_attempts"] = recon["http_attempts"]
                values["http_attempts"] = recon["http_attempts"]
            if recon.get("usage_unknown_history") and not values.get("usage_unknown"):
                patch["usage_unknown"] = True
                values["usage_unknown"] = True
            if resume_token_patch:
                patch.update(resume_token_patch)
                values.update(resume_token_patch)
            # Never lower graph http_attempts below ledger; never invent free budget.
            if patch:
                compiled.update_state(config_run, patch)
                snap = compiled.get_state(config_run)
                values = dict(snap.values) if snap and snap.values else values

            if not snap or not snap.next:
                if values.get("user_decision") is not None:
                    if decisions_equivalent(values.get("user_decision"), decision):
                        report = _public_result(values, thread_id=thread_id)
                        report["resume_idempotent"] = True
                        report["checkpoint_rel"] = checkpoint_rel
                        report["http_attempts"] = recon["http_attempts"]
                        report["ledger_reconcile"] = recon
                        return report, 0
                    return {
                        "status": "failed",
                        "thread_id": thread_id,
                        "errors": [
                            "thread has no pending interrupt; different decision cannot be applied"
                        ],
                        "stop_reason": "no_pending_interrupt",
                    }, 2
                return {
                    "status": "failed",
                    "thread_id": thread_id,
                    "errors": ["thread has no pending interrupt to resume"],
                    "stop_reason": "no_pending_interrupt",
                }, 2

            # Pending interrupt + same original decision already stored → idempotent.
            if values.get("user_decision") is not None and decisions_equivalent(
                values.get("user_decision"), decision
            ):
                # Still pending means prior resume did not finish; allow re-entry only if
                # digest matches (same confirmation).
                pass

            final = compiled.invoke(Command(resume=decision), config_run)
            snap2 = compiled.get_state(config_run)
            if snap2 and snap2.next:
                values2 = dict(snap2.values)
                report = _public_result(values2, thread_id=thread_id, interrupted=True)
                report["checkpoint_rel"] = checkpoint_rel
                return report, 0
            report = _public_result(dict(final), thread_id=thread_id)
            report["checkpoint_rel"] = checkpoint_rel
            # After completion, same decision again should be idempotent via no-pending path.
            code = 0
            if report.get("status") == "failed":
                code = 2
            return report, code
        finally:
            conn.close()


def status_agent(
    *,
    workspace: Path,
    thread_id: str,
    _locked: bool = False,
) -> tuple[dict[str, Any], int]:
    def _body() -> tuple[dict[str, Any], int]:
        meta = load_thread_meta(workspace, thread_id)
        checkpoint_rel = str(meta["checkpoint_rel"])
        checkpointer, conn, path = open_sqlite_checkpointer(
            workspace, checkpoint_rel, create=False
        )
        try:
            graph = build_agent_graph(
                tool_context_factory=lambda s: ToolContext(
                    workspace=workspace, case_id=str(meta["case_id"])
                ),
                model_adapter=ScriptedModelAdapter(script=[]),
                enable_interrupt_on_conflict=False,
            )
            compiled = compile_agent_graph(graph, checkpointer=checkpointer)
            config_run = {"configurable": {"thread_id": thread_id}}
            snap = compiled.get_state(config_run)
            values = dict(snap.values) if snap and snap.values else {}
            ledger = load_ledger(workspace, thread_id)
            recon = reconcile_http_attempts(
                checkpoint_http=values.get("http_attempts"),
                ledger=ledger,
            )
            return {
                "status": "ok",
                "thread_id": thread_id,
                "meta": {
                    k: v
                    for k, v in meta.items()
                    if k
                    in {
                        "case_id",
                        "config_hash",
                        "config_rel",
                        "mode",
                        "checkpoint_rel",
                        "question_sha256",
                        "retrieval_identity",
                        "allow_vector",
                        "enable_interrupt_on_conflict",
                    }
                },
                "next_nodes": list(snap.next) if snap else [],
                "model_requests": values.get("model_requests"),
                "http_attempts": recon["http_attempts"],
                "ledger_reconcile": recon,
                "tool_calls": values.get("tool_calls"),
                "graph_steps": values.get("graph_steps"),
                "answer_status": values.get("answer_status"),
                "interrupt_pending": bool(snap.next) if snap else False,
                "checkpoint_path": str(path),
                "evidence_verified": False,
                "solve_authorized": False,
                "hfss_executed": False,
                "model_api_executed": bool(values.get("model_api_executed")),
            }, 0
        finally:
            conn.close()

    if _locked:
        return _body()
    with ThreadWriteGuard(workspace, thread_id):
        return _body()
