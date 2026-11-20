"""LangGraph StateGraph for offline validate → inventory → finalize."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.inventory import run_inventory
from antenna_agent.json_util import load_json_object
from antenna_agent.optional_deps import require_langgraph
from antenna_agent.paths import resolve_under_workspace
from antenna_agent.validate_config import run_validate_config
from antenna_agent.workflow.state import (
    WorkflowState,
    append_unique,
    config_sha256,
)


def _trace_event(node: str, status: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    event: dict[str, Any] = {"node": node, "status": status}
    if detail:
        event["detail"] = detail
    return event


def node_validate(state: WorkflowState) -> dict[str, Any]:
    workspace = state["workspace"]
    config_path = state["config_path"]
    report, code = run_validate_config(config=config_path, workspace=workspace)

    evidence_ids: list[str] = []
    cfg_hash: str | None = None
    try:
        abs_config = resolve_under_workspace(Path(workspace), config_path)
        raw = load_json_object(abs_config)
        cfg_hash = config_sha256(raw)
        for item in raw.get("parameters") or []:
            if isinstance(item, dict):
                ids = item.get("evidence_ids") or []
                if isinstance(ids, list):
                    evidence_ids.extend(
                        str(x) for x in ids if isinstance(x, str) and x.strip()
                    )
    except Exception:  # noqa: BLE001
        pass

    if report.get("status") == "invalid" or code == 2:
        status = "failed"
    elif report.get("status") == "needs_evidence" or code == 3:
        status = "needs_evidence"
    else:
        status = "validated"

    return {
        "case_id": report.get("case_id"),
        "design_name": report.get("design_name"),
        "port_count": report.get("port_count"),
        "mode": report.get("mode"),
        "geometry_verified": report.get("geometry_verified"),
        "config_hash": cfg_hash,
        "validation_report": report,
        "evidence_ids": append_unique(state.get("evidence_ids") or [], evidence_ids),
        "issues": append_unique(
            state.get("issues") or [], list(report.get("missing_evidence") or [])
        ),
        "errors": append_unique(
            state.get("errors") or [], list(report.get("errors") or [])
        ),
        "status": status,
        "step_count": int(state.get("step_count") or 0) + 1,
        "trace": [
            *(state.get("trace") or []),
            _trace_event("validate", status, {"exit_code": code}),
        ],
        "validation_scope": "declarations_only",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "model_api_executed": False,
        "workflow_kind": "deterministic_langgraph",
    }


def node_inventory(state: WorkflowState) -> dict[str, Any]:
    workspace = state["workspace"]
    report, code = run_inventory(workspace=workspace)
    prior = state.get("status")
    errors = list(state.get("errors") or [])
    if code != 0:
        errors = append_unique(
            errors,
            [*(report.get("errors") or []), *(report.get("missing") or [])],
        )
        status = "failed"
    elif prior == "needs_evidence":
        status = "needs_evidence"
    else:
        status = "inventoried"

    return {
        "inventory_report": report,
        "errors": errors,
        "status": status,
        "step_count": int(state.get("step_count") or 0) + 1,
        "trace": [
            *(state.get("trace") or []),
            _trace_event(
                "inventory",
                status,
                {"exit_code": code, "complete": report.get("complete")},
            ),
        ],
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "model_api_executed": False,
    }


def node_finalize(state: WorkflowState) -> dict[str, Any]:
    current = state.get("status") or "failed"
    if current in {"inventoried", "validated"}:
        final = "completed"
    elif current == "needs_evidence":
        final = "needs_evidence"
    else:
        final = "failed"
    return {
        "status": final,
        "step_count": int(state.get("step_count") or 0) + 1,
        "trace": [*(state.get("trace") or []), _trace_event("finalize", final)],
        "validation_scope": "declarations_only",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "model_api_executed": False,
        "workflow_kind": "deterministic_langgraph",
    }


def route_after_validate(state: WorkflowState) -> str:
    if state.get("status") == "failed":
        return "finalize"
    return "inventory"


def route_after_inventory(state: WorkflowState) -> str:
    return "finalize"


def build_workflow_graph():
    START, END, StateGraph = require_langgraph()
    graph = StateGraph(WorkflowState)
    graph.add_node("validate", node_validate)
    graph.add_node("inventory", node_inventory)
    graph.add_node("finalize", node_finalize)
    graph.add_edge(START, "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"inventory": "inventory", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "inventory",
        route_after_inventory,
        {"finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


def mermaid_diagram() -> str:
    return """flowchart TD
  START([START]) --> validate
  validate -->|status failed| finalize
  validate -->|validated or needs_evidence| inventory
  inventory --> finalize
  finalize --> END([END])
"""
