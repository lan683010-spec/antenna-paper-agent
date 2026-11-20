"""Run the offline LangGraph workflow and produce a structured report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.optional_deps import OptionalDependencyError
from antenna_agent.paths import normalize_workspace
from antenna_agent.workflow.graph import build_workflow_graph, mermaid_diagram
from antenna_agent.workflow.state import WorkflowState, initial_state

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_NEEDS_EVIDENCE = 3
EXIT_DEPENDENCY = 4

MAX_STEPS = 8


def run_workflow(
    *,
    workspace: str | Path,
    config: str,
) -> tuple[dict[str, Any], int]:
    try:
        ws = normalize_workspace(workspace)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "errors": [str(exc)],
            "trace": [],
            "validation_scope": "declarations_only",
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
            "model_api_executed": False,
            "workflow_kind": "deterministic_langgraph",
        }, EXIT_INVALID

    state: WorkflowState = initial_state(str(ws), config)
    try:
        app = build_workflow_graph()
    except OptionalDependencyError as exc:
        return {
            "status": "failed",
            "errors": [str(exc)],
            "trace": [],
            "validation_scope": "declarations_only",
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
            "model_api_executed": False,
            "workflow_kind": "deterministic_langgraph",
        }, EXIT_DEPENDENCY

    try:
        # recursion_limit guards runaway graphs; this workflow is short.
        final: WorkflowState = app.invoke(state, config={"recursion_limit": MAX_STEPS})
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "status": "failed",
            "errors": [*(state.get("errors") or []), f"{type(exc).__name__}: {exc}"],
            "trace": [
                *(state.get("trace") or []),
                {"node": "runtime", "status": "failed", "detail": {"error": str(exc)}},
            ],
        }, EXIT_INVALID

    report = {
        "status": final.get("status"),
        "case_id": final.get("case_id"),
        "config_hash": final.get("config_hash"),
        "design_name": final.get("design_name"),
        "port_count": final.get("port_count"),
        "mode": final.get("mode"),
        "geometry_verified": final.get("geometry_verified"),
        "evidence_ids": final.get("evidence_ids") or [],
        "issues": final.get("issues") or [],
        "errors": final.get("errors") or [],
        "step_count": final.get("step_count") or 0,
        "trace": final.get("trace") or [],
        "workspace": final.get("workspace"),
        "config_path": final.get("config_path"),
        "mermaid": mermaid_diagram(),
        "validation_scope": "declarations_only",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "model_api_executed": False,
        "workflow_kind": "deterministic_langgraph",
    }

    status = report["status"]
    if status == "completed":
        return report, EXIT_OK
    if status == "needs_evidence":
        return report, EXIT_NEEDS_EVIDENCE
    return report, EXIT_INVALID
