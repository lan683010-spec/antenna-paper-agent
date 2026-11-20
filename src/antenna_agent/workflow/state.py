"""Workflow state contracts."""

from __future__ import annotations

import json
from typing import Any, Literal, TypedDict

from antenna_agent.hashing import sha256_json


WorkflowStatus = Literal[
    "started",
    "validated",
    "inventoried",
    "completed",
    "needs_evidence",
    "failed",
]


class WorkflowState(TypedDict, total=False):
    """LangGraph state.

    Overwrite fields: case_id, config_hash, status, mode, design_name, port_count,
    geometry_verified, validation_scope, evidence_verified, solve_authorized,
    hfss_executed, model_api_executed, workflow_kind.
    Accumulate fields: evidence_ids, issues, errors, trace, step_count.
    """

    workspace: str
    config_path: str
    case_id: str | None
    config_hash: str | None
    design_name: str | None
    port_count: int | None
    mode: str | None
    geometry_verified: bool | None
    evidence_ids: list[str]
    issues: list[str]
    errors: list[str]
    status: WorkflowStatus
    step_count: int
    trace: list[dict[str, Any]]
    validation_report: dict[str, Any]
    inventory_report: dict[str, Any]
    validation_scope: str
    evidence_verified: bool
    solve_authorized: bool
    hfss_executed: bool
    model_api_executed: bool
    workflow_kind: str


def initial_state(workspace: str, config_path: str) -> WorkflowState:
    return {
        "workspace": workspace,
        "config_path": config_path,
        "case_id": None,
        "config_hash": None,
        "design_name": None,
        "port_count": None,
        "mode": None,
        "geometry_verified": None,
        "evidence_ids": [],
        "issues": [],
        "errors": [],
        "status": "started",
        "step_count": 0,
        "trace": [],
        "validation_report": {},
        "inventory_report": {},
        "validation_scope": "declarations_only",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
        "model_api_executed": False,
        "workflow_kind": "deterministic_langgraph",
    }


def config_sha256(data: dict[str, Any]) -> str:
    return sha256_json(data)


def append_unique(existing: list[str], values: list[str]) -> list[str]:
    seen = set(existing)
    out = list(existing)
    for value in values:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out
