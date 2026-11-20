from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from antenna_agent.workflow.graph import mermaid_diagram
from antenna_agent.workflow.run import run_workflow


def _seed_workflow_ws(make_workspace, write_json) -> Path:
    ws = make_workspace(name="wf_ws")
    return ws


def test_workflow_valid_path_trace(make_workspace) -> None:
    ws = make_workspace(name="wf_valid")
    report, code = run_workflow(
        workspace=ws, config="config/examples/config.example.json"
    )
    assert code == 0
    assert report["status"] == "completed"
    nodes = [t["node"] for t in report["trace"]]
    assert nodes == ["validate", "inventory", "finalize"]
    assert report["workflow_kind"] == "deterministic_langgraph"
    assert report["evidence_verified"] is False
    assert report["solve_authorized"] is False
    assert report["hfss_executed"] is False
    assert report["model_api_executed"] is False
    assert "flowchart" in report["mermaid"]
    assert report["case_id"] == "synthetic-case-001"


def test_workflow_needs_evidence_still_runs_inventory(make_workspace) -> None:
    ws = make_workspace(name="wf_needs")
    report, code = run_workflow(
        workspace=ws, config="tests/fixtures/valid_inferred.json"
    )
    assert code == 3
    assert report["status"] == "needs_evidence"
    nodes = [t["node"] for t in report["trace"]]
    assert nodes == ["validate", "inventory", "finalize"]


def test_workflow_invalid_skips_inventory(make_workspace) -> None:
    ws = make_workspace(name="wf_invalid")
    report, code = run_workflow(
        workspace=ws, config="tests/fixtures/duplicate_keys.json"
    )
    assert code == 2
    assert report["status"] == "failed"
    nodes = [t["node"] for t in report["trace"]]
    assert nodes == ["validate", "finalize"]
    assert "inventory" not in nodes


def test_mermaid_local_string() -> None:
    text = mermaid_diagram()
    assert "validate" in text and "inventory" in text
