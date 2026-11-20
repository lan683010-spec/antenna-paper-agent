"""b6 remaining offline: agent→proposal tool loop cfg, C02 structure refuse."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.pipeline.mainline import _stage_modeling, run_production_pipeline

REPO = Path(__file__).resolve().parents[1]


def test_b6_c02_structure_support_refuses_silent_build(make_workspace):
    ws = make_workspace(name="b6_c02", seed_examples=False)
    # Copy structure_support into workspace cases/
    src = REPO / "cases/C02/structure_support.json"
    dest = ws / "cases/C02/structure_support.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    out = _stage_modeling(
        ws,
        case_id="C02",
        cfg={"run_modeling_build": True, "modeling_dry_run": True, "mode": "scripted"},
    )
    assert out["ok"] is False
    assert "structure_support" in (out.get("error") or "")


def test_b6_agent_proposal_variants_drive_public_and_run(make_workspace):
    pytest.importorskip("langgraph")
    ws = make_workspace(name="b6_agent", seed_examples=True)
    # Seed EngineeringDemo chunks for finish citations.
    base = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    cfg = dict(
        base,
        run_id="agent_prop",
        run_agent=True,
        agent_mode="mock",
        question="propose length variants for demo",
        agent_proposal_variants=[
            {
                "id": "from_agent",
                "parameters": {"length_mm": 7.5, "frequencies_ghz": [9.0]},
            }
        ],
        agent_proposal_notes=["b6 mock tool-loop proposal"],
        max_model_requests=8,
        max_tool_calls=12,
    )
    out = run_production_pipeline(ws, config=cfg)
    assert out["ok"] is True, out
    agent = next(s for s in out["steps"] if s["stage"] == "agent")
    assert agent.get("proposal", {}).get("ok") is True or agent.get("proposal_full")
    props = out["artifacts"].get("proposal_run_parameters") or {}
    assert props.get("run_parameters", {}).get("length_mm") == 7.5
    assert props.get("run_parameters", {}).get("frequencies_ghz") == [9.0]
