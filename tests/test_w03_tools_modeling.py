"""W03-E: evidence tools and modeling plan (scripted; no HFSS/DeepSeek)."""

from __future__ import annotations

import json

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan
from antenna_agent.papers.evidence import build_parameter_evidence_table
from antenna_agent.papers.registry import register_case_source
from antenna_agent.papers.report import write_parameter_evidence_reports
from antenna_agent.rag.documents import load_text_pages


def test_list_sources_and_read_evidence_tools(make_workspace) -> None:
    ws = make_workspace(name="w03_tools", seed_examples=False)
    rel = "papers/demo.txt"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("d1 = 0.35 mm\n", encoding="utf-8")
    register_case_source(
        ws,
        case_id="demo",
        doc_id="demo_txt",
        workspace_rel=rel,
        media_type="text/plain",
    )
    pages = load_text_pages(ws, rel, case_id="demo", doc_id="demo_txt")
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["d1"])
    write_parameter_evidence_reports(ws, table)
    ctx = ToolContext(workspace=ws, case_id="demo")
    listed = execute_tool(name="list_case_sources", arguments={}, ctx=ctx, evidence_blocks=[])
    assert listed["ok"] is True
    assert listed["sources"]
    report = execute_tool(
        name="read_parameter_evidence_report", arguments={}, ctx=ctx, evidence_blocks=[]
    )
    assert report["ok"] is True
    assert report["geometry_equivalence_verified"] is False
    plan_tool = execute_tool(
        name="propose_modeling_plan",
        arguments={"design_name": "Draft", "missing": ["ports"]},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert plan_tool["ok"] is True
    assert plan_tool["hfss_file_created"] is False


def test_modeling_plan_rejects_nonpositive_and_cycles() -> None:
    bad = build_modeling_plan(
        case_id="x",
        design_name="D",
        entities=[
            {"id": "a", "size": {"x": -1}, "material": "pec"},
            {"id": "b", "size": {"x": 1}, "material": "pec"},
        ],
        dependencies=[{"from": "a", "to": "b"}, {"from": "b", "to": "a"}],
    )
    assert bad["validation"]["ok"] is False
    assert any("positive" in e or "cycle" in e for e in bad["validation"]["errors"])
    good = validate_modeling_plan(
        {
            "entities": [{"id": "a", "size": {"x": 1.0}, "material": "pec"}],
            "dependencies": [],
            "ports": [{"name": "p1", "entity_ref": "a"}],
        }
    )
    assert good["ok"] is True
