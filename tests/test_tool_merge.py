"""Tool-set merge B1–B5: branch validation, legacy parity, thread resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.agent.persistence import assert_resume_identity, load_thread_meta
from antenna_agent.agent.mock_model import ScriptedModelAdapter, conflict_interrupt_script
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    write_chunk_manifest_safe,
)
from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    LEGACY_SCHEMAS,
    TOOL_SCHEMAS,
    ToolContext,
    execute_tool,
    validate_tool_arguments,
)
from antenna_agent.papers.evidence import build_parameter_evidence_table
from antenna_agent.papers.registry import register_case_source
from antenna_agent.papers.report import write_parameter_evidence_reports
from antenna_agent.rag.documents import load_text_pages
from antenna_agent.agent.persistence import default_thread_meta_rel
from antenna_agent.paths import resolve_under_workspace
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    query_solve_run,
    submit_solve_run,
)

LEGACY_ALLOWED_26 = [
    "compare_experiment_report",
    "compare_verified_run",
    "compute_farfield_metrics",
    "compute_sparam_metrics",
    "dry_run_modeling_build",
    "export_solve_data",
    "finish_answer",
    "finish_needs_evidence",
    "inspect_run",
    "keyword_search",
    "list_case_sources",
    "prepare_experiment_plan",
    "prepare_run_bundle",
    "prepare_solve_spec",
    "propose_modeling_plan",
    "query_solve_run",
    "read_geometry_mapping_report",
    "read_hfss_readonly_report",
    "read_parameter_evidence_report",
    "route_knowledge",
    "run_whitelisted_formula",
    "submit_structured_proposal",
    "suggest_evidence_plan",
    "validate_dipole_modeling_plan",
    "validate_run_bundle",
    "vector_search",
]


def test_visible_and_legacy_schema_counts():
    assert len(TOOL_SCHEMAS) == 16
    assert len(LEGACY_SCHEMAS) == 16
    assert len(ALLOWED_TOOL_NAMES) == 32


def _seed_demo_evidence(ws) -> ToolContext:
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
    return ToolContext(workspace=ws, case_id="demo")


def test_read_case_branch_rejects_extra_fields(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_read_branch", seed_examples=False)
    ctx = _seed_demo_evidence(ws)

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("list_case_sources", {"report_rel": "x.json"})

    bad = execute_tool(
        name="read_case",
        arguments={"kind": "sources", "report_rel": "not_the_requested_source.json"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert bad["ok"] is False
    assert "schema validation" in str(bad.get("error", "")).lower()

    for kind, legacy in [
        ("sources", "list_case_sources"),
        ("parameter_evidence", "read_parameter_evidence_report"),
    ]:
        new = execute_tool(
            name="read_case", arguments={"kind": kind}, ctx=ctx, evidence_blocks=[]
        )
        old = execute_tool(name=legacy, arguments={}, ctx=ctx, evidence_blocks=[])
        assert new["ok"] == old["ok"]
        assert new["tool"] == "read_case"
        assert old["tool"] == legacy

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("read_case", {"kind": "not_a_kind"})


@pytest.mark.parametrize("rel", [
    "reports/development/cases/demo/modeling_spec.json",
    "cases/demo/modeling_spec.json",
])
def test_read_case_modeling_spec_from_supported_locations(make_workspace, rel: str) -> None:
    ws = make_workspace(name="tool_merge_modeling_spec", seed_examples=False)
    spec = json.loads(
        (Path(__file__).parent / "fixtures" / "p01_modeling_spec.json").read_text(encoding="utf-8")
    )
    spec["case_id"] = "demo"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec), encoding="utf-8")

    out = execute_tool(
        name="read_case",
        arguments={"kind": "modeling_spec"},
        ctx=ToolContext(workspace=ws, case_id="demo"),
        evidence_blocks=[],
    )
    assert out["ok"] is True, out
    assert out["report_rel"] == rel
    assert out["modeling_spec"] == spec
    assert out["validation"]["ok"] is True
    assert out["hfss_solved"] is False


def test_read_case_modeling_spec_missing_and_extra_fields(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_modeling_spec_missing", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="demo")
    out = execute_tool(
        name="read_case", arguments={"kind": "modeling_spec"}, ctx=ctx, evidence_blocks=[]
    )
    assert out["ok"] is False
    assert out["error_type"] == "missing"
    assert out["candidates"] == [
        "reports/development/cases/demo/modeling_spec.json",
        "cases/demo/modeling_spec.json",
    ]
    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("read_case", {"kind": "modeling_spec", "report_rel": "other.json"})


def test_prepare_solve_spec_rejects_experiment_kind_cross_branch(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_prepare_cross", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    cross = {"kind": "solve_spec", "experiment_kind": "c01_doubts", "run_id": "probe"}

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("prepare", cross)

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("prepare_solve_spec", {"experiment_kind": "c01_doubts", "run_id": "probe"})

    merged = execute_tool(
        name="prepare",
        arguments=cross,
        ctx=ctx,
        evidence_blocks=[],
    )
    assert merged["ok"] is False
    assert "schema validation" in str(merged.get("error", "")).lower()


def test_prepare_experiment_kind_translation(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_exp_kind", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    validate_tool_arguments(
        "prepare",
        {"kind": "experiment_plan", "experiment_kind": "demo"},
    )
    out = execute_tool(
        name="prepare",
        arguments={"kind": "experiment_plan", "experiment_kind": "demo"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert out["ok"], out


def test_suggest_plan_rejects_suggestion_only_fields(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_suggest_plan", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    bad = {
        "task": "test",
        "mode": "plan",
        "design_name": "D",
        "evidence_report_rel": "missing.json",
    }

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("suggest_evidence_plan", bad)

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments(
            "propose_modeling_plan",
            {"design_name": "D", "evidence_report_rel": "missing.json"},
        )

    out = execute_tool(name="suggest_evidence_plan", arguments=bad, ctx=ctx, evidence_blocks=[])
    assert out["ok"] is False
    assert "schema validation" in str(out.get("error", "")).lower()


def test_public_validate_matches_execute_branch_rules() -> None:
    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("compare", {"kind": "experiment"})
    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments(
            "compute_metrics", {"kind": "sparam", "metric": "realized_gain_dbi"}
        )


def test_prepare_experiment_plan_rejects_live_mode_like_legacy(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_prepare", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    reports = ws / "reports"
    count_before = len(list(reports.rglob("*.json"))) if reports.is_dir() else 0

    with pytest.raises(ValueError, match="schema validation failed"):
        validate_tool_arguments("prepare_experiment_plan", {"mode": "live"})

    merged = execute_tool(
        name="prepare",
        arguments={"kind": "experiment_plan", "mode": "live"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert merged["ok"] is False
    assert "schema validation" in str(merged.get("error", "")).lower()
    count_after = len(list(reports.rglob("*.json"))) if reports.is_dir() else 0
    assert count_after == count_before


def test_compute_and_compare_merged_match_legacy(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_metrics", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="tm1",
        design_name="D",
        setup_name="S",
        port_order=["P1"],
        frequencies_ghz=[10.0],
    )
    assert prep.get("ok"), prep
    submit_solve_run(ws, case_id="EngineeringDemo", run_id="tm1")
    query_solve_run(ws, case_id="EngineeringDemo", run_id="tm1")
    exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="tm1")
    assert exp.get("ok"), exp
    sparam_rel = str(exp["export_rel"])
    sparam_args = {
        "sparam_rel": sparam_rel,
        "metric": "reflection_db",
        "port": "P1",
        "frequency": 10.0,
    }
    leg_met = execute_tool(
        name="compute_sparam_metrics",
        arguments=sparam_args,
        ctx=ctx,
        evidence_blocks=[],
    )
    new_met = execute_tool(
        name="compute_metrics",
        arguments={"kind": "sparam", **sparam_args},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert leg_met["ok"] and new_met["ok"]
    assert new_met["tool"] == "compute_metrics"
    assert leg_met["metric_result"] == new_met["metric_result"]

    bad_metric = execute_tool(
        name="compute_metrics",
        arguments={"kind": "sparam", "metric": "realized_gain_dbi"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert bad_metric["ok"] is False
    assert "schema validation" in str(bad_metric.get("error", "")).lower()

    cmp_args = {
        "sparam_rel": sparam_rel,
        "metric": "reflection_db",
        "port": "P1",
        "frequency": 10.0,
        "target_value_db": -5.0,
        "tolerance_db": 20.0,
    }
    leg_cmp = execute_tool(
        name="compare_experiment_report",
        arguments=cmp_args,
        ctx=ctx,
        evidence_blocks=[],
    )
    new_cmp = execute_tool(
        name="compare",
        arguments={"kind": "experiment", **cmp_args},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert leg_cmp["ok"] and new_cmp["ok"]
    assert new_cmp["tool"] == "compare"


def test_search_legacy_and_vector_disabled(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_search", seed_examples=True)
    ctx = ToolContext(workspace=ws, case_id="case_alpha", allow_vector=False)
    disabled = execute_tool(
        name="search",
        arguments={"query": "antenna", "method": "vector"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert disabled["ok"] is False
    assert disabled["error_type"] == "disabled"
    assert disabled["tool"] == "search"

    legacy = execute_tool(
        name="vector_search",
        arguments={"query": "antenna"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert legacy["error_type"] == "disabled"
    assert legacy["tool"] == "vector_search"


def test_legacy_thread_resume_executes_old_tool_name(make_workspace) -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("langgraph.checkpoint.sqlite")

    ws = make_workspace(name="tool_merge_resume", seed_examples=False)
    case_id = "case_beta"
    src = Path(__file__).resolve().parents[1] / "config" / "examples" / "cases" / case_id / "paper_en.txt"
    rel = f"config/examples/cases/{case_id}/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    pages = load_text_pages(ws, rel, case_id=case_id, doc_id=f"{case_id}_en")
    chunks = chunk_pages(pages)
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunks,
        registered_inputs=[dest],
        case_id=case_id,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )

    thread_id = "thr_tool_merge_legacy"
    first, _ = run_agent(
        workspace=ws,
        case_id=case_id,
        question="length_demo conflict resume",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(
            script=[
                *conflict_interrupt_script(),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_kw2",
                            "type": "function",
                            "function": {
                                "name": "keyword_search",
                                "arguments": json.dumps(
                                    {"query": "port count mismatch 8 9", "top_k": 5}
                                ),
                            },
                        }
                    ],
                },
            ]
        ),
        thread_id=thread_id,
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted", first

    meta = load_thread_meta(ws, thread_id)
    meta["allowed_tools"] = list(LEGACY_ALLOWED_26)
    meta_path = resolve_under_workspace(ws, default_thread_meta_rel(thread_id))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    second = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_list",
                    "type": "function",
                    "function": {
                        "name": "list_case_sources",
                        "arguments": "{}",
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_done",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps({"reason": "legacy tool executed"}),
                    },
                }
            ],
        },
    ]
    report, code = resume_agent(
        workspace=ws,
        thread_id=thread_id,
        case_id=case_id,
        decision={"chosen": "0.85 mm"},
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=second),
        enable_interrupt_on_conflict=True,
    )
    assert code in {0, 3}, report
    resumed_tools = [
        v.get("tool")
        for v in (report.get("action_results") or {}).values()
        if isinstance(v, dict) and v.get("tool")
    ]
    assert "list_case_sources" in resumed_tools, report.get("action_results")


def test_legacy_thread_allowed_tools_snapshot():
    meta = {
        "case_id": "case_alpha",
        "allowed_tools": LEGACY_ALLOWED_26,
        "allow_vector": True,
    }
    assert_resume_identity(meta, case_id="case_alpha", question=None, config_hash=None)
    for old_name in (
        "read_parameter_evidence_report",
        "keyword_search",
        "prepare_solve_spec",
    ):
        assert old_name in ALLOWED_TOOL_NAMES


def test_prepare_validate_suggest_wrappers(make_workspace) -> None:
    ws = make_workspace(name="tool_merge_wrap", seed_examples=False)
    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    plan = execute_tool(
        name="suggest_evidence_plan",
        arguments={"task": "draft", "mode": "plan", "design_name": "D"},
        ctx=ctx,
        evidence_blocks=[],
    )
    legacy = execute_tool(
        name="propose_modeling_plan",
        arguments={"design_name": "D"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert plan["ok"] and legacy["ok"]
    assert plan["plan"]["design_name"] == legacy["plan"]["design_name"]

    dip = execute_tool(
        name="validate",
        arguments={"kind": "dipole_plan"},
        ctx=ctx,
        evidence_blocks=[],
    )
    dip_old = execute_tool(
        name="validate_dipole_modeling_plan",
        arguments={},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert dip["ok"] == dip_old["ok"]