"""74: unit conversion, markdown tables, conflict interrupt, hybrid, resume artifacts."""

from __future__ import annotations

from antenna_agent.agent.graph import _detect_conflict
from antenna_agent.agent.tools import TOOL_SCHEMAS, ToolContext, execute_tool
from antenna_agent.papers.evidence import build_parameter_evidence_table


def _pages(text: str) -> list[dict]:
    return [
        {
            "text": text,
            "page": 1,
            "case_id": "demo",
            "doc_id": "paper",
            "source_hash": "abc",
            "extraction_method": "synthetic",
            "gaps": [],
        }
    ]


def test_same_dimension_units_are_one_explicit():
    text = "w = 2.8 cm. w = 28 mm. f0 = 2.45 GHz. f0 = 2450 MHz."
    table = build_parameter_evidence_table(_pages(text), case_id="demo", symbols=["w", "f0"])
    by_symbol = {row["symbol"]: row for row in table["rows"]}
    assert by_symbol["w"]["status"] == "paper_explicit"
    assert by_symbol["w"]["raw_expression"] in {"2.8 cm", "28 mm"}
    assert by_symbol["f0"]["status"] == "paper_explicit"


def test_markdown_table_extracts_declared_unit_only():
    text = """
| Parameter | Values (mm) |
| --- | --- |
| Width of patch (w) | 12.5 |

| Parameter | Length (cm) | Freq (GHz) |
| --- | --- | --- |
| Width of patch (w) | 1.2 | 2.4 |
"""
    table = build_parameter_evidence_table(_pages(text), case_id="demo", symbols=["w"])
    row = table["rows"][0]
    assert row["status"] == "paper_explicit"
    assert row["value"] == "12.5"
    assert row["unit"] == "mm"
    assert row["candidates"][0]["binding"] == "table_cell_assignment"


def test_structured_conflict_interrupts_without_dropping_length_demo():
    structured = _detect_conflict(
        [],
        parameter_rows=[
            {
                "status": "conflict",
                "symbol": "w",
                "candidates": [
                    {"value": "10", "unit": "mm", "page": 1, "evidence_id": "ev-a"},
                    {"value": "12", "unit": "mm", "page": 2, "evidence_id": "ev-b"},
                ],
            }
        ],
    )
    assert structured is not None
    assert structured["conflict_id"] == "param_conflict_w"
    assert structured["symbol"] == "w"
    demo = _detect_conflict(
        [{"text": "length_demo 0.85 mm and 0.90 mm", "evidence_id": "ev", "page": 1}]
    )
    assert demo is not None
    assert demo["conflict_id"] == "length_demo_085_090"


def test_visible_tools_stay_16_and_hybrid_does_not_fall_back(monkeypatch, tmp_path):
    assert len(TOOL_SCHEMAS) == 16
    from antenna_agent.rag.hybrid import HybridSearchError

    monkeypatch.setattr("antenna_agent.agent.tools._load_case_chunks", lambda ctx: [])

    def _boom(*_args, **_kwargs):
        raise HybridSearchError("vector_failed", "vector index unavailable")

    def _keyword(*_args, **_kwargs):
        raise AssertionError("hybrid must not fall back to keyword")

    monkeypatch.setattr("antenna_agent.rag.hybrid.hybrid_search", _boom)
    monkeypatch.setattr("antenna_agent.rag.keyword.keyword_search", _keyword)
    result = execute_tool(
        name="search",
        arguments={"query": "patch width", "method": "hybrid"},
        ctx=ToolContext(workspace=tmp_path, case_id="demo"),
        evidence_blocks=[],
    )
    assert result["ok"] is False
    assert result["error_type"] == "vector_failed"
    assert result["method"] == "hybrid"

    formula = execute_tool(
        name="run_whitelisted_formula",
        arguments={
            "formula_id": "microstrip_patch_estimate",
            "frequency": 2.45,
            "frequency_unit": "GHz",
            "er": 4.4,
            "substrate_height_mm": 1.6,
        },
        ctx=ToolContext(workspace=tmp_path, case_id="demo"),
        evidence_blocks=[],
    )
    assert formula["ok"] is True
    assert formula["paper_explicit"] is False
    assert formula["result"]["paper_explicit"] is False


def test_resume_refuses_missing_artifact(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws = make_workspace(name="artifact_missing", seed_examples=False)
    cfg = {"case_id": "EngineeringDemo", "mode": "scripted", "parser": "auto"}
    ledger = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    ledger.record(
        "paper_evidence",
        {"ok": True, "evidence_rel": "reports/development/cases/EngineeringDemo/missing.json"},
        cfg,
    )
    ledger.flush()
    reopened = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    assert reopened.reuse("paper_evidence", cfg) is None
    assert reopened.recomputed[0]["reason"] == "artifact_missing"


def test_retrieve_hybrid_failure_is_explicit(make_workspace, monkeypatch):
    from antenna_agent.pipeline.mainline import _stage_retrieve
    from antenna_agent.rag.documents import current_pointer_relative
    from antenna_agent.rag.hybrid import HybridSearchError

    ws = make_workspace(name="retrieve_hybrid", seed_examples=False)
    pointer = ws / current_pointer_relative("demo")
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text('{"chunks_rel": "reports/development/chunks/demo/chunks.json"}', encoding="utf-8")
    chunks = ws / "reports/development/chunks/demo/chunks.json"
    chunks.parent.mkdir(parents=True, exist_ok=True)
    chunks.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "antenna_agent.rag.documents.load_chunks_json",
        lambda _path: [],
    )

    def _boom(*_args, **_kwargs):
        raise HybridSearchError("vector_failed", "no vector index")

    monkeypatch.setattr("antenna_agent.rag.hybrid.hybrid_search", _boom)
    result = _stage_retrieve(
        ws,
        case_id="demo",
        cfg={"retrieve_question": "width", "retrieve_method": "hybrid"},
    )
    assert result["ok"] is False
    assert "HybridSearchError" in result["error"] or "no vector index" in result["error"]


def test_table_conflict_stays_empty_and_keeps_a_page_span():
    from antenna_agent.papers.evidence import parse_page_evidence_id

    text = """
w = 11.6 mm.
| Parameter | Values (μm) |
| --- | --- |
| Width of patch (w) | 12000 |
"""
    table = build_parameter_evidence_table(
        [
            {
                "text": text,
                "page": 2,
                "case_id": "demo",
                "doc_id": "paper",
                "source_hash": "abc123",
                "extraction_method": "synthetic",
                "gaps": [],
            }
        ],
        case_id="demo",
        symbols=["w"],
    )
    row = table["rows"][0]
    assert row["status"] == "conflict"
    assert row["value"] is None
    assert row["raw_expression"] is None
    assert row["evidence_ids"]
    assert parse_page_evidence_id(row["evidence_ids"][0]) is not None
    assert any(occ.get("evidence_id") for cand in row["candidates"] for occ in cand["occurrences"])


def test_incomparable_units_are_not_merged():
    text = "w = 28 mm. w = 2.45 GHz."
    table = build_parameter_evidence_table(_pages(text), case_id="demo", symbols=["w"])
    row = table["rows"][0]
    assert row["status"] == "conflict"
    assert row["value"] is None


def test_structured_conflict_reaches_graph_interrupt(make_workspace):
    from antenna_agent.agent.mock_model import ScriptedModelAdapter
    from antenna_agent.agent.run import run_agent

    ws = make_workspace(name="conflict_interrupt", seed_examples=False)
    report, _code = run_agent(
        workspace=ws,
        case_id="demo",
        question="which patch width",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(
            script=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_width",
                            "type": "function",
                            "function": {
                                "name": "keyword_search",
                                "arguments": '{"query":"patch width only","top_k":3}',
                            },
                        }
                    ],
                }
            ]
        ),
        parameter_rows=[
            {
                "status": "conflict",
                "symbol": "patch_W",
                "value": None,
                "candidates": [
                    {
                        "value": "11.6",
                        "unit": "mm",
                        "raw_expression": "11.6 mm",
                        "page": 2,
                        "evidence_id": "ev-a",
                    },
                    {
                        "value": "12.0",
                        "unit": "mm",
                        "raw_expression": "12.0 mm",
                        "page": 3,
                        "evidence_id": "ev-b",
                    },
                ],
            }
        ],
        enable_interrupt_on_conflict=True,
    )
    assert report["status"] == "interrupted"
    payload = report["interrupt_payload"]
    assert payload["conflict_id"] == "param_conflict_patch_W"
    assert payload["conflict_id"] != "length_demo_085_090"
    assert [item["evidence_id"] for item in payload["candidates"]] == ["ev-a", "ev-b"]

