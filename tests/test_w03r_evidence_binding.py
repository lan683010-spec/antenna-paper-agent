"""W03-R: strict evidence binding, conflict, stale report, HFSS cleanup probes."""

from __future__ import annotations

from pathlib import Path

import pytest

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.hfss.readonly import read_project_readonly
from antenna_agent.hfss.scripted import ScriptedHfssBackend
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan
from antenna_agent.papers.evidence import build_parameter_evidence_table
from antenna_agent.papers.registry import register_case_source
from antenna_agent.papers.report import write_parameter_evidence_reports
from antenna_agent.rag.documents import load_pdf_pages, load_text_pages


def _pages(text: str, page: int = 1) -> list[dict]:
    return [
        {
            "text": text,
            "page": page,
            "case_id": "demo",
            "doc_id": "demo",
            "source_hash": "synthetic",
            "extraction_method": "synthetic",
            "gaps": [],
        }
    ]


def test_w03_01_figure_number_is_not_dimension() -> None:
    table = build_parameter_evidence_table(
        _pages("The suspended column height hs produces an effect [Fig. 4(a)]."),
        case_id="demo",
        symbols=["hs"],
    )
    row = table["rows"][0]
    assert row["symbol"] == "hs"
    assert row["value"] is None
    assert row["status"] in {"mention_only", "missing"}
    assert row["status"] != "paper_explicit"


def test_w03_02_conflict_keeps_null_and_no_c01_doubts() -> None:
    pages = _pages("x f = 0.7 mm, and h f = 0.5 mm.") + _pages(
        "x f = 1.55 mm, and h f = 0.5 mm.", page=2
    )
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["Xf", "hf"])
    by_sym = {r["symbol"]: r for r in table["rows"]}
    xf = by_sym["Xf"]
    assert xf["value"] is None
    assert xf["status"] == "conflict"
    assert len(xf["candidates"]) >= 2
    values = {c["value"] for c in xf["candidates"]}
    assert "0.7" in values and "1.55" in values
    # hf must not leak into Xf candidates
    assert "0.5" not in values
    assert by_sym["hf"]["value"] == "0.5"
    assert table["doubt_issues"] == []


def test_w03_03_partial_open_still_releases(make_workspace) -> None:
    ws = make_workspace(name="w03r_partial", seed_examples=False)
    source = ws / "source.aedt"
    copy = ws / "copy.aedt"
    source.write_bytes(b"SYNTHETIC-NOT-AEDT")
    copy.write_bytes(source.read_bytes())

    class Partial(ScriptedHfssBackend):
        close_count = 0

        def open_project(self, **kw):  # type: ignore[no-untyped-def]
            self.opened = True
            self.desktop_created = True
            self.stages["desktop"] = "created"
            raise ValueError("owned desktop created but missing requested design")

        def close_owned(self):  # type: ignore[no-untyped-def]
            self.close_count += 1
            return super().close_owned()

    backend = Partial()
    report = read_project_readonly(
        backend=backend,
        source=source,
        work_copy=copy,
        design_name="Missing",
    )
    assert backend.opened is False or backend.released or backend.close_count >= 1
    assert backend.close_count == 1
    assert report["release"]["status"] == "succeeded"
    assert report["hfss_opened"] is True
    assert report["ok"] is False
    assert report["source_unchanged"] is True


def test_w03_04_close_exception_becomes_structured(make_workspace) -> None:
    ws = make_workspace(name="w03r_close", seed_examples=False)
    source = ws / "source.aedt"
    copy = ws / "copy.aedt"
    source.write_bytes(b"SYNTHETIC-NOT-AEDT")
    copy.write_bytes(source.read_bytes())
    backend = ScriptedHfssBackend(raise_on_release="release raised")
    report = read_project_readonly(
        backend=backend,
        source=source,
        work_copy=copy,
        design_name="HFSSDesign8",
    )
    assert report["release"]["status"] == "failed"
    assert "RuntimeError" in str(report["release"].get("errors") or [])
    assert report.get("error") is None or report["read_completed"] is True
    assert report["ok"] is False
    assert report["source_unchanged"] is True
    assert "rows" not in report  # still a full report object
    assert report["hfss_opened"] is True


def test_w03_05_stale_source_rejects_old_report(make_workspace) -> None:
    ws = make_workspace(name="w03r_stale", seed_examples=False)
    rel = "paper.txt"
    path = ws / rel
    path.write_text("d1 = 0.35 mm", encoding="utf-8")
    register_case_source(
        ws, case_id="demo", doc_id="paper", workspace_rel=rel, media_type="text/plain"
    )
    pages = load_text_pages(ws, rel, case_id="demo", doc_id="paper")
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["d1"])
    write_parameter_evidence_reports(ws, table)
    path.write_text("d1 = 9.99 mm", encoding="utf-8")
    result = execute_tool(
        name="read_parameter_evidence_report",
        arguments={},
        ctx=ToolContext(workspace=ws, case_id="demo"),
        evidence_blocks=[],
    )
    assert result["ok"] is False
    assert result["error_type"] == "stale_or_invalid"


def test_assignment_negatives_exponents_and_subscripts() -> None:
    pages = _pages("gap hₛ = -1.5e-2 mm across line")
    # Unicode subscript alias for hs
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["hs"])
    row = table["rows"][0]
    assert row["status"] == "paper_explicit"
    assert row["value"] == "-1.5e-2"
    assert row["unit"] == "mm"


def test_cross_line_assignment() -> None:
    pages = _pages("feed x f =\n0.7 mm measured")
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["Xf"])
    assert table["rows"][0]["value"] == "0.7"


def test_modeling_plan_rejects_bool_nan_dup_unknown_op() -> None:
    import math

    bad = build_modeling_plan(
        case_id="x",
        design_name="D",
        entities=[
            {"id": "a", "size": {"x": True}, "material": "pec"},
            {"id": "a", "size": {"x": 1.0}, "material": "pec"},
        ],
        operations=[{"op": "launch_solve"}],
        missing=["ports"],
    )
    errs = " ".join(bad["validation"]["errors"])
    assert "bool" in errs or "duplicate" in errs
    assert bad["validation"]["executable"] is False
    nan_plan = validate_modeling_plan(
        {
            "length_unit": "mm",
            "entities": [{"id": "a", "size": {"x": math.nan}, "material": "pec"}],
            "dependencies": [],
            "ports": [],
            "operations": [],
            "missing": [],
        }
    )
    assert nan_plan["structure_valid"] is False


def test_synthetic_pdf_fixture_must_exist(make_workspace) -> None:
    pytest.importorskip("pypdf")
    ws = make_workspace(name="w03r_pdf", seed_examples=True)
    rel = "config/examples/cases/case_alpha/synthetic_alpha.pdf"
    assert (ws / rel).is_file(), f"synthetic pdf fixture missing: {rel}"
    pages = load_pdf_pages(ws, rel, case_id="case_alpha", doc_id="synth")
    assert pages
    assert pages[0]["page"] == 1
    assert pages[0]["extraction_method"] == "pypdf"


def test_missing_design_releases_owned_desktop(make_workspace) -> None:
    ws = make_workspace(name="w03r_miss", seed_examples=False)
    source = ws / "orig.aedt"
    copy = ws / "work.aedt"
    source.write_bytes(b"AEDT-OFFLINE")
    copy.write_bytes(source.read_bytes())
    backend = ScriptedHfssBackend(design_list=["OnlyA"])
    report = read_project_readonly(
        backend=backend, source=source, work_copy=copy, design_name="Missing"
    )
    assert report["ok"] is False
    assert backend.released is True
    assert report["release"]["status"] == "succeeded"
    assert report["hfss_opened"] is True
    assert report["partial_open"] is True
