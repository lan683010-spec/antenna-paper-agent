"""W03-B/C: paper registry, PDF evidence, no invented values."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.papers.evidence import build_parameter_evidence_table, known_c01_doubt_issues
from antenna_agent.papers.registry import (
    import_registered_source,
    load_case_source_manifest,
    register_case_source,
)
from antenna_agent.papers.report import write_parameter_evidence_reports
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import load_pdf_pages, load_text_pages, sha256_file

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"


def test_register_and_reload_source(make_workspace) -> None:
    ws = make_workspace(name="w03_reg", seed_examples=False)
    src = "cases/case_alpha/paper_en.txt"
    path = ws / src
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("length_demo = 1.20 mm\n", encoding="utf-8")
    report = register_case_source(
        ws,
        case_id="case_alpha",
        doc_id="alpha_en",
        workspace_rel=src,
        media_type="text/plain",
        public=True,
    )
    assert report["status"] == "ok"
    manifest = load_case_source_manifest(ws, "case_alpha")
    assert manifest is not None
    assert len(manifest["sources"]) == 1
    assert manifest["sources"][0]["doc_id"] == "alpha_en"
    assert manifest["sources"][0]["sha256"] == sha256_file(path)


def test_import_rejects_hash_mismatch(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="w03_imp", seed_examples=False)
    external = tmp_path / "paper.pdf"
    external.write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(PathSafetyError):
        import_registered_source(
            ws,
            case_id="C01",
            doc_id="c01_pdf",
            external_path=external,
            dest_rel="cases/C01/sources/paper.pdf",
            expected_sha256="0" * 64,
        )


def test_parameter_evidence_from_text_no_zeros(make_workspace) -> None:
    ws = make_workspace(name="w03_ev", seed_examples=False)
    rel = "papers/demo.txt"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "Element dimensions: d1 = 0.35 mm and d2 = 0.15 mm appear in Table I.\n"
        "Feed offset Xf is shown in Fig.2 without a clear numeric in this sentence.\n",
        encoding="utf-8",
    )
    pages = load_text_pages(ws, rel, case_id="demo", doc_id="demo_txt")
    table = build_parameter_evidence_table(pages, case_id="demo", symbols=["d1", "d2", "Xf", "zz"])
    by_sym = {r["symbol"]: r for r in table["rows"]}
    assert by_sym["d1"]["value"] == "0.35"
    assert by_sym["d2"]["value"] == "0.15"
    assert by_sym["zz"]["status"] == "missing"
    assert by_sym["zz"]["value"] is None
    assert table["geometry_equivalence_verified"] is False
    assert table["correction_verified"] is False
    written = write_parameter_evidence_reports(ws, table)
    assert (ws / written["json_rel"]).is_file()
    assert (ws / written["md_rel"]).is_file()
    md = (ws / written["md_rel"]).read_text(encoding="utf-8")
    assert "参数证据表" in md
    assert "known_from_development" in md or "开发疑点" in md


def test_known_doubts_marked_not_blind() -> None:
    issues = known_c01_doubt_issues()
    assert issues
    assert all(i.get("known_from_development") is True for i in issues)
    assert all(i.get("correction_verified") is False for i in issues)


@pytest.mark.parametrize("pdf_name", ["synthetic_alpha.pdf"])
def test_synthetic_pdf_pages(make_workspace, pdf_name: str) -> None:
    pytest.importorskip("pypdf")
    ws = make_workspace(name="w03_pdf", seed_examples=True)
    rel = f"config/examples/cases/case_alpha/{pdf_name}"
    assert (ws / rel).is_file(), f"synthetic pdf fixture must be seeded: {rel}"
    pages = load_pdf_pages(ws, rel, case_id="case_alpha", doc_id="synth")
    assert pages
    assert pages[0]["page"] == 1
    assert pages[0]["extraction_method"] == "pypdf"
