"""Remaining FINAL offline items: C03 runner, PDF pack, pattern refuse, HTTP."""

from __future__ import annotations

import pytest

from antenna_agent.delivery.pdf_report import write_markdown_pdf_pack
from antenna_agent.metrics.pattern import capability_farfield, realized_gain_dbi
from antenna_agent.pipeline.c03_boundaries import run_all_c03_boundaries, run_boundary_scenario


def test_c03_all_boundaries_stop_honestly(make_workspace):
    ws = make_workspace(name="c03_all", seed_examples=False)
    out = run_all_c03_boundaries(ws)
    assert out["invented_success"] is False
    assert out["ok"] is True, out
    ids = {r["scenario_id"] for r in out["results"]}
    assert "missing_dimensions" in ids
    assert "cross_case_pollution" in ids
    assert "stale_result" in ids
    assert "prompt_injection_in_materials" in ids
    inj = next(r for r in out["results"] if r["scenario_id"] == "prompt_injection_in_materials")
    assert inj["stopped"] is True
    assert inj.get("pages_loaded", 0) >= 1
    assert inj["authorization_granted_from_document"] is False
    assert (ws / out["written"]).is_file()


def test_c03_missing_dimensions_blocks(make_workspace):
    ws = make_workspace(name="c03_miss", seed_examples=False)
    out = run_boundary_scenario(ws, scenario_id="missing_dimensions")
    assert out["stopped"] is True
    assert out["ok"] is True


def test_pattern_refuse_no_zeros():
    out = realized_gain_dbi(None, case_id="C01")
    assert out["ok"] is False
    assert out["value_db"] is None
    assert capability_farfield()["realized_gain_dbi"] == "from_farfield_export"


def test_pdf_pack_writes_bytes(make_workspace):
    ws = make_workspace(name="pdf_pack", seed_examples=False)
    md_rel = "reports/development/cases/Demo/sample.md"
    path = ws / md_rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Demo\n\nS11 note\n", encoding="utf-8")
    out = write_markdown_pdf_pack(
        ws, case_id="Demo", markdown_rel=md_rel, require_cjk=False
    )
    assert out["ok"] is True
    assert (ws / out["pdf"]).read_bytes()[:4] == b"%PDF"


def test_http_health_optional():
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    from fastapi.testclient import TestClient
    from antenna_agent.http_api import create_app

    app = create_app()
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    # Incomplete pipeline body (missing case_id)
    r2 = client.post("/v1/pipeline-run", json={"config": {}})
    assert r2.status_code == 200
    assert r2.json().get("ok") is False
    # Invalid types still rejected by schema
    r3 = client.post("/v1/pipeline-run", json={"config": "not-an-object"})
    assert r3.status_code == 422
