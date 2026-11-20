"""Stage-level resume: identity rules, refusal cases, and one real rerun."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _ledger(make_workspace, name: str = "resume_ws"):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws = make_workspace(name=name, seed_examples=False)
    cfg = {"case_id": "EngineeringDemo", "run_id": "r1", "top_k": 5, "mode": "scripted"}
    return ws, cfg, open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)


def test_fingerprint_binds_file_content(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws = make_workspace(name="fp", seed_examples=False)
    paper = ws / "cases" / "EngineeringDemo" / "paper_en.txt"
    paper.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("arm_length = 30 mm", encoding="utf-8")
    cfg = {"paper_rel": "cases/EngineeringDemo/paper_en.txt", "top_k": 5, "mode": "scripted"}

    first = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    fp1 = first.fingerprint("paper_evidence", cfg)

    paper.write_text("arm_length = 28 mm", encoding="utf-8")
    second = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    fp2 = second.fingerprint("paper_evidence", cfg)

    assert fp1 != fp2


def test_record_then_reuse_roundtrip(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "roundtrip")
    assert ledger.reuse("retrieve", cfg) is None
    ledger.record("retrieve", {"ok": True, "hits": 2, "top_evidence_ids": ["a", "b"]}, cfg)
    ledger.flush()

    reopened = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    hit = reopened.reuse("retrieve", cfg)
    assert hit is not None
    assert hit["hits"] == 2
    assert hit["reused"] is True
    assert hit["resume_reason"] == "fingerprint_match"


def test_changed_config_invalidates_only_that_stage(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "invalidate")
    ledger.record("paper_evidence", {"ok": True, "rows": 3}, cfg)
    ledger.record("retrieve", {"ok": True, "hits": 2}, cfg)
    ledger.flush()

    changed = dict(cfg, top_k=1)
    reopened = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=changed)
    assert reopened.reuse("paper_evidence", changed) is not None
    assert reopened.reuse("retrieve", changed) is None
    assert reopened.recomputed[0]["reason"] == "input_fingerprint_changed"


def test_failed_stage_is_not_reused(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "failed")
    ledger.record("modeling", {"ok": False, "error": "dipole config missing"}, cfg)
    ledger.flush()

    reopened = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    assert reopened.reuse("modeling", cfg) is None
    assert reopened.recomputed[0]["reason"] == "previous_stage_failed"


def test_skipped_stage_is_not_reused(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "skipped")
    ledger.record("agent", {"ok": True, "skipped": True, "reason": "run_agent not set"}, cfg)
    ledger.flush()

    reopened = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    assert reopened.reuse("agent", cfg) is None
    assert reopened.recomputed[0]["reason"] == "previous_stage_skipped"


def test_other_run_id_has_no_ledger(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "isolation")
    ledger.record("retrieve", {"ok": True, "hits": 2}, cfg)
    ledger.flush()

    other = open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r2", cfg=cfg)
    assert other.reuse("retrieve", cfg) is None


def test_engineering_stage_refuses_reuse(make_workspace):
    from antenna_agent.pipeline.resume import open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "nonresumable")
    with pytest.raises(ValueError):
        ledger.reuse("export", cfg)
    with pytest.raises(ValueError):
        ledger.reuse("delivery", cfg)


def test_foreign_ledger_is_refused(make_workspace):
    from antenna_agent.pipeline.resume import ledger_rel, open_resume_ledger

    ws, cfg, ledger = _ledger(make_workspace, "foreign")
    path = ws / ledger_rel("EngineeringDemo", "r1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"owner": "someone.else", "case_id": "X"}), encoding="utf-8")

    with pytest.raises(Exception) as excinfo:
        open_resume_ledger(ws, case_id="EngineeringDemo", run_id="r1", cfg=cfg)
    assert "foreign" in str(excinfo.value).lower()


def test_resume_reruns_only_after_failure(make_workspace):
    """Real rerun: fail at modeling, fix config, resume must skip the first three."""
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_text_splitters")

    from antenna_agent.pipeline.mainline import load_pipeline_config, run_production_pipeline
    from antenna_agent.pipeline.offline_demo import (
        DEMO_CASE_ID,
        index_demo_documents,
        prepare_offline_demo_workspace,
    )

    ws = make_workspace(name="resume_rerun", seed_examples=False)
    prep = prepare_offline_demo_workspace(ws)
    assert prep.get("ok"), prep
    assert index_demo_documents(ws, case_id=DEMO_CASE_ID).get("ok")

    base = load_pipeline_config(ws / str(prep["config_rel"]))
    base["paper_rel"] = prep["paper_rel"]
    base["run_id"] = "resume_rerun"
    base["resume"] = True
    base.pop("dipole_config", None)
    broken = dict(base, dipole_config="config/examples/cases/EngineeringDemo/missing.json")

    first = run_production_pipeline(ws, config=broken)
    assert first.get("status") == "failed", first.get("status")
    stages = {s.get("stage"): s for s in first.get("steps") or []}
    assert stages["modeling"].get("ok") is False
    assert first.get("resume_ledger_rel")

    fixed = dict(base, dipole_config=prep["dipole_rel"])
    second = run_production_pipeline(ws, config=fixed)

    resume = second.get("resume") or {}
    assert resume.get("reused_stages") == ["paper_evidence", "retrieve", "agent"], resume
    steps = {s.get("stage"): s for s in second.get("steps") or []}
    for name in ("paper_evidence", "retrieve", "agent"):
        assert steps[name].get("reused") is True, name
    assert steps["modeling"].get("reused") is None
    assert second.get("ok") is True, second.get("errors")
