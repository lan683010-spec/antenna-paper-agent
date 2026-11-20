"""W06 B–D: locators, vector pointer, evidence plans, dependency precheck."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.route import route_query
from antenna_agent.knowledge.vector_index import (
    VECTOR_POINTER_OWNER,
    load_source_vector_pointer,
    publish_source_revision_index,
)
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
from antenna_agent.modeling.evidence_plan import (
    offline_precheck_plan,
    render_chinese_check_report,
    suggest_evidence_plan,
    write_evidence_plan_outputs,
)
from antenna_agent.modeling.identity import dependency_digest, verify_dependency_currency
from antenna_agent.paths import PathSafetyError
from antenna_agent.report_io import write_new_json_file


REPO = Path(__file__).resolve().parents[1]


def test_w06b_route_passthrough_locator_fields(make_workspace):
    ws = make_workspace(name="w06b_loc", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    # Re-ingest HTML so fresh chunks carry path/url/anchor.
    ingest_source(ws, "official.pyaedt.lumped_port", activate=True)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(
        ws,
        "lumped_port create",
        policy=policy,
        roles=["api_reference"],
        prefer_semantic=False,
    )
    assert routed["hits"], routed
    hit = routed["hits"][0]
    assert hit.get("source_id") == "official.pyaedt.lumped_port"
    assert hit.get("anchor") or hit.get("locator")
    assert hit.get("locator_kind") in {"html_anchor", "html_structure", "structure_heading"}
    block = routed["context_blocks"][0]
    assert block.get("evidence_id")
    assert block.get("revision_id")
    assert block.get("locator_kind")
    # Must not invent a fake PDF page claim for HTML when page absent.
    if block.get("content_format") == "html" and block.get("page") in (None, ""):
        assert block.get("locator_kind") != "pdf_page"


def test_w06b_vector_pointer_owner_and_foreign_refuse(make_workspace):
    ws = make_workspace(name="w06b_ptr", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    from antenna_agent.knowledge.registry import get_source

    row = get_source(ws, "theory.free_space_wavelength")
    rev = row["current_revision"]
    # Without embedder cache this may degrade; still exercise pointer ownership via manual write.
    ptr_dir = ws / "reports/development/knowledge/vector_pointers"
    ptr_dir.mkdir(parents=True, exist_ok=True)
    foreign = ptr_dir / "theory.free_space_wavelength.json"
    write_new_json_file(
        foreign,
        {
            "owner": "not_antenna_agent",
            "source_id": "theory.free_space_wavelength",
            "revision_id": rev,
        },
    )
    with pytest.raises(PathSafetyError):
        load_source_vector_pointer(ws, "theory.free_space_wavelength")

    foreign.unlink()
    write_new_json_file(
        foreign,
        {
            "owner": VECTOR_POINTER_OWNER,
            "source_id": "theory.free_space_wavelength",
            "revision_id": rev,
            "case_id": "kb.theory.free_space_wavelength",
            "persist_rel": "indexes/knowledge_chroma",
            "identity_key": "dummy",
            "collection": "dummy",
        },
    )
    loaded = load_source_vector_pointer(ws, "theory.free_space_wavelength")
    assert loaded["owner"] == VECTOR_POINTER_OWNER
    assert loaded["revision_id"] == rev


def test_w06c_engineering_demo_plan_and_chinese_report(make_workspace):
    ws = make_workspace(name="w06c_demo", seed_examples=True)
    cfg_rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="合成中心馈电直偶极子离线预检",
        dipole_config_rel=cfg_rel,
        allow_engineering_demo_defaults=True,
    )
    assert report["structure_summary"]["family"]["supported"] is True
    assert report["candidate_plan"]
    assert report["candidate_plan"]["plan_hash"]
    assert report["judgments"]["paper_reproduction_claimed"] is False
    assert any(f["basis_role"] == "engineering_demo_config" for f in report["fields"])
    pre = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        resolve_live=True,
    )
    assert pre["schema_valid"] is True
    assert pre["dependencies_valid"] is True
    assert pre["geometry_created"] is False
    assert pre["hfss_solved"] is False
    md = render_chinese_check_report(report)
    assert "证据化建模检查报告" in md
    assert "论文复现" in md
    written = write_evidence_plan_outputs(
        ws,
        report,
        output_rel="reports/development/cases/EngineeringDemo/w06_evidence_plan.json",
        chinese_report_rel="reports/development/cases/EngineeringDemo/w06_check_report.md",
    )
    assert (ws / written["json"]).is_file()
    assert (ws / written["markdown"]).is_file()


def test_w06c_c01_xf_conflict_retained(make_workspace):
    ws = make_workspace(name="w06c_c01", seed_examples=False)
    src = REPO / "reports/development/cases/C01/parameter_evidence.json"
    assert src.is_file()
    dest = ws / "reports/development/cases/C01/parameter_evidence.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    # Optional geometry map if present.
    gsrc = REPO / "reports/development/cases/C01/geometry_mapping.json"
    grel = None
    if gsrc.is_file():
        gdest = ws / "reports/development/cases/C01/geometry_mapping.json"
        shutil.copy2(gsrc, gdest)
        grel = "reports/development/cases/C01/geometry_mapping.json"
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="C01",
        task="检查 C01 的 d1/d2/Xf 疑点，输出有引用缺口报告",
        evidence_report_rel="reports/development/cases/C01/parameter_evidence.json",
        geometry_map_rel=grel,
    )
    assert report["judgments"]["paper_reproduction_claimed"] is False
    xf_conflicts = [c for c in report["conflicts"] if c.get("field_id") == "Xf"]
    assert xf_conflicts, report["conflicts"]
    vals = []
    for c in xf_conflicts:
        for cand in c.get("candidates") or []:
            if isinstance(cand, dict) and cand.get("value") is not None:
                vals.append(str(cand["value"]))
    assert "0.7" in vals and "1.55" in vals
    # Must not auto-pick a corrected value.
    xf_fields = [f for f in report["fields"] if f.get("field_id") == "Xf"]
    assert xf_fields
    assert xf_fields[0].get("adopted_value") in (None, "")
    assert report["candidate_plan"] is None or report["structure_summary"]["family"]["supported"] is False


def test_w06c_alias_case_not_c01(make_workspace):
    ws = make_workspace(name="w06c_alias", seed_examples=True)
    # Different name and implied port count — proves config generality only.
    cfg_path = ws / "config/examples/cases/SynthDipole2Port/dipole_plan.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    base = load_dipole_config(
        REPO / "config/examples/cases/EngineeringDemo/dipole_plan.json"
    )
    base["case_id"] = "SynthDipole2Port"
    base["design_name"] = "TwoPortSynth"
    base["port"] = {
        "name": "LumpPortA",
        "impedance_ohm": 50.0,
        "integration_line": "x",
    }
    cfg_path.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="SynthDipole2Port",
        task="异名合成偶极子通用流程验证（非第二篇真实论文）",
        dipole_config_rel="config/examples/cases/SynthDipole2Port/dipole_plan.json",
        allow_engineering_demo_defaults=True,
    )
    assert report["case_id"] == "SynthDipole2Port"
    assert report["case_id"] != "C01"
    assert report["candidate_plan"]["case_id"] == "SynthDipole2Port"
    assert report["judgments"]["paper_reproduction_claimed"] is False


def test_w06d_dependency_invalidation_and_unused_ok(make_workspace):
    ws = make_workspace(name="w06d_dep", seed_examples=True)
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="偶极子",
        dipole_config_rel="config/examples/cases/EngineeringDemo/dipole_plan.json",
        knowledge_blocks=[
            {
                "evidence_id": "kb|theory.free_space_wavelength|r1|u0|v",
                "revision_id": "rev-old",
                "source_hash": "a" * 64,
                "source_id": "theory.free_space_wavelength",
                "knowledge_role": "theory",
                "evidence_kind": "theory_estimate",
                "used_as_plan_dependency": True,
            }
        ],
        allow_engineering_demo_defaults=True,
    )
    snap = report["dependency_snapshot"]
    assert snap["dependency_hash"] == dependency_digest(snap)
    live_ok = [
        {
            "evidence_id": "kb|theory.free_space_wavelength|r1|u0|v",
            "revision_id": "rev-old",
            "source_hash": "a" * 64,
        }
    ]
    assert verify_dependency_currency(snap, live_ok)["ok"] is True
    live_bad = [
        {
            "evidence_id": "kb|theory.free_space_wavelength|r1|u0|v",
            "revision_id": "rev-new",
            "source_hash": "b" * 64,
        }
    ]
    bad = verify_dependency_currency(snap, live_bad)
    assert bad["ok"] is False
    # Unused other evidence absence does not matter.
    assert verify_dependency_currency(snap, live_ok + [])["ok"] is True

    # Wrong unit / forged citation / unsupported structure stops.
    bad_plan = build_center_fed_dipole_plan(
        load_dipole_config(REPO / "config/examples/cases/EngineeringDemo/dipole_plan.json")
    )
    bad_plan["length_unit"] = "lightyear"
    bad_plan.pop("plan_hash", None)
    from antenna_agent.modeling.identity import attach_plan_digest

    bad_plan = attach_plan_digest(bad_plan)
    pre = offline_precheck_plan(bad_plan, workspace=ws)
    assert pre["ok"] is False
    assert pre["schema_valid"] is False

    unsupported = suggest_evidence_plan(
        workspace=ws,
        case_id="C01",
        task="复现 1x8 ME-dipole 阵列并新建工程",
    )
    assert unsupported["structure_summary"]["family"]["supported"] is False
    assert unsupported["candidate_plan"] is None
