"""W06-R: four Codex boundary probes + regressions."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import disable_source
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.modeling.evidence_plan import (
    offline_precheck_plan,
    suggest_evidence_plan,
    write_evidence_plan_outputs,
)
from antenna_agent.modeling.identity import dependency_digest, verify_plan_identity
from antenna_agent.paths import PathSafetyError


REPO = Path(__file__).resolve().parents[1]


def _seed_demo(ws: Path) -> str:
    rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dst = ws / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((REPO / rel).read_bytes())
    return rel


def test_w06_01_report_refuses_overwrite_input(make_workspace):
    ws = make_workspace(name="w06r_01", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    input_rel = "config/input_evidence.json"
    before = b'{"case_id":"EngineeringDemo","parameters":[],"user_original":true}\n'
    ip = ws / input_rel
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_bytes(before)
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        evidence_report_rel=input_rel,
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    written = write_evidence_plan_outputs(
        ws,
        report,
        output_rel=input_rel,
        protected_inputs=[input_rel, rel],
    )
    assert written.get("ok") is False
    assert ip.read_bytes() == before
    assert any("reports/development" in e or "overwrite" in e.lower() or "refusing" in e.lower()
               for e in (written.get("errors") or []))

    # Valid report path under reports/development works without deleting inputs.
    ok_write = write_evidence_plan_outputs(
        ws,
        report,
        output_rel="reports/development/cases/EngineeringDemo/w06r_plan.json",
        chinese_report_rel="reports/development/cases/EngineeringDemo/w06r_plan.md",
        protected_inputs=[input_rel, rel],
    )
    assert ok_write.get("ok") is True
    assert ip.read_bytes() == before
    assert (ws / ok_write["json"]).is_file()


def test_w06_02_disabled_kb_not_valid_via_history_blocks(make_workspace):
    ws = make_workspace(name="w06r_02", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    libs = tuple(operator_policy(ws, case_id="EngineeringDemo").allowed_libraries)
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    routed = execute_tool(
        name="route_knowledge",
        arguments={"question": "free space wavelength", "role": "theory"},
        ctx=ctx,
        evidence_blocks=[],
    )
    blocks = routed["context_blocks"]
    assert blocks
    # Mark as plan dependency then disable — history blocks must not keep precheck green.
    for b in blocks:
        b["used_as_plan_dependency"] = True
    disable_source(ws, "theory.free_space_wavelength")
    out = execute_tool(
        name="suggest_evidence_plan",
        arguments={"task": "center-fed dipole", "dipole_config_rel": rel},
        ctx=ctx,
        evidence_blocks=blocks,
    )
    # Tool no longer auto-marks session KB as plan deps; force a plan that depended on them.
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=[{**b, "used_as_plan_dependency": True} for b in blocks],
    )
    pre = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        live_knowledge_blocks=blocks,  # historical
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        resolve_live=True,
    )
    assert pre.get("dependencies_valid") is False
    assert pre.get("ok") is False


def test_w06_03_dependency_swap_breaks_identity(make_workspace):
    ws = make_workspace(name="w06r_03", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    plan = copy.deepcopy(report["candidate_plan"])
    old_hash = plan["plan_hash"]
    empty = {
        "schema_version": 1,
        "dependencies": [],
        "software": {},
        "authorization": {},
        "synthetic_config": {},
    }
    empty["dependency_hash"] = dependency_digest(empty)
    # Keep claimed plan_hash, swap stub.
    plan["dependency_snapshot"] = {
        "dependency_hash": empty["dependency_hash"],
        "count": 0,
    }
    # Identity must fail: either plan_hash no longer matches content once dependency_hash
    # field changes, or snapshot mismatch if dependency_hash field left stale.
    plan_stale = copy.deepcopy(report["candidate_plan"])
    plan_stale["dependency_snapshot"] = {
        "dependency_hash": empty["dependency_hash"],
        "count": 0,
    }
    # dependency_hash field on plan still old; stub disagrees with full empty when checked.
    ident = verify_plan_identity(plan_stale, dependency_snapshot=empty)
    assert ident["ok"] is False

    swapped = copy.deepcopy(report["candidate_plan"])
    swapped["dependency_hash"] = empty["dependency_hash"]
    swapped["dependency_snapshot"] = {
        "dependency_hash": empty["dependency_hash"],
        "count": 0,
    }
    # Old plan_hash retained → content digest mismatch.
    assert swapped["plan_hash"] == old_hash
    ident2 = verify_plan_identity(swapped, dependency_snapshot=empty)
    assert ident2["ok"] is False

    checked = offline_precheck_plan(
        swapped,
        workspace=ws,
        dependency_snapshot=empty,
        resolve_live=True,
    )
    assert checked.get("ok") is False

    # Hash/count stub without full snapshot or snapshot_rel must not succeed.
    stub_plan = copy.deepcopy(report["candidate_plan"])
    stub_plan["dependency_snapshot"] = {
        "dependency_hash": report["dependency_snapshot"]["dependency_hash"],
        "count": 0,
        # deliberately omit snapshot_rel
    }
    skipped = offline_precheck_plan(
        stub_plan,
        workspace=ws,
        dependency_snapshot={
            "dependency_hash": report["dependency_snapshot"]["dependency_hash"],
            "count": 0,
        },
        resolve_live=True,
    )
    assert skipped.get("ok") is False
    assert skipped.get("dependencies_valid") is False


def test_w06_04_cross_case_demo_config_blocked(make_workspace):
    ws = make_workspace(name="w06r_04", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    ctx = ToolContext(workspace=ws, case_id="OtherCase")
    out = execute_tool(
        name="suggest_evidence_plan",
        arguments={
            "task": "复现1x8 ME-dipole阵列",
            "dipole_config_rel": rel,
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    rep = out["report"]
    plan = rep.get("candidate_plan")
    assert rep["case_id"] == "OtherCase"
    assert rep["structure_summary"]["family"]["supported"] is False
    assert plan is None
    assert (out.get("offline_precheck") or {}).get("ok") in (None, False)


def test_w06r_engineering_demo_still_works(make_workspace):
    ws = make_workspace(name="w06r_ok", seed_examples=True)
    rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="合成中心馈电直偶极子离线预检",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    assert report["candidate_plan"]
    assert report["candidate_plan"]["case_id"] == "EngineeringDemo"
    assert report["candidate_plan"].get("dependency_hash")
    pre = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        resolve_live=True,
    )
    assert pre["schema_valid"] is True
    assert pre["dependencies_valid"] is True
    assert pre["geometry_created"] is False
