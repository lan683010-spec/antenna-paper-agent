"""W04: dipole plan validation, scripted build, geometry mapping offline."""

from __future__ import annotations

import json
from pathlib import Path

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.hfss.geometry_map import build_geometry_mapping_report
from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
from antenna_agent.modeling.families import describe_families


def test_dipole_plan_executable():
    plan = build_center_fed_dipole_plan()
    assert plan["family_id"] == "center_fed_straight_dipole"
    assert plan["paper_explicit"] is False
    assert plan["validation"]["structure_valid"] is True
    assert plan["validation"]["supported_by_builder"] is True
    assert plan["validation"]["executable"] is True
    assert plan["hfss_solved"] is False


def test_scripted_build_create_save_reopen(make_workspace):
    ws = make_workspace(name="w04_build", seed_examples=False)
    plan = build_center_fed_dipole_plan()
    result = execute_modeling_plan(
        plan,
        backend=ScriptedBuildBackend(),
        workspace=ws,
        output_rel="hfss_work/EngineeringDemo/dipole.aedt",
        dry_run=False,
        expected_config_hash=plan["config_hash"],
    )
    assert result["geometry_created"] is True
    assert result["saved"] is True
    assert result["reopened"] is True
    assert result["ok"] is True
    assert result["hfss_solved"] is False
    assert len(result["port_map"]) >= 1
    assert (ws / "hfss_work/EngineeringDemo/dipole.aedt").is_file()


def test_refuse_overwrite_existing_project(make_workspace):
    ws = make_workspace(name="w04_overwrite", seed_examples=False)
    out = ws / "hfss_work" / "exists.aedt"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"EXISTING")
    plan = build_center_fed_dipole_plan()
    result = execute_modeling_plan(
        plan,
        backend=ScriptedBuildBackend(),
        workspace=ws,
        output_rel="hfss_work/exists.aedt",
        dry_run=False,
    )
    assert result["ok"] is False
    assert result.get("error", {}).get("type") in {"PathSafetyError", "operation_failed"} or (
        "overwrite" in str(result.get("error")).lower()
        or result.get("error", {}).get("type") == "PathSafetyError"
        or "refusing" in str(result.get("error")).lower()
        or result.get("partial") is True
    )


def test_geometry_mapping_does_not_claim_equivalence():
    readonly = {
        "variables": {
            "status": "read",
            "items": {"d1": {"expression": "0.35mm", "entity_ref": "unknown"}},
        },
        "ports": {
            "status": "read",
            "items": [{"name": "1", "type": "Lumped Port", "position": "unknown"}],
        },
        "entities": {"status": "not_read"},
        "materials": {"status": "not_read"},
        "source_unchanged": True,
        "release": {"status": "succeeded"},
    }
    evidence = {
        "rows": [{"symbol": "d1", "status": "missing", "value": None, "unit": None}]
    }
    report = build_geometry_mapping_report(
        case_id="C01",
        readonly_report=readonly,
        parameter_evidence=evidence,
    )
    assert report["geometry_equivalence_verified"] is False
    assert report["port_count"] == 1
    assert report["symbol_maps"][0]["same_name_not_evidence"] is True


def test_agent_dry_run_and_c01_refuse(make_workspace):
    ws = make_workspace(name="w04_tools", seed_examples=True)
    # Copy example config into workspace.
    src = Path(__file__).resolve().parents[1] / "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dest = ws / "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    demo = execute_tool(
        name="dry_run_modeling_build",
        arguments={
            "config_rel": "config/examples/cases/EngineeringDemo/dipole_plan.json",
            "output_rel": "hfss_work/demo.aedt",
        },
        ctx=ToolContext(workspace=ws, case_id="EngineeringDemo"),
        evidence_blocks=[],
    )
    assert demo["ok"] is True
    assert demo["geometry_created"] is False
    blocked = execute_tool(
        name="dry_run_modeling_build",
        arguments={},
        ctx=ToolContext(workspace=ws, case_id="C01"),
        evidence_blocks=[],
    )
    assert blocked["ok"] is False
    assert blocked["error_type"] == "unsupported"


def test_families_declared():
    info = describe_families()
    assert any(f["id"] == "center_fed_straight_dipole" for f in info["families"])


def test_hfss_project_path_ascii_rule(tmp_path):
    from pathlib import Path

    import pytest

    from antenna_agent.hfss.solver_paths import (
        aedt_api_path,
        design_name_allowed,
        path_has_non_ascii,
        require_ascii_solver_path,
        validate_path_alias,
    )
    from antenna_agent.paths import PathSafetyError

    # 1) String policy (no assumption that tmp_path absolute path is ASCII).
    assert design_name_allowed("偶极子演示") is True
    assert path_has_non_ascii(r"G:\agent应用\项目\a.aedt") is True
    with pytest.raises(PathSafetyError):
        require_ascii_solver_path(r"G:\agent应用\项目\a.aedt")

    # 2) Independent directories are not a valid alias (same-resolve required).
    left = tmp_path / "alias_left"
    right = tmp_path / "alias_right"
    left.mkdir()
    right.mkdir()
    with pytest.raises(PathSafetyError):
        validate_path_alias({"from": str(left), "to": str(right)})

    # 3) Optional machine junction: only when it truly maps to the workspace.
    alias = Path("G:/aa_proj")
    root = Path("G:/agent应用/项目")
    if alias.exists() and root.exists() and alias.resolve() == root.resolve():
        spelled = aedt_api_path(
            root / "hfss_work" / "demo.aedt",
            {"from": str(root), "to": str(alias)},
        )
        assert not path_has_non_ascii(spelled)
        assert spelled.lower().startswith(str(alias).lower())
