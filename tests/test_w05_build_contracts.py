"""W05-A: W04 build contract probes must fail closed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.hfss.live_build import LiveBuildBackend, integration_line_endpoints
from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan
from antenna_agent.modeling.identity import plan_content_digest


class _ReleaseFailBackend(ScriptedBuildBackend):
    def close_owned(self) -> dict[str, Any]:
        self._owned = False
        return {"status": "failed", "errors": ["simulated release failure"]}


class _FakeHfss:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def lumped_port(self, **kwargs):
        self.calls.append(kwargs)
        return False

    def assign_material(self, *args, **kwargs):
        return True

    def assign_radiation_boundary_to_objects(self, *args, **kwargs):
        return True


def test_w04_01_mutated_plan_size_refused(make_workspace):
    ws = make_workspace(name="w05_a01", seed_examples=False)
    plan = build_center_fed_dipole_plan()
    frozen = plan["plan_hash"]
    cfg_hash = plan["config_hash"]
    # Mutate executable content but leave caller-facing hashes alone.
    plan["entities"][0]["size"]["x"] = 999
    plan["plan_hash"] = frozen
    plan["config_hash"] = cfg_hash
    assert plan_content_digest(plan) != frozen
    result = execute_modeling_plan(
        plan,
        backend=ScriptedBuildBackend(),
        workspace=ws,
        output_rel="hfss_work/demo.aedt",
        dry_run=True,
        expected_config_hash=cfg_hash,
    )
    assert result["ok"] is False
    assert result["error"]["type"] == "plan_identity_mismatch"


def test_w04_02_reopen_mismatch_refused(make_workspace):
    ws = make_workspace(name="w05_a02", seed_examples=False)
    plan = build_center_fed_dipole_plan()

    class BadReopen(ScriptedBuildBackend):
        def reopen_and_enumerate(self, *, project_path: Path, design_name: str):
            objects = []
            for ent in plan["entities"]:
                objects.append(
                    {
                        "plan_id": ent["id"],
                        "object_name": ent["id"],
                        "size": {"x": 999, "y": 999, "z": 999},
                        "origin": ent.get("origin"),
                        "material": "wrong",
                    }
                )
            return {
                "status": "reopened",
                "reopened": True,
                "objects": objects,
                "ports": [{"name": "UNEXPECTED_PORT", "entity_ref": "WRONG_ENTITY"}],
                "boundaries": [],
                "hfss_solved": False,
            }

    result = execute_modeling_plan(
        plan,
        backend=BadReopen(),
        workspace=ws,
        output_rel="hfss_work/demo.aedt",
        dry_run=False,
        expected_config_hash=plan["config_hash"],
    )
    assert result["ok"] is False
    assert result.get("reopen_comparison", {}).get("ok") is False


def test_w04_03_release_after_save_blocks_reopen(make_workspace):
    ws = make_workspace(name="w05_a03", seed_examples=False)
    plan = build_center_fed_dipole_plan()
    result = execute_modeling_plan(
        plan,
        backend=_ReleaseFailBackend(),
        workspace=ws,
        output_rel="hfss_work/demo.aedt",
        dry_run=False,
        expected_config_hash=plan["config_hash"],
    )
    assert result["ok"] is False
    assert result["error"]["type"] == "release_after_save_failed"
    assert "reopen" not in result or result.get("reopened") is False


def test_w04_04_live_port_uses_plan_and_false_not_applied():
    plan = build_center_fed_dipole_plan()
    # Force declared 75Ω / z into the plan digest path.
    plan["ports"][0]["impedance_ohm"] = 75.0
    plan["ports"][0]["integration_line"] = "x"
    for op in plan["operations"]:
        if op.get("op") == "assign_lumped_port":
            op["impedance_ohm"] = 75.0
            op["integration_line"] = "x"
    from antenna_agent.modeling.identity import attach_plan_digest

    plan = attach_plan_digest(plan)
    backend = LiveBuildBackend(
        aedt_version="2026.1",
        expected_executable="G:/ANSYS Inc/v261/AnsysEM/ansysedt.exe",
    )
    fake = _FakeHfss()
    backend._hfss = fake  # type: ignore[attr-defined]
    result = backend.apply_operation(
        {
            "op": "assign_lumped_port",
            "port_name": "LumpPort1",
            "entity_ref": "port_sheet",
            "impedance_ohm": 75.0,
            "integration_line": "x",
        },
        plan,
    )
    assert result["status"] == "failed"
    assert fake.calls and fake.calls[0]["impedance"] == 75.0
    start, end = fake.calls[0]["integration_line"]
    assert start[0] != end[0]  # spans x
    assert result["status"] != "applied"


def test_integration_line_z_requires_thickness():
    try:
        integration_line_endpoints(
            origin={"x": 0, "y": 0, "z": 0},
            size={"x": 1, "y": 2},
            direction="z",
        )
        raised = False
    except ValueError:
        raised = True
    assert raised is True
