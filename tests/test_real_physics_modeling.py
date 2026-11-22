"""Offline unit tests for Part 2 real-physics CAD primitives and multi-port S-parameter export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from antenna_agent.hfss.live_backend import _export_s11_via_solution_data
from antenna_agent.modeling.builder import (
    ScriptedBuildBackend,
    compare_reopen_to_plan,
    execute_modeling_plan,
)
from antenna_agent.modeling.families import (
    ADVANCED_BUILDER_OPERATIONS,
    ALL_BUILDER_OPERATIONS,
    BUILDER_OPERATIONS,
    FAMILY_DUAL_POL_ME_DIPOLE_SI,
    family_supported,
)
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan


def test_advanced_operations_do_not_mutate_mvp_six():
    assert len(BUILDER_OPERATIONS) == 6
    assert {"define_material", "create_cylinder", "create_circle", "subtract", "unite", "assign_perfect_e", "assign_wave_port"} <= ADVANCED_BUILDER_OPERATIONS
    assert BUILDER_OPERATIONS < ALL_BUILDER_OPERATIONS
    assert family_supported(FAMILY_DUAL_POL_ME_DIPOLE_SI)


def test_scripted_build_and_strict_reopen_with_booleans_and_vias(tmp_path: Path):
    plan = build_modeling_plan(
        case_id="P01_TEST",
        design_name="RealPhysicsUnit",
        length_unit="mm",
        entities=[
            {"id": "sub1", "type": "box", "origin": {"x": -2.0, "y": -2.0, "z": 0.0}, "size": {"x": 4.0, "y": 4.0, "z": 0.338}, "material": "Rogers_RO4350B_Paper"},
            {"id": "groove_cut", "type": "box", "origin": {"x": -0.2, "y": -0.5, "z": 0.0}, "size": {"x": 0.4, "y": 1.0, "z": 0.338}, "material": "vacuum"},
            {"id": "via_1", "type": "cylinder", "origin": {"x": 0.5, "y": 0.5, "z": 0.0}, "axis": "Z", "radius": 0.1, "height": 0.338, "material": "pec"},
            {"id": "lprobe_v", "type": "cylinder", "origin": {"x": -0.5, "y": 0.0, "z": 0.0}, "axis": "Z", "radius": 0.08, "height": 0.5, "material": "pec"},
            {"id": "lprobe_h", "type": "box", "origin": {"x": -0.58, "y": -0.08, "z": 0.5}, "size": {"x": 0.8, "y": 0.16, "z": 0.08}, "material": "pec"},
            {"id": "patch_sheet", "type": "rectangle", "origin": {"x": -1.0, "y": -1.0, "z": 0.338}, "size": {"x": 2.0, "y": 2.0}},
            {"id": "port_v", "type": "rectangle", "origin": {"x": -0.58, "y": -0.08, "z": 0.0}, "size": {"x": 0.16, "z": 0.1}},
            {"id": "air_box", "type": "air_region", "origin": {"x": -5.0, "y": -5.0, "z": -3.0}, "size": {"x": 10.0, "y": 10.0, "z": 8.0}, "material": "vacuum"},
        ],
        materials=[
            {"name": "Rogers_RO4350B_Paper", "permittivity": 3.66, "dielectric_loss_tangent": 0.0037},
        ],
        ports=[
            {"name": "PortV", "entity_ref": "port_v", "impedance_ohm": 50.0, "integration_line": "z"},
        ],
        boundaries=[
            {"id": "pe_patches", "type": "Perfect E", "entity_ref": "patch_sheet"},
            {"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"},
        ],
        operations=[
            {"op": "define_material", "name": "Rogers_RO4350B_Paper", "permittivity": 3.66, "dielectric_loss_tangent": 0.0037},
            {"op": "create_box", "entity_id": "sub1"},
            {"op": "create_box", "entity_id": "groove_cut"},
            {"op": "subtract", "blank": "sub1", "tools": ["groove_cut"], "keep_originals": False},
            {"op": "create_cylinder", "entity_id": "via_1"},
            {"op": "create_cylinder", "entity_id": "lprobe_v"},
            {"op": "create_box", "entity_id": "lprobe_h"},
            {"op": "unite", "entities": ["lprobe_v", "lprobe_h"], "keep_originals": False},
            {"op": "create_rectangle", "entity_id": "patch_sheet"},
            {"op": "assign_perfect_e", "boundary_id": "pe_patches", "entity_ref": "patch_sheet"},
            {"op": "create_rectangle", "entity_id": "port_v"},
            {"op": "assign_lumped_port", "port_name": "PortV", "entity_ref": "port_v", "impedance_ohm": 50.0, "integration_line": "z"},
            {"op": "create_air_region", "entity_id": "air_box"},
            {"op": "assign_radiation_boundary", "boundary_id": "rad_1", "entity_ref": "air_box"},
        ],
    )
    plan["family_id"] = FAMILY_DUAL_POL_ME_DIPOLE_SI
    plan = attach_plan_digest(plan)

    backend = ScriptedBuildBackend()
    report = execute_modeling_plan(
        plan,
        backend=backend,
        workspace=tmp_path,
        output_rel="hfss_work/p01_real.aedt",
        persist_reopen=False,
    )
    assert report["ok"] is True, report
    assert report["reopen_comparison"]["ok"] is True
    assert report["reopen_comparison"]["errors"] == []
    assert report["reopen_comparison"]["unknowns"] == []

    # Verify consumed entities were removed and united bbox is strictly enforced
    reopen = report["reopen"]
    reopen_names = {o["plan_id"] for o in reopen["objects"]}
    assert "groove_cut" not in reopen_names
    assert "lprobe_h" not in reopen_names
    assert "lprobe_v" in reopen_names

    # Corrupting united bbox must fail strict reopen check
    tampered = {**reopen, "objects": [dict(o) for o in reopen["objects"]]}
    for o in tampered["objects"]:
        if o["plan_id"] == "lprobe_v":
            o["size"] = {"x": 0.16, "y": 0.16, "z": 0.5}  # missing horizontal arm
    bad = compare_reopen_to_plan(plan, tampered)
    assert bad["ok"] is False
    assert any("lprobe_v.size mismatch" in e for e in bad["errors"])


def test_multiport_complex_solution_data_export():
    freqs = np.array([24.0, 28.0, 34.0])
    # Synthetic 2-port dual-pol data: well-matched S11/S22 (<-15 dB) and >25 dB isolation
    table: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "S(PortV,PortV)": (np.array([0.1, 0.05, 0.12]), np.array([0.05, -0.02, 0.04])),
        "S(PortH,PortH)": (np.array([0.11, 0.04, 0.10]), np.array([-0.03, 0.03, -0.05])),
        "S(PortH,PortV)": (np.array([0.02, 0.01, 0.02]), np.array([0.01, -0.01, 0.01])),
        "S(PortV,PortH)": (np.array([0.02, 0.01, 0.02]), np.array([0.01, -0.01, 0.01])),
    }

    class _Sol:
        units_sweeps = {"Freq": "GHz"}

        def __init__(self, expr: str) -> None:
            self._expr = expr

        def get_expression_data(self, expression: str, formula: str = "real"):
            re_v, im_v = table[expression]
            return freqs, (re_v if formula == "real" else im_v)

    class _Post:
        def get_solution_data(self, expressions: list[str], **_kwargs: Any):
            expr = expressions[0]
            return _Sol(expr) if expr in table else None

    class _Hfss:
        post = _Post()
        excitation_names = ["PortV", "PortH"]

    out = _export_s11_via_solution_data(
        _Hfss(),
        setup_name="Setup1",
        sweep_candidates=["Sweep1"],
        port_order=None,
        reference_impedance_ohm=50.0,
    )
    assert out["ok"] is True
    assert out["format"] == "antenna_agent.sparam_v1"
    assert out["phase_available"] is True
    assert out["n_ports"] == 2
    assert out["port_order"] == ["PortV", "PortH"]
    assert len(out["s_ri"]) == 3
    assert len(out["s_ri"][0]) == 2 and len(out["s_ri"][0][0]) == 2
    assert out["isolation_min_db"] > 30.0
    assert max(out["s11_db"]) < -15.0
    assert max(out["s22_db"]) < -15.0


def test_dual_pol_me_dipole_si_plan_from_paper_spec(tmp_path: Path):
    from antenna_agent.modeling.me_dipole_si import build_dual_pol_me_dipole_si_plan

    spec = {
        "schema_version": "paper_modeling_spec_v1",
        "case_id": "P01_M02_Zhao_DualPol_ME",
        "stackup": [
            {"layer_id": "Substrate 3", "order_bottom_to_top": 1, "material": "Rogers RO4350B", "permittivity": 3.66, "loss_tangent": None, "thickness_mm": 0.338},
            {"layer_id": "Bonding Film 2", "order_bottom_to_top": 2, "material": "Rogers RO4450F", "permittivity": None, "loss_tangent": None, "thickness_mm": 0.202},
            {"layer_id": "Substrate 2", "order_bottom_to_top": 3, "material": "Rogers RO4350B", "permittivity": 3.66, "loss_tangent": None, "thickness_mm": 0.422},
            {"layer_id": "Bonding Film 1", "order_bottom_to_top": 4, "material": "Rogers RO4450F", "permittivity": None, "loss_tangent": None, "thickness_mm": 0.202},
            {"layer_id": "Substrate 1", "order_bottom_to_top": 5, "material": "Rogers RO4350B", "permittivity": 3.66, "loss_tangent": None, "thickness_mm": 0.254},
        ],
        "parameters": {
            k: {"value": v, "unit": "mm", "provenance": "paper_explicit", "source_ref": "Table I"}
            for k, v in {
                "l1": 1.0, "ld": 1.3, "w1": 0.65, "ls": 1.9, "ws": 0.25, "d": 4.4,
                "lp1": 2.0, "wp1": 0.25, "lp2": 1.65, "wp2": 0.35, "dp": 0.2,
                "dp1": 0.15, "dp2": 0.15, "dps": 0.5, "dps1": 0.35, "sd": 0.45,
            }.items()
        },
    }
    plan = build_dual_pol_me_dipole_si_plan(spec)
    assert plan["family_id"] == FAMILY_DUAL_POL_ME_DIPOLE_SI
    assert plan["validation"]["structure_valid"] is True
    assert plan["validation"]["information_complete"] is True
    assert len(plan["ports"]) == 2

    backend = ScriptedBuildBackend()
    report = execute_modeling_plan(
        plan,
        backend=backend,
        workspace=tmp_path,
        output_rel="hfss_work/p01_si.aedt",
        persist_reopen=False,
    )
    assert report["ok"] is True, report
    assert report["reopen_comparison"]["ok"] is True, report["reopen_comparison"]
    assert report["reopen_comparison"]["errors"] == []
    assert report["reopen_comparison"]["unknowns"] == []
