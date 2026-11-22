"""Live-build rectangle orientation + AEDT-like reopen comparison."""

from __future__ import annotations

from pathlib import Path

from antenna_agent.hfss.live_build import (
    LiveBuildBackend,
    bbox_to_origin_size,
    rectangle_orientation_and_sizes,
)
from antenna_agent.modeling.builder import compare_reopen_to_plan
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan
from antenna_agent.modeling.unit_approx import build_me_dipole_unit_approx_plan


def test_rectangle_orientation_xy_xz_yz():
    assert rectangle_orientation_and_sizes({"x": 1.0, "y": 2.0}) == ("XY", [1.0, 2.0])
    assert rectangle_orientation_and_sizes({"x": 1.0, "z": 3.0}) == ("XZ", [1.0, 3.0])
    assert rectangle_orientation_and_sizes({"y": 2.0, "z": 3.0}) == ("YZ", [2.0, 3.0])


def test_rectangle_orientation_rejects_one_axis():
    try:
        rectangle_orientation_and_sizes({"x": 1.0})
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_bbox_to_origin_size():
    origin, size = bbox_to_origin_size([-1, -2, 0, 1, 2, 4])
    assert origin == {"x": -1.0, "y": -2.0, "z": 0.0}
    assert size == {"x": 2.0, "y": 4.0, "z": 4.0}


def test_live_create_rectangle_xy_stacked_patch_gap_port():
    # Stacked-patch uses proven XY gap port (same as me_dipole / dipole).
    from antenna_agent.modeling.unit_approx import build_stacked_patch_unit_approx_plan

    plan = build_stacked_patch_unit_approx_plan(
        {
            "case_id": "StackUnitTest",
            "design_name": "StackedPatch_UnitApprox",
            "geometry": {
                "lower_patch_side_mm": 1.0,
                "upper_patch_side_mm": 0.9,
                "substrate_side_mm": 2.0,
                "substrate_height_mm": 0.2,
                "spacer_height_mm": 0.1,
                "probe_size_mm": 0.1,
                "air_padding_mm": 1.0,
            },
            "acknowledge_partial_patch": True,
        }
    )
    port = next(e for e in plan["entities"] if e["id"] == "port_sheet")
    assert set(port["size"]) == {"x", "y"}
    assert plan["ports"][0]["integration_line"] == "x"
    ids = {e["id"] for e in plan["entities"]}
    assert "lower_patch_pos" in ids and "lower_patch_neg" in ids
    assert "lower_patch" not in ids

    class _Modeler:
        def __init__(self):
            self.calls = []

        def create_rectangle(self, **kwargs):
            self.calls.append(kwargs)
            return type("Obj", (), {"name": kwargs["name"]})()

    class _Hfss:
        def __init__(self):
            self.modeler = _Modeler()

    backend = LiveBuildBackend(
        aedt_version="2026.1",
        expected_executable="G:/ANSYS Inc/v261/AnsysEM/ansysedt.exe",
    )
    backend._hfss = _Hfss()  # type: ignore[attr-defined]
    result = backend.apply_operation({"op": "create_rectangle", "entity_id": "port_sheet"}, plan)
    assert result["status"] == "applied"
    assert backend._hfss.modeler.calls[0]["orientation"] == "XY"
    assert backend._hfss.modeler.calls[0]["sizes"] == [port["size"]["x"], port["size"]["y"]]


def test_live_create_rectangle_xz_does_not_keyerror_y():
    # Generic XZ sheet still must not KeyError on missing y.
    plan = {
        "entities": [
            {
                "id": "port_sheet",
                "type": "rectangle",
                "size": {"x": 0.1, "z": 0.2},
                "origin": {"x": 0.0, "y": 0.0, "z": 0.0},
            }
        ]
    }

    class _Modeler:
        def __init__(self):
            self.calls = []

        def create_rectangle(self, **kwargs):
            self.calls.append(kwargs)
            return type("Obj", (), {"name": kwargs["name"]})()

    class _Hfss:
        def __init__(self):
            self.modeler = _Modeler()

    backend = LiveBuildBackend(
        aedt_version="2026.1",
        expected_executable="G:/ANSYS Inc/v261/AnsysEM/ansysedt.exe",
    )
    backend._hfss = _Hfss()  # type: ignore[attr-defined]
    result = backend.apply_operation({"op": "create_rectangle", "entity_id": "port_sheet"}, plan)
    assert result["status"] == "applied"
    assert backend._hfss.modeler.calls[0]["orientation"] == "XZ"
    assert backend._hfss.modeler.calls[0]["sizes"] == [0.1, 0.2]


def test_me_unit_port_sheet_is_xy_feed_gap():
    plan = build_me_dipole_unit_approx_plan(
        {
            "case_id": "MEUnitTest",
            "design_name": "ME_UnitApprox",
            "geometry": {
                "arm_length_mm": 1.0,
                "arm_width_mm": 0.2,
                "arm_thickness_mm": 0.05,
                "wall_height_mm": 0.5,
                "wall_thickness_mm": 0.05,
                "feed_gap_mm": 0.1,
                "substrate_side_mm": 2.0,
                "substrate_height_mm": 0.2,
                "probe_size_mm": 0.1,
                "air_padding_mm": 1.0,
            },
            "acknowledge_partial_patch": True,
        }
    )
    ents = {e["id"]: e for e in plan["entities"]}
    port = ents["port_sheet"]
    assert "probe" not in ents
    assert set(port["size"]) == {"x", "y"}
    assert plan["ports"][0]["integration_line"] == "x"
    assert abs(port["origin"]["z"] - 0.2) < 1e-9  # substrate top
    # Walls sit on arm tops (no volume overlap with arms).
    assert abs(ents["wall_pos"]["origin"]["z"] - (0.2 + 0.05)) < 1e-9

def test_reopen_comparison_marks_aedt2026_opaque_port_and_rad_partial():
    plan = build_center_fed_dipole_plan()
    # Simulate AEDT reopen: bbox-derived size/origin, opaque port sheet assignment,
    # renamed radiation boundary.
    objects = []
    for ent in plan["entities"]:
        size = dict(ent["size"])
        # Sheets may only declare two axes; bbox always has three.
        if "z" not in size:
            size["z"] = 0.0
        if "y" not in size:
            size["y"] = 0.0
        if "x" not in size:
            size["x"] = 0.0
        objects.append(
            {
                "plan_id": ent["id"],
                "object_name": ent["id"],
                "size": size,
                "origin": ent["origin"],
                "material": ent.get("material") or "vacuum",
            }
        )
    reopen = {
        "objects": objects,
        "ports": [
            {
                "name": "LumpPort1",
                "entity_ref": "unknown",
                "impedance_ohm": "unknown",
                "integration_line": "unknown",
            }
        ],
        "boundaries": [{"name": "Rad1", "type": "Radiation", "entity_ref": "unknown"}],
    }
    comparison = compare_reopen_to_plan(plan, reopen)
    # Strict P0 contract: unreadable fields are not contradictions (errors==[]),
    # but they must be flagged as partial/unknown rather than full ok=True.
    assert comparison["errors"] == [], comparison
    assert comparison["partial"] is True, comparison
    assert comparison["ok"] is False, comparison
    assert "port:LumpPort1.entity_ref" in (comparison.get("unknowns") or [])
    assert "boundary:rad_1.entity_ref" in (comparison.get("unknowns") or [])


def test_reopen_comparison_marks_opaque_material_partial_and_accepts_air_vacuum_alias():
    plan = build_center_fed_dipole_plan()
    objects = []
    for ent in plan["entities"]:
        size = dict(ent["size"])
        for axis in ("x", "y", "z"):
            size.setdefault(axis, 0.0)
        mat = ent.get("material")
        if mat == "vacuum":
            mat = "air"  # AEDT may normalize vacuum→air
        objects.append(
            {
                "plan_id": ent["id"],
                "object_name": ent["id"],
                "size": size,
                "origin": ent["origin"],
                "material": mat,
            }
        )
    # First verify vacuum->air alias alone passes full strict comparison.
    reopen_full = {
        "objects": objects,
        "ports": [
            {
                "name": "LumpPort1",
                "entity_ref": "port_sheet",
                "impedance_ohm": 50.0,
                "integration_line": "x",
            }
        ],
        "boundaries": [{"name": "Rad1", "type": "Radiation", "entity_ref": "air_box"}],
    }
    full_cmp = compare_reopen_to_plan(plan, reopen_full)
    assert full_cmp["ok"] is True, full_cmp
    assert full_cmp["partial"] is False, full_cmp
    assert full_cmp["errors"] == []

    # Now force opaque material & port fields → must downgrade to partial=True, ok=False.
    objects[0]["material"] = "unknown"
    reopen_opaque = {
        "objects": objects,
        "ports": [
            {
                "name": "LumpPort1",
                "entity_ref": "unknown",
                "impedance_ohm": "unknown",
                "integration_line": "unknown",
            }
        ],
        "boundaries": [{"name": "Rad1", "type": "Radiation", "entity_ref": "unknown"}],
    }
    comparison = compare_reopen_to_plan(plan, reopen_opaque)
    assert comparison["errors"] == [], comparison
    assert comparison["partial"] is True, comparison
    assert comparison["ok"] is False, comparison
    assert any("material" in u for u in (comparison.get("unknowns") or []))


def test_reopen_comparison_marks_unmapped_numeric_port_entity_ref_partial():
    """Unresolved numeric face id '90' must be surfaced in unknowns (partial=True)."""
    plan = build_center_fed_dipole_plan()
    objects = []
    for ent in plan["entities"]:
        size = dict(ent["size"])
        for axis in ("x", "y", "z"):
            size.setdefault(axis, 0.0)
        objects.append(
            {
                "plan_id": ent["id"],
                "object_name": ent["id"],
                "size": size,
                "origin": ent["origin"],
                "material": ent.get("material") or "vacuum",
            }
        )
    reopen = {
        "objects": objects,
        "ports": [
            {
                "name": "LumpPort1",
                "entity_ref": "90",
                "impedance_ohm": "unknown",
                "integration_line": "unknown",
            }
        ],
        "boundaries": [{"name": "Rad__NWL4FQ", "type": "Radiation", "entity_ref": "unknown"}],
    }
    comparison = compare_reopen_to_plan(plan, reopen)
    assert comparison["errors"] == [], comparison
    assert comparison["partial"] is True, comparison
    assert comparison["ok"] is False, comparison
    assert any("opaque id" in u for u in (comparison.get("unknowns") or []))