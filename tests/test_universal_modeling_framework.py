"""Offline acceptance for universal HFSS recipes, geometry and routing."""

from __future__ import annotations

import json
import math
import re
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from antenna_agent import modeling
from antenna_agent.agent.tools import ALLOWED_TOOL_NAMES, TOOL_SCHEMAS
from antenna_agent.cli import main
from antenna_agent.hfss.live_build import LiveBuildBackend
from antenna_agent.modeling import (
    ANTENNA_RECIPE_SCHEMA, ScriptedBuildBackend, axial_helix_recipe, build_plan_from_spec,
    compile_antenna_recipe, cylindrical_dra_recipe, dual_pol_me_dipole_stackup_recipe,
    evaluate_exponential_taper, execute_modeling_plan, exponential_taper_coefficients, families,
    hfss_exponential_taper_expression, oewg_metallic_array_recipe, parabolic_reflector_recipe,
    periodic_unitcell_floquet_recipe, planar_multilayer_array_recipe, preflight_check_modeling_plan,
    pyramidal_horn_recipe, validate_modeling_plan, vivaldi_tapered_slot_recipe,
)
from antenna_agent.modeling.aedt_expression import evaluate, expression_tree
from antenna_agent.modeling.builder import compare_reopen_to_plan
from antenna_agent.modeling.families import (
    ADVANCED_BUILDER_OPERATIONS, ALL_BUILDER_OPERATIONS, ALL_SCHEMA_OPERATIONS, BUILDER_OPERATIONS,
    FAMILY_UNIVERSAL_RECIPE, UNIVERSAL_CAD_OPERATIONS,
)
from antenna_agent.modeling.identity import verify_plan_identity

P01_SPEC = Path(__file__).parent / "fixtures" / "p01_modeling_spec.json"
PRESETS = (
    pyramidal_horn_recipe, axial_helix_recipe, parabolic_reflector_recipe, cylindrical_dra_recipe,
    periodic_unitcell_floquet_recipe, planar_multilayer_array_recipe, vivaldi_tapered_slot_recipe,
    dual_pol_me_dipole_stackup_recipe, oewg_metallic_array_recipe,
)


def _strict(plan, tmp_path):
    report = execute_modeling_plan(plan, backend=ScriptedBuildBackend(), workspace=tmp_path,
                                   output_rel="hfss_work/universal.aedt", persist_reopen=False)
    assert report["ok"], report
    comparison = compare_reopen_to_plan(plan, report["reopen"])
    assert comparison["ok"] and comparison["errors"] == comparison["unknowns"] == [], comparison
    return report["reopen"]


@pytest.mark.parametrize("preset", PRESETS)
def test_reference_recipe_compiles_and_strictly_reopens(preset, tmp_path):
    recipe = preset()
    plan = compile_antenna_recipe(recipe)
    assert plan["status"] == "executable", plan
    assert plan["family_id"] == FAMILY_UNIVERSAL_RECIPE and not plan["paper_exact"]
    assert validate_modeling_plan(plan)["executable"]
    assert verify_plan_identity(plan)["ok"]
    assert plan == compile_antenna_recipe(deepcopy(recipe))
    assert preflight_check_modeling_plan(plan)["ok"]
    reopened = _strict(plan, tmp_path)
    if preset is periodic_unitcell_floquet_recipe:
        assert reopened["ports"][0]["modes"] == 2
        assert [b["id"] for b in reopened["boundaries"] if b["type"] == "Lattice Pair"] == ["PeriodicX", "PeriodicY"]
        reopened["boundaries"] = [b for b in reopened["boundaries"] if b["id"] != "PeriodicX"]
        assert compare_reopen_to_plan(plan, reopened)["errors"]


@pytest.mark.parametrize("rate", [.16, -.16, 1e-10])
def test_exponential_taper_coefficients_expression_and_samples(rate):
    y1, z1, y2, z2 = -1.2, -1.5, 6.3, 9.5
    inputs = y1, z1, y2, z2, rate
    c1, c2 = exponential_taper_coefficients(*inputs)
    expression = hfss_exponential_taper_expression(*inputs)
    assert f"exp({rate}*((_t)/1mm))" in expression
    assert not re.search(r"/\s*mm\b", expression)
    tree = expression_tree(expression)
    for z, y in ((z1, y1), (z2, y2)):
        assert evaluate_exponential_taper(z, *inputs) == y
        assert c1 * math.exp(rate * z) + c2 == pytest.approx(y, abs=2e-5)
        assert evaluate(tree, {"_t": z}.__getitem__) == pytest.approx(y, abs=2e-5)
    mid = (z1 + z2) / 2
    expected = y1 + (y2 - y1) / (1 + math.exp(rate * (z2-z1)/2))
    assert evaluate_exponential_taper(mid, *inputs) == pytest.approx(expected)
    assert evaluate_exponential_taper(mid, y2, z2, y1, z1, rate) == pytest.approx(expected)


@pytest.mark.parametrize("inputs", [(0, 0, 1, 1, 0), (0, 1, 1, 1, .2), (0, 0, 1, 1, float("nan"))])
def test_exponential_taper_rejects_invalid_endpoints_or_rate(inputs):
    with pytest.raises(ValueError):
        exponential_taper_coefficients(*inputs)
    with pytest.raises(ValueError):
        evaluate_exponential_taper(.5, *inputs)
    with pytest.raises(ValueError):
        hfss_exponential_taper_expression(*inputs)


@pytest.mark.parametrize(("plane", "start", "end", "axis"), [
    ("YZ", [3, 1, -2], [3, 4, 6], "y"),
    ("XY", [-2, 1, 3], [6, 4, 3], "y"),
    ("XZ", [1, 3, -2], [4, 3, 6], "x"),
])
def test_declarative_taper_compiles_in_all_planes(plane, start, end, axis, tmp_path):
    recipe = {"schema_version": ANTENNA_RECIPE_SCHEMA, "parts": [
        {"id": "Taper", "type": "exponential_taper_curve", "plane": plane, "x_const": 3,
         "y_start": 4, "z_start": 6, "y_end": 1, "z_end": -2, "rate": -.2, "material": "copper"},
    ]}
    plan = compile_antenna_recipe(recipe)
    assert validate_modeling_plan(plan)["executable"], plan
    curve = plan["entities"][0]
    assert curve["type"] == "equation_curve" and curve["num_points"] == len(curve["sampled_points"]) == 25
    assert curve["sampled_points"][0] == start and curve["sampled_points"][-1] == end
    assert curve["t_start"] == -2 and curve["t_end"] == 6 and "/1mm" in curve[f"{axis}_t"]
    expressions = [expression_tree(curve[f"{a}_t"]) for a in "xyz"]
    for i, point in enumerate(curve["sampled_points"]):
        assert [evaluate(tree, {"_t": -2 + 8*i/24}.__getitem__) for tree in expressions] == pytest.approx(point)
    _strict(plan, tmp_path)


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_oewg_centered_array_cavities_and_independent_wave_ports(count, tmp_path):
    recipe = oewg_metallic_array_recipe(nx=count, ny=count, opening=(12., 6.), pitch=(16., 10.))
    plan = compile_antenna_recipe(recipe)
    assert recipe["dielectric_free"] and plan["validation"]["executable"], plan
    expected = {(f"Feed_{i+1}_{j+1}", f"WaveSheet_{i+1}_{j+1}")
                for i in range(count) for j in range(count)}
    assert {(row["name"], row["entity_ref"]) for row in plan["ports"]} == expected
    tool_ops = [op for op in plan["operations"] if op["op"] == "subtract"]
    assert len(tool_ops) == count * count and all(op["blank"] == "GuideBlock" for op in tool_ops)
    objects = {row["id"]: row for row in plan["entities"]}
    for axis, width, step in (("x", 12., 16.), ("y", 6., 10.)):
        ports = {objects[ref]["origin"][axis] + width/2 for _, ref in expected}
        cavities = {objects[op["tools"][0]]["origin"][axis] + width/2 for op in tool_ops}
        assert ports == cavities == {(i - (count-1)/2)*step for i in range(count)}
    checks = preflight_check_modeling_plan(plan)["checks"]
    assert checks["overlapping_port_sheets"] == checks["pec_buried_ports"] == []
    assert len(_strict(plan, tmp_path)["ports"]) == count * count


@pytest.mark.parametrize("kind", ["lumped_port", "wave_port", "lumped_rlc", "perfect_e", "finite_conductivity"])
def test_array_from_replicates_all_supported_excitation_types(kind, tmp_path):
    row = {"type": kind, "id": "Batch", "array_from": "Sheet"}
    if kind in {"lumped_port", "wave_port", "lumped_rlc"}:
        row["integration_line"] = [[0, .5, 0], [1, .5, 0]]
    if kind == "lumped_rlc":
        row["resistance_ohm"] = 75
    if kind == "finite_conductivity":
        row["conductivity"] = 5.8e7
    recipe = {"schema_version": ANTENNA_RECIPE_SCHEMA, "parts": [
        {"id": "Sheet", "type": "rectangle", "size": {"x": 1, "y": 1},
         "array_grid": {"nx": 2, "ny": 2, "dx": 3, "dy": 4}},
    ], "excitations_and_boundaries": [row]}
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    entities = {entity["id"]: entity for entity in plan["entities"]}
    assert entities["Sheet_1_1"]["origin"] == {"x": 0, "y": 0, "z": 0}
    assert entities["Sheet_2_2"]["origin"] == {"x": 3, "y": 4, "z": 0}
    records = plan["ports"] or plan["boundaries"]
    assert {(entry.get("name", entry.get("id")), entry["entity_ref"]) for entry in records} == {
        (f"Batch_{i}_{j}", f"Sheet_{i}_{j}") for i in (1, 2) for j in (1, 2)}
    if "integration_line" in row:
        operation = next(op for op in plan["operations"] if op.get("entity_ref") == "Sheet_2_2")
        assert operation["integration_line"] == [[3, 4.5, 0], [4, 4.5, 0]]
    _strict(plan, tmp_path)


def _generic_stack():
    return {"schema_version": ANTENNA_RECIPE_SCHEMA,
            "materials": [{"name": "Laminate", "permittivity": 3.1, "loss_tangent": .002}],
            "stackup": {"origin": [-10, -10, 0], "size_xy": [20, 20], "layers": [
                {"id": name, "material": "Laminate", "thickness": 1} for name in ("Lower", "Middle", "Upper")
            ]}}


def test_perimeter_matrix_vias_capture_pads_and_replication(tmp_path):
    recipe = _generic_stack()
    common = {"from_layer": "M0", "to_layer": "M2", "diameter": .2}
    recipe["vias_and_drills"] = [
        {"id": "Fence", **common, "rect_fence": {"center": [0, 0], "size_xy": [4, 2], "nx": 4, "ny": 3},
         "capture_pad_diameter": .5, "capture_pad_layers": ["M1", "M2"],
         "array_grid": {"nx": 2, "dx": 8, "centered": True}},
        {"id": "Matrix", **common, "via_grid": {"x_centers": [-1, 1], "y_centers": [0, 1], "center": [0, 5]}},
        {"id": "Centered", **common, "via_grid": {"nx": 2, "ny": 2, "dx": 2, "dy": 2, "centered": True}},
    ]
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    pins = {e["id"]: e for e in plan["entities"] if e["type"] == "cylinder"}
    pads = [e for e in plan["entities"] if e["type"] == "circle"]
    assert len(pins) == 28 and len(pads) == 40
    for i, cx in enumerate((-4, 4), 1):
        perimeter = [e["origin"] for k, e in pins.items() if k.startswith(f"Fence_{i}_1_")]
        expected = {(cx + x, y) for x in (-2, -2/3, 2/3, 2) for y in (-1, 1)} | {(cx-2, 0), (cx+2, 0)}
        assert len({(p["x"], p["y"]) for p in perimeter}) == len(perimeter) == 10
        for p in perimeter:
            assert any(math.isclose(p["x"], x) and p["y"] == y for x, y in expected)
    for prefix, coords in (("Matrix", {(-1, 5), (-1, 6), (1, 5), (1, 6)}),
                           ("Centered", {(-1, -1), (-1, 1), (1, -1), (1, 1)})):
        assert {(e["origin"]["x"], e["origin"]["y"]) for k, e in pins.items() if k.startswith(prefix)} == coords
    for pad in pads:
        pin_id, plane = pad["id"].split("_Pad_")
        assert pad["radius"] == .25 and pad["material"] == "copper"
        assert pad["origin"] == {**pins[pin_id]["origin"], "z": plan["z_planes"][plane]}
    drills = [op for op in plan["operations"] if op["op"] == "subtract"]
    assert {op["blank"] for op in drills} == {"Lower", "Middle"}
    assert all(op["keep_originals"] for op in drills)
    for layer in ("Lower", "Middle"):
        assert {tool for op in drills if op["blank"] == layer for tool in op["tools"]} == set(pins)
    assert preflight_check_modeling_plan(plan)["checks"]["undrilled_intersections"] == []
    _strict(plan, tmp_path)


@pytest.mark.parametrize("target_key", ["targets", "target_all_dielectrics"])
def test_stack_cuts_reuse_one_tool_and_skip_other_layers(target_key, tmp_path):
    recipe = _generic_stack()
    recipe["cuts"] = [{"id": "Groove", "type": "box", "origin": [0, 0, .25],
                       "size": {"x": 1, "y": 2, "z": 1.75},
                       target_key: ["Lower", "Middle"] if target_key == "targets" else True}]
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    assert [(op["blank"], op["tools"], op["keep_originals"]) for op in plan["operations"] if op["op"] == "subtract"] == [
        ("Lower", ["Groove"], True), ("Middle", ["Groove"], False)]
    assert "Groove" not in {e["plan_id"] for e in _strict(plan, tmp_path)["objects"]}


def test_probe_array_arm_antipad_drilling_and_both_port_types(tmp_path):
    recipe = _generic_stack()
    recipe["parts"] = [{"id": "Ground", "type": "rectangle", "layer": "M0", "origin": [-10, -10, 0],
                        "size": {"x": 20, "y": 20}, "material": "pec"}]
    common = {"from_layer": "M0", "to_layer": "M2", "pin_diameter": .4,
              "arm_length": 1.5, "arm_width": .3, "antipad_diameter": 1.2, "ground_target": "Ground"}
    recipe["probe_feeds"] = [
        {"id": "LProbe", **common, "arm_direction": "y-", "arm_thickness": .2, "port_name": "LFeed",
         "port_gap_mm": .4, "port_size": .3, "array_grid": {"nx": 2, "dx": 4, "centered": True},
         "integration_line": [[.2, 0, 0], [.6, 0, 0]]},
        {"id": "Coax", **common, "xy": [0, 4], "arm_direction": "x-", "port_name": "WFeed",
         "port_type": "wave_port", "impedance_ohm": 70},
    ]
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    by_id = {e["id"]: e for e in plan["entities"]}
    assert by_id["LProbe_1_1_Arm"]["origin"]["y"] == -1.5
    assert by_id["Coax_Arm"]["type"] == "rectangle" and by_id["Coax_PortSheet"]["type"] == "circle"
    unite = [op for op in plan["operations"] if op["op"] == "unite"]
    assert [op["entities"] for op in unite] == [[f"LProbe_{i}_1", f"LProbe_{i}_1_Arm"] for i in (1, 2)]
    drill = [op for op in plan["operations"] if op["op"] == "subtract" and op["keep_originals"]]
    assert {(op["blank"], op["tools"][0]) for op in drill} == {
        (layer, pin) for layer in ("Lower", "Middle") for pin in ("LProbe_1_1", "LProbe_2_1", "Coax")}
    antipads = [op["tools"][0] for op in plan["operations"] if op["op"] == "subtract" and op["blank"] == "Ground"]
    assert len(antipads) == 3 and all(by_id[tool]["radius"] == .6 for tool in antipads)
    ports = {port["name"]: port for port in plan["ports"]}
    assert ports["LFeed_1_1"]["integration_line"] == [[-1.8, 0, 0], [-1.4, 0, 0]]
    assert ports["WFeed"]["impedance_ohm"] == 70 and ports["WFeed"]["type"] == "Wave Port"
    report = preflight_check_modeling_plan(plan)
    assert report["ok"] and all(not report["checks"][k] for k in
                                ("undrilled_intersections", "overlapping_port_sheets", "pec_buried_ports"))
    _strict(plan, tmp_path)


def test_load_and_integrations_use_pyaedt_arguments_with_offline_double(tmp_path):
    recipe = vivaldi_tapered_slot_recipe(loading={"capacitance_f": 1e-12})
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    reopen = _strict(plan, tmp_path)
    load = next(row for row in reopen["boundaries"] if row["id"] == "SlotLoad")
    assert load["capacitance_f"] == 1e-12
    load["capacitance_f"] = "1pF"
    assert compare_reopen_to_plan(plan, reopen)["ok"]
    load["capacitance_f"] = "2pF"
    assert "boundary:SlotLoad.capacitance_f mismatch" in compare_reopen_to_plan(plan, reopen)["errors"][0]
    assert preflight_check_modeling_plan(plan)["checks"]["minimum_air_padding_mm"] == pytest.approx(299.792458 / 24)
    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable="unused")
    fake = SimpleNamespace(lumped_port=Mock(return_value=True), assign_lumped_rlc_to_sheet=Mock(return_value=True),
                           wave_port=Mock(return_value=True))
    backend._hfss = fake
    for op in plan["operations"]:
        if op["op"] in {"assign_lumped_port", "assign_lumped_rlc_to_sheet"}:
            assert backend.apply_operation(op, plan)["status"] == "applied"
    fake.lumped_port.assert_called_once()
    assert fake.lumped_port.call_args.kwargs["integration_line"] == [[0, -.4, 0], [0, .4, 0]]
    fake.assign_lumped_rlc_to_sheet.assert_called_once()
    kwargs = fake.assign_lumped_rlc_to_sheet.call_args.kwargs
    assert kwargs["resistance"] is None and kwargs["capacitance"] == 1e-12
    assert kwargs["start_direction"] == next(op["integration_line"] for op in plan["operations"]
                                             if op["op"] == "assign_lumped_rlc_to_sheet")
    probe = _generic_stack()
    probe["probe_feeds"] = [{"id": "Pin", "from_layer": "M0", "to_layer": "M1", "pin_diameter": .4,
                              "port_name": "Probe", "port_type": "wave_port"}]
    plan = compile_antenna_recipe(probe)
    assert plan["validation"]["executable"], plan
    op = next(op for op in plan["operations"] if op["op"] == "assign_wave_port")
    assert backend.apply_operation(op, plan)["status"] == "applied"
    assert fake.wave_port.call_args.kwargs["integration_line"] == op["integration_line"]


def test_assumptions_are_validated_copied_and_bound_to_plan_hash():
    recipe = pyramidal_horn_recipe()
    recipe["assumptions"] = ["Ideal metal", {"item": "Air fill", "nominal": True, "options": [1, None]}]
    plan = compile_antenna_recipe(recipe)
    assert plan["validation"]["executable"], plan
    assert plan["assumptions"] == recipe["assumptions"] and not plan["paper_exact"]
    assert verify_plan_identity(plan)["ok"]
    recipe["assumptions"][1]["item"] = "Changed"
    assert plan["assumptions"][1]["item"] == "Air fill"
    plan["assumptions"][0] = "Changed"
    assert not verify_plan_identity(plan)["ok"]
    recipe["missing_required"] = ["guide dimensions"]
    assert compile_antenna_recipe(recipe)["assumptions"] == recipe["assumptions"]
    for invalid in ("ideal", [False], [{"bad": float("nan")}]):
        recipe["assumptions"] = invalid
        rejected = compile_antenna_recipe(recipe)
        assert rejected["status"] == "needs_evidence" and not rejected["operations"]
        assert "assumptions" not in rejected


def test_auto_drill_covers_each_entire_dielectric_layer():
    plan = compile_antenna_recipe(planar_multilayer_array_recipe(x_centers=(-4, 0, 4)))
    vias = {e["id"] for e in plan["entities"] if e["type"] == "cylinder"}
    assert plan["z_planes"] == {"M0": 0, "M1": .22, "M2": .44, "PatchPlane": .44}
    drills = [op for op in plan["operations"] if op["op"] == "subtract" and set(op["tools"]) & vias]
    assert {op["blank"] for op in drills} == {"Lower", "Upper"}
    assert all(op["keep_originals"] is True for op in drills)
    for layer in ("Lower", "Upper"):
        assert {t for op in drills if op["blank"] == layer for t in op["tools"]} == vias
    assert preflight_check_modeling_plan(plan)["checks"]["undrilled_intersections"] == []


@pytest.mark.parametrize(("fault", "check"), [
    ("port", "overlapping_port_sheets"), ("drill", "undrilled_intersections"),
    ("outside", "out_of_air_region"), ("expression", "invalid_variables"),
    ("buried", "pec_buried_ports"),
])
def test_preflight_reports_faults(fault, check):
    plan = compile_antenna_recipe(planar_multilayer_array_recipe())
    if fault == "port":
        plan["ports"].append({**plan["ports"][0], "name": "DuplicatedPort"})
    elif fault == "drill":
        plan["operations"] = [op for op in plan["operations"]
                              if not (op["op"] == "subtract" and op["blank"] == "Lower")]
    elif fault == "outside":
        plan["entities"].append({"id": "Outside", "type": "sphere", "origin": {"x":999, "y":0, "z":0},
                                 "radius": 1, "material": "pec"})
    elif fault == "expression":
        plan["operations"].append({"op": "set_design_variable", "name": "k", "expression": "0.02/mm"})
    else:
        plan["entities"].append({"id": "SolidPEC", "type": "box", "origin": {"x":-5,"y":-.5,"z":-.5},
                                 "size": {"x":2,"y":1,"z":1.5}, "material":"pec"})
    report = preflight_check_modeling_plan(plan)
    assert not report["ok"] and report["errors"] and report["checks"][check], report


def test_padding_warning_and_wavelength_default():
    recipe = axial_helix_recipe(frequency_ghz=2.45)
    plan = compile_antenna_recipe(recipe)
    result = preflight_check_modeling_plan(plan)
    assert result["checks"]["minimum_air_padding_mm"] == pytest.approx(299.792458/(4*2.45))
    assert not any("lambda/4" in warning for warning in result["warnings"])
    recipe["excitations_and_boundaries"][-1]["padding_mm"] = 2
    result = preflight_check_modeling_plan(compile_antenna_recipe(recipe), f0_ghz=2.45)
    assert result["ok"] and any("lambda/4" in warning for warning in result["warnings"])


def _all_cad_recipe():
    base = axial_helix_recipe()
    base["variables"] = {"R": "1mm", "Minor": "R/5"}
    base["parts"].extend([
        {"id":"Cone", "type":"cone", "origin":[0,0,2], "radius":"R", "top_radius":.5, "height":2, "material":"pec"},
        {"id":"Sphere", "type":"sphere", "origin":[0,0,3], "radius":2, "material":"pec"},
        {"id":"Torus", "type":"torus", "origin":[9,0,3], "major_radius":1., "minor_radius":"Minor", "material":"pec"},
        {"id":"Spiral", "type":"spiral", "radius":1, "pitch":.2, "turns":2, "width":.2, "height":.1,
         "elevation":2, "material":"copper"},
        {"id":"Surface", "type":"equation_surface", "x_uv":"_u", "y_uv":"_v", "z_uv":3,
         "sampled_points":[[0,0,3],[1,0,3],[0,1,3],[1,1,3]]},
        {"id":"Profile", "type":"rectangle", "origin":[-9,0,2], "size":{"x":1, "y":1}, "sweep_path":"Path"},
        {"id":"Path", "type":"polyline", "points":[[-9,0,2],[-9,0,4]]},
    ])
    base["cad_operations"] = [
        {"op":"intersect", "entities":["Cone","Sphere"], "keep_originals":True, "result_id":"Intersection"},
        {"op":"move", "entity_id":"Intersection", "vector":[0,0,3]},
        {"op":"mirror", "entity_id":"Cone", "origin":[0,0,0], "vector":[1,0,0]},
        {"op":"rotate", "entity_id":"Torus", "axis":"Z", "angle":90},
        {"op":"duplicate_along_line", "entity_id":"Torus", "vector":[3,0,0], "result_ids":["TorusA","TorusB"]},
        {"op":"duplicate_around_axis", "entity_id":"Torus", "axis":"Z", "angle":90, "result_ids":["TorusC"]},
    ]
    base["excitations_and_boundaries"][-1]["boundary"] = "pml"
    base["excitations_and_boundaries"].append({"type":"finite_conductivity", "id":"Loss",
                                                "entity_ref":"Surface", "conductivity":5.8e7, "thickness":.018})
    return base


def test_every_new_cad_primitive_and_boundary_runs_in_scripted_backend(tmp_path):
    plan = compile_antenna_recipe(_all_cad_recipe())
    assert plan["status"] == "executable", plan
    seen = {op["op"] for ref in (*PRESETS, _all_cad_recipe)
            for op in compile_antenna_recipe(ref())["operations"]}
    assert UNIVERSAL_CAD_OPERATIONS <= seen
    assert "variables" not in plan and len([o for o in plan["operations"] if o["op"] == "set_design_variable"]) == 2
    reopened = _strict(plan, tmp_path)
    objects = {o["plan_id"]: o for o in reopened["objects"]}
    assert {"Intersection", "TorusA", "TorusB", "TorusC", "Profile"} <= objects.keys()
    assert "Path" not in objects
    assert objects["TorusB"]["origin"]["x"] - objects["Torus"]["origin"]["x"] == pytest.approx(6)
    assert {"PML", "Finite Conductivity"} <= {b["type"] for b in reopened["boundaries"]}
    objects["TorusB"]["origin"]["x"] += 1
    assert any("TorusB.origin mismatch" in e for e in compare_reopen_to_plan(plan, reopened)["errors"])


def test_bad_universal_references_and_dimensions_are_fail_closed():
    for mutate in (
        lambda r: r["parts"][0].update(radius=-1),
        lambda r: r["cad_operations"][1].update(entity_id="Missing"),
        lambda r: r["cad_operations"][4].update(result_ids=["Cone"]),
        lambda r: r["variables"].update(k="0.02/mm"),
        lambda r: r.update(missing_required=["aperture depth"]),
    ):
        recipe = _all_cad_recipe()
        mutate(recipe)
        plan = compile_antenna_recipe(recipe)
        assert plan["status"] == "needs_evidence" and not plan["paper_exact"] and not plan["operations"], plan


def _parametric_cad_recipe():
    return {
        "schema_version": ANTENNA_RECIPE_SCHEMA,
        "design_name": "ParametricCAD",
        "frequency_ghz": 10,
        "variables": {"Span": "2mm", "Thickness": "Span/50"},
        "parts": [
            {
                "id": "Curve", "type": "equation_curve", "material": "copper",
                "x_t": "Span*_t", "y_t": "Span*_t*_t", "z_t": "0mm", "is_parametric": True,
                "t_start": 0, "t_end": 1, "num_points": 17,
                "sampled_points": [[0, 0, 0], ["Span/2", "Span/4", 0], ["Span", "Span", 0]],
            },
            {
                "id": "Profile", "type": "polyline", "material": "copper",
                "points": [[4, 1, 0], [6, 1, 0], [6, 0, 0], [4, 0, 0]],
                "cover_and_thicken_mm": "Thickness",
            },
            {"id": "LoadSheet", "type": "rectangle", "origin": [7, 0, 0], "size": {"x": 1, "y": 1}},
        ],
        "excitations_and_boundaries": [
            {
                "id": "Load", "type": "lumped_rlc", "entity_ref": "LoadSheet",
                "integration_line": [[7, 0, 0], [8, 0, 0]], "start_direction": 0,
                "resistance_ohm": 75, "inductance_h": 2e-9, "capacitance_f": 1e-12,
            },
            {"id": "Air", "type": "air_region"},
        ],
    }


def test_parametric_cad_and_rlc_compile_and_strictly_reopen(tmp_path):
    recipe = _parametric_cad_recipe()
    plan = compile_antenna_recipe(recipe)
    assert plan["status"] == "executable", plan
    ops = [op["op"] for op in plan["operations"]]
    expected = (
        "set_design_variable", "create_equationbased_curve", "create_polyline",
        "cover_lines", "thicken_sheet", "assign_lumped_rlc_to_sheet",
    )
    assert list(map(ops.index, expected)) == sorted(map(ops.index, expected))

    reopened = _strict(plan, tmp_path)
    assert reopened["design_variables"] == recipe["variables"]
    objects = {obj["plan_id"]: obj for obj in reopened["objects"]}
    assert objects["Curve"]["num_points"] == 17
    assert objects["Profile"]["covered"] and objects["Profile"]["closed"]
    assert objects["Profile"]["size"]["z"] == pytest.approx(0.04)
    load = next(row for row in reopened["boundaries"] if row["id"] == "Load")
    assert load["resistance_ohm"] == 75
    assert load["inductance_h"] == 2e-9
    assert load["capacitance_f"] == 1e-12

    for key, field, value, error in (
        ("design_variables", "Span", "3mm", "design variable Span mismatch"),
        ("Curve", "y_t", "0mm", "Curve.y_t mismatch"),
        ("Load", "resistance_ohm", 50, "boundary:Load.resistance_ohm mismatch"),
    ):
        target = {"design_variables": reopened["design_variables"], "Curve": objects["Curve"], "Load": load}[key]
        original = target[field]
        target[field] = value
        assert any(error in item for item in compare_reopen_to_plan(plan, reopened)["errors"])
        target[field] = original

    recipe["variables"]["Span"] = "3mm"
    changed = compile_antenna_recipe(recipe)
    assert changed["status"] == "executable", changed
    assert changed["plan_hash"] != plan["plan_hash"]
    assert next(e for e in changed["entities"] if e["id"] == "Curve")["sampled_points"][-1] == [3, 3, 0]
    assert next(o for o in changed["operations"] if o["op"] == "thicken_sheet")["thickness"] == pytest.approx(0.06)


def test_parametric_cad_and_rlc_use_pyaedt_arguments_with_offline_double():
    plan = compile_antenna_recipe(_parametric_cad_recipe())
    assert plan["status"] == "executable", plan
    hfss = SimpleNamespace(
        modeler=SimpleNamespace(
            create_equationbased_curve=Mock(return_value=SimpleNamespace(name="Curve")),
            create_polyline=Mock(return_value=SimpleNamespace(name="Profile")),
            cover_lines=Mock(return_value=True),
            thicken_sheet=Mock(return_value=SimpleNamespace(name="Profile")),
        ),
        variable_manager=SimpleNamespace(design_variables={}),
        __setitem__=Mock(side_effect=lambda name, value: not hfss.variable_manager.design_variables.update({name: value})),
        assign_lumped_rlc_to_sheet=Mock(return_value=SimpleNamespace(name="Load")),
    )
    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable="unused")
    backend._hfss = hfss
    selected = {
        "set_design_variable", "create_equationbased_curve", "create_polyline",
        "cover_lines", "thicken_sheet", "assign_lumped_rlc_to_sheet",
    }
    for op in plan["operations"]:
        if op["op"] in selected:
            result = backend.apply_operation(op, plan)
            assert result["status"] == "applied", result

    assert hfss.__setitem__.call_args_list == [((name, text), {}) for name, text in _parametric_cad_recipe()["variables"].items()]
    hfss.modeler.create_equationbased_curve.assert_called_once_with(
        x_t="Span*_t", y_t="Span*_t*_t", z_t="0mm", t_start=0.0, t_end=1.0, num_points=17, name="Curve",
    )
    profile = next(entity for entity in plan["entities"] if entity["id"] == "Profile")
    assert profile["points"] == [[4, 0, 0], [6, 0, 0], [6, 1, 0], [4, 1, 0]]
    hfss.modeler.create_polyline.assert_called_once_with(
        points=profile["points"], cover_surface=False, close_surface=True, name="Profile", material="copper",
    )
    hfss.modeler.cover_lines.assert_called_once_with(assignment="Profile")
    hfss.modeler.thicken_sheet.assert_called_once_with(assignment="Profile", thickness=0.04, both_sides=False)
    hfss.assign_lumped_rlc_to_sheet.assert_called_once_with(
        assignment="LoadSheet", start_direction=0, name="Load", rlc_type="Parallel",
        resistance=75, inductance=2e-9, capacitance=1e-12,
    )


@pytest.mark.parametrize("persists", [False, True])
def test_pyaedt_design_variable_persistence_is_checked(persists):
    variables = {}

    def set_variable(name, expression):
        if persists:
            variables[name] = expression
        return True

    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable="unused")
    backend._hfss = SimpleNamespace(
        __setitem__=set_variable, variable_manager=SimpleNamespace(design_variables=variables),
    )
    op = {"op": "set_design_variable", "name": "Span", "expression": "2mm"}
    result = backend.apply_operation(op, {"entities": []})
    if persists:
        assert result["status"] == "applied" and backend.design_variables == {"Span": "2mm"}
    else:
        assert result["status"] == "failed" and "did not persist" in result["error"]
        assert backend.design_variables == {}


def test_pyaedt_reopen_reads_variables_and_lumped_rlc_with_offline_double(tmp_path, monkeypatch):
    project = tmp_path / "parametric.aedt"
    project.write_text("offline SDK double", encoding="utf-8")
    monkeypatch.setattr(LiveBuildBackend, "_fs", lambda self, path: str(path))
    executable = str(tmp_path / "ansysedt.exe")
    load_sheet = SimpleNamespace(
        name="LoadSheet", id=12, faces=[], material_name=None, bounding_box=[7, 0, 0, 8, 1, 0],
    )

    class Modeler:
        object_names = ["LoadSheet"]

        def __getitem__(self, name):
            assert name == "LoadSheet"
            return load_sheet

    hfss = SimpleNamespace(
        design_name="ParametricCAD", project_file=str(project), modeler=Modeler(),
        boundaries=[SimpleNamespace(
            name="Load", type="Lumped RLC",
            props={"Objects": ["12"], "Resistance": "75ohm", "StartDirection": 0},
        )],
        variable_manager=SimpleNamespace(design_variables={
            "Span": "2mm", "Thickness": SimpleNamespace(expression="Span/50"),
        }, project_variables={"$Board": SimpleNamespace(expression="4mm")}),
        close_project=Mock(return_value=True),
    )
    desktop = SimpleNamespace(
        aedt_process_id=4321, launched_by_pyaedt=True,
        odesktop=SimpleNamespace(OpenProject=Mock(return_value=SimpleNamespace(GetName=lambda: "Parametric"))),
        design_list=Mock(return_value=["ParametricCAD"]), release_desktop=Mock(return_value=True),
    )
    core = ModuleType("ansys.aedt.core")
    core.Desktop = Mock(return_value=desktop)
    core.Hfss = Mock(return_value=hfss)
    core.settings = SimpleNamespace()
    ansys, aedt = ModuleType("ansys"), ModuleType("ansys.aedt")
    ansys.aedt, aedt.core = aedt, core
    psutil = ModuleType("psutil")
    psutil.process_iter = Mock(return_value=[])
    psutil.pid_exists = Mock(return_value=False)
    psutil.Process = Mock(return_value=SimpleNamespace(exe=lambda: executable))
    for module in (ansys, aedt, core, psutil):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable=executable)
    reopened = backend.reopen_and_enumerate(project_path=project, design_name="ParametricCAD")
    assert reopened["status"] == "reopened" and reopened["reopened"] is True, reopened
    assert reopened["design_variables"] == {"Span": "2mm", "Thickness": "Span/50", "$Board": "4mm"}
    load = next(row for row in reopened["boundaries"] if row["name"] == "Load")
    assert load["type"] == "Lumped RLC" and load["entity_ref"] == "LoadSheet"
    assert load["resistance_ohm"] == "75ohm" and load["start_direction"] == 0
    assert reopened["release"]["status"] == "succeeded"


def test_recipe_dispatch_accepts_direct_and_nested_blueprints():
    recipe = pyramidal_horn_recipe()
    direct = build_plan_from_spec(recipe)
    nested = build_plan_from_spec({"schema_version": "paper_modeling_spec_v1", "antenna_recipe": recipe})
    assert direct == nested and direct["preflight"]["ok"]
    assert verify_plan_identity(direct)["ok"]
    assert "preflight" not in build_plan_from_spec(recipe, run_preflight=False)
    assert build_plan_from_spec({**recipe, "antenna_recipe": {}}) == direct
    payload = dict(recipe)
    payload.pop("design_name")
    wrapped = {"design_name": "FromEnvelope", "antenna_recipe": payload}
    assert build_plan_from_spec(wrapped)["design_name"] == "FromEnvelope"
    invalid = build_plan_from_spec({**recipe, "missing_required": ["aperture depth"]})
    assert invalid["status"] == "needs_evidence" and "preflight" not in invalid


def test_cli_from_spec_and_legacy_flags(tmp_path, capsys):
    rel = "recipe.json"
    (tmp_path / rel).write_text(json.dumps(pyramidal_horn_recipe()), encoding="utf-8")
    args = ["modeling-plan", "--workspace", str(tmp_path), "--from-spec", rel]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["preflight"]["ok"] and plan["validation"]["executable"]
    assert main([*args, "--no-preflight", "--mode", "2x2", "--allow-engineering-defaults",
                 "--design-name", "NamedFromCLI"]) == 0
    override = json.loads(capsys.readouterr().out)["plan"]
    assert "preflight" not in override
    assert override["design_name"] == "NamedFromCLI" and override["operations"] == plan["operations"]
    assert main(["modeling-plan", "--workspace", str(tmp_path), "--case-id", "Draft"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["case_id"] == "Draft"
    assert main(["modeling-plan", "--workspace", str(tmp_path), "--from-spec", "../recipe.json"]) == 2
    capsys.readouterr()
    (tmp_path / rel).write_bytes(P01_SPEC.read_bytes())
    assert main(args) == 2
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["status"] == rejected["plan"]["status"] == "needs_evidence"
    assert rejected["plan"]["operations"] == []
    assert ANTENNA_RECIPE_SCHEMA in rejected["plan"]["missing"][0]


def test_live_build_universal_adapter_stub_coverage():
    class _FakeFace:
        def __init__(self, fid, center):
            self.id = fid
            self.center = center

    class _FakeObj:
        def __init__(self, name, bbox=(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)):
            self.name = name
            self.bounding_box = list(bbox)
            self.faces = [
                _FakeFace(11, [bbox[0], 5.0, 5.0]),
                _FakeFace(12, [bbox[3], 5.0, 5.0]),
                _FakeFace(13, [5.0, bbox[1], 5.0]),
                _FakeFace(14, [5.0, bbox[4], 5.0]),
                _FakeFace(15, [5.0, 5.0, bbox[2]]),
                _FakeFace(16, [5.0, 5.0, bbox[5]]),
            ]

    class _FakeModeler:
        def __init__(self):
            self.objs = {"CellRegion": _FakeObj("CellRegion"), "Air": _FakeObj("Air"), "Surface": _FakeObj("Surface")}
            self.calls = []

        @property
        def object_names(self):
            return list(self.objs.keys())

        def __getitem__(self, key):
            return self.objs[key]

        def refresh_all_ids(self):
            self.calls.append("refresh_all_ids")

        def create_polyline(self, points, name, **kw):
            self.calls.append(("create_polyline", name))
            self.objs[name] = _FakeObj(name)
            return self.objs[name]

        def create_helix(self, assignment, **kw):
            self.calls.append(("create_helix", assignment))
            return self.objs[assignment]

        def create_cone(self, name, **kw):
            self.calls.append(("create_cone", name))
            self.objs[name] = _FakeObj(name)
            return self.objs[name]

        def duplicate_along_line(self, assignment, vector, clones, duplicate_assignment=False):
            created = [f"{assignment}_dup{i}" for i in range(1, clones)]
            for cname in created:
                self.objs[cname] = _FakeObj(cname)
            self.calls.append(("duplicate_along_line", assignment, created))
            return True, created

    class _FakeBoundary:
        def __init__(self, modeler):
            self._m = modeler
            self.pml_calls = []

        def CreatePML(self, args):
            self.pml_calls.append(args)
            for idx in range(6):
                self._m.objs[f"PML_Cover_{idx}"] = _FakeObj(f"PML_Cover_{idx}")

    modeler = _FakeModeler()
    oboundary = _FakeBoundary(modeler)
    em_calls = []

    def _rec(kind):
        def _fn(**kw):
            em_calls.append((kind, kw))
            return SimpleNamespace(name=kw["name"])
        return _fn

    fake_hfss = SimpleNamespace(
        modeler=modeler,
        oboundary=oboundary,
        create_floquet_port=_rec("create_floquet_port"),
        assign_lattice_pair=_rec("assign_lattice_pair"),
        assign_finite_conductivity=_rec("assign_finite_conductivity"),
    )
    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable=Path("ansysedt.exe"))
    backend._hfss = fake_hfss
    entities = {
        "Winding": {"id": "Winding", "type": "helix", "origin": {"x": 0, "y": 0, "z": 1}, "axis": "Z",
                    "radius": 10.0, "wire_radius": 0.5, "pitch": 12.0, "turns": 3, "material": "copper"},
        "Cone": {"id": "Cone", "type": "cone", "origin": {"x": 0, "y": 0, "z": 0}, "axis": "Z",
                 "radius": 2.0, "top_radius": 1.0, "height": 3.0, "material": "pec"},
    }
    assert backend._apply_universal({"op": "create_helix", "entity_id": "Winding"}, entities, "mm")["status"] == "applied"
    assert backend._apply_universal({"op": "create_cone", "entity_id": "Cone"}, entities, "mm")["status"] == "applied"
    # Verify duplicate_along_line renames native clones to plan result_ids
    old_setattr = _FakeObj.__setattr__
    def _track_rename(self, attr, value):
        if attr == "name" and hasattr(self, "name") and self.name in modeler.objs and value != self.name:
            modeler.objs[value] = modeler.objs.pop(self.name)
        old_setattr(self, attr, value)
    _FakeObj.__setattr__ = _track_rename
    dup = backend._apply_universal(
        {"op": "duplicate_along_line", "entity_id": "Cone", "vector": [5, 0, 0], "result_ids": ["ConeA", "ConeB"]},
        entities, "mm",
    )
    assert dup["status"] == "applied" and {"ConeA", "ConeB"} <= set(modeler.object_names)
    assert backend._apply_universal(
        {"op": "assign_lattice_pair", "boundary_id": "PerX", "entity_ref": "CellRegion", "faces": ["xmin", "xmax"]},
        entities, "mm",
    )["status"] == "applied"
    assert backend._apply_universal(
        {"op": "assign_floquet_port", "port_name": "FP1", "entity_ref": "CellRegion", "face": "zmax", "modes": 2},
        entities, "mm",
    )["status"] == "applied"
    assert backend._apply_universal(
        {"op": "assign_finite_conductivity", "boundary_id": "Loss", "entity_ref": "Surface",
         "conductivity": 5.8e7, "thickness": 0.018},
        entities, "mm",
    )["status"] == "applied"
    pml = backend._apply_universal(
        {"op": "assign_pml_boundary", "boundary_id": "AirPML", "entity_ref": "Air", "frequency_ghz": 10.0},
        entities, "mm",
    )
    assert pml["status"] == "applied" and len(pml["boundary"]["native_objects"]) == 6
    assert len(oboundary.pml_calls) == 1 and len(em_calls) == 3


def test_no_paper_specific_modeling_scripts_or_families_allowed():
    retired_modules = {
        "me_dipole_si", "me_dipole_decoupled_array", "me_dipole_stepped_ltcc", "vca_rl",
        "me_dipole_hdi_sicl", "uslot_patch_wband", "coplanar_me_amc_hdi", "dual_pol_tgv_aip",
        "oewg_wband_array", "stacked_glass_eiml_aip",
    }
    source = Path(modeling.__file__).parent
    assert not any((source / f"{name}.py").exists() for name in retired_modules)
    prohibited_files = [
        str(path.relative_to(source))
        for path in source.rglob("*")
        if path.is_file() and (
            re.match(r"p[0-9]+|paper_", path.name, flags=re.IGNORECASE)
            or path.name.lower().split(".")[0] in retired_modules
        )
    ]
    assert prohibited_files == []
    assert not any(re.fullmatch(r"p[0-9]+_.*_reference_spec", name, flags=re.IGNORECASE)
                   for name in set(dir(modeling)) | set(modeling.__all__))

    assert {row.family_id for row in families.list_families()} == {
        "universal_antenna_recipe", "center_fed_straight_dipole", "microstrip_probe_fed_patch",
        "me_dipole_unit_approx", "stacked_patch_unit_approx", "open_waveguide_unit_approx",
    }
    retired_families = {
        "dual_polarized_me_dipole_si", "vca_rl_time_domain", "u_slot_stacked_patch_array",
        "dual_pol_tgv_aip", "me_dipole_decoupled_linear_array", "me_dipole_stepped_ltcc",
        "me_dipole_hdi_sicl_aip", "coplanar_me_amc_hdi", "oewg_wband_active_array",
        "stacked_glass_eiml_aip",
    }
    for name in sorted(retired_families | {"p01_custom", "paper_demo", "P99_Custom"}):
        spec = families.AntennaFamilySpec(
            family_id=name, title="Forbidden", status="declared", note="",
            required_entities=(), required_ports=0,
        )
        with pytest.raises(ValueError, match="Per-paper modeling families.*antenna_recipe_v1"):
            families.register_family(spec)

    legacy_inputs = [
        json.loads(P01_SPEC.read_text(encoding="utf-8")),
        {"schema_version": "paper_modeling_spec_v1"},
        {"family_id": "unknown", "antenna_recipe": {}},
        {"antenna_recipe": {"schema_version": "antenna_recipe_v0"}},
        {"antenna_recipe": ANTENNA_RECIPE_SCHEMA},
        None,
        *({"family_id": name} for name in sorted(retired_families)),
        *({"antenna_type": name} for name in sorted(retired_families)),
    ]
    for incoming in legacy_inputs:
        plan = build_plan_from_spec(incoming, mode="2x2", allow_engineering_defaults=True)
        assert plan["status"] == "needs_evidence" and plan["operations"] == []
        assert plan["paper_exact"] is False and plan["validation"]["executable"] is False
        assert "preflight" not in plan and verify_plan_identity(plan)["ok"]
        assert "Per-paper Python modeling scripts and builders are disabled" in plan["missing"][0]
        assert "Supply a declarative antenna_recipe_v1 blueprint" in plan["missing"][0]

    assert (len(BUILDER_OPERATIONS), len(ADVANCED_BUILDER_OPERATIONS)) == (6, 13)
    assert (len(TOOL_SCHEMAS), len(ALLOWED_TOOL_NAMES)) == (16, 32)
    assert len(UNIVERSAL_CAD_OPERATIONS) == 19
    assert not UNIVERSAL_CAD_OPERATIONS & (BUILDER_OPERATIONS | ADVANCED_BUILDER_OPERATIONS)
    assert UNIVERSAL_CAD_OPERATIONS <= ALL_BUILDER_OPERATIONS & ALL_SCHEMA_OPERATIONS
