"""Lightweight box/rectangle unit approximations (partial; never full arrays).

Families:
- me_dipole_unit_approx
- stacked_patch_unit_approx
- open_waveguide_unit_approx

All require explicit positive geometry; never invent zeros for missing dims.
Non-air_box solid boxes must not share 3D volume (face contact only).
"""

from __future__ import annotations

from typing import Any

from antenna_agent.hashing import sha256_json
from antenna_agent.modeling.families import (
    BUILDER_OPERATIONS,
    FAMILY_ME_DIPOLE_UNIT,
    FAMILY_OPEN_WAVEGUIDE_UNIT,
    FAMILY_STACKED_PATCH_UNIT,
)
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan


def _cfg_hash(config: dict[str, Any]) -> str:
    return sha256_json(config, compact=False)


def _require_positive(geo: dict[str, Any], keys: tuple[str, ...]) -> None:
    missing = [k for k in keys if geo.get(k) is None]
    if missing:
        raise ValueError(f"geometry missing required keys: {missing}")
    for k in keys:
        if float(geo[k]) <= 0:
            raise ValueError(f"geometry {k} must be positive")


def _finalize_partial(
    plan: dict[str, Any],
    *,
    family_id: str,
    config: dict[str, Any],
    operations: list[dict[str, Any]],
    omitted: list[str],
) -> dict[str, Any]:
    plan["family_id"] = family_id
    plan["project_name"] = config.get("project_name") or plan.get("case_id")
    plan["config_hash"] = _cfg_hash(config)
    plan["assumptions"] = list(config.get("assumptions") or [])
    plan["source_kind"] = "unit_approx_config"
    plan["paper_explicit"] = bool(config.get("paper_dims"))
    plan["partial_structure"] = True
    plan["acknowledge_partial_patch"] = True
    plan["omitted_structures"] = omitted
    plan["reproduction_complete"] = False
    plan["geometry_created"] = False
    plan["saved"] = False
    plan["gaps"] = list(plan.get("missing") or [])
    plan["missing"] = []
    validation = validate_modeling_plan(plan)
    unsupported = [op.get("op") for op in operations if op.get("op") not in BUILDER_OPERATIONS]
    validation["supported_by_builder"] = not unsupported
    validation["unsupported_operations"] = unsupported
    validation["executable"] = bool(
        validation.get("structure_valid")
        and validation.get("information_complete")
        and validation.get("supported_by_builder")
    )
    validation["partial_ok"] = True
    validation["reproduction_complete"] = False
    plan["validation"] = validation
    return attach_plan_digest(plan)


def build_me_dipole_unit_approx_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Box-approx ME dipole unit: E-arms + walls on arm tops + substrate + gap port."""
    cfg = dict(config)
    geo = dict(cfg.get("geometry") or {})
    _require_positive(
        geo,
        (
            "arm_length_mm",
            "arm_width_mm",
            "arm_thickness_mm",
            "wall_height_mm",
            "wall_thickness_mm",
            "feed_gap_mm",
            "substrate_side_mm",
            "substrate_height_mm",
        ),
    )
    arm_l = float(geo["arm_length_mm"])
    arm_w = float(geo["arm_width_mm"])
    arm_t = float(geo["arm_thickness_mm"])
    wall_h = float(geo["wall_height_mm"])
    wall_t = float(geo["wall_thickness_mm"])
    gap = float(geo["feed_gap_mm"])
    sub_side = float(geo["substrate_side_mm"])
    h_sub = float(geo["substrate_height_mm"])
    pad = float(geo.get("air_padding_mm") or max(sub_side * 0.5, 2.0))
    mats = dict(cfg.get("materials") or {})
    conductor = mats.get("conductor") or "pec"
    dielectric = mats.get("substrate") or "FR4_epoxy"
    air = mats.get("air") or "vacuum"
    port_cfg = dict(cfg.get("port") or {})
    port_name = port_cfg.get("name") or "LumpPort1"
    z0 = float(port_cfg.get("impedance_ohm") or 50.0)
    half = sub_side / 2
    # Walls sit on arm tops (face contact only — no volume overlap with arms).
    wall_z0 = h_sub + arm_t

    entities = [
        {
            "id": "ground",
            "type": "box",
            "size": {"x": sub_side, "y": sub_side, "z": 0.035},
            "origin": {"x": -half, "y": -half, "z": -0.035},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "substrate",
            "type": "box",
            "size": {"x": sub_side, "y": sub_side, "z": h_sub},
            "origin": {"x": -half, "y": -half, "z": 0.0},
            "material": dielectric,
            "source": "unit_approx",
        },
        {
            "id": "arm_pos",
            "type": "box",
            "size": {"x": arm_l, "y": arm_w, "z": arm_t},
            "origin": {"x": gap / 2, "y": -arm_w / 2, "z": h_sub},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "arm_neg",
            "type": "box",
            "size": {"x": arm_l, "y": arm_w, "z": arm_t},
            "origin": {"x": -gap / 2 - arm_l, "y": -arm_w / 2, "z": h_sub},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "wall_pos",
            "type": "box",
            "size": {"x": wall_t, "y": arm_w, "z": wall_h},
            "origin": {"x": gap / 2 + arm_l - wall_t, "y": -arm_w / 2, "z": wall_z0},
            "material": conductor,
            "source": "unit_approx",
            "note": "vertical wall on arm top; face contact only",
        },
        {
            "id": "wall_neg",
            "type": "box",
            "size": {"x": wall_t, "y": arm_w, "z": wall_h},
            "origin": {"x": -gap / 2 - arm_l, "y": -arm_w / 2, "z": wall_z0},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "port_sheet",
            "type": "rectangle",
            # Dipole-style XY sheet in the arm feed gap (no buried PEC probe).
            "size": {"x": gap, "y": arm_w},
            "origin": {"x": -gap / 2, "y": -arm_w / 2, "z": h_sub},
            "material": None,
            "source": "unit_approx",
            "note": "XY feed-gap sheet between arms; integration along x",
        },
        {
            "id": "air_box",
            "type": "box",
            "size": {
                "x": sub_side + 2 * pad,
                "y": sub_side + 2 * pad,
                "z": wall_z0 + wall_h + 2 * pad,
            },
            "origin": {"x": -half - pad, "y": -half - pad, "z": -pad},
            "material": air,
            "source": "unit_approx",
        },
    ]
    operations = [
        {"op": "create_box", "entity_id": "ground"},
        {"op": "create_box", "entity_id": "substrate"},
        {"op": "create_box", "entity_id": "arm_pos"},
        {"op": "create_box", "entity_id": "arm_neg"},
        {"op": "create_box", "entity_id": "wall_pos"},
        {"op": "create_box", "entity_id": "wall_neg"},
        {"op": "create_rectangle", "entity_id": "port_sheet"},
        {"op": "create_air_region", "entity_id": "air_box"},
        {"op": "assign_material", "entity_id": "ground", "material": conductor},
        {"op": "assign_material", "entity_id": "substrate", "material": dielectric},
        {"op": "assign_material", "entity_id": "arm_pos", "material": conductor},
        {"op": "assign_material", "entity_id": "arm_neg", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_pos", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_neg", "material": conductor},
        {
            "op": "assign_lumped_port",
            "port_name": port_name,
            "entity_ref": "port_sheet",
            "impedance_ohm": z0,
            "integration_line": "x",
        },
        {
            "op": "assign_radiation_boundary",
            "boundary_id": "rad_1",
            "entity_ref": "air_box",
        },
    ]
    plan = build_modeling_plan(
        case_id=str(cfg.get("case_id") or "MEUnit"),
        design_name=str(cfg.get("design_name") or "ME_UnitApprox"),
        length_unit=str(cfg.get("length_unit") or "mm"),
        entities=entities,
        materials=[
            {"id": "mat_conductor", "name": conductor},
            {"id": "mat_substrate", "name": dielectric},
            {"id": "mat_air", "name": air},
        ],
        ports=[
            {
                "name": port_name,
                "entity_ref": "port_sheet",
                "impedance_ohm": z0,
                "integration_line": "x",
                "type": "Lumped Port",
            }
        ],
        boundaries=[{"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"}],
        operations=operations,
        missing=["full_array", "blind_spot_network", "dual_pol_feed_network"],
    )
    plan["assumptions"] = list(cfg.get("assumptions") or []) + [
        "single-unit ME dipole box approximation only",
        "not a full phased-array / dual-pol feed-network reproduction",
        "no buried PEC probe; feed is XY gap port like center-fed dipole",
    ]
    return _finalize_partial(
        plan,
        family_id=FAMILY_ME_DIPOLE_UNIT,
        config=cfg,
        operations=operations,
        omitted=["full_array", "blind_spot_network", "dual_pol_feed_network"],
    )


def build_stacked_patch_unit_approx_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Two stacked patches over substrate; U-slot / array omitted.

    Lower patch is split into ±x halves with an XY gap port (same stable topology as
    me_dipole / center-fed dipole). Edge XZ sheets through substrate are rejected by
    AEDT 2026.1 lumped-port validation.
    """
    cfg = dict(config)
    geo = dict(cfg.get("geometry") or {})
    _require_positive(
        geo,
        (
            "lower_patch_side_mm",
            "upper_patch_side_mm",
            "substrate_side_mm",
            "substrate_height_mm",
            "spacer_height_mm",
        ),
    )
    lower = float(geo["lower_patch_side_mm"])
    upper = float(geo["upper_patch_side_mm"])
    sub_side = float(geo["substrate_side_mm"])
    h_sub = float(geo["substrate_height_mm"])
    h_sp = float(geo["spacer_height_mm"])
    pad = float(geo.get("air_padding_mm") or max(sub_side * 0.5, 1.0))
    # Center feed gap between lower-patch halves (proven dipole-style XY port).
    gap = float(geo.get("probe_size_mm") or max(lower * 0.05, 0.05))
    if gap >= lower * 0.9:
        raise ValueError("probe_size_mm / feed gap must be smaller than lower_patch_side_mm")
    half_patch = (lower - gap) / 2.0
    if half_patch <= 0:
        raise ValueError("lower patch halves must be positive after feed gap")
    mats = dict(cfg.get("materials") or {})
    conductor = mats.get("conductor") or "pec"
    dielectric = mats.get("substrate") or "FR4_epoxy"
    air = mats.get("air") or "vacuum"
    port_cfg = dict(cfg.get("port") or {})
    port_name = port_cfg.get("name") or "LumpPort1"
    z0 = float(port_cfg.get("impedance_ohm") or 50.0)
    half = sub_side / 2
    metal_t = 0.035
    z_lower = h_sub
    z_spacer = z_lower + metal_t
    # Upper patch sits on spacer top (face contact; no volume overlap).
    z_upper = z_spacer + h_sp

    entities = [
        {
            "id": "ground",
            "type": "box",
            "size": {"x": sub_side, "y": sub_side, "z": metal_t},
            "origin": {"x": -half, "y": -half, "z": -metal_t},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "substrate",
            "type": "box",
            "size": {"x": sub_side, "y": sub_side, "z": h_sub},
            "origin": {"x": -half, "y": -half, "z": 0.0},
            "material": dielectric,
            "source": "unit_approx",
        },
        {
            "id": "lower_patch_pos",
            "type": "box",
            "size": {"x": half_patch, "y": lower, "z": metal_t},
            "origin": {"x": gap / 2, "y": -lower / 2, "z": z_lower},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "lower_patch_neg",
            "type": "box",
            "size": {"x": half_patch, "y": lower, "z": metal_t},
            "origin": {"x": -gap / 2 - half_patch, "y": -lower / 2, "z": z_lower},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "spacer",
            "type": "box",
            "size": {"x": sub_side * 0.8, "y": sub_side * 0.8, "z": h_sp},
            "origin": {"x": -sub_side * 0.4, "y": -sub_side * 0.4, "z": z_spacer},
            "material": dielectric,
            "source": "unit_approx",
        },
        {
            "id": "upper_patch",
            "type": "box",
            "size": {"x": upper, "y": upper, "z": metal_t},
            "origin": {"x": -upper / 2, "y": -upper / 2, "z": z_upper},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "port_sheet",
            "type": "rectangle",
            # XY sheet in lower-patch feed gap (me_dipole / dipole proven topology).
            "size": {"x": gap, "y": lower},
            "origin": {"x": -gap / 2, "y": -lower / 2, "z": z_lower},
            "material": None,
            "source": "unit_approx",
            "note": "XY gap port between lower_patch halves; integration along x",
        },
        {
            "id": "air_box",
            "type": "box",
            "size": {
                "x": sub_side + 2 * pad,
                "y": sub_side + 2 * pad,
                "z": z_upper + metal_t + 2 * pad,
            },
            "origin": {"x": -half - pad, "y": -half - pad, "z": -pad},
            "material": air,
            "source": "unit_approx",
        },
    ]
    operations = [
        {"op": "create_box", "entity_id": "ground"},
        {"op": "create_box", "entity_id": "substrate"},
        {"op": "create_box", "entity_id": "lower_patch_pos"},
        {"op": "create_box", "entity_id": "lower_patch_neg"},
        {"op": "create_box", "entity_id": "spacer"},
        {"op": "create_box", "entity_id": "upper_patch"},
        {"op": "create_rectangle", "entity_id": "port_sheet"},
        {"op": "create_air_region", "entity_id": "air_box"},
        {"op": "assign_material", "entity_id": "ground", "material": conductor},
        {"op": "assign_material", "entity_id": "substrate", "material": dielectric},
        {"op": "assign_material", "entity_id": "lower_patch_pos", "material": conductor},
        {"op": "assign_material", "entity_id": "lower_patch_neg", "material": conductor},
        {"op": "assign_material", "entity_id": "spacer", "material": dielectric},
        {"op": "assign_material", "entity_id": "upper_patch", "material": conductor},
        {
            "op": "assign_lumped_port",
            "port_name": port_name,
            "entity_ref": "port_sheet",
            "impedance_ohm": z0,
            "integration_line": "x",
        },
        {
            "op": "assign_radiation_boundary",
            "boundary_id": "rad_1",
            "entity_ref": "air_box",
        },
    ]
    plan = build_modeling_plan(
        case_id=str(cfg.get("case_id") or "StackUnit"),
        design_name=str(cfg.get("design_name") or "StackedPatch_UnitApprox"),
        length_unit=str(cfg.get("length_unit") or "mm"),
        entities=entities,
        materials=[
            {"id": "mat_conductor", "name": conductor},
            {"id": "mat_substrate", "name": dielectric},
            {"id": "mat_air", "name": air},
        ],
        ports=[
            {
                "name": port_name,
                "entity_ref": "port_sheet",
                "impedance_ohm": z0,
                "integration_line": "x",
                "type": "Lumped Port",
            }
        ],
        boundaries=[{"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"}],
        operations=operations,
        missing=["u_slot", "full_2x8_array"],
    )
    plan["assumptions"] = list(cfg.get("assumptions") or []) + [
        "stacked two-patch unit only; U-slot and array omitted",
        "lower patch center-gap XY lumped port (dipole-proven); no buried PEC probe",
    ]
    return _finalize_partial(
        plan,
        family_id=FAMILY_STACKED_PATCH_UNIT,
        config=cfg,
        operations=operations,
        omitted=["u_slot", "full_2x8_array"],
    )


def build_open_waveguide_unit_approx_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Open-ended waveguide from five non-overlapping PEC boxes + cavity port sheet.

    Avoids boolean subtract (not in BUILDER_OPERATIONS) while keeping a true hollow
    cavity so the lumped port is not buried in solid metal.
    """
    cfg = dict(config)
    geo = dict(cfg.get("geometry") or {})
    _require_positive(
        geo,
        ("guide_a_mm", "guide_b_mm", "guide_length_mm", "wall_thickness_mm"),
    )
    a = float(geo["guide_a_mm"])
    b = float(geo["guide_b_mm"])
    length = float(geo["guide_length_mm"])
    wall = float(geo["wall_thickness_mm"])
    pad = float(geo.get("air_padding_mm") or max(a, 2.0))
    mats = dict(cfg.get("materials") or {})
    conductor = mats.get("conductor") or "pec"
    air = mats.get("air") or "vacuum"
    port_cfg = dict(cfg.get("port") or {})
    port_name = port_cfg.get("name") or "LumpPort1"
    z0 = float(port_cfg.get("impedance_ohm") or 50.0)

    outer_x = a + 2 * wall
    outer_y = b + 2 * wall
    wall_len = length - wall
    if wall_len <= 0:
        raise ValueError("guide_length_mm must exceed wall_thickness_mm")
    port_z = wall + min(length * 0.2, a * 0.25)
    port_x = a * 0.4

    entities = [
        {
            "id": "back_short",
            "type": "box",
            "size": {"x": outer_x, "y": outer_y, "z": wall},
            "origin": {"x": -outer_x / 2, "y": -outer_y / 2, "z": 0.0},
            "material": conductor,
            "source": "unit_approx",
            "note": "shorting back wall",
        },
        {
            "id": "wall_left",
            "type": "box",
            "size": {"x": wall, "y": outer_y, "z": wall_len},
            "origin": {"x": -outer_x / 2, "y": -outer_y / 2, "z": wall},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "wall_right",
            "type": "box",
            "size": {"x": wall, "y": outer_y, "z": wall_len},
            "origin": {"x": a / 2, "y": -outer_y / 2, "z": wall},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "wall_bottom",
            "type": "box",
            # x limited to cavity so left/right walls share only faces, not volume.
            "size": {"x": a, "y": wall, "z": wall_len},
            "origin": {"x": -a / 2, "y": -outer_y / 2, "z": wall},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "wall_top",
            "type": "box",
            "size": {"x": a, "y": wall, "z": wall_len},
            "origin": {"x": -a / 2, "y": b / 2, "z": wall},
            "material": conductor,
            "source": "unit_approx",
        },
        {
            "id": "aperture",
            "type": "rectangle",
            "size": {"x": a, "y": b},
            "origin": {"x": -a / 2, "y": -b / 2, "z": length},
            "material": None,
            "source": "unit_approx",
            "note": "radiating aperture sheet at open end",
        },
        {
            "id": "port_sheet",
            "type": "rectangle",
            "size": {"x": port_x, "y": b},
            "origin": {"x": -port_x / 2, "y": -b / 2, "z": port_z},
            "material": None,
            "source": "unit_approx",
            "note": "cavity XY sheet spanning guide height; not buried in PEC",
        },
        {
            "id": "air_box",
            "type": "box",
            "size": {
                "x": outer_x + 2 * pad,
                "y": outer_y + 2 * pad,
                "z": length + 2 * pad,
            },
            "origin": {
                "x": -outer_x / 2 - pad,
                "y": -outer_y / 2 - pad,
                "z": -pad,
            },
            "material": air,
            "source": "unit_approx",
        },
    ]
    operations = [
        {"op": "create_box", "entity_id": "back_short"},
        {"op": "create_box", "entity_id": "wall_left"},
        {"op": "create_box", "entity_id": "wall_right"},
        {"op": "create_box", "entity_id": "wall_bottom"},
        {"op": "create_box", "entity_id": "wall_top"},
        {"op": "create_rectangle", "entity_id": "aperture"},
        {"op": "create_rectangle", "entity_id": "port_sheet"},
        {"op": "create_air_region", "entity_id": "air_box"},
        {"op": "assign_material", "entity_id": "back_short", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_left", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_right", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_bottom", "material": conductor},
        {"op": "assign_material", "entity_id": "wall_top", "material": conductor},
        {
            "op": "assign_lumped_port",
            "port_name": port_name,
            "entity_ref": "port_sheet",
            "impedance_ohm": z0,
            "integration_line": "y",
        },
        {
            "op": "assign_radiation_boundary",
            "boundary_id": "rad_1",
            "entity_ref": "air_box",
        },
    ]
    plan = build_modeling_plan(
        case_id=str(cfg.get("case_id") or "OEWGUnit"),
        design_name=str(cfg.get("design_name") or "OEWG_UnitApprox"),
        length_unit=str(cfg.get("length_unit") or "mm"),
        entities=entities,
        materials=[
            {"id": "mat_conductor", "name": conductor},
            {"id": "mat_air", "name": air},
        ],
        ports=[
            {
                "name": port_name,
                "entity_ref": "port_sheet",
                "impedance_ohm": z0,
                "integration_line": "y",
                "type": "Lumped Port",
            }
        ],
        boundaries=[{"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"}],
        operations=operations,
        missing=["full_array", "active_scanning_network"],
    )
    plan["assumptions"] = list(cfg.get("assumptions") or []) + [
        "five-box hollow OEWG proxy without boolean; not full active scanning array",
    ]
    return _finalize_partial(
        plan,
        family_id=FAMILY_OPEN_WAVEGUIDE_UNIT,
        config=cfg,
        operations=operations,
        omitted=["full_array", "active_scanning_network"],
    )


PLAN_BUILDERS = {
    FAMILY_ME_DIPOLE_UNIT: build_me_dipole_unit_approx_plan,
    FAMILY_STACKED_PATCH_UNIT: build_stacked_patch_unit_approx_plan,
    FAMILY_OPEN_WAVEGUIDE_UNIT: build_open_waveguide_unit_approx_plan,
}
