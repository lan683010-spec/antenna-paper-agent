"""Probe-fed microstrip patch ModelingPlan factory (partial; no SRR/switches)."""

from __future__ import annotations

from typing import Any

from antenna_agent.hashing import sha256_json

from antenna_agent.modeling.families import BUILDER_OPERATIONS, FAMILY_MICROSTRIP_PROBE_PATCH
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan


FROZEN_PATCH_CASES = frozenset({"C02", "EngineeringDemo"})


def _config_hash(config: dict[str, Any]) -> str:
    return sha256_json(config, compact=False)


def build_microstrip_probe_patch_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Build a box-approx probe-fed patch plan from explicit geometry.

    Never invents missing substrate height. Never includes SRR or switches.
    """
    cfg = dict(config)
    if cfg.get("case_id") not in FROZEN_PATCH_CASES:
        from antenna_agent.modeling.dispatcher import build_plan_from_spec

        return build_plan_from_spec(cfg)
    geo = dict(cfg.get("geometry") or {})
    missing = [
        k
        for k in ("patch_side_mm", "substrate_height_mm", "substrate_side_mm")
        if geo.get(k) is None
    ]
    if missing:
        raise ValueError(f"patch geometry missing required keys: {missing}")

    side = float(geo["patch_side_mm"])
    h_sub = float(geo["substrate_height_mm"])
    sub_side = float(geo["substrate_side_mm"])
    gnd_side = float(geo.get("ground_side_mm") or sub_side)
    probe = float(geo.get("probe_size_mm") or 0.5)
    probe_off = float(geo.get("probe_offset_mm") or 0.0)
    pad = float(geo.get("air_padding_mm") or 10.0)
    if min(side, h_sub, sub_side, gnd_side, probe, pad) <= 0:
        raise ValueError("patch geometry dimensions must be positive")

    mats = dict(cfg.get("materials") or {})
    conductor = mats.get("conductor") or "pec"
    dielectric = mats.get("substrate") or "FR4_epoxy"
    air = mats.get("air") or "vacuum"
    port_cfg = dict(cfg.get("port") or {})
    port_name = port_cfg.get("name") or "LumpPort1"
    z0 = float(port_cfg.get("impedance_ohm") or 50.0)

    half_sub = sub_side / 2
    half_patch = side / 2
    half_gnd = gnd_side / 2
    entities = [
        {
            "id": "ground",
            "type": "box",
            "size": {"x": gnd_side, "y": gnd_side, "z": 0.035},
            "origin": {"x": -half_gnd, "y": -half_gnd, "z": -0.035},
            "material": conductor,
            "source": "partial_patch_factory",
        },
        {
            "id": "substrate",
            "type": "box",
            "size": {"x": sub_side, "y": sub_side, "z": h_sub},
            "origin": {"x": -half_sub, "y": -half_sub, "z": 0.0},
            "material": dielectric,
            "source": "partial_patch_factory",
        },
        {
            "id": "patch",
            "type": "box",
            "size": {"x": side, "y": side, "z": 0.035},
            "origin": {"x": -half_patch, "y": -half_patch, "z": h_sub},
            "material": conductor,
            "source": "paper_explicit_text" if cfg.get("paper_dims") else "config",
        },
        {
            "id": "probe",
            "type": "box",
            "size": {"x": probe, "y": probe, "z": h_sub},
            "origin": {
                "x": probe_off - probe / 2,
                "y": 0.0,
                "z": 0.0,
            },
            "material": conductor,
            "source": "engineering_assumption",
            "note": "box approx of coaxial probe in +Y; not paper-exact",
        },
        {
            "id": "port_sheet",
            "type": "rectangle",
            "size": {"x": probe, "z": h_sub},
            "origin": {
                "x": probe_off - probe / 2,
                "y": 0.0,
                "z": 0.0,
            },
            "material": None,
            "source": "engineering_assumption",
            "note": "XZ sheet on probe -Y face; integration along z",
        },
        {
            "id": "air_box",
            "type": "box",
            "size": {
                "x": sub_side + 2 * pad,
                "y": sub_side + 2 * pad,
                "z": h_sub + 2 * pad,
            },
            "origin": {
                "x": -half_sub - pad,
                "y": -half_sub - pad,
                "z": -pad,
            },
            "material": air,
            "source": "engineering_assumption",
        },
    ]
    materials = [
        {"id": "mat_conductor", "name": conductor},
        {"id": "mat_substrate", "name": dielectric},
        {"id": "mat_air", "name": air},
    ]
    ports = [
        {
            "name": port_name,
            "entity_ref": "port_sheet",
            "impedance_ohm": z0,
            "integration_line": "z",
            "type": "Lumped Port",
        }
    ]
    boundaries = [
        {"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"},
    ]
    operations = [
        {"op": "create_box", "entity_id": "ground"},
        {"op": "create_box", "entity_id": "substrate"},
        {"op": "create_box", "entity_id": "patch"},
        {"op": "create_box", "entity_id": "probe"},
        {"op": "create_rectangle", "entity_id": "port_sheet"},
        {"op": "create_air_region", "entity_id": "air_box"},
        {"op": "assign_material", "entity_id": "ground", "material": conductor},
        {"op": "assign_material", "entity_id": "substrate", "material": dielectric},
        {"op": "assign_material", "entity_id": "patch", "material": conductor},
        {"op": "assign_material", "entity_id": "probe", "material": conductor},
        {
            "op": "assign_lumped_port",
            "port_name": port_name,
            "entity_ref": "port_sheet",
            "impedance_ohm": z0,
            "integration_line": "z",
        },
        {
            "op": "assign_radiation_boundary",
            "boundary_id": "rad_1",
            "entity_ref": "air_box",
        },
    ]
    plan = build_modeling_plan(
        case_id=cfg["case_id"],
        design_name=str(cfg.get("design_name") or "C02_PartialPatch"),
        length_unit=str(cfg.get("length_unit") or "mm"),
        entities=entities,
        materials=materials,
        ports=ports,
        boundaries=boundaries,
        operations=operations,
        missing=[
            "srr_geometry",
            "switch_geometry",
            "substrate_epsilon_r_unconfirmed",
        ],
    )
    plan["family_id"] = FAMILY_MICROSTRIP_PROBE_PATCH
    plan["project_name"] = cfg.get("project_name") or "C02_partial_patch"
    plan["config_hash"] = _config_hash(cfg)
    plan["assumptions"] = list(cfg.get("assumptions") or []) + [
        "partial microstrip probe-fed patch only",
        "SRR rings and switching devices intentionally omitted",
        "not a complete C02 paper reproduction",
    ]
    plan["source_kind"] = "partial_patch_config"
    plan["paper_explicit"] = bool(cfg.get("paper_dims"))
    plan["partial_structure"] = True
    plan["acknowledge_partial_patch"] = bool(
        cfg.get("acknowledge_partial_patch") is True
    )
    plan["omitted_structures"] = ["srr", "switches"]
    plan["reproduction_complete"] = False
    plan["geometry"] = geo
    # Keep SRR/switch gaps out of plan.missing so partial builder can execute;
    # reproduction_complete stays false and omitted_structures documents the gap.
    plan["gaps"] = list(plan.get("missing") or [])
    plan["missing"] = []
    validation = validate_modeling_plan(plan)
    unsupported = [
        op.get("op") for op in operations if op.get("op") not in BUILDER_OPERATIONS
    ]
    validation["supported_by_builder"] = not unsupported
    validation["unsupported_operations"] = unsupported
    validation["executable"] = bool(
        validation.get("structure_valid")
        and validation.get("information_complete")
        and validation.get("supported_by_builder")
        and plan["acknowledge_partial_patch"]
    )
    validation["partial_ok"] = plan["acknowledge_partial_patch"]
    validation["reproduction_complete"] = False
    plan["validation"] = validation
    plan["geometry_created"] = False
    plan["saved"] = False
    plan["notes"] = list(plan.get("assumptions") or [])
    return attach_plan_digest(plan)
