"""Center-fed straight dipole ModelingPlan factory (synthetic EngineeringDemo)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.hashing import sha256_json
from antenna_agent.modeling.families import BUILDER_OPERATIONS, FAMILY_CENTER_FED_DIPOLE
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan


DEFAULT_ENGINEERING_DEMO = {
    "case_id": "EngineeringDemo",
    "family_id": FAMILY_CENTER_FED_DIPOLE,
    "design_name": "DipoleDemo",
    "project_name": "EngineeringDemo_dipole",
    "length_unit": "mm",
    "assumptions": [
        "Engineering dimensions for builder validation only",
        "Not paper-extracted; not C01/C02 reproduction evidence",
    ],
    "geometry": {
        "arm_length": 30.0,
        "arm_width": 2.0,
        "arm_thickness": 0.2,
        "feed_gap": 1.0,
        "port_width": 2.0,
        "air_padding": 20.0,
    },
    "materials": {
        "conductor": "pec",
        "air": "vacuum",
    },
    "port": {
        "name": "LumpPort1",
        "impedance_ohm": 50.0,
        # Feed gap spans x between arms; XY port sheet → integration along x.
        "integration_line": "x",
    },
}


def load_dipole_config(
    path: Path | None = None,
    *,
    merge_defaults: bool = True,
) -> dict[str, Any]:
    """Load dipole config.

    ``merge_defaults=True`` is only for explicitly authorized EngineeringDemo
    synthetic samples. Other cases must pass ``merge_defaults=False`` so missing
    dimensions stay missing instead of being filled from the demo template.
    """
    if path is None:
        if not merge_defaults:
            raise ValueError("path required when merge_defaults is False")
        return dict(DEFAULT_ENGINEERING_DEMO)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("dipole config must be an object")
    if not merge_defaults:
        return dict(data)
    merged = dict(DEFAULT_ENGINEERING_DEMO)
    merged.update(data)
    if "geometry" in data:
        geo = dict(DEFAULT_ENGINEERING_DEMO["geometry"])
        geo.update(data["geometry"] or {})
        merged["geometry"] = geo
    return merged


def config_hash(config: dict[str, Any]) -> str:
    return sha256_json(config, compact=False)


def build_center_fed_dipole_plan(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_ENGINEERING_DEMO if config is None else config)
    geo = cfg["geometry"]
    arm_l = float(geo["arm_length"])
    arm_w = float(geo["arm_width"])
    arm_t = float(geo["arm_thickness"])
    gap = float(geo["feed_gap"])
    port_w = float(geo["port_width"])
    pad = float(geo["air_padding"])
    conductor = cfg["materials"]["conductor"]
    air = cfg["materials"]["air"]
    total_span = 2 * arm_l + gap

    entities = [
        {
            "id": "arm_pos",
            "type": "box",
            "size": {"x": arm_l, "y": arm_w, "z": arm_t},
            "origin": {"x": gap / 2, "y": -arm_w / 2, "z": -arm_t / 2},
            "material": conductor,
            "source": "engineering_assumption",
        },
        {
            "id": "arm_neg",
            "type": "box",
            "size": {"x": arm_l, "y": arm_w, "z": arm_t},
            "origin": {"x": -gap / 2 - arm_l, "y": -arm_w / 2, "z": -arm_t / 2},
            "material": conductor,
            "source": "engineering_assumption",
        },
        {
            "id": "feed_gap",
            "type": "gap_region",
            "size": {"x": gap, "y": arm_w, "z": arm_t},
            "origin": {"x": -gap / 2, "y": -arm_w / 2, "z": -arm_t / 2},
            "material": air,
            "source": "engineering_assumption",
            "note": "Finite feed gap between arms; not a paper dimension",
        },
        {
            "id": "port_sheet",
            "type": "rectangle",
            "size": {"x": gap, "y": port_w},
            "origin": {"x": -gap / 2, "y": -port_w / 2, "z": 0.0},
            "material": None,
            "source": "engineering_assumption",
            "note": "Sheet in XY; thickness axis omitted on purpose",
        },
        {
            "id": "air_box",
            "type": "box",
            "size": {
                "x": total_span + 2 * pad,
                "y": arm_w + 2 * pad,
                "z": arm_t + 2 * pad,
            },
            "origin": {
                "x": -total_span / 2 - pad,
                "y": -arm_w / 2 - pad,
                "z": -arm_t / 2 - pad,
            },
            "material": air,
            "source": "engineering_assumption",
        },
    ]
    materials = [
        {"id": "mat_conductor", "name": conductor},
        {"id": "mat_air", "name": air},
    ]
    ports = [
        {
            "name": cfg["port"]["name"],
            "entity_ref": "port_sheet",
            "impedance_ohm": cfg["port"]["impedance_ohm"],
            "integration_line": cfg["port"]["integration_line"],
            "type": "Lumped Port",
        }
    ]
    boundaries = [
        {
            "id": "rad_1",
            "type": "Radiation",
            "entity_ref": "air_box",
        }
    ]
    operations = [
        {"op": "create_box", "entity_id": "arm_pos"},
        {"op": "create_box", "entity_id": "arm_neg"},
        {"op": "create_box", "entity_id": "feed_gap"},
        {"op": "create_rectangle", "entity_id": "port_sheet"},
        {"op": "create_air_region", "entity_id": "air_box"},
        {"op": "assign_material", "entity_id": "arm_pos", "material": conductor},
        {"op": "assign_material", "entity_id": "arm_neg", "material": conductor},
        {
            "op": "assign_lumped_port",
            "port_name": cfg["port"]["name"],
            "entity_ref": "port_sheet",
            "impedance_ohm": cfg["port"]["impedance_ohm"],
            "integration_line": cfg["port"]["integration_line"],
        },
        {
            "op": "assign_radiation_boundary",
            "boundary_id": "rad_1",
            "entity_ref": "air_box",
        },
    ]
    plan = build_modeling_plan(
        case_id=str(cfg["case_id"]),
        design_name=str(cfg["design_name"]),
        length_unit=str(cfg["length_unit"]),
        entities=entities,
        materials=materials,
        ports=ports,
        boundaries=boundaries,
        operations=operations,
        missing=[],
    )
    plan["family_id"] = FAMILY_CENTER_FED_DIPOLE
    plan["project_name"] = cfg["project_name"]
    plan["config_hash"] = config_hash(cfg)
    plan["assumptions"] = list(cfg.get("assumptions") or [])
    plan["source_kind"] = "engineering_demo_config"
    plan["paper_explicit"] = False
    validation = validate_modeling_plan(plan)
    # Builder support is separate from schema structure validity.
    unsupported = [
        op.get("op")
        for op in operations
        if op.get("op") not in BUILDER_OPERATIONS
    ]
    validation["supported_by_builder"] = not unsupported
    validation["unsupported_operations"] = unsupported
    validation["executable"] = bool(
        validation.get("structure_valid")
        and validation.get("information_complete")
        and validation.get("supported_by_builder")
    )
    plan["validation"] = validation
    plan["geometry_created"] = False
    plan["saved"] = False
    plan["reopened"] = False
    plan["hfss_solved"] = False
    return attach_plan_digest(plan)
