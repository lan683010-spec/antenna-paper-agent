"""Paper-driven multi-layer substrate-integrated dual-polarized ME dipole planner.

Consumes a canonical ``paper_modeling_spec_v1`` document (produced by
``antenna_agent.papers.vision_extract``) and emits a deterministic, strictly
reopen-verifiable ``ModelingPlan`` using real RF substrate materials, full-height
shorting vias, Substrate-1 meander bridges, Substrate-3 grounded strips with blind
vias, full-depth air grooves, and dual orthogonal coaxial L-shaped coupling probes.
"""

from __future__ import annotations

import math
from typing import Any

from antenna_agent.hashing import sha256_json
from antenna_agent.modeling.families import FAMILY_DUAL_POL_ME_DIPOLE_SI
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan

# Datasheet defaults used ONLY when the paper omits tan(delta) or RO4450 er.
# Every fallback is explicitly tagged as engineering_assumption in provenance.
_MATERIAL_DATASHEET_DEFAULTS: dict[str, dict[str, float]] = {
    "rogers ro4350b": {"permittivity": 3.66, "dielectric_loss_tangent": 0.0037},
    "rogers 4350": {"permittivity": 3.66, "dielectric_loss_tangent": 0.0037},
    "rogers ro4450f": {"permittivity": 3.52, "dielectric_loss_tangent": 0.0040},
    "rogers 4450": {"permittivity": 3.52, "dielectric_loss_tangent": 0.0040},
    "teflon_coax": {"permittivity": 2.1, "dielectric_loss_tangent": 0.0002},
}


def _sanitized_mat_name(raw: str) -> str:
    clean = "".join(ch if ch.isalnum() else "_" for ch in str(raw or "Dielectric"))
    while "__" in clean:
        clean = clean.replace("__", "_")
    return clean.strip("_") or "Dielectric"


def _param_value(spec: dict[str, Any], key: str, default: float | None = None) -> tuple[float, str]:
    params = spec.get("parameters") or {}
    row = params.get(key)
    if isinstance(row, dict) and row.get("value") is not None:
        return float(row["value"]), str(row.get("provenance") or "paper_explicit")
    if default is not None:
        return float(default), "engineering_assumption"
    raise ValueError(f"missing required paper parameter: {key}")


def _r(val: float) -> float:
    return round(float(val), 6)


def build_dual_pol_me_dipole_si_plan(
    spec: dict[str, Any],
    *,
    design_name: str = "DualPolMEDipole_SI",
    substrate_side_mm: float | None = None,
    coax_length_mm: float = 1.0,
    ground_thickness_mm: float = 0.035,
    include_meanders: bool = True,
    include_grounded_strips: bool = True,
    include_air_grooves: bool = True,
    air_padding_xy_mm: float = 4.0,
    air_padding_z_top_mm: float = 5.0,
    air_padding_z_bot_mm: float = 3.0,
) -> dict[str, Any]:
    """Build a real-physics dual-polarized SI-ME dipole ModelingPlan from paper_modeling_spec_v1."""
    if spec.get("schema_version") != "paper_modeling_spec_v1":
        raise ValueError("spec must have schema_version='paper_modeling_spec_v1'")

    case_id = str(spec.get("case_id") or "ME_DIPOLE_SI")
    provenance_map: dict[str, dict[str, Any]] = {}

    def getp(k: str, default: float | None = None) -> float:
        val, prov = _param_value(spec, k, default)
        provenance_map[k] = {"value": val, "provenance": prov}
        return val

    l1 = getp("l1")
    ld = getp("ld")
    w1 = getp("w1")
    ls = getp("ls")
    ws = getp("ws")
    d_pitch = getp("d")
    lp1 = getp("lp1")
    wp1 = getp("wp1")
    lp2 = getp("lp2")
    wp2 = getp("wp2")
    dp = getp("dp")
    dp1 = getp("dp1")
    dp2 = getp("dp2")
    dps = getp("dps")
    dps1 = getp("dps1")
    sd = getp("sd")

    stackup = sorted(
        list(spec.get("stackup") or []),
        key=lambda row: int(row.get("order_bottom_to_top") or 0),
    )
    if not stackup:
        raise ValueError("spec.stackup must contain at least one dielectric layer")

    # Determine standalone substrate outer size (paper Fig. 1(b) shows margin around unit cell d)
    sub_side = float(substrate_side_mm) if substrate_side_mm is not None else round(d_pitch + 3.6, 4)
    provenance_map["substrate_side_mm"] = {
        "value": sub_side,
        "provenance": "engineering_assumption",
        "note": "standalone finite substrate margin outside array pitch d",
    }

    entities: list[dict[str, Any]] = []
    operations: list[dict[str, Any]] = []
    materials_list: list[dict[str, Any]] = []
    ports: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    defined_mats: dict[str, dict[str, Any]] = {}

    def ensure_material(raw_name: str, er: float | None, tand: float | None) -> str:
        mat_id = _sanitized_mat_name(raw_name)
        key = raw_name.strip().lower()
        defaults = _MATERIAL_DATASHEET_DEFAULTS.get(key, {})
        resolved_er = float(er) if er is not None else float(defaults.get("permittivity", 3.55))
        resolved_tand = float(tand) if tand is not None else float(defaults.get("dielectric_loss_tangent", 0.004))
        if mat_id not in defined_mats:
            mat_def = {
                "name": mat_id,
                "permittivity": resolved_er,
                "dielectric_loss_tangent": resolved_tand,
                "permittivity_provenance": "paper_explicit" if er is not None else "engineering_assumption",
                "loss_tangent_provenance": "paper_explicit" if tand is not None else "engineering_assumption",
            }
            defined_mats[mat_id] = mat_def
            materials_list.append(mat_def)
            operations.append(
                {
                    "op": "define_material",
                    "name": mat_id,
                    "permittivity": resolved_er,
                    "dielectric_loss_tangent": resolved_tand,
                }
            )
        return mat_id

    # Coaxial Teflon dielectric for 50-ohm Wave Port launches
    teflon_mat = ensure_material("Teflon_Coax", 2.1, 0.0002)

    # 1. Build 5-layer dielectric stackup bottom-to-top from z = 0
    z_cursor = 0.0
    layer_z: dict[str, tuple[float, float]] = {}
    layer_entity_ids: list[str] = []
    for idx, layer in enumerate(stackup, start=1):
        thick = float(layer["thickness_mm"])
        mat_name = ensure_material(
            str(layer.get("material") or f"LayerMat_{idx}"),
            layer.get("permittivity"),
            layer.get("loss_tangent"),
        )
        lid = f"layer_{idx}_{_sanitized_mat_name(str(layer.get('layer_id') or idx)).lower()}"
        z0 = _r(z_cursor)
        z1 = _r(z_cursor + thick)
        layer_z[str(layer.get("layer_id") or idx)] = (z0, z1)
        layer_entity_ids.append(lid)
        entities.append(
            {
                "id": lid,
                "type": "box",
                "origin": {"x": _r(-sub_side / 2), "y": _r(-sub_side / 2), "z": z0},
                "size": {"x": _r(sub_side), "y": _r(sub_side), "z": _r(thick)},
                "material": mat_name,
            }
        )
        operations.append({"op": "create_box", "entity_id": lid})
        z_cursor += thick

    z_top = _r(z_cursor)
    # Identify Substrate 3 top (grounded strips) and Substrate 1 bottom (meanders + green L-probe)
    z_sub3_top = layer_z.get("Substrate 3", (0.0, float(stackup[0]["thickness_mm"])))[1]
    z_sub1_bot = layer_z.get("Substrate 1", (z_top - float(stackup[-1]["thickness_mm"]), z_top))[0]

    # 2. Subtract 4 full-depth air grooves from all dielectric layers
    r_groove_outer = d_pitch / 2.0
    r_groove_inner = r_groove_outer - ws
    if include_air_grooves and r_groove_inner > (w1 / 2.0 + ld):
        groove_specs = [
            ("groove_xp", r_groove_inner, -ls / 2.0, ws, ls),
            ("groove_xn", -r_groove_outer, -ls / 2.0, ws, ls),
            ("groove_yp", -ls / 2.0, r_groove_inner, ls, ws),
            ("groove_yn", -ls / 2.0, -r_groove_outer, ls, ws),
        ]
        # Subtract from each dielectric layer using dedicated cutters (consumed on subtract)
        for lid_idx, lid in enumerate(layer_entity_ids, start=1):
            cutter_ids: list[str] = []
            for gname, gx, gy, gsx, gsy in groove_specs:
                cid = f"{gname}_cut_l{lid_idx}"
                cutter_ids.append(cid)
                entities.append(
                    {
                        "id": cid,
                        "type": "box",
                        "origin": {"x": _r(gx), "y": _r(gy), "z": -0.01},
                        "size": {"x": _r(gsx), "y": _r(gsy), "z": _r(z_top + 0.02)},
                        "material": "vacuum",
                    }
                )
                operations.append({"op": "create_box", "entity_id": cid})
            operations.append(
                {
                    "op": "subtract",
                    "blank": lid,
                    "tools": cutter_ids,
                    "keep_originals": False,
                }
            )

    # 3. Coax feed coordinates (derived from Fig. 1(b) dashed lines aligned with l1/2 = 0.50 mm)
    r_in = dp / 2.0
    # Exact 50-ohm Teflon coaxial outer radius: Z0 = (60 / sqrt(2.1)) * ln(r_out / r_in) = 50 ohm
    r_out = _r(r_in * math.exp(50.0 * math.sqrt(2.1) / 60.0))
    r_shield = _r(r_out + 0.06)
    p1_xy = (0.0, _r(-l1 / 2.0))  # Brown V-pol probe pin at (0, -0.50)
    p2_xy = (_r(-l1 / 2.0), 0.0)  # Green H-pol probe pin at (-0.50, 0)
    provenance_map["feed_pin_coords_mm"] = {
        "Port1": list(p1_xy),
        "Port2": list(p2_xy),
        "coax_r_out_mm": r_out,
        "provenance": "derived",
        "note": "aligned with Fig. 1(b) dashed extension through l1/2 pin column; 50-ohm Teflon coax",
    }

    # 4. Ground plane (z = -ground_thickness_mm .. 0) with circular anti-pads for Port1 & Port2
    entities.append(
        {
            "id": "ground",
            "type": "box",
            "origin": {"x": _r(-sub_side / 2), "y": _r(-sub_side / 2), "z": _r(-ground_thickness_mm)},
            "size": {"x": _r(sub_side), "y": _r(sub_side), "z": _r(ground_thickness_mm)},
            "material": "pec",
        }
    )
    operations.append({"op": "create_box", "entity_id": "ground"})
    antipad_tools: list[str] = []
    for pname, (px, py) in (("p1", p1_xy), ("p2", p2_xy)):
        aid = f"antipad_{pname}"
        antipad_tools.append(aid)
        entities.append(
            {
                "id": aid,
                "type": "cylinder",
                "origin": {"x": _r(px), "y": _r(py), "z": _r(-ground_thickness_mm - 0.01)},
                "axis": "Z",
                "radius": r_out,
                "height": _r(ground_thickness_mm + 0.02),
                "material": "vacuum",
            }
        )
        operations.append({"op": "create_cylinder", "entity_id": aid})
    operations.append(
        {
            "op": "subtract",
            "blank": "ground",
            "tools": antipad_tools,
            "keep_originals": False,
        }
    )

    # 5. Four Horizontal Radiating Patches on top of Substrate 1 (z = z_top) + outer slits + meanders
    perfect_e_sheets: list[str] = []
    short_pin_ids: list[str] = []
    meander_via_ids: list[str] = []
    blind_via_ids: list[str] = []
    p_in = w1 / 2.0
    p_out = p_in + ld
    slit_w = 0.24
    slit_d = 0.24
    bridge_w = 0.20
    bridge_l = dps + dp2
    quadrants = [("q1_pp", 1, 1), ("q2_np", -1, 1), ("q3_nn", -1, -1), ("q4_pn", 1, -1)]
    for qname, sx, sy in quadrants:
        x0 = p_in if sx > 0 else -p_out
        y0 = p_in if sy > 0 else -p_out
        pid = f"patch_{qname}"
        entities.append(
            {
                "id": pid,
                "type": "rectangle",
                "origin": {"x": _r(x0), "y": _r(y0), "z": z_top},
                "size": {"x": _r(ld), "y": _r(ld)},
            }
        )
        operations.append({"op": "create_rectangle", "entity_id": pid})

        if include_meanders:
            # Cut 2 outer edge slits on each patch (outer X edge & outer Y edge)
            cx = sx * (p_in + ld / 2.0)
            cy = sy * (p_in + ld / 2.0)
            slit_x_origin = (p_out - slit_d) if sx > 0 else -p_out
            slit_y_origin = (p_out - slit_d) if sy > 0 else -p_out
            sid_x = f"slit_{qname}_x"
            sid_y = f"slit_{qname}_y"
            entities.append(
                {
                    "id": sid_x,
                    "type": "rectangle",
                    "origin": {"x": _r(slit_x_origin), "y": _r(cy - slit_w / 2.0), "z": z_top},
                    "size": {"x": _r(slit_d), "y": _r(slit_w)},
                }
            )
            entities.append(
                {
                    "id": sid_y,
                    "type": "rectangle",
                    "origin": {"x": _r(cx - slit_w / 2.0), "y": _r(slit_y_origin), "z": z_top},
                    "size": {"x": _r(slit_w), "y": _r(slit_d)},
                }
            )
            operations.append({"op": "create_rectangle", "entity_id": sid_x})
            operations.append({"op": "create_rectangle", "entity_id": sid_y})
            operations.append(
                {
                    "op": "subtract",
                    "blank": pid,
                    "tools": [sid_x, sid_y],
                    "keep_originals": False,
                }
            )
            # Under-bridge strips on bottom of Substrate 1 (z = z_sub1_bot) + pair of dp2 vias per slit
            # Outer-X slit meander bridge (runs along y)
            vx_pos = sx * (p_out - 0.14)
            bx_id = f"meander_bridge_{qname}_x"
            entities.append(
                {
                    "id": bx_id,
                    "type": "rectangle",
                    "origin": {"x": _r(vx_pos - bridge_w / 2.0), "y": _r(cy - bridge_l / 2.0), "z": z_sub1_bot},
                    "size": {"x": _r(bridge_w), "y": _r(bridge_l)},
                }
            )
            operations.append({"op": "create_rectangle", "entity_id": bx_id})
            perfect_e_sheets.append(bx_id)
            for vi, sign_v in enumerate((-1, 1), start=1):
                vid = f"meander_via_{qname}_x{vi}"
                meander_via_ids.append(vid)
                entities.append(
                    {
                        "id": vid,
                        "type": "cylinder",
                        "origin": {"x": _r(vx_pos), "y": _r(cy + sign_v * dps / 2.0), "z": z_sub1_bot},
                        "axis": "Z",
                        "radius": _r(dp2 / 2.0),
                        "height": _r(z_top - z_sub1_bot),
                        "material": "pec",
                    }
                )
                operations.append({"op": "create_cylinder", "entity_id": vid})

            # Outer-Y slit meander bridge (runs along x)
            vy_pos = sy * (p_out - 0.14)
            by_id = f"meander_bridge_{qname}_y"
            entities.append(
                {
                    "id": by_id,
                    "type": "rectangle",
                    "origin": {"x": _r(cx - bridge_l / 2.0), "y": _r(vy_pos - bridge_w / 2.0), "z": z_sub1_bot},
                    "size": {"x": _r(bridge_l), "y": _r(bridge_w)},
                }
            )
            operations.append({"op": "create_rectangle", "entity_id": by_id})
            perfect_e_sheets.append(by_id)
            for vi, sign_v in enumerate((-1, 1), start=1):
                vid = f"meander_via_{qname}_y{vi}"
                meander_via_ids.append(vid)
                entities.append(
                    {
                        "id": vid,
                        "type": "cylinder",
                        "origin": {"x": _r(cx + sign_v * dps / 2.0), "y": _r(vy_pos), "z": z_sub1_bot},
                        "axis": "Z",
                        "radius": _r(dp2 / 2.0),
                        "height": _r(z_top - z_sub1_bot),
                        "material": "pec",
                    }
                )
                operations.append({"op": "create_cylinder", "entity_id": vid})

        perfect_e_sheets.append(pid)

        # 6. Three full-height metallic shorting pins per patch (z = 0 -> z_top, diameter dp1)
        pin_coords = [
            (sx * (l1 / 2.0), sy * (l1 / 2.0)),
            (sx * (l1 / 2.0 + dps1), sy * (l1 / 2.0)),
            (sx * (l1 / 2.0), sy * (l1 / 2.0 + dps1)),
        ]
        for idx_p, (px, py) in enumerate(pin_coords, start=1):
            spid = f"short_pin_{qname}_{idx_p}"
            short_pin_ids.append(spid)
            entities.append(
                {
                    "id": spid,
                    "type": "cylinder",
                    "origin": {"x": _r(px), "y": _r(py), "z": 0.0},
                    "axis": "Z",
                    "radius": _r(dp1 / 2.0),
                    "height": z_top,
                    "material": "pec",
                }
            )
            operations.append({"op": "create_cylinder", "entity_id": spid})

    # 7. Grounded strips on top of Substrate 3 (z = z_sub3_top) + blind vias through Substrate 3
    if include_grounded_strips:
        strip_w = 0.28
        strip_outer = d_pitch / 2.0 - sd  # 2.20 - 0.45 = 1.75 mm
        strip_center = strip_outer - strip_w / 2.0  # 1.61 mm
        strip_specs = [
            ("gstrip_xp", strip_outer - strip_w, -d_pitch / 2.0, strip_w, d_pitch),
            ("gstrip_xn", -strip_outer, -d_pitch / 2.0, strip_w, d_pitch),
            ("gstrip_yp", -d_pitch / 2.0, strip_outer - strip_w, d_pitch, strip_w),
            ("gstrip_yn", -d_pitch / 2.0, -strip_outer, d_pitch, strip_w),
        ]
        for sname, sx0, sy0, swx, swy in strip_specs:
            entities.append(
                {
                    "id": sname,
                    "type": "rectangle",
                    "origin": {"x": _r(sx0), "y": _r(sy0), "z": z_sub3_top},
                    "size": {"x": _r(swx), "y": _r(swy)},
                }
            )
            operations.append({"op": "create_rectangle", "entity_id": sname})
        # Unite the 4 overlapping strips into one clean #-frame Perfect E sheet
        operations.append(
            {
                "op": "unite",
                "entities": ["gstrip_xp", "gstrip_xn", "gstrip_yp", "gstrip_yn"],
                "keep_originals": False,
            }
        )
        perfect_e_sheets.append("gstrip_xp")

        # 5 blind vias per side along the #-frame (16 unique positions, diameter dp2)
        offsets = [-strip_center, -strip_center / 2.0, 0.0, strip_center / 2.0, strip_center]
        blind_coords: set[tuple[float, float]] = set()
        for off in offsets:
            blind_coords.add((_r(strip_center), _r(off)))
            blind_coords.add((_r(-strip_center), _r(off)))
            blind_coords.add((_r(off), _r(strip_center)))
            blind_coords.add((_r(off), _r(-strip_center)))
        for bidx, (bx, by) in enumerate(sorted(blind_coords), start=1):
            bid = f"blind_via_{bidx:02d}"
            blind_via_ids.append(bid)
            entities.append(
                {
                    "id": bid,
                    "type": "cylinder",
                    "origin": {"x": bx, "y": by, "z": 0.0},
                    "axis": "Z",
                    "radius": _r(dp2 / 2.0),
                    "height": z_sub3_top,
                    "material": "pec",
                }
            )
            operations.append({"op": "create_cylinder", "entity_id": bid})

    # 8. Two Orthogonal L-Shaped Probes + 50-ohm Coaxial Wave Port Launches
    z_port = _r(-coax_length_mm)
    # Port 1 (V-pol, brown): vertical pin z = z_port -> z_top, horizontal arm along +y on z = z_top
    p1x, p1y = p1_xy
    entities.append(
        {
            "id": "probe1_pin",
            "type": "cylinder",
            "origin": {"x": p1x, "y": p1y, "z": z_port},
            "axis": "Z",
            "radius": _r(r_in),
            "height": _r(z_top - z_port),
            "material": "pec",
        }
    )
    operations.append({"op": "create_cylinder", "entity_id": "probe1_pin"})
    entities.append(
        {
            "id": "probe1_arm",
            "type": "rectangle",
            "origin": {"x": _r(p1x - wp2 / 2.0), "y": _r(p1y - r_in), "z": z_top},
            "size": {"x": _r(wp2), "y": _r(lp1 + r_in)},
        }
    )
    operations.append({"op": "create_rectangle", "entity_id": "probe1_arm"})
    perfect_e_sheets.append("probe1_arm")

    # Port 2 (H-pol, green): vertical pin z = z_port -> z_sub1_bot, horizontal arm along +x on z = z_sub1_bot
    p2x, p2y = p2_xy
    entities.append(
        {
            "id": "probe2_pin",
            "type": "cylinder",
            "origin": {"x": p2x, "y": p2y, "z": z_port},
            "axis": "Z",
            "radius": _r(r_in),
            "height": _r(z_sub1_bot - z_port),
            "material": "pec",
        }
    )
    operations.append({"op": "create_cylinder", "entity_id": "probe2_pin"})
    entities.append(
        {
            "id": "probe2_arm",
            "type": "rectangle",
            "origin": {"x": _r(p2x - r_in), "y": _r(p2y - wp1 / 2.0), "z": z_sub1_bot},
            "size": {"x": _r(lp2 + r_in), "y": _r(wp1)},
        }
    )
    operations.append({"op": "create_rectangle", "entity_id": "probe2_arm"})
    perfect_e_sheets.append("probe2_arm")

    # Drill clean conformal via/pin holes through every dielectric layer (keep_originals=True)
    # so zero solid-to-solid intersections exist even with HFSS Material Override disabled.
    for idx_l, (layer, lid) in enumerate(zip(stackup, layer_entity_ids)):
        z0, z1 = layer_z[str(layer.get("layer_id") or (idx_l + 1))]
        tools_for_layer: list[str] = list(short_pin_ids) + ["probe1_pin"]
        if z0 < z_sub1_bot - 1e-6:
            tools_for_layer.append("probe2_pin")
        if z0 < z_sub3_top - 1e-6 and blind_via_ids:
            tools_for_layer.extend(blind_via_ids)
        if z1 > z_sub1_bot + 1e-6 and meander_via_ids:
            tools_for_layer.extend(meander_via_ids)
        operations.append(
            {
                "op": "subtract",
                "blank": lid,
                "tools": tools_for_layer,
                "keep_originals": True,
            }
        )

    # Assign single Perfect E boundary to all 2D conductor sheets
    boundaries.append({"id": "pe_conductors", "type": "Perfect E", "entity_ref": list(perfect_e_sheets)})
    operations.append(
        {
            "op": "assign_perfect_e",
            "boundary_id": "pe_conductors",
            "entity_refs": list(perfect_e_sheets),
        }
    )

    # Coaxial dielectric, shared PEC coax housing block (avoids thin-wall overlap between adjacent ports),
    # shared PEC back-cap, and Wave Ports for Port1 & Port2
    cap_thick = 0.20
    hx0, hx1 = _r(min(p1x, p2x) - r_out - 0.35), _r(max(p1x, p2x) + r_out + 0.35)
    hy0, hy1 = _r(min(p1y, p2y) - r_out - 0.35), _r(max(p1y, p2y) + r_out + 0.35)
    entities.append(
        {
            "id": "coax_housing",
            "type": "box",
            "origin": {"x": hx0, "y": hy0, "z": z_port},
            "size": {"x": _r(hx1 - hx0), "y": _r(hy1 - hy0), "z": _r(-ground_thickness_mm - z_port)},
            "material": "pec",
        }
    )
    operations.append({"op": "create_box", "entity_id": "coax_housing"})
    housing_cuts: list[str] = []
    for tag, (px, py) in (("p1", p1_xy), ("p2", p2_xy)):
        hcut = f"coax_housing_cut_{tag}"
        housing_cuts.append(hcut)
        entities.append(
            {
                "id": hcut,
                "type": "cylinder",
                "origin": {"x": px, "y": py, "z": _r(z_port - 0.01)},
                "axis": "Z",
                "radius": r_out,
                "height": _r(-ground_thickness_mm - z_port + 0.02),
                "material": "vacuum",
            }
        )
        operations.append({"op": "create_cylinder", "entity_id": hcut})
    operations.append(
        {
            "op": "subtract",
            "blank": "coax_housing",
            "tools": housing_cuts,
            "keep_originals": False,
        }
    )

    # Shared PEC back-cap below z = z_port closing both wave port faces cleanly
    entities.append(
        {
            "id": "coax_cap",
            "type": "box",
            "origin": {"x": hx0, "y": hy0, "z": _r(z_port - cap_thick)},
            "size": {"x": _r(hx1 - hx0), "y": _r(hy1 - hy0), "z": cap_thick},
            "material": "pec",
        }
    )
    operations.append({"op": "create_box", "entity_id": "coax_cap"})

    for port_name, tag, (px, py) in (("Port1", "p1", p1_xy), ("Port2", "p2", p2_xy)):
        diel_id = f"coax_diel_{tag}"
        diel_inner_cut = f"coax_diel_cut_{tag}"
        sheet_id = f"port_sheet_{tag}"

        # Coax Teflon ring (r_in .. r_out, z = z_port .. 0)
        entities.append(
            {
                "id": diel_id,
                "type": "cylinder",
                "origin": {"x": px, "y": py, "z": z_port},
                "axis": "Z",
                "radius": r_out,
                "height": _r(-z_port),
                "material": teflon_mat,
            }
        )
        entities.append(
            {
                "id": diel_inner_cut,
                "type": "cylinder",
                "origin": {"x": px, "y": py, "z": _r(z_port - 0.01)},
                "axis": "Z",
                "radius": _r(r_in),
                "height": _r(-z_port + 0.02),
                "material": "vacuum",
            }
        )
        operations.append({"op": "create_cylinder", "entity_id": diel_id})
        operations.append({"op": "create_cylinder", "entity_id": diel_inner_cut})
        operations.append({"op": "subtract", "blank": diel_id, "tools": [diel_inner_cut], "keep_originals": False})

        # Circular wave port sheet at z = z_port (radius r_out, backed by coax_cap PEC)
        entities.append(
            {
                "id": sheet_id,
                "type": "circle",
                "origin": {"x": px, "y": py, "z": z_port},
                "axis": "Z",
                "radius": r_out,
            }
        )
        operations.append({"op": "create_circle", "entity_id": sheet_id})
        ports.append(
            {
                "name": port_name,
                "type": "Wave Port",
                "entity_ref": sheet_id,
                "impedance_ohm": 50.0,
                "deembed": coax_length_mm,
            }
        )
        operations.append(
            {
                "op": "assign_wave_port",
                "port_name": port_name,
                "entity_ref": sheet_id,
                "impedance_ohm": 50.0,
                "deembed": coax_length_mm,
            }
        )

    # 9. Radiation Air Box
    air_x = _r(sub_side + 2.0 * air_padding_xy_mm)
    air_z_min = _r(z_port - cap_thick - air_padding_z_bot_mm)
    air_z_max = _r(z_top + air_padding_z_top_mm)
    entities.append(
        {
            "id": "air_box",
            "type": "air_region",
            "origin": {"x": _r(-air_x / 2.0), "y": _r(-air_x / 2.0), "z": air_z_min},
            "size": {"x": air_x, "y": air_x, "z": _r(air_z_max - air_z_min)},
            "material": "vacuum",
        }
    )
    operations.append({"op": "create_air_region", "entity_id": "air_box"})
    boundaries.append({"id": "rad_1", "type": "Radiation", "entity_ref": "air_box"})
    operations.append({"op": "assign_radiation_boundary", "boundary_id": "rad_1", "entity_ref": "air_box"})

    plan = build_modeling_plan(
        case_id=case_id,
        design_name=design_name,
        length_unit="mm",
        entities=entities,
        materials=materials_list,
        ports=ports,
        boundaries=boundaries,
        operations=operations,
    )
    plan["family_id"] = FAMILY_DUAL_POL_ME_DIPOLE_SI
    plan["source_kind"] = "paper_modeling_spec_v1"
    plan["paper_explicit"] = False  # Honest: Table I + stackup are paper_explicit, margins/tan_d are assumptions
    plan["spec_sha256"] = sha256_json(spec, compact=True)
    plan["config_hash"] = sha256_json(
        {
            "spec_sha256": plan["spec_sha256"],
            "design_name": design_name,
            "substrate_side_mm": sub_side,
            "coax_length_mm": coax_length_mm,
            "include_meanders": include_meanders,
            "include_grounded_strips": include_grounded_strips,
            "include_air_grooves": include_air_grooves,
        },
        compact=True,
    )
    plan["parameter_provenance"] = provenance_map
    plan["assumptions"] = [
        "Table I 16/16 geometry dimensions and 5-layer thicknesses are paper_explicit",
        "RO4350B tan_d=0.0037 and RO4450F er=3.52/tan_d=0.004 are Rogers datasheet assumptions",
        f"Standalone element substrate footprint={sub_side} mm and 50-ohm Teflon coax launch (L={coax_length_mm} mm)",
    ]
    return attach_plan_digest(plan)
