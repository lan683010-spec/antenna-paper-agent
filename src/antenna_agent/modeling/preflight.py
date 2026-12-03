"""Pure static checks for geometry and AEDT syntax before solver startup."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from antenna_agent.modeling.aedt_expression import LENGTH_MM, expression_tree, resolve_variables
from antenna_agent.modeling.universal_geometry import (
    GEOMETRY_OPS, Bounds, axis_index, conductor_intersects_box, entity_bounds, envelope,
    finite, geometry_effect, positive_overlap,
)

C_MM_GHZ = 299.792458
TOL = 1e-8
METALS = {"pec", "perfect conductor", "perfectconductor", "copper", "cu", "aluminum",
          "aluminium", "gold", "silver", "brass", "steel", "stainless_steel", "nickel", "metal"}
VACUUM = {"", "air", "vacuum"}
SHEET_TYPES = {"rectangle", "circle", "resistor_sheet", "polyline", "equation_surface"}


def _as_names(value):
    return [value] if isinstance(value, str) else value or []


def _fold_geometry(plan):
    entities = {e["id"]: dict(e) for e in plan.get("entities") or []}
    declared = {key: entity_bounds(e, hints=False) for key, e in entities.items()}
    boxes = declared.copy()
    drilled = {}
    for op in plan.get("operations") or []:
        kind = op.get("op")
        key = op.get("entity_id") or op.get("entity_ref")
        if kind == "subtract":
            blanks = _as_names(op.get("blank"))
            tools = _as_names(op.get("tools") or op.get("tool_list"))
            for blank in blanks:
                drilled.setdefault(blank, {}).update({t: boxes.get(t) for t in tools})
            if not op.get("keep_originals"):
                for tool in tools:
                    boxes.pop(tool, None)
        elif kind == "unite":
            names = _as_names(op.get("entities") or op.get("assignment"))
            if names:
                stocks = [boxes.get(n) for n in names]
                boxes[names[0]] = envelope(p for b in stocks for p in b) if all(stocks) else None
                entities[names[0]]["_union"] = True
                if not op.get("keep_originals"):
                    for name in names[1:]:
                        boxes.pop(name, None)
        elif kind == "thicken_sheet" and boxes.get(key):
            base = boxes[key]
            axis = op.get("normal_axis") or entities[key].get("normal_axis")
            axis = axis_index(axis) if axis else next((i for i in range(3) if base[0][i] == base[1][i]), 2)
            thickness = float(op.get("thickness", entities[key].get("thickness")))
            lo, hi = map(list, base)
            lo[axis] -= thickness / 2 if op.get("both_sides") else 0
            hi[axis] += thickness / 2 if op.get("both_sides") else thickness
            boxes[key] = tuple(lo), tuple(hi)
            entities[key]["_thickened"] = True
        elif kind == "assign_material" and key in entities:
            entities[key]["material"] = op.get("material")
        elif kind in GEOMETRY_OPS:
            removed, changed = geometry_effect(op, boxes)
            for name, bounds in changed.items():
                boxes[name] = bounds
                entities[name]["_transformed"] = kind
            for name in removed:
                boxes.pop(name, None)
        elif key in entities and entities[key].get("expected_origin") is not None:
            boxes[key] = entity_bounds(entities[key])
    return entities, boxes, drilled


def _plane_pair(a, b):
    for axis in range(3):
        if abs(a[0][axis] - a[1][axis]) <= TOL and abs(b[0][axis] - b[1][axis]) <= TOL:
            if abs(a[0][axis] - b[0][axis]) <= TOL:
                return axis
    return None


def _port_shape(port, entities, boxes):
    ref = port.get("entity_ref")
    bounds = boxes.get(ref)
    entity = entities.get(ref, {})
    if bounds and port.get("face") in {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"}:
        face = port["face"]
        axis = axis_index(face[0])
        lo, hi = map(list, bounds)
        lo[axis] = hi[axis] = bounds[int(face.endswith("max"))][axis]
        return (tuple(lo), tuple(hi)), {}
    if bounds and entity.get("type") in SHEET_TYPES and not entity.get("_thickened"):
        return bounds, entity
    return None, {}


def _sheets_overlap(a, b, ea, eb):
    ax = _plane_pair(a, b)
    if ax is None:
        return False
    plane = [i for i in range(3) if i != ax]
    if not positive_overlap(a, b, plane):
        return False
    circles = [e.get("type") == "circle" for e in (ea, eb)]
    if all(circles):
        d2 = sum(((a[0][i] + a[1][i] - b[0][i] - b[1][i]) / 2) ** 2 for i in plane)
        return d2 < (float(ea["radius"]) + float(eb["radius"])) ** 2 - TOL**2
    if any(circles):
        circle, rect, radius = (a, b, ea["radius"]) if circles[0] else (b, a, eb["radius"])
        mid = [(circle[0][i] + circle[1][i]) / 2 for i in range(3)]
        return sum(max(rect[0][i] - mid[i], mid[i] - rect[1][i], 0) ** 2 for i in plane) < float(radius) ** 2
    return True


def _contains(outer: Bounds, inner: Bounds, *, strict=False):
    tol = -TOL if strict else TOL
    return all(outer[0][i] - tol <= inner[0][i] <= inner[1][i] <= outer[1][i] + tol for i in range(3))


def _electrical_materials(plan):
    conductive = set(METALS)
    for material in plan.get("materials") or []:
        if finite(material.get("conductivity")) and material["conductivity"] > 0:
            conductive.add(str(material.get("name", "")).lower())
    return conductive


def preflight_check_modeling_plan(plan: dict[str, Any], *, f0_ghz: float | None = None) -> dict[str, Any]:
    """Verify nominal geometry, recording unsupported geometry as an advisory."""
    errors, warnings = [], []
    checks: dict[str, Any] = {"overlapping_port_sheets": [], "undrilled_intersections": [],
                             "out_of_air_region": [], "invalid_variables": [], "pec_buried_ports": [],
                             "unknown_bounds": [], "minimum_air_padding_mm": None}
    unit = plan.get("length_unit", "mm")
    factor = LENGTH_MM.get(unit)
    variables = plan.get("variables") or {}
    if not isinstance(variables, dict):
        checks["invalid_variables"].append("variables must be an object")
        variables = {}
    variables = dict(variables)
    for op in plan.get("operations") or []:
        if op.get("op") == "set_design_variable":
            variables[op.get("name")] = op.get("expression")
    if factor is None:
        errors.append(f"invalid length unit {unit!r}")
    for name, expression in variables.items():
        try:
            expression_tree(expression)
        except (ValueError, OverflowError) as exc:
            checks["invalid_variables"].append(f"{name}: {exc}")
    if variables and not checks["invalid_variables"] and factor is not None:
        try:
            resolve_variables(variables, length_unit=unit)
        except (ValueError, OverflowError, RecursionError) as exc:
            checks["invalid_variables"].append(str(exc))
    errors.extend(f"design variable {msg}" for msg in checks["invalid_variables"])
    try:
        entities, boxes, drilled = _fold_geometry(plan)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return {"ok": False, "errors": [*errors, f"invalid geometry operation: {exc}"],
                "warnings": warnings, "checks": checks}
    port_shapes = [(p, *_port_shape(p, entities, boxes)) for p in plan.get("ports") or []]
    for (p, a, ea), (q, b, eb) in combinations(port_shapes, 2):
        if a and b and _sheets_overlap(a, b, ea, eb):
            pair = [p.get("name"), q.get("name")]
            checks["overlapping_port_sheets"].append(pair)
            errors.append(f"overlapping port sheets: {pair[0]} and {pair[1]}")

    conductive = _electrical_materials(plan)
    material = {k: str(e.get("material") or "").lower() for k, e in entities.items()}
    solids = {k: b for k, b in boxes.items() if b and all(y - x > TOL for x, y in zip(*b))}
    metals = {k: b for k, b in solids.items() if material[k] in conductive and
              (entities[k]["type"] in {"box", "cylinder"} or entities[k].get("_thickened"))}
    dielectrics = {k: b for k, b in solids.items() if material[k] not in conductive | VACUUM and entities[k]["type"] == "box"}
    for name, b in metals.items():
        for dielectric, d in dielectrics.items():
            if not conductor_intersects_box(entities[name], b, d):
                continue
            drill = drilled.get(dielectric, {}).get(name)
            if drill and _contains(drill, b):
                continue
            checks["undrilled_intersections"].append([name, dielectric])
            errors.append(f"undrilled conductor/dielectric intersection: {name} in {dielectric}")
    for port, b, _ in port_shapes:
        if b is None:
            continue
        for name, m in metals.items():
            if material[name] not in {"pec", "perfect conductor", "perfectconductor"} or not _contains(m, b, strict=True):
                continue
            cuts = drilled.get(name, {})
            if any(cut and _contains(cut, b) for cut in cuts.values()):
                continue
            if entities[name]["type"] == "cylinder":
                axis = axis_index(entities[name].get("axis", "Z"))
                distance2 = sum(max(abs(row[i] - (m[0][i] + m[1][i]) / 2) for row in b) ** 2
                                for i in range(3) if i != axis)
                if distance2 >= float(entities[name]["radius"]) ** 2:
                    continue
            checks["pec_buried_ports"].append([port.get("name"), name])
            errors.append(f"port {port.get('name')} buried in solid PEC {name}")

    regions = {k: b for k, b in boxes.items() if b and
               (entities[k]["type"] == "air_region" or k == "air_box")}
    radiating_regions = {b.get("entity_ref") for b in plan.get("boundaries") or []
                         if b.get("type") in {"Radiation", "PML"} and isinstance(b.get("entity_ref"), str)}
    frequency = f0_ghz if f0_ghz is not None else plan.get("frequency_ghz")
    margins = []
    for name, b in boxes.items():
        if b is None:
            checks["unknown_bounds"].append(name)
        elif regions and name not in regions:
            containing = [r for r, region in regions.items() if _contains(region, b)]
            if not containing:
                checks["out_of_air_region"].append(name)
                errors.append(f"entity {name} outside air region")
            for r in containing:
                if r in radiating_regions and name not in {p.get("entity_ref") for p in plan.get("ports") or []}:
                    lo, hi = regions[r]
                    margins.append(min(*(b[0][i] - lo[i] for i in range(3)),
                                       *(hi[i] - b[1][i] for i in range(3))))
    if checks["unknown_bounds"]:
        warnings.append("static bounds unavailable: " + ", ".join(checks["unknown_bounds"]))
    if factor and margins:
        margin = min(margins) * factor
        checks["minimum_air_padding_mm"] = margin
        if finite(frequency) and frequency > 0:
            required = C_MM_GHZ / (4 * frequency)
            if margin + TOL < required:
                warnings.append(f"air region padding {margin:.6g} mm is below lambda/4 ({required:.6g} mm)")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}
