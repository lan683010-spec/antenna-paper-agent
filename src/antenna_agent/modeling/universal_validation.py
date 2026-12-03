"""Validation for the additive universal CAD and EM operation contract."""

from __future__ import annotations

from antenna_agent.modeling.aedt_expression import expression_tree, valid_name
from antenna_agent.modeling.universal_geometry import (
    BOUNDARY_TYPES, CREATE_TYPES, DUPLICATIONS, GEOMETRY_OPS,
    axis_index, em_record, finite, operation_targets, vector,
)


def positive(value, label):
    if not finite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def analytic_entity(entity):
    kind = entity["type"]
    if kind not in {"spiral", "equation_surface"}:
        vector(entity.get("origin"))
    if kind in {"cone", "torus", "helix"}:
        axis_index(entity.get("axis", "Z"))
    dimensions = {
        "cone": ("radius", "height"), "sphere": ("radius",),
        "torus": ("major_radius", "minor_radius"),
        "helix": ("radius", "pitch", "turns", "wire_radius"),
        "spiral": ("radius", "pitch", "turns", "width", "height"),
        "equation_surface": (),
    }
    for field in dimensions[kind]:
        positive(entity.get(field), field)
    if kind == "cone" and (not finite(entity.get("top_radius", 0)) or entity.get("top_radius", 0) < 0):
        raise ValueError("top_radius must be finite and non-negative")
    if kind == "torus" and entity["minor_radius"] >= entity["major_radius"]:
        raise ValueError("torus minor_radius must be smaller than major_radius")
    if kind == "helix":
        increment = entity.get("radius_increment", 0)
        if not finite(increment) or entity["radius"] + min(0, increment * entity["turns"]) <= entity["wire_radius"]:
            raise ValueError("helix radius must exceed wire_radius over all turns")
        if type(entity.get("right_hand", True)) is not bool:
            raise ValueError("right_hand must be boolean")
    if kind == "spiral":
        integer(entity["turns"], "turns")
        integer(entity.get("faces", 8), "faces", 3)
        if not finite(entity.get("elevation", 0)):
            raise ValueError("elevation must be finite")
    if kind == "equation_surface":
        for field in ("x_uv", "y_uv", "z_uv"):
            expression_tree(entity.get(field))
        for p in ("u", "v"):
            start, end = entity.get(f"{p}_start", 0), entity.get(f"{p}_end", 1)
            if not finite(start) or not finite(end) or start >= end:
                raise ValueError(f"{p}_start/end must be finite and increasing")
    if entity.get("sampled_points") is not None:
        if len(entity["sampled_points"]) < 3:
            raise ValueError("sampled_points requires at least three points")
        for point in entity["sampled_points"]:
            vector(point)


def validate_universal_operations(plan):
    """Validate references against both declarations and operation order."""
    entities = {e["id"]: e for e in plan.get("entities", []) if isinstance(e.get("id"), str)}
    ports = {p.get("name"): p for p in plan.get("ports", [])}
    boundaries = {b.get("id"): b for b in plan.get("boundaries", [])}
    have, assigned_ports, assigned_boundaries = set(), set(), set()
    errors = []
    for op in plan.get("operations") or []:
        kind = op.get("op")
        eid = op.get("entity_id")
        try:
            if kind in CREATE_TYPES:
                if eid not in entities or entities[eid].get("type") != CREATE_TYPES[kind] or eid in have:
                    raise ValueError(f"expected a new {CREATE_TYPES[kind]} entity, got {eid!r}")
                have.add(eid)
            elif kind in GEOMETRY_OPS:
                _validate_geometry(op, entities, have)
            elif kind in BOUNDARY_TYPES or kind == "assign_floquet_port":
                expected = em_record(op)
                key = expected.get("name") or expected.get("id")
                ref = expected["entity_ref"]
                refs = ref if isinstance(ref, list) else [ref]
                if not refs or any(r not in have for r in refs):
                    raise ValueError(f"unknown or unavailable entity references: {refs}")
                is_port = kind == "assign_floquet_port"
                rows, assigned = (ports, assigned_ports) if is_port else (boundaries, assigned_boundaries)
                record = rows.get(key, {})
                if not valid_name(key) or key in assigned or record.get("type") != expected["type"] or record.get("entity_ref") != ref:
                    raise ValueError(f"missing, duplicate, or mismatched EM declaration: {key!r}")
                _validate_em(op)
                assigned.add(key)
            elif kind and kind.startswith("create_") and eid in entities:
                have.add(eid)
            elif kind in {"subtract", "unite"} and not op.get("keep_originals"):
                tools = (op.get("tools") or op.get("tool_list") or []) if kind == "subtract" else (
                    op.get("entities") or op.get("assignment") or [])[1:]
                have.difference_update([tools] if isinstance(tools, str) else tools)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            errors.append(f"{kind}: {exc}")
    for key, row in ports.items():
        if row.get("type") == "Floquet Port" and key not in assigned_ports:
            errors.append(f"Floquet Port {key!r} has no valid assignment")
    for key, row in boundaries.items():
        if row.get("type") in BOUNDARY_TYPES.values() and key not in assigned_boundaries:
            errors.append(f"boundary {key!r} has no valid assignment")
    return errors


def _validate_geometry(op, entities, have):
    kind = op["op"]
    refs = operation_targets(op)
    if not isinstance(refs, list) or not refs or len(set(refs)) != len(refs) or any(r not in have for r in refs):
        raise ValueError(f"unknown, repeated, or unavailable entity references: {refs}")
    if kind in {"intersect", "connect"} and len(refs) < 2:
        raise ValueError("at least two entities are required")
    if kind in {"move", "mirror", "duplicate_along_line"}:
        if not any(vector(op.get("vector"))):
            raise ValueError("vector must be nonzero")
    if kind == "mirror":
        vector(op.get("origin"))
    if kind in {"rotate", "sweep_around_axis", "duplicate_around_axis"}:
        axis_index(op.get("axis", "Z"))
        angle = op.get("angle", 360 if kind == "sweep_around_axis" else 90)
        if not finite(angle) or not angle or (kind == "sweep_around_axis" and abs(angle) > 360):
            raise ValueError("invalid angle")
    if kind == "sweep_along_path":
        if entities[refs[1]]["type"] not in {"equation_curve", "polyline"}:
            raise ValueError("sweep path must be a curve or polyline")
        if "path_start" in op:
            vector(op["path_start"])
    if "keep_originals" in op and type(op["keep_originals"]) is not bool:
        raise ValueError("keep_originals must be boolean")
    if kind in DUPLICATIONS:
        results = op["result_ids"]
        if not isinstance(results, list) or not results:
            raise ValueError("result_ids must be a nonempty list")
    elif kind == "intersect" and op.get("keep_originals"):
        results = [op["result_id"]]
    else:
        results = []
        if kind in {"intersect", "connect", "sweep_along_path"}:
            have.difference_update(refs[1:])
    if (len(set(results)) != len(results) or any(r in have or r not in entities for r in results)):
        raise ValueError("result references must be unique, declared, and not yet created")
    have.update(results)


def _validate_em(op):
    kind = op["op"]
    selectors = ([op["face"]] if op.get("face") is not None else [])
    if kind == "assign_lattice_pair":
        if len(op.get("faces", [])) != 2:
            raise ValueError("lattice pair requires two face selectors")
        selectors = op["faces"]
    elif kind == "assign_pml_boundary":
        positive(op.get("frequency_ghz"), "PML frequency_ghz")
        if op.get("faces") is not None and not op["faces"]:
            raise ValueError("PML faces cannot be empty")
        selectors = op.get("faces") or []
    elif kind == "assign_finite_conductivity":
        positive(op.get("conductivity"), "conductivity")
        if op.get("thickness") is not None:
            positive(op["thickness"], "thickness")
    elif kind == "assign_floquet_port":
        integer(op.get("modes", 2), "modes")
        lattice = [op.get(k) for k in ("lattice_origin", "lattice_a_end", "lattice_b_end")]
        if any(p is not None for p in lattice):
            origin, a, b = map(vector, lattice)
            a, b = ([x - y for x, y in zip(p, origin)] for p in (a, b))
            if not any(a[i] * b[j] - a[j] * b[i] for i, j in ((0, 1), (1, 2), (2, 0))):
                raise ValueError("Floquet lattice vectors must be non-collinear")
        selectors = [op["face"]] if op.get("face") is not None else []
    for selector in selectors:
        if not ((type(selector) is int and selector >= 0) or
                (isinstance(selector, str) and selector.lower() in {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})):
            raise ValueError(f"invalid face selector {selector!r}")
    if kind == "assign_lattice_pair" and len(set(selectors)) < 2 and not op.get("entity_refs"):
        raise ValueError("lattice faces must be distinct")
