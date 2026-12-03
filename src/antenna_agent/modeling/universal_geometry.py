"""Shared geometry and operation semantics for declarative HFSS plans."""

from __future__ import annotations

import math
from itertools import product
from typing import Any

AXES = "xyz"
CREATE_TYPES = {
    "create_cone": "cone", "create_sphere": "sphere", "create_torus": "torus",
    "create_helix": "helix", "create_spiral": "spiral",
    "create_equationbased_surface": "equation_surface",
}
BOUNDARY_TYPES = {
    "assign_lattice_pair": "Lattice Pair",
    "assign_finite_conductivity": "Finite Conductivity",
    "assign_pml_boundary": "PML",
}
DUPLICATIONS = {"duplicate_along_line", "duplicate_around_axis"}
GEOMETRY_OPS = {
    "connect", "intersect", "sweep_along_path", "sweep_around_axis",
    "move", "rotate", "mirror", *DUPLICATIONS,
}
Bounds = tuple[tuple[float, ...], tuple[float, ...]]


def finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _taper_reference(y1, z1, y2, z2, rate):
    if not all(map(finite, (y1, z1, y2, z2, rate))) or rate == 0 or z1 == z2:
        raise ValueError("exponential taper requires finite values, nonzero rate and distinct endpoints")
    # Anchor at the larger exponent so the endpoint difference cannot overflow.
    if (rate > 0) == (z2 > z1):
        y1, z1, y2, z2 = y2, z2, y1, z1
    denominator = math.expm1(rate * (z2 - z1))
    if not denominator:
        raise ValueError("exponential taper endpoints are too close for this rate")
    return y1, z1, y2, denominator


def exponential_taper_coefficients(y1, z1, y2, z2, rate) -> tuple[float, float]:
    """Return coefficients of c1*exp(rate*z) + c2 in the supplied length unit."""
    anchor_y, anchor_z, far_y, difference = _taper_reference(y1, z1, y2, z2, rate)
    if anchor_y == far_y:
        return 0.0, float(anchor_y)
    scale = (far_y - anchor_y) / difference
    try:
        c1, c2 = scale * math.exp(-rate * anchor_z), anchor_y - scale
    except OverflowError as exc:
        raise ValueError("exponential taper coefficients exceed floating-point range") from exc
    if not finite(c1) or not finite(c2) or c1 == 0:
        raise ValueError("exponential taper coefficients exceed floating-point range")
    return c1, c2


def evaluate_exponential_taper(z, y1, z1, y2, z2, rate) -> float:
    """Evaluate the taper with exact endpoint returns and stable interpolation."""
    anchor_y, anchor_z, far_y, difference = _taper_reference(y1, z1, y2, z2, rate)
    if not finite(z):
        raise ValueError("exponential taper coordinate must be finite")
    if z == z1 or y1 == y2:
        return float(y1)
    if z == z2:
        return float(y2)
    try:
        weight = math.expm1(rate * (z - anchor_z)) / difference
        result = anchor_y + (far_y - anchor_y) * weight
    except OverflowError as exc:
        raise ValueError("exponential taper result exceeds floating-point range") from exc
    if not finite(result):
        raise ValueError("exponential taper result exceeds floating-point range")
    return result


def hfss_exponential_taper_expression(y1, z1, y2, z2, rate, var="_t", length_unit="mm") -> str:
    """Emit a length-valued AEDT expression for a length-valued parameter."""
    c1, c2 = exponential_taper_coefficients(y1, z1, y2, z2, rate)
    if c1 == 0:
        return f"{c2}{length_unit}"
    return f"({c1}{length_unit})*exp({rate}*(({var})/1{length_unit}))+({c2}{length_unit})"


def vector(value: Any) -> tuple[float, ...]:
    if isinstance(value, dict):
        value = [value.get(axis) for axis in AXES]
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(map(finite, value)):
        raise ValueError("expected three finite coordinates")
    return tuple(value)


def axis_index(value: Any) -> int:
    if not isinstance(value, str) or value.upper() not in {"X", "Y", "Z"}:
        raise ValueError("axis must be X, Y or Z")
    return AXES.index(value.lower())


def envelope(points) -> Bounds:
    axes = list(zip(*points))
    return tuple(map(min, axes)), tuple(map(max, axes))


def corners(bounds: Bounds):
    return product(*zip(*bounds))


def origin_size(bounds: Bounds | None):
    if bounds is None:
        return None, None
    lo, hi = bounds
    return dict(zip(AXES, lo)), dict(zip(AXES, (b - a for a, b in zip(lo, hi))))


def entity_bounds(entity: dict[str, Any], *, hints: bool = True) -> Bounds | None:
    """Return an analytic envelope or an explicitly supplied bound."""
    try:
        kind = entity.get("type")
        if hints and entity.get("expected_origin") is not None:
            lo = vector(entity["expected_origin"])
            size = vector(entity["expected_size"])
            return lo, tuple(a + b for a, b in zip(lo, size))
        if kind in {"polyline", "equation_curve", "equation_surface"}:
            points = entity.get("points") or entity.get("sampled_points")
            return envelope(map(vector, points)) if points else None
        if kind == "spiral":
            radius = entity["radius"] + entity["turns"] * (entity["pitch"] + entity["width"]) + entity["width"]
            z = entity.get("elevation", 0)
            return (-radius, -radius, z - entity["height"]), (radius, radius, z + entity["height"])
        center = vector(entity["origin"])
        if kind in {"cylinder", "cone", "circle", "sphere", "torus", "helix"}:
            axis = axis_index(entity.get("axis", "Z"))
            if kind == "torus":
                minor = entity["minor_radius"]
                radii = [entity["major_radius"] + minor] * 3
                radii[axis] = minor
            elif kind == "helix":
                wire = entity["wire_radius"]
                radial = entity["radius"] + abs(entity.get("radius_increment", 0)) * entity["turns"] + wire
                lo = [c - radial for c in center]
                hi = [c + radial for c in center]
                lo[axis] = center[axis] - wire
                hi[axis] = center[axis] + entity["turns"] * entity["pitch"] + wire
                return tuple(lo), tuple(hi)
            else:
                radii = [float(entity["radius"])] * 3
                if kind == "cone":
                    radii = [max(radii[0], entity.get("top_radius", 0))] * 3
                if kind != "sphere":
                    radii[axis] = 0
            lo = tuple(c - d for c, d in zip(center, radii))
            hi = [c + d for c, d in zip(center, radii)]
            if kind in {"cone", "cylinder"}:
                hi[axis] += float(entity["height"])
            return lo, tuple(hi)
        if kind in {"box", "air_region", "gap_region", "rectangle", "resistor_sheet"}:
            size = entity["size"]
            extents = tuple(float(size.get(a, 0)) for a in AXES)
            return center, tuple(a + b for a, b in zip(center, extents))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return None


def positive_overlap(a: Bounds, b: Bounds, axes=range(3), *, tol: float = 1e-8) -> bool:
    return all(min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) > tol for i in axes)


def conductor_intersects_box(metal: dict[str, Any], m: Bounds, box: Bounds) -> bool:
    if not positive_overlap(m, box):
        return False
    if metal.get("type") != "cylinder":
        return True
    ax = axis_index(metal.get("axis", "Z"))
    radial_axes = set(range(3)) - {ax}
    distance2 = sum(
        max(box[0][i] - (m[0][i] + m[1][i]) / 2, (m[0][i] + m[1][i]) / 2 - box[1][i], 0) ** 2
        for i in radial_axes
    )
    return distance2 < float(metal["radius"]) ** 2


def transform_bounds(bounds: Bounds, op: dict[str, Any], *, multiplier: int = 1) -> Bounds:
    kind = op["op"]
    if kind in {"move", "duplicate_along_line"}:
        delta = vector(op["vector"])
        return tuple(tuple(a + multiplier * b for a, b in zip(row, delta)) for row in bounds)
    if kind == "mirror":
        center, normal = vector(op["origin"]), vector(op["vector"])
        norm2 = sum(v * v for v in normal)
        def reflect(point):
            factor = 2 * sum((a - b) * n for a, b, n in zip(point, center, normal)) / norm2
            return tuple(a - factor * n for a, n in zip(point, normal))
        return envelope(map(reflect, corners(bounds)))

    axis = axis_index(op.get("axis", "Z"))
    u, v = (axis + 1) % 3, (axis + 2) % 3
    degrees = op.get("angle", 360 if kind == "sweep_around_axis" else 90) * multiplier
    points = list(corners(bounds))
    if kind == "sweep_around_axis":
        lo, hi = bounds
        rotated = []
        for point in points:
            angle = math.degrees(math.atan2(point[v], point[u]))
            critical = [(target - angle) % 360 for target in (0, 90, 180, 270)]
            if degrees < 0:
                critical = [a - 360 if a else 0 for a in critical]
            angles = [0, degrees, *(a for a in critical if min(0, degrees) <= a <= max(0, degrees))]
            rotated.extend(_rotated(point, u, v, a) for a in angles)
        if lo[u] <= 0 <= hi[u] and lo[v] <= 0 <= hi[v]:
            rotated.extend(tuple(z if i == axis else 0 for i in range(3)) for z in (lo[axis], hi[axis]))
        return envelope(rotated)
    return envelope(_rotated(point, u, v, degrees) for point in points)


def _rotated(point, u, v, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    output = list(point)
    output[u], output[v] = c * point[u] - s * point[v], s * point[u] + c * point[v]
    return tuple(output)


def operation_targets(op: dict[str, Any]) -> list[str]:
    if op["op"] in {"connect", "intersect"}:
        return op["entities"]
    if op["op"] == "sweep_along_path":
        return [op["entity_id"], op["path_id"]]
    return [op["entity_id"]]


def geometry_effect(op: dict[str, Any], known: dict[str, Bounds | None]):
    """Return removed IDs and changed envelopes for one CAD operation."""
    kind = op["op"]
    primary, *other = operation_targets(op)
    base = known.get(primary)
    if kind in DUPLICATIONS:
        return [], {
            eid: transform_bounds(base, op, multiplier=i) if base else None
            for i, eid in enumerate(op["result_ids"], 1)
        }
    if kind in {"connect", "intersect", "sweep_along_path"}:
        members = [known.get(eid) for eid in [primary, *other]]
        result = None
        if all(members):
            if kind == "intersect":
                result = tuple(map(max, zip(*(row[0] for row in members)))), tuple(map(min, zip(*(row[1] for row in members))))
            elif kind == "connect":
                result = envelope(point for row in members for point in row)
            else:
                path = members[1]
                start = op.get("path_start")
                if start is not None:
                    start = vector(start)
                    result = tuple(tuple(base[j][i] + path[j][i] - start[i] for i in range(3)) for j in range(2))
        if kind == "intersect" and op.get("keep_originals"):
            return [], {op["result_id"]: result}
        return other, {primary: result}
    return [], {primary: transform_bounds(base, op) if base else None}


def em_record(op: dict[str, Any]) -> dict[str, Any]:
    name = op["op"]
    if name == "assign_floquet_port":
        return {"name": op["port_name"], "type": "Floquet Port",
                "entity_ref": op["entity_ref"], "modes": op.get("modes", 2)}
    refs = op.get("entity_refs")
    return {"id": op["boundary_id"], "type": BOUNDARY_TYPES[name],
            "entity_ref": refs if refs and len(refs) > 1 else (refs or [op.get("entity_ref")])[0]}
