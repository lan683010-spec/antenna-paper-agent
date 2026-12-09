"""Constrained ModelingPlan execution (dry-run and injectable backends)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol

from antenna_agent.modeling.families import (
    ALL_BUILDER_OPERATIONS,
    BUILDER_OPERATIONS,
    UNIVERSAL_CAD_OPERATIONS,
    family_supported,
)
from antenna_agent.modeling.identity import verify_plan_identity
from antenna_agent.modeling.plan import validate_modeling_plan
from antenna_agent.modeling.universal_geometry import (
    BOUNDARY_TYPES, CREATE_TYPES, GEOMETRY_OPS, em_record, entity_bounds,
    geometry_effect, operation_targets, origin_size, vector,
)
from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import replace_owned_pointer_file, write_new_bytes, write_new_json_file


class BuildBackend(Protocol):
    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]: ...

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]: ...

    def save(self) -> dict[str, Any]: ...

    def close_owned(self) -> dict[str, Any]: ...

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]: ...

    def has_owned_resources(self) -> bool: ...


def _num_close(a: Any, b: Any, *, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _vec_close(a: Any, b: Any) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return a == b
    # Compare axes declared in the plan vector. AEDT bounding-box reopen may add a
    # near-zero thickness axis that the plan sheet intentionally omitted.
    return all(k in b and _num_close(av, b[k]) for k, av in a.items()) and all(
        _num_close(b[k], 0.0) for k in b.keys() - a.keys()
    )


def _impedance_close(got: Any, expected: Any) -> bool:
    if got in (None, "unknown"):
        return False
    if _num_close(got, expected):
        return True
    try:
        text = str(got).strip().lower().replace("ohm", "").replace("Ω", "").strip()
        return _num_close(float(text), expected)
    except (TypeError, ValueError):
        return False


def _material_aliases(name: str) -> set[str]:
    n = str(name).strip().lower()
    if n in {"air", "vacuum"}:
        return {"air", "vacuum"}
    if n in {"pec", "perfect conductor", "perfectconductor"}:
        return {"pec", "perfect conductor", "perfectconductor"}
    return {n}


def _material_close(got: Any, expected: Any) -> bool:
    if got in (None, "", "unknown") or expected in (None, ""):
        return False
    return bool(_material_aliases(str(got)) & _material_aliases(str(expected)))


_NUM_UNIT_EXPR = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµμΩ°]+)\s*$"
)


def _expression_close(got: Any, expected: Any) -> bool:
    if got is None or expected is None:
        return False
    got_s = str(got).replace(" ", "")
    exp_s = str(expected).replace(" ", "")
    if got_s == exp_s:
        return True
    if _num_close(got_s, exp_s):
        return True
    mg = _NUM_UNIT_EXPR.fullmatch(got_s)
    me = _NUM_UNIT_EXPR.fullmatch(exp_s)
    if mg and me:
        ug, ue = mg.group(2), me.group(2)
        same_unit = ug == ue or (ug.lower() == ue.lower() and ug.lower() not in {"mhz", "mohm"})
        if same_unit:
            return _num_close(mg.group(1), me.group(1))
    return False


def _integration_line_close(got: Any, expected: Any) -> bool:
    if not (isinstance(got, list) and isinstance(expected, list)):
        return False
    if len(got) != 2 or len(expected) != 2:
        return False
    if any(not isinstance(v, (list, tuple)) or len(v) != 3 for v in (*got, *expected)):
        return False
    return all(_num_close(a, b) for av, bv in zip(got, expected) for a, b in zip(av, bv))


def _resistance_close(got: Any, expected: Any) -> bool:
    try:
        actual = float(str(got).strip().lower().replace("ohm", "").replace("ω", "").strip())
        wanted = float(expected)
    except (TypeError, ValueError):
        return False
    return _num_close(actual, wanted, tol=1e-4 * max(1.0, abs(wanted)))


def _reactive_value_close(got: Any, expected: Any, unit: str) -> bool:
    text = str(got).strip()
    scale = 1.0
    if text.endswith(unit):
        text = text[:-len(unit)]
        factors = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3}
        if text[-1:] in factors:
            scale = factors[text[-1]]
            text = text[:-1]
    try:
        actual, wanted = float(text) * scale, float(expected)
    except (TypeError, ValueError):
        return False
    return _num_close(actual, wanted, tol=1e-4 * abs(wanted))


def _points_origin_size(points: Any) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    if not isinstance(points, list) or not points:
        return None, None
    try:
        coords = [[float(axis) for axis in point[:3]] for point in points]
    except (TypeError, ValueError, IndexError):
        return None, None
    if any(len(point) != 3 for point in coords):
        return None, None
    origin = {axis: min(point[index] for point in coords) for index, axis in enumerate("xyz")}
    size = {axis: max(point[index] for point in coords) - origin[axis] for index, axis in enumerate("xyz")}
    return origin, size


def _entity_origin_size(ent: dict[str, Any]) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Derive axis-aligned bounding boxes for solids, sheets, and curves."""
    if ent.get("expected_origin") is not None and ent.get("expected_size") is not None:
        return dict(ent["expected_origin"]), dict(ent["expected_size"])
    ent_type = str(ent.get("type") or "")
    if ent_type in CREATE_TYPES.values():
        return origin_size(entity_bounds(ent))
    if ent_type == "cylinder" and ent.get("origin") is not None and ent.get("radius") is not None and ent.get("height") is not None:
        o = ent["origin"]
        x, y, z = float(o.get("x", 0.0)), float(o.get("y", 0.0)), float(o.get("z", 0.0))
        r, h = float(ent["radius"]), float(ent["height"])
        axis = str(ent.get("axis") or "Z").upper()
        if axis == "X":
            return {"x": min(x, x + h), "y": y - r, "z": z - r}, {"x": abs(h), "y": 2 * r, "z": 2 * r}
        if axis == "Y":
            return {"x": x - r, "y": min(y, y + h), "z": z - r}, {"x": 2 * r, "y": abs(h), "z": 2 * r}
        return {"x": x - r, "y": y - r, "z": min(z, z + h)}, {"x": 2 * r, "y": 2 * r, "z": abs(h)}
    if ent_type == "circle" and ent.get("origin") is not None and ent.get("radius") is not None:
        o = ent["origin"]
        x, y, z = float(o.get("x", 0.0)), float(o.get("y", 0.0)), float(o.get("z", 0.0))
        r = float(ent["radius"])
        axis = str(ent.get("axis") or "Z").upper()
        if axis == "X":
            return {"x": x, "y": y - r, "z": z - r}, {"y": 2 * r, "z": 2 * r}
        if axis == "Y":
            return {"x": x - r, "y": y, "z": z - r}, {"x": 2 * r, "z": 2 * r}
        return {"x": x - r, "y": y - r, "z": z}, {"x": 2 * r, "y": 2 * r}
    if ent_type == "polyline":
        return _points_origin_size(ent.get("points"))
    if ent_type == "equation_curve" and ent.get("sampled_points") is not None:
        return _points_origin_size(ent.get("sampled_points"))
    return ent.get("origin"), ent.get("size")


def _sheet_normal_axis(ent: dict[str, Any], explicit: Any = None) -> str:
    if explicit is not None:
        return str(explicit).strip().lower()
    points = ent.get("points") or ent.get("sampled_points") or []
    constant = []
    for index, axis in enumerate("xyz"):
        try:
            if points and all(float(point[index]) == float(points[0][index]) for point in points):
                constant.append(axis)
        except (TypeError, ValueError, IndexError):
            continue
    return constant[0] if len(constant) == 1 else "z"


def _thickened_origin_size(
    ent: dict[str, Any],
    origin: dict[str, Any] | None,
    size: dict[str, Any] | None,
    thickness: Any,
    *,
    both_sides: bool = False,
    normal_axis: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if origin is None or size is None:
        return origin, size
    try:
        value = float(thickness)
    except (TypeError, ValueError):
        return dict(origin), dict(size)
    axis = _sheet_normal_axis(ent, normal_axis)
    new_origin, new_size = dict(origin), dict(size)
    if both_sides:
        new_origin[axis] = float(new_origin.get(axis, 0.0)) - value
        new_size[axis] = float(new_size.get(axis, 0.0)) + 2.0 * value
    else:
        new_size[axis] = float(new_size.get(axis, 0.0)) + value
    return new_origin, new_size


def _union_origin_size(
    boxes: list[tuple[dict[str, float] | None, dict[str, float] | None]],
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    valid = [(o, s) for o, s in boxes if isinstance(o, dict) and isinstance(s, dict)]
    if not valid:
        return None, None
    mins = {"x": float("inf"), "y": float("inf"), "z": float("inf")}
    maxs = {"x": float("-inf"), "y": float("-inf"), "z": float("-inf")}
    present_axes: set[str] = set()
    for o, s in valid:
        for ax in ("x", "y", "z"):
            v0 = float(o.get(ax, 0.0))
            dv = float(s.get(ax, 0.0))
            if ax in s:
                present_axes.add(ax)
            mins[ax] = min(mins[ax], v0, v0 + dv)
            maxs[ax] = max(maxs[ax], v0, v0 + dv)
    origin = {ax: mins[ax] for ax in ("x", "y", "z")}
    size = {ax: maxs[ax] - mins[ax] for ax in ("x", "y", "z") if ax in present_axes}
    return origin, size


def _bounds_from_row(origin, size):
    if origin is None or size is None:
        return None
    if isinstance(size, dict):
        size = {axis: size.get(axis, 0.0) for axis in "xyz"}
    lo, dims = vector(origin), vector(size)
    return lo, tuple(a + b for a, b in zip(lo, dims))


def _boolean_plan_effects(
    plan: dict[str, Any],
) -> tuple[set[str], dict[str, tuple[dict[str, float] | None, dict[str, float] | None]]]:
    """Compute entities consumed by subtract/unite and updated union bboxes for surviving targets."""
    entities = {str(e.get("id")): e for e in (plan.get("entities") or []) if e.get("id")}
    consumed: set[str] = set()
    bbox_overrides: dict[str, tuple[dict[str, float] | None, dict[str, float] | None]] = {}
    for op in plan.get("operations") or []:
        kind = op.get("op")
        if kind == "subtract":
            if not bool(op.get("keep_originals", False)):
                tools = op.get("tools") or op.get("tool_list") or []
                if isinstance(tools, str):
                    tools = [tools]
                for t in tools:
                    consumed.add(str(t))
        elif kind == "unite":
            members = [str(m) for m in (op.get("entities") or op.get("assignment") or []) if m]
            if len(members) >= 2:
                primary = members[0]
                if not bool(op.get("keep_originals", False)):
                    for m in members[1:]:
                        consumed.add(m)
                member_boxes = []
                for m in members:
                    if m in bbox_overrides:
                        member_boxes.append(bbox_overrides[m])
                    elif m in entities:
                        member_boxes.append(_entity_origin_size(entities[m]))
                bbox_overrides[primary] = _union_origin_size(member_boxes)
        elif kind == "thicken_sheet":
            target = str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
            ent = entities.get(target)
            if ent is not None:
                base = bbox_overrides.get(target, _entity_origin_size(ent))
                bbox_overrides[target] = _thickened_origin_size(
                    ent,
                    base[0],
                    base[1],
                    op.get("thickness", ent.get("thickness")),
                    both_sides=bool(op.get("both_sides", False)),
                    normal_axis=op.get("normal_axis", ent.get("normal_axis")),
                )
        elif kind in GEOMETRY_OPS:
            known = {
                eid: _bounds_from_row(*bbox_overrides.get(eid, _entity_origin_size(entities[eid])))
                for eid in operation_targets(op)
            }
            removed, changed = geometry_effect(op, known)
            consumed.update(removed)
            bbox_overrides.update((eid, origin_size(bounds)) for eid, bounds in changed.items())
    return consumed, bbox_overrides


def compare_reopen_to_plan(
    plan: dict[str, Any],
    reopen: dict[str, Any],
    extension_checkers: Any = None,
) -> dict[str, Any]:
    """Strict reopen check: names alone / port count alone are insufficient."""
    errors: list[str] = []
    unknowns: list[str] = []
    notes: list[str] = []
    objects = {str(o.get("plan_id") or o.get("object_name")): o for o in (reopen.get("objects") or [])}
    ports_by_name = {str(p.get("name")): p for p in (reopen.get("ports") or [])}
    boundaries = list(reopen.get("boundaries") or [])
    consumed_entities, bbox_overrides = _boolean_plan_effects(plan)
    if any(op.get("op") in GEOMETRY_OPS for op in plan.get("operations") or []):
        errors.extend(f"consumed object {eid} still exists" for eid in sorted(consumed_entities & objects.keys()))
    covered_entities = {
        str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
        for op in (plan.get("operations") or [])
        if op.get("op") == "cover_lines"
    }

    for ent in plan.get("entities") or []:
        eid = str(ent.get("id"))
        if eid in consumed_entities:
            notes.append(f"entity {eid} consumed by boolean operation")
            continue
        got = objects.get(eid)
        if got is None:
            errors.append(f"missing object {eid}")
            continue
        exp_origin, exp_size = bbox_overrides.get(eid, _entity_origin_size(ent))
        if exp_size is not None:
            if got.get("size") in (None, "unknown"):
                unknowns.append(f"{eid}.size")
            elif not _vec_close(exp_size, got.get("size")):
                errors.append(
                    f"{eid}.size mismatch plan={exp_size} got={got.get('size')}"
                )
        if exp_origin is not None:
            if got.get("origin") in (None, "unknown"):
                unknowns.append(f"{eid}.origin")
            elif not _vec_close(exp_origin, got.get("origin")):
                errors.append(
                    f"{eid}.origin mismatch plan={exp_origin} got={got.get('origin')}"
                )
        if ent.get("material") not in (None, ""):
            got_mat = got.get("material")
            if got_mat in (None, "", "unknown"):
                # AEDT 2026.1 often omits material_name on reopen; geometry+ports gate remains.
                unknowns.append(f"{eid}.material")
            elif not _material_close(got_mat, ent.get("material")):
                errors.append(
                    f"{eid}.material mismatch plan={ent.get('material')!r} got={got_mat!r}"
                )
        ent_type = str(ent.get("type") or "")
        if ent_type == "equation_curve":
            for field in ("x_t", "y_t", "z_t"):
                if field in got and not _expression_close(got.get(field), ent.get(field)):
                    errors.append(
                        f"{eid}.{field} mismatch plan={ent.get(field)!r} got={got.get(field)!r}"
                    )
        elif ent_type == "polyline":
            expected_points = ent.get("points") or []
            got_points = got.get("points")
            if isinstance(got_points, list):
                if len(got_points) != len(expected_points):
                    errors.append(f"{eid}.points count mismatch")
                elif expected_points and (
                    any(
                        len(got_points[index]) != 3
                        or any(not _num_close(a, b) for a, b in zip(got_points[index], expected_points[index]))
                        for index in (0, -1)
                    )
                ):
                    errors.append(f"{eid}.points endpoints mismatch")
            if "point_count" in got and got.get("point_count") != len(expected_points):
                errors.append(f"{eid}.point_count mismatch")
            if "covered" in got:
                expected_covered = bool(ent.get("cover_surface", False) or eid in covered_entities)
                if got.get("covered") is not expected_covered:
                    errors.append(
                        f"{eid}.covered mismatch plan={expected_covered} got={got.get('covered')!r}"
                    )
    for port in plan.get("ports") or []:
        name = str(port.get("name"))
        got = ports_by_name.get(name)
        if got is None:
            errors.append(f"missing port {name}")
            continue
        got_ref = str(got.get("entity_ref") or "unknown")
        plan_ref = str(port.get("entity_ref") or "")
        if got_ref == "unknown":
            unknowns.append(f"port:{name}.entity_ref")
        elif got_ref != plan_ref:
            # AEDT 2026.1 may return a numeric face/object id (e.g. "90") instead of
            # the sheet name; accept when the plan sheet object is present.
            if plan_ref and plan_ref in objects and (
                got_ref.isdigit() or got_ref.lower() in {"unknown", "none"}
            ):
                unknowns.append(
                    f"port:{name}.entity_ref opaque id {got_ref!r}; "
                    f"plan sheet {plan_ref!r} present"
                )
            else:
                errors.append(
                    f"port:{name}.entity_ref mismatch plan={plan_ref!r} got={got_ref!r}"
                )
        if port.get("type") == "Floquet Port":
            if str(got.get("type") or "").lower() != "floquet port":
                errors.append(f"port:{port['name']}.type mismatch")
            if got.get("modes") is None:
                unknowns.append(f"port:{port['name']}.modes")
            elif got["modes"] != port.get("modes", 2):
                errors.append(f"port:{port['name']}.modes mismatch")
        if port.get("impedance_ohm") is not None:
            if got.get("impedance_ohm") in (None, "unknown"):
                # Impedance props are frequently opaque on reopen; name+geometry gate remains.
                unknowns.append(f"port:{name}.impedance_ohm")
            elif not _impedance_close(got.get("impedance_ohm"), port.get("impedance_ohm")):
                errors.append(f"port:{name}.impedance_ohm mismatch")
        if port.get("integration_line") is not None:
            if got.get("integration_line") in (None, "unknown") and got.get(
                "integration_direction"
            ) in (None, "unknown"):
                unknowns.append(f"port:{name}.integration_line")
            elif (
                isinstance(got.get("integration_line"), list)
                and isinstance(port.get("integration_line"), str)
            ):
                from antenna_agent.hfss.live_build import integration_line_endpoints
                entity = next((e for e in plan.get("entities", []) if e.get("id") == plan_ref), {})
                try:
                    expected = integration_line_endpoints(origin=entity["origin"], size=entity["size"], direction=port["integration_line"])
                    actual = got["integration_line"]
                    if len(actual) != 2 or any(len(v) != 3 for v in actual) or not all(
                        _num_close(a, b) for av, bv in zip(actual, expected) for a, b in zip(av, bv)
                    ):
                        errors.append(f"port:{name}.integration_line mismatch")
                except (KeyError, ValueError, TypeError):
                    unknowns.append(f"port:{name}.integration_line")
            elif isinstance(got.get("integration_line"), list) and isinstance(
                port.get("integration_line"), list
            ):
                if not _integration_line_close(got.get("integration_line"), port.get("integration_line")):
                    errors.append(f"port:{name}.integration_line mismatch")
            elif got.get("integration_line") != port.get("integration_line"):
                # Direction token vs endpoint list: require explicit match or recorded direction.
                if got.get("integration_direction") != port.get("integration_line"):
                    if got.get("integration_line") not in (None, "unknown"):
                        errors.append(f"port:{name}.integration_line mismatch")

    for boundary in plan.get("boundaries") or []:
        bid = str(boundary.get("id") or boundary.get("entity_ref"))
        match = None
        strict_name = boundary.get("type") in BOUNDARY_TYPES.values()
        candidates = ([row for row in boundaries if bid in {str(row.get("id")), str(row.get("name"))}]
                      if strict_name else boundaries)
        for row in candidates:
            if str(row.get("id") or row.get("name") or "") == bid or str(row.get("entity_ref") or "") == str(
                boundary.get("entity_ref")
            ):
                match = row
                break
            if str(row.get("name") or "") and str(row.get("type") or "") == str(boundary.get("type")):
                # Type-only match is insufficient unless entity_ref also aligns.
                if str(row.get("entity_ref") or "unknown") == str(boundary.get("entity_ref")):
                    match = row
                    break
        if match is None and not strict_name:
            # Accept radiation boundary recorded by entity_ref alone.
            for row in boundaries:
                if str(row.get("entity_ref")) == str(boundary.get("entity_ref")) and str(
                    row.get("type")
                ) == str(boundary.get("type")):
                    match = row
                    break
        if match is None and not strict_name:
            # AEDT may rename Rad1/Radiation and omit entity_ref; accept unique type match.
            btype = str(boundary.get("type") or "").lower()
            same_type = [
                row
                for row in boundaries
                if str(row.get("type") or "").lower() == btype
            ]
            if len(same_type) == 1:
                match = same_type[0]
                notes.append(
                    f"boundary {bid} matched unique AEDT type {boundary.get('type')!r} "
                    f"as {match.get('name')!r}"
                )
        if match is None:
            errors.append(
                "missing boundary "
                f"{bid}; plan_type={boundary.get('type')!r} "
                f"aedt_boundaries={[b.get('name') for b in boundaries]}"
            )
        else:
            raw_got_ref = match.get("entity_ref")
            raw_plan_ref = boundary.get("entity_ref")
            if isinstance(raw_plan_ref, list):
                expected_set = {str(x) for x in raw_plan_ref}
                if isinstance(raw_got_ref, list):
                    got_set = {str(x) for x in raw_got_ref}
                    if got_set != expected_set:
                        errors.append(f"boundary:{bid}.entity_ref mismatch")
                elif raw_got_ref in (None, "unknown") or str(raw_got_ref).isdigit():
                    unknowns.append(f"boundary:{bid}.entity_ref")
                elif {str(raw_got_ref)} != expected_set:
                    errors.append(f"boundary:{bid}.entity_ref mismatch")
            else:
                ref = str(raw_got_ref or "unknown")
                if ref == "unknown" or ref.isdigit():
                    unknowns.append(f"boundary:{bid}.entity_ref")
                elif ref != str(raw_plan_ref):
                    errors.append(f"boundary:{bid}.entity_ref mismatch")
            if not match.get("type"):
                unknowns.append(f"boundary:{bid}.type")
            elif str(match["type"]).lower() != str(boundary.get("type")).lower():
                errors.append(f"boundary:{bid}.type mismatch")
            if str(boundary.get("type") or "").lower() == "lumped rlc":
                for field, unit in (("resistance_ohm", "ohm"), ("inductance_h", "H"), ("capacitance_f", "F")):
                    wanted = boundary.get(field)
                    if wanted is None:
                        continue
                    actual = match.get(field)
                    if actual in (None, "", "unknown"):
                        unknowns.append(f"boundary:{bid}.{field}")
                    elif not (_resistance_close(actual, wanted) if unit == "ohm"
                              else _reactive_value_close(actual, wanted, unit)):
                        errors.append(f"boundary:{bid}.{field} mismatch plan={wanted!r} got={actual!r}")

    variable_ops = [
        op for op in (plan.get("operations") or []) if op.get("op") == "set_design_variable"
    ]
    if variable_ops:
        if "design_variables" not in reopen:
            unknowns.extend(f"design_variables.{op.get('name')}" for op in variable_ops)
        else:
            reopened_variables = reopen.get("design_variables") or {}
            for op in variable_ops:
                var_name = str(op.get("name"))
                if var_name not in reopened_variables:
                    errors.append(f"missing design variable {var_name}")
                elif not _expression_close(reopened_variables.get(var_name), op.get("expression")):
                    errors.append(
                        f"design variable {var_name} mismatch "
                        f"plan={op.get('expression')!r} got={reopened_variables.get(var_name)!r}"
                    )

    if extension_checkers:
        for checker in extension_checkers:
            extra = checker(plan, reopen) or []
            errors.extend(str(item) for item in extra)

    ok = not errors and not unknowns
    return {
        "ok": ok,
        "errors": errors,
        "unknowns": unknowns,
        "notes": notes,
        "partial": bool(unknowns),
        "diff": {
            "plan_entity_ids": [str(e.get("id")) for e in (plan.get("entities") or [])],
            "reopen_object_names": list(objects.keys()),
            "plan_port_names": [str(p.get("name")) for p in (plan.get("ports") or [])],
            "reopen_port_names": list(ports_by_name.keys()),
            "plan_boundary_ids": [
                str(b.get("id") or b.get("entity_ref")) for b in (plan.get("boundaries") or [])
            ],
            "reopen_boundary_names": [b.get("name") for b in boundaries],
        },
    }


class ScriptedBuildBackend:
    """Offline builder stand-in: writes a sidecar manifest, no AEDT."""

    def __init__(self) -> None:
        self.created_objects: list[dict[str, Any]] = []
        self.ports: list[dict[str, Any]] = []
        self.boundaries: list[dict[str, Any]] = []
        self.design_variables: dict[str, str] = {}
        self.project_path: Path | None = None
        self.design_name: str | None = None
        self._owned = False
        self._saved = False

    def has_owned_resources(self) -> bool:
        return self._owned

    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        sidecar = project_path.with_suffix(project_path.suffix + ".build.json")
        for target in (project_path, sidecar):
            if target.exists() or target.is_symlink():
                raise PathSafetyError(f"refusing to overwrite existing project file: {target}")
        write_new_bytes(project_path, b"ANTENNA_AGENT_SCRIPTED_BUILD_PLACEHOLDER\n")
        write_new_json_file(
            sidecar,
            {
                "owner": "antenna_agent.scripted_build",
                "project": str(project_path),
                "design_name": design_name,
                "objects": [],
                "ports": [],
                "boundaries": [],
                "design_variables": {},
                "hfss_solved": False,
            },
        )
        self.project_path = project_path
        self.design_name = design_name
        self._owned = True
        return {
            "status": "created",
            "project_path": str(project_path),
            "design_name": design_name,
            "backend": "scripted",
        }

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
        name = op.get("op")
        if name not in ALL_BUILDER_OPERATIONS:
            return {"status": "unsupported", "op": name}
        entity_id = op.get("entity_id") or op.get("entity_ref")
        entities = {e["id"]: e for e in plan.get("entities") or [] if e.get("id")}
        ports = {p["name"]: p for p in plan.get("ports") or [] if p.get("name")}
        if name in UNIVERSAL_CAD_OPERATIONS:
            return self._apply_universal(op, entities)
        if name == "define_material":
            mat_name = str(op.get("name") or op.get("material") or "")
            if not mat_name:
                return {"status": "failed", "error": "define_material requires name"}
            return {
                "status": "applied",
                "material": mat_name,
                "permittivity": op.get("permittivity"),
                "dielectric_loss_tangent": op.get("dielectric_loss_tangent"),
            }
        if name == "set_design_variable":
            var_name = str(op.get("name") or "").strip()
            expression = op.get("expression")
            if not var_name or expression in (None, "") or isinstance(expression, bool):
                return {"status": "failed", "error": "set_design_variable requires non-empty name and expression"}
            self.design_variables[var_name] = str(expression)
            return {"status": "applied", "name": var_name, "expression": str(expression)}
        if name == "create_equationbased_curve":
            ent = entities.get(str(entity_id))
            if not ent:
                return {"status": "failed", "error": f"unknown entity {entity_id}"}
            exp_origin, exp_size = _entity_origin_size(ent)
            obj = {
                "plan_id": entity_id,
                "object_name": str(entity_id),
                "type": "equation_curve",
                "x_t": ent.get("x_t"),
                "y_t": ent.get("y_t"),
                "z_t": ent.get("z_t"),
                "t_start": ent.get("t_start"),
                "t_end": ent.get("t_end"),
                "num_points": ent.get("num_points"),
                "origin": exp_origin,
                "size": exp_size,
                "material": ent.get("material"),
                "is_parametric": True,
            }
            self.created_objects.append(obj)
            return {"status": "applied", "object": obj}
        if name == "create_polyline":
            ent = entities.get(str(entity_id))
            if not ent:
                return {"status": "failed", "error": f"unknown entity {entity_id}"}
            exp_origin, exp_size = _entity_origin_size(ent)
            obj = {
                "plan_id": entity_id,
                "object_name": str(entity_id),
                "type": "polyline",
                "points": list(ent.get("points") or []),
                "point_count": len(ent.get("points") or []),
                "closed": bool(op.get("closed", op.get("close_surface", ent.get("closed", False)))),
                "covered": bool(op.get("cover_surface", ent.get("cover_surface", False))),
                "origin": exp_origin,
                "size": exp_size,
                "material": ent.get("material"),
            }
            self.created_objects.append(obj)
            return {"status": "applied", "object": obj}
        if name == "cover_lines":
            target = str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
            obj = next(
                (row for row in self.created_objects if str(row.get("plan_id") or row.get("object_name")) == target),
                None,
            )
            if obj is None:
                return {"status": "failed", "error": f"cover_lines target missing: {target}"}
            obj["covered"] = True
            return {"status": "applied", "entity_ref": target, "covered": True}
        if name == "thicken_sheet":
            target = str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
            obj = next(
                (row for row in self.created_objects if str(row.get("plan_id") or row.get("object_name")) == target),
                None,
            )
            if obj is None:
                return {"status": "failed", "error": f"thicken_sheet target missing: {target}"}
            thickness = op.get("thickness")
            if thickness in (None, ""):
                return {"status": "failed", "error": "thicken_sheet requires thickness"}
            ent = entities.get(target, {})
            origin, size = _thickened_origin_size(
                ent,
                obj.get("origin"),
                obj.get("size"),
                thickness,
                both_sides=bool(op.get("both_sides", False)),
                normal_axis=op.get("normal_axis", ent.get("normal_axis")),
            )
            obj.update(
                {
                    "thickened": True,
                    "thickness": thickness,
                    "both_sides": bool(op.get("both_sides", False)),
                    "origin": origin,
                    "size": size,
                }
            )
            return {"status": "applied", "object": obj}
        if name == "assign_lumped_rlc_to_sheet":
            entity_ref = str(op.get("entity_ref") or op.get("entity_id") or op.get("assignment") or "")
            plan_boundary = next(
                (
                    row
                    for row in (plan.get("boundaries") or [])
                    if str(row.get("id") or "") == str(op.get("boundary_id") or op.get("name") or "")
                    or str(row.get("entity_ref") or "") == entity_ref
                ),
                {},
            )
            resistance = op.get("resistance_ohm", plan_boundary.get("resistance_ohm"))
            inductance = op.get("inductance_h", plan_boundary.get("inductance_h"))
            capacitance = op.get("capacitance_f", plan_boundary.get("capacitance_f"))
            if not entity_ref or all(value is None for value in (resistance, inductance, capacitance)):
                return {"status": "failed", "error": "lumped RLC requires entity_ref and an R, L or C value"}
            boundary = {
                "id": op.get("boundary_id") or plan_boundary.get("id") or op.get("name"),
                "name": op.get("name") or op.get("boundary_id") or plan_boundary.get("id"),
                "entity_ref": entity_ref,
                "type": "Lumped RLC",
                "resistance_ohm": resistance,
                "inductance_h": inductance,
                "capacitance_f": capacitance,
                "rlc_type": op.get("rlc_type", plan_boundary.get("rlc_type", "Parallel")),
                "start_direction": op.get("start_direction", plan_boundary.get("start_direction", 0)),
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        if name in {"create_box", "create_rectangle", "create_air_region", "create_cylinder", "create_circle"}:
            ent = entities.get(str(entity_id))
            if not ent:
                return {"status": "failed", "error": f"unknown entity {entity_id}"}
            exp_origin, exp_size = _entity_origin_size(ent)
            obj = {
                "plan_id": entity_id,
                "object_name": str(entity_id),
                "type": ent.get("type"),
                "size": exp_size,
                "origin": exp_origin,
                "material": ent.get("material"),
            }
            self.created_objects.append(obj)
            return {"status": "applied", "object": obj}
        if name == "subtract":
            blank = str(op.get("blank") or "")
            tools = op.get("tools") or op.get("tool_list") or []
            if isinstance(tools, str):
                tools = [tools]
            tools = [str(t) for t in tools]
            if not blank or not tools:
                return {"status": "failed", "error": "subtract requires blank and tools"}
            if not bool(op.get("keep_originals", False)):
                tool_set = set(tools)
                self.created_objects = [
                    o for o in self.created_objects if str(o.get("plan_id")) not in tool_set
                ]
            return {"status": "applied", "blank": blank, "tools": tools}
        if name == "unite":
            members = [str(m) for m in (op.get("entities") or op.get("assignment") or []) if m]
            if len(members) < 2:
                return {"status": "failed", "error": "unite requires at least 2 entities"}
            primary = members[0]
            by_id = {str(o.get("plan_id")): o for o in self.created_objects}
            union_origin, union_size = _union_origin_size(
                [(by_id[m].get("origin"), by_id[m].get("size")) for m in members if m in by_id]
            )
            if primary in by_id and union_origin is not None and union_size is not None:
                by_id[primary]["origin"] = union_origin
                by_id[primary]["size"] = union_size
            if not bool(op.get("keep_originals", False)):
                drop = set(members[1:])
                self.created_objects = [
                    o for o in self.created_objects if str(o.get("plan_id")) not in drop
                ]
            return {"status": "applied", "primary": primary, "entities": members}
        if name == "assign_material":
            return {
                "status": "applied",
                "entity_id": entity_id,
                "material": op.get("material"),
            }
        if name == "assign_lumped_port":
            port_name = op.get("port_name")
            plan_port = ports.get(str(port_name)) or {}
            impedance = op.get("impedance_ohm", plan_port.get("impedance_ohm"))
            direction = op.get("integration_line", plan_port.get("integration_line"))
            if impedance is None or direction is None:
                return {
                    "status": "failed",
                    "error": "lumped port requires impedance_ohm and integration_line",
                }
            port = {
                "name": port_name,
                "entity_ref": op.get("entity_ref"),
                "object_name": op.get("entity_ref"),
                "impedance_ohm": impedance,
                "integration_line": direction,
                "integration_direction": direction,
            }
            self.ports.append(port)
            return {"status": "applied", "port": port}
        if name == "assign_wave_port":
            port_name = op.get("port_name")
            plan_port = ports.get(str(port_name)) or {}
            port = {
                "name": port_name,
                "type": "Wave Port",
                "entity_ref": op.get("entity_ref"),
                "object_name": op.get("entity_ref"),
                "impedance_ohm": op.get("impedance_ohm", plan_port.get("impedance_ohm", 50.0)),
                "integration_line": op.get("integration_line", plan_port.get("integration_line")),
                "integration_direction": op.get("integration_line", plan_port.get("integration_line")),
            }
            self.ports.append(port)
            return {"status": "applied", "port": port}
        if name == "assign_radiation_boundary":
            boundary = {
                "id": op.get("boundary_id"),
                "entity_ref": op.get("entity_ref"),
                "type": "Radiation",
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        if name == "assign_perfect_e":
            refs = op.get("entity_refs") or ([op.get("entity_ref")] if op.get("entity_ref") else [])
            boundary = {
                "id": op.get("boundary_id"),
                "entity_ref": refs[0] if len(refs) == 1 else refs,
                "type": "Perfect E",
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        return {"status": "unsupported", "op": name}

    def _apply_universal(self, op, entities):
        kind = op["op"]
        active = {o["plan_id"]: o for o in self.created_objects}
        if kind in CREATE_TYPES:
            eid = op["entity_id"]
            ent = entities[eid]
            origin, size = _entity_origin_size(ent)
            obj = {"plan_id": eid, "object_name": eid, "type": ent["type"],
                   "origin": origin, "size": size, "material": ent.get("material")}
            self.created_objects.append(obj)
            return {"status": "applied", "object": obj}
        if kind in GEOMETRY_OPS:
            refs = operation_targets(op)
            if any(eid not in active for eid in refs):
                return {"status": "failed", "error": f"{kind} references unavailable entities: {refs}"}
            known = {eid: _bounds_from_row(active[eid].get("origin"), active[eid].get("size")) for eid in refs}
            removed, changed = geometry_effect(op, known)
            self.created_objects = [o for o in self.created_objects if o["plan_id"] not in removed]
            for eid, bounds in changed.items():
                if eid not in active:
                    active[eid] = {**active[refs[0]], "plan_id": eid, "object_name": eid}
                    self.created_objects.append(active[eid])
                active[eid]["origin"], active[eid]["size"] = origin_size(bounds)
            return {"status": "applied", "consumed": removed, "entities": list(changed)}
        record = em_record(op)
        if kind == "assign_floquet_port":
            self.ports.append(record)
            return {"status": "applied", "port": record}
        self.boundaries.append(record)
        return {"status": "applied", "boundary": record}

    def save(self) -> dict[str, Any]:
        if self.project_path is None:
            return {"status": "failed", "error": "no project"}
        sidecar = self.project_path.with_suffix(self.project_path.suffix + ".build.json")
        payload = {
            "owner": "antenna_agent.scripted_build",
            "project": str(self.project_path),
            "design_name": self.design_name,
            "objects": self.created_objects,
            "ports": self.ports,
            "boundaries": self.boundaries,
            "design_variables": dict(self.design_variables),
            "hfss_solved": False,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if sidecar.is_symlink() or not sidecar.is_file():
            raise PathSafetyError(f"expected the original scripted project sidecar: {sidecar}")
        replace_owned_pointer_file(
            sidecar, payload, owner_key="antenna_agent.scripted_build",
            expect_identity={"project": str(self.project_path), "design_name": self.design_name},
        )
        self._saved = True
        return {"status": "saved", "project_path": str(self.project_path), "sidecar": str(sidecar)}

    def close_owned(self) -> dict[str, Any]:
        self._owned = False
        return {"status": "succeeded", "closed_owned_session": True, "errors": []}

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        sidecar = project_path.with_suffix(project_path.suffix + ".build.json")
        if not project_path.is_file() or not sidecar.is_file():
            return {
                "status": "failed",
                "error": "project or sidecar missing on reopen",
                "reopened": False,
            }
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return {
            "status": "reopened",
            "reopened": True,
            "ok": True,
            "design_name": data.get("design_name") or design_name,
            "objects": data.get("objects") or [],
            "ports": data.get("ports") or [],
            "boundaries": data.get("boundaries") or [],
            "design_variables": dict(data.get("design_variables") or self.design_variables),
            "hfss_solved": False,
            "backend": "scripted",
            "errors": [],
        }


def _safe_close(backend: Any) -> dict[str, Any]:
    try:
        return backend.close_owned()
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "errors": [f"{type(exc).__name__}: {exc}"],
        }


def resolve_build_target(workspace: Path, output_rel: str) -> Path:
    """Accept only a fresh .aedt file inside the configured workspace."""
    relative = require_workspace_relative(output_rel)
    windows_path = PureWindowsPath(relative)
    if any(
        part.rstrip(" .") != part
        or any(ch in part for ch in ':<>"|?*\0')
        or PureWindowsPath(part).is_reserved()
        for part in windows_path.parts
    ):
        raise PathSafetyError(f"invalid project path: {output_rel}")
    target = resolve_under_workspace(workspace, relative)
    if target.suffix.lower() != ".aedt":
        raise PathSafetyError("output must be .aedt")
    requested = workspace / relative
    if requested.is_symlink() or target.exists():
        raise PathSafetyError(f"refusing to overwrite existing project: {target}")
    return target


def _persist_build_reopen(
    report, *, backend, workspace, plan, run_id, output_rel, aedt_version, persist_reopen,
):
    if not (persist_reopen and report.get("reopened") and plan.get("case_id") and run_id):
        return
    from antenna_agent.delivery.reopen_evidence import persist_reopen_evidence

    reopen = report["reopen"]
    comparison = report.get("reopen_comparison") or {}
    backend_label = str(
        reopen.get("backend") or getattr(backend, "backend_name", None) or type(backend).__name__
    )
    report["reopen_evidence"] = persist_reopen_evidence(
        workspace,
        case_id=str(plan["case_id"]),
        run_id=str(run_id),
        work_copy_rel=output_rel,
        tool_result={**reopen, "ok": bool(report["ok"]), "errors": list(comparison.get("errors") or [])},
        source_tool="execute_modeling_plan",
        backend=backend_label,
        aedt_version=aedt_version,
        evidence_kind="scripted_reopen" if "scripted" in backend_label.lower() else "tool_reopen",
    )


def execute_modeling_plan(
    plan: dict[str, Any],
    *,
    backend: BuildBackend,
    workspace: Path,
    output_rel: str,
    dry_run: bool = False,
    expected_config_hash: str | None = None,
    expected_plan_hash: str | None = None,
    run_id: str | None = None,
    aedt_version: str | None = None,
    persist_reopen: bool = True,
) -> dict[str, Any]:
    """Validate then optionally build. Never solves. Never overwrites existing outputs."""
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "case_id": plan.get("case_id"),
        "run_id": run_id,
        "family_id": plan.get("family_id"),
        "structure_valid": False,
        "information_complete": False,
        "supported_by_builder": False,
        "geometry_created": False,
        "saved": False,
        "operations": [],
        "reopened": False,
        "hfss_solved": False,
        "ok": False,
        "object_map": [],
        "port_map": [],
        "release": {"status": "not_attempted"},
    }
    family = plan.get("family_id")
    if family and not family_supported(str(family)):
        report["error"] = {"type": "unsupported_family", "message": str(family)}
        report["unsupported"] = True
        return report

    identity = verify_plan_identity(
        plan,
        expected_config_hash=expected_config_hash,
        expected_plan_hash=expected_plan_hash,
    )
    report["plan_identity"] = identity
    if not identity["ok"]:
        report["error"] = {
            "type": "plan_identity_mismatch",
            "message": "plan content digest failed; refuse execution",
            "errors": identity["errors"],
        }
        return report
    if plan.get("paper_explicit") is True and plan.get("source_kind") == "engineering_demo_config":
        report["error"] = {
            "type": "false_paper_claim",
            "message": "engineering demo must not claim paper_explicit",
        }
        return report

    validation = validate_modeling_plan(plan)
    ops = list(plan.get("operations") or [])
    unsupported = [op.get("op") for op in ops if op.get("op") not in ALL_BUILDER_OPERATIONS]
    validation["supported_by_builder"] = not unsupported and bool(ops)
    validation["unsupported_operations"] = unsupported
    validation["executable"] = bool(
        validation.get("structure_valid")
        and validation.get("information_complete")
        and validation.get("supported_by_builder")
    )
    if (
        plan.get("partial_structure")
        and plan.get("acknowledge_partial_patch") is True
        and validation.get("structure_valid")
        and validation.get("supported_by_builder")
    ):
        # Partial patch may execute builder ops while reproduction_complete stays false.
        validation["executable"] = True
        validation["partial_ok"] = True
        validation["reproduction_complete"] = False
    if validation.get("extensions_pending"):
        validation["executable"] = False
        validation["extensions_not_executed"] = list(validation.get("extensions_pending") or [])
    report["validation"] = validation
    report["structure_valid"] = bool(validation.get("structure_valid"))
    report["information_complete"] = bool(validation.get("information_complete"))
    report["supported_by_builder"] = bool(validation.get("supported_by_builder"))
    report["reproduction_complete"] = bool(plan.get("reproduction_complete") is True)
    report["partial_structure"] = bool(plan.get("partial_structure"))
    if not validation.get("executable"):
        report["error"] = {
            "type": "plan_not_executable",
            "message": "structure/info/builder gates failed",
            "errors": validation.get("errors"),
            "warnings": validation.get("warnings"),
            "unsupported_operations": unsupported,
        }
        return report

    if dry_run:
        report["ok"] = True
        report["note"] = "dry-run only; no geometry created"
        return report

    design_name = str(plan.get("design_name") or "Design1")
    try:
        out_path = resolve_build_target(workspace, output_rel)
        if getattr(backend, "executes_plan_at_once", False):
            report.update(backend.execute_plan(plan=plan, project_path=out_path, design_name=design_name))
            report["output_rel"] = output_rel.replace("\\", "/")
            report["hfss_solved"] = False
            _persist_build_reopen(
                report, backend=backend, workspace=workspace, plan=plan, run_id=run_id,
                output_rel=report["output_rel"], aedt_version=aedt_version, persist_reopen=persist_reopen,
            )
            return report
        created = backend.create_project(project_path=out_path, design_name=design_name)
        report["project"] = created
        if created.get("status") not in {"created", "ok"}:
            report["ok"] = False
            report["partial"] = True
            report["error"] = {
                "type": "create_failed",
                "message": str(created.get("error") or created.get("status")),
                "result": created,
            }
            if created.get("state") == "unknown":
                report["state"] = "unknown"
            report["hfss_solved"] = False
            report["output_rel"] = output_rel.replace("\\", "/")
            return report
        object_map: list[dict[str, Any]] = []
        port_map: list[dict[str, Any]] = []
        for index, op in enumerate(ops):
            try:
                outcome = backend.apply_operation(op, plan)
            except Exception as exc:  # noqa: BLE001 — keep the failing operation and successful prefix
                outcome = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            result = {
                **outcome, "index": index, "op": op.get("op"),
                "action_id": f"op-{index}-{op.get('op')}",
            }
            report["operations"].append(result)
            if result.get("status") not in {"applied", "succeeded"}:
                report["error"] = {"type": "operation_failed", "op": op, "result": result}
                report["failed_op"] = op.get("op")
                report["failed_op_index"] = index
                report["partial"] = True
                report["object_map"] = object_map
                report["port_map"] = port_map
                break
            if "object" in result:
                object_map.append(result["object"])
            if "port" in result:
                port_map.append(result["port"])
        else:
            report["geometry_created"] = True
            report["object_map"] = object_map
            report["port_map"] = port_map
            save_result = backend.save()
            report["save"] = save_result
            report["saved"] = save_result.get("status") == "saved"
            if report["saved"] and isinstance(backend, ScriptedBuildBackend):
                from antenna_agent.hfss.copy_guard import record_owned_work_copy

                record_owned_work_copy(workspace, out_path)
            if not report["saved"]:
                report["partial"] = True
                report["error"] = {"type": "save_failed", "message": str(save_result)}
            else:
                report["release_after_save"] = _safe_close(backend)
                if report["release_after_save"].get("status") != "succeeded":
                    report["ok"] = False
                    report["partial"] = True
                    report["error"] = {
                        "type": "release_after_save_failed",
                        "message": "create-session release failed; refuse reopen",
                        "release": report["release_after_save"],
                    }
                else:
                    reopen = backend.reopen_and_enumerate(
                        project_path=out_path, design_name=design_name
                    )
                    report["reopen"] = reopen
                    report["reopened"] = bool(reopen.get("reopened"))
                    if reopen.get("release") and reopen["release"].get("status") != "succeeded":
                        report["ok"] = False
                        report["error"] = {
                            "type": "reopen_release_failed",
                            "message": "reopen session release failed",
                            "release": reopen.get("release"),
                        }
                    else:
                        comparison = compare_reopen_to_plan(plan, reopen)
                        report["reopen_comparison"] = comparison
                        report["object_map"] = reopen.get("objects") or object_map
                        report["port_map"] = reopen.get("ports") or port_map
                        report["missing_objects_on_reopen"] = [
                            e for e in comparison.get("errors") or [] if e.startswith("missing object")
                        ]
                        if comparison.get("unknowns"):
                            report["partial"] = True
                        report["ok"] = (
                            report["geometry_created"]
                            and report["saved"]
                            and report["reopened"]
                            and bool(comparison.get("ok"))
                        )
                        if not report["ok"] and "error" not in report:
                            report["error"] = {
                                "type": "reopen_mismatch",
                                "message": "reopened geometry/ports/boundaries do not match plan",
                                "comparison": comparison,
                            }
                        _persist_build_reopen(
                            report, backend=backend, workspace=workspace, plan=plan, run_id=run_id,
                            output_rel=output_rel.replace("\\", "/"), aedt_version=aedt_version,
                            persist_reopen=persist_reopen,
                        )
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["partial"] = True
    finally:
        if getattr(backend, "has_owned_resources", lambda: False)():
            report["release"] = _safe_close(backend)
            if report["release"].get("status") != "succeeded":
                report["ok"] = False
                if "error" not in report:
                    report["error"] = {
                        "type": "release_failed",
                        "message": "owned session release failed",
                        "release": report["release"],
                    }
    report["created_objects"] = list(getattr(backend, "created_objects", ()) or ())
    report["hfss_solved"] = False
    report["output_rel"] = output_rel.replace("\\", "/")
    return report
