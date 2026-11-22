"""Structured ModelingPlan draft and static validation (no AEDT writes)."""

from __future__ import annotations

import math
from typing import Any

from antenna_agent.modeling.families import ALL_SCHEMA_OPERATIONS, SCHEMA_OPERATIONS

SUPPORTED_OPS = SCHEMA_OPERATIONS
SUPPORTED_UNITS = frozenset({"mm", "um", "µm", "μm", "mil", "m", "cm", "in"})


def _is_finite_positive_number(value: Any) -> tuple[bool, str | None]:
    if isinstance(value, bool):
        return False, "bool is not a dimension"
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return False, "non-finite number"
        if float(value) <= 0:
            return False, "must be positive"
        return True, None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return False, "not numeric"
        if not math.isfinite(number):
            return False, "non-finite number"
        if number <= 0:
            return False, "must be positive"
        return True, None
    return False, f"unsupported type {type(value).__name__}"


def build_modeling_plan(
    *,
    case_id: str,
    design_name: str | None,
    length_unit: str = "mm",
    entities: list[dict[str, Any]] | None = None,
    materials: list[dict[str, Any]] | None = None,
    ports: list[dict[str, Any]] | None = None,
    boundaries: list[dict[str, Any]] | None = None,
    dependencies: list[dict[str, Any]] | None = None,
    operations: list[dict[str, Any]] | None = None,
    missing: list[str] | None = None,
    variables: dict[str, Any] | None = None,
    optimetrics: list[dict[str, Any]] | None = None,
    reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    plan = {
        "schema_version": 2,
        "case_id": case_id,
        "design_name": design_name,
        "length_unit": length_unit,
        "coordinate_system": "cartesian",
        "entities": entities or [],
        "materials": materials or [],
        "ports": ports or [],
        "boundaries": boundaries or [],
        "dependencies": dependencies or [],
        "operations": operations or [],
        "missing": missing or [],
        "hfss_file_created": False,
        "hfss_solved": False,
        "note": (
            "Plan draft only. Draft structure validity ≠ information completeness ≠ "
            "executable modeling. Validating a plan is not modeling success."
        ),
    }
    # Optional extension slots stay off the digest and off the plan unless requested.
    if variables is not None:
        plan["variables"] = variables
    if optimetrics is not None:
        plan["optimetrics"] = optimetrics
    if reports is not None:
        plan["reports"] = reports
    plan["validation"] = validate_modeling_plan(plan)
    return plan


def validate_modeling_plan(plan: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    structure_ok = True
    info_complete = True
    executable = True

    unit = plan.get("length_unit", "mm")
    if unit not in SUPPORTED_UNITS:
        errors.append(f"illegal length_unit: {unit!r}")
        structure_ok = False

    entity_ids: list[str] = []
    seen_ids: set[str] = set()
    for ent in plan.get("entities") or []:
        eid = ent.get("id")
        if not eid:
            errors.append("entity missing id")
            structure_ok = False
            continue
        if eid in seen_ids:
            errors.append(f"duplicate entity id: {eid}")
            structure_ok = False
        seen_ids.add(eid)
        entity_ids.append(eid)
        ent_type = str(ent.get("type") or "")
        size = ent.get("size") or {}
        if ent_type == "cylinder":
            for fld in ("radius", "height"):
                ok, reason = _is_finite_positive_number(ent.get(fld))
                if not ok:
                    errors.append(f"entity {eid} {fld} {reason}")
                    structure_ok = False
        elif ent_type == "circle":
            ok, reason = _is_finite_positive_number(ent.get("radius"))
            if not ok:
                errors.append(f"entity {eid} radius {reason}")
                structure_ok = False
        elif not size:
            warnings.append(f"entity {eid} missing size")
            info_complete = False
        for axis, value in size.items():
            ok, reason = _is_finite_positive_number(value)
            if not ok:
                errors.append(f"entity {eid} axis {axis} {reason}")
                structure_ok = False
        if ent_type in {"box", "cylinder", "gap_region", "air_region"} and not ent.get(
            "material"
        ):
            warnings.append(f"entity {eid} missing material")
            info_complete = False
        elif ent_type in {"rectangle", "circle"} and ent.get("material") in (None, ""):
            # Port sheets and Perfect-E sheets may omit volume material intentionally.
            pass
        elif not ent.get("material") and ent_type not in {"rectangle", "circle"}:
            warnings.append(f"entity {eid} missing material")
            info_complete = False

    # Dependency cycle check (simple DFS).
    graph: dict[str, list[str]] = {eid: [] for eid in entity_ids}
    for dep in plan.get("dependencies") or []:
        src, dst = dep.get("from"), dep.get("to")
        if src in graph and dst in graph:
            graph[src].append(dst)
        else:
            errors.append(f"dependency references unknown entity: {src}->{dst}")
            structure_ok = False
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for nxt in graph.get(node, []):
            if dfs(nxt):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    for eid in entity_ids:
        if dfs(eid):
            errors.append("dependency cycle detected")
            structure_ok = False
            break

    for port in plan.get("ports") or []:
        if not port.get("name"):
            errors.append("port missing name")
            structure_ok = False
        ref = port.get("entity_ref")
        if ref and ref not in entity_ids:
            errors.append(f"port entity_ref unknown: {ref}")
            structure_ok = False

    for op in plan.get("operations") or []:
        name = op.get("op") or op.get("operation")
        if name not in ALL_SCHEMA_OPERATIONS:
            errors.append(f"unknown operation: {name!r}")
            structure_ok = False

    extensions_pending: list[str] = []
    if "variables" in plan and plan.get("variables") is not None:
        variables = plan.get("variables")
        if not isinstance(variables, dict) or any(
            not isinstance(key, str) or not key.strip() for key in variables
        ):
            errors.append("variables must be a dict with non-empty string keys")
            structure_ok = False
        elif variables:
            extensions_pending.append("variables")
            warnings.append("variables extension is not executed by the current builder")
    if "optimetrics" in plan and plan.get("optimetrics") is not None:
        rows = plan.get("optimetrics")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            errors.append("optimetrics must be a list of objects")
            structure_ok = False
        elif rows:
            extensions_pending.append("optimetrics")
            warnings.append("optimetrics extension is not executed by the current builder")
    if "reports" in plan and plan.get("reports") is not None:
        rows = plan.get("reports")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            errors.append("reports must be a list of objects")
            structure_ok = False
        elif rows:
            extensions_pending.append("reports")
            warnings.append("reports extension is not executed by the current builder")

    missing = list(plan.get("missing") or [])
    if missing:
        info_complete = False
        executable = False
        warnings.append("missing fields present; plan not executable")
    if not (plan.get("entities") or []):
        info_complete = False
        executable = False
        warnings.append("empty geometry; cannot claim modelable")

    if not structure_ok:
        executable = False
        info_complete = False
    if not info_complete:
        executable = False
    if extensions_pending:
        executable = False

    return {
        "ok": structure_ok,  # draft structure validity
        "structure_valid": structure_ok,
        "information_complete": info_complete,
        "executable": executable,
        "errors": errors,
        "warnings": warnings,
        "extensions_pending": extensions_pending,
        "supported_operations": sorted(SUPPORTED_OPS),
        "hfss_file_created": False,
        "note": "structure_valid ≠ information_complete ≠ executable",
    }
