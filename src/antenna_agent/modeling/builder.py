"""Constrained ModelingPlan execution (dry-run and injectable backends)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol

from antenna_agent.modeling.families import (
    ALL_BUILDER_OPERATIONS,
    BUILDER_OPERATIONS,
    family_supported,
)
from antenna_agent.modeling.identity import verify_plan_identity
from antenna_agent.modeling.plan import validate_modeling_plan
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

def _entity_origin_size(ent: dict[str, Any]) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Derive axis-aligned bounding-box origin/size for box, rectangle, cylinder, or circle."""
    if ent.get("expected_origin") is not None and ent.get("expected_size") is not None:
        return dict(ent["expected_origin"]), dict(ent["expected_size"])
    ent_type = str(ent.get("type") or "")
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
    return ent.get("origin"), ent.get("size")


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
            elif got.get("integration_line") != port.get("integration_line"):
                # Direction token vs endpoint list: require explicit match or recorded direction.
                if got.get("integration_direction") != port.get("integration_line"):
                    if got.get("integration_line") not in (None, "unknown"):
                        errors.append(f"port:{name}.integration_line mismatch")

    for boundary in plan.get("boundaries") or []:
        bid = str(boundary.get("id") or boundary.get("entity_ref"))
        match = None
        for row in boundaries:
            if str(row.get("id") or "") == bid or str(row.get("entity_ref") or "") == str(
                boundary.get("entity_ref")
            ):
                match = row
                break
            if str(row.get("name") or "") and str(row.get("type") or "") == str(boundary.get("type")):
                # Type-only match is insufficient unless entity_ref also aligns.
                if str(row.get("entity_ref") or "unknown") == str(boundary.get("entity_ref")):
                    match = row
                    break
        if match is None:
            # Accept radiation boundary recorded by entity_ref alone.
            for row in boundaries:
                if str(row.get("entity_ref")) == str(boundary.get("entity_ref")) and str(
                    row.get("type")
                ) == str(boundary.get("type")):
                    match = row
                    break
        if match is None:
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
