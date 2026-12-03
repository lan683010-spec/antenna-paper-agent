"""Live PyAEDT build backend for whitelist center-fed dipole (no solve)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from antenna_agent.hfss.owned_process import finish_owned_process, process_create_time

from antenna_agent.hfss.solver_paths import aedt_api_path, design_name_allowed
from antenna_agent.modeling.builder import _entity_origin_size, _thickened_origin_size
from math import cos, sin, tau

from antenna_agent.modeling.families import ALL_BUILDER_OPERATIONS, BUILDER_OPERATIONS, UNIVERSAL_CAD_OPERATIONS
from antenna_agent.modeling.universal_geometry import (
    CREATE_TYPES, DUPLICATIONS, GEOMETRY_OPS, axis_index, em_record, operation_targets, vector,
)
from antenna_agent.paths import PathSafetyError


def rectangle_orientation_and_sizes(size: dict[str, Any]) -> tuple[str, list[float]]:
    """Infer AEDT rectangle orientation from which two size axes are present/non-zero.

    Plan entities may declare XY sheets as ``{x,y}``, XZ as ``{x,z}``, YZ as ``{y,z}``.
    """
    if not isinstance(size, dict):
        raise ValueError("rectangle size must be an object")
    axes = []
    for axis in ("x", "y", "z"):
        if axis not in size:
            continue
        try:
            value = float(size.get(axis) or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"rectangle size.{axis} must be numeric") from exc
        if abs(value) > 0:
            axes.append((axis, value))
    names = "".join(axis for axis, _ in axes).upper()
    if names == "XY":
        return "XY", [axes[0][1], axes[1][1]]
    if names == "XZ":
        return "XZ", [axes[0][1], axes[1][1]]
    if names == "YZ":
        return "YZ", [axes[0][1], axes[1][1]]
    raise ValueError(
        "rectangle size must define exactly two positive axes among x/y/z "
        f"(got {sorted(size.keys())})"
    )


def bbox_to_origin_size(bbox: list[Any] | tuple[Any, ...]) -> tuple[dict[str, float], dict[str, float]] | None:
    """Convert AEDT ``[xmin,ymin,zmin,xmax,ymax,zmax]`` to origin/size dicts."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 6:
        return None
    try:
        nums = [float(v) for v in bbox[:6]]
    except (TypeError, ValueError):
        return None
    origin = {"x": nums[0], "y": nums[1], "z": nums[2]}
    size = {
        "x": abs(nums[3] - nums[0]),
        "y": abs(nums[4] - nums[1]),
        "z": abs(nums[5] - nums[2]),
    }
    return origin, size


def integration_line_endpoints(
    *,
    origin: dict[str, Any],
    size: dict[str, Any],
    direction: str,
) -> tuple[list[float], list[float]]:
    """Build port integration endpoints from a declared direction token."""
    axis = direction.strip().lower()
    axis = axis.replace("pos", "+").replace("neg", "-")
    if axis not in {"x", "y", "z", "x+", "y+", "z+", "x-", "y-", "z-"}:
        raise ValueError(f"unsupported integration_line direction: {direction!r}")
    i = "xyz".index(axis[0])
    base = [float(origin.get(a) or 0) for a in "xyz"]
    spans = [float(size.get(a) or 0) for a in "xyz"]
    # Keep the historical unsigned X/Y endpoints for legacy plan declarations.
    if axis == "x":
        return [base[0], base[1] + spans[1]/2, base[2]], [base[0] + spans[0], base[1] + spans[1]/2, base[2]]
    if axis == "y":
        return [base[0] + spans[0]/2, base[1], base[2]], [base[0] + spans[0]/2, base[1] + spans[1], base[2]]
    if spans[i] == 0:
        raise ValueError(f"integration_line={direction} requires non-zero size.{axis[0]} on the port entity")
    start = [a + b/2 for a, b in zip(base, spans)]
    end = start.copy()
    start[i], end[i] = base[i], base[i] + spans[i]
    return (end, start) if axis.endswith("-") else (start, end)


def _truthy_api_result(result: Any) -> bool:
    if result is False or result is None:
        return False
    return True


def _read_variables(hfss: Any, *, project: bool) -> dict[str, str] | None:
    try:
        manager = hfss.variable_manager
        variables = manager.project_variables if project else manager.design_variables
    except (AttributeError, RuntimeError):
        return None
    if not isinstance(variables, dict):
        return None
    result: dict[str, str] = {}
    for name, raw in variables.items():
        if str(name).startswith("$") != project:
            continue
        try:
            if isinstance(raw, dict):
                value = raw.get("expression", raw.get("value"))
            else:
                value = getattr(raw, "expression", None)
                if value is None:
                    value = getattr(raw, "value", raw)
            if value is not None:
                result[str(name)] = str(value)
        except Exception:  # noqa: BLE001
            continue
    return result


class LiveBuildBackend:
    """Creates a new owned AEDT project; never opens originals.

    In-process path kept for rollback when ``build_via_bridge`` is false.
    Prefer ``BridgeBuildBackend`` once that switch is explicitly enabled.
    """

    def __init__(
        self,
        *,
        aedt_version: str,
        expected_executable: str,
        student_version: bool = False,
        non_graphical: bool = True,
        path_alias: dict[str, Any] | None = None,
        workspace: Path | None = None,
        on_session_started: Callable[[int], None] | None = None,
    ) -> None:
        self.aedt_version = aedt_version
        self.expected_executable = expected_executable
        self.student_version = student_version
        self.non_graphical = non_graphical
        self.path_alias = path_alias
        self.workspace = workspace
        self.on_session_started = on_session_started
        self._desktop = None
        self._hfss = None
        self._owned = False
        self._create_time = None
        self._pid: int | None = None
        self.created_objects: list[dict[str, Any]] = []
        self.ports: list[dict[str, Any]] = []
        self.boundaries: list[dict[str, Any]] = []
        self.design_variables: dict[str, str] = {}
        self.project_path: Path | None = None
        self._api_project_path: str | None = None
        self.design_name: str | None = None

    def has_owned_resources(self) -> bool:
        return bool(self._owned and self._desktop is not None)

    def _fs(self, path: Path) -> str:
        return aedt_api_path(path, self.path_alias)

    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        import psutil
        from ansys.aedt.core import Desktop, Hfss, settings

        if not design_name_allowed(design_name):
            raise PathSafetyError("design_name must be non-empty (Chinese allowed)")
        if project_path.exists():
            raise PathSafetyError(f"refusing to overwrite existing project: {project_path}")
        project_path.parent.mkdir(parents=True, exist_ok=True)
        api_path = Path(self._fs(project_path))
        api_path.parent.mkdir(parents=True, exist_ok=True)
        if api_path.exists():
            raise PathSafetyError(f"refusing to overwrite existing project: {api_path}")

        settings.enable_screen_logs = False
        settings.enable_file_logs = False
        settings.enable_desktop_logs = False
        settings.enable_error_handler = False

        baseline = {
            p.pid
            for p in psutil.process_iter(["name"])
            if (p.info["name"] or "").lower() == "ansysedt.exe"
        }
        desktop = Desktop(
            version=self.aedt_version,
            non_graphical=self.non_graphical,
            new_desktop=True,
            close_on_exit=False,
            student_version=self.student_version,
        )
        self._desktop = desktop
        pid = int(desktop.aedt_process_id)
        self._pid = pid
        self._create_time = process_create_time(pid)
        owned = bool(desktop.launched_by_pyaedt) and pid not in baseline
        self._owned = owned
        if not owned:
            raise RuntimeError("unowned session; refuse create")
        if self.on_session_started:
            self.on_session_started(pid)
        executable = str(psutil.Process(pid).exe())
        if Path(executable).resolve() != Path(self.expected_executable).resolve():
            raise RuntimeError(f"AEDT executable mismatch: {executable}")

        hfss = Hfss(
            project=None,
            design=design_name,
            solution_type="DrivenModal",
            version=self.aedt_version,
            non_graphical=self.non_graphical,
            new_desktop=False,
            aedt_process_id=pid,
            close_on_exit=False,
        )
        self._hfss = hfss
        self.project_path = project_path
        self._api_project_path = str(api_path)
        self.design_name = hfss.design_name
        return {
            "status": "created",
            "project_path": str(self.project_path),
            "aedt_api_path": self._api_project_path,
            "design_name": self.design_name,
            "pid": pid,
            "create_time": self._create_time,
            "backend": "live",
            "owned_by_this_build": owned,
        }

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
        assert self._hfss is not None
        name = op.get("op")
        if name not in ALL_BUILDER_OPERATIONS:
            return {"status": "unsupported", "op": name}
        unit = plan.get("length_unit") or "mm"
        entities = {e["id"]: e for e in plan.get("entities") or [] if e.get("id")}
        if name in UNIVERSAL_CAD_OPERATIONS:
            return self._apply_universal(op, entities, unit)
        if name == "define_material":
            mat_name = str(op.get("name") or op.get("material") or "").strip()
            if not mat_name:
                return {"status": "failed", "error": "define_material requires name", "op": name}
            materials = self._hfss.materials
            mat = None
            try:
                if hasattr(materials, "exists_material") and materials.exists_material(mat_name):
                    mat = materials[mat_name]
                else:
                    mat = materials.add_material(mat_name)
            except Exception:  # noqa: BLE001
                mat = materials.add_material(mat_name)
            if not _truthy_api_result(mat):
                return {"status": "failed", "error": f"add_material failed for {mat_name}", "op": name}
            if op.get("permittivity") is not None:
                mat.permittivity = float(op["permittivity"])
            if op.get("dielectric_loss_tangent") is not None:
                mat.dielectric_loss_tangent = float(op["dielectric_loss_tangent"])
            if op.get("permeability") is not None:
                mat.permeability = float(op["permeability"])
            if op.get("conductivity") is not None:
                mat.conductivity = float(op["conductivity"])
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
                return {"status": "failed", "error": "set_design_variable requires non-empty name and expression", "op": name}
            result = self._hfss.__setitem__(var_name, expression)
            if not _truthy_api_result(result):
                return {"status": "failed", "error": f"setting design variable failed: {var_name}", "op": name}
            persisted = _read_variables(self._hfss, project=var_name.startswith("$"))
            if persisted is None or var_name not in persisted:
                return {
                    "status": "failed",
                    "error": f"design variable {var_name} did not persist in AEDT",
                    "op": name,
                }
            self.design_variables[var_name] = str(expression)
            return {"status": "applied", "name": var_name, "expression": expression}
        if name == "create_equationbased_curve":
            ent = entities[str(op.get("entity_id"))]
            obj = self._hfss.modeler.create_equationbased_curve(
                x_t=ent["x_t"],
                y_t=ent["y_t"],
                z_t=ent["z_t"],
                t_start=ent.get("t_start_expr", ent["t_start"]),
                t_end=ent.get("t_end_expr", ent["t_end"]),
                num_points=ent["num_points"],
                name=str(ent["id"]),
            )
            if not _truthy_api_result(obj):
                return {"status": "failed", "error": "create_equationbased_curve returned False/None", "op": name}
            origin, size = _entity_origin_size(ent)
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "equation_curve",
                "x_t": ent["x_t"],
                "y_t": ent["y_t"],
                "z_t": ent["z_t"],
                "t_start": ent["t_start"],
                "t_end": ent["t_end"],
                "num_points": ent["num_points"],
                "origin": origin,
                "size": size,
                "material": ent.get("material"),
                "is_parametric": True,
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "create_polyline":
            ent = entities[str(op.get("entity_id"))]
            cover_surface = bool(op.get("cover_surface", ent.get("cover_surface", False)))
            close_surface = bool(op.get("close_surface", ent.get("closed", False)))
            obj = self._hfss.modeler.create_polyline(
                points=ent.get("points_expr", ent["points"]),
                cover_surface=cover_surface,
                close_surface=close_surface,
                name=str(ent["id"]),
                material=ent.get("material"),
            )
            if not _truthy_api_result(obj):
                return {"status": "failed", "error": "create_polyline returned False/None", "op": name}
            origin, size = _entity_origin_size(ent)
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "polyline",
                "points": list(ent["points"]),
                "point_count": len(ent["points"]),
                "closed": close_surface,
                "covered": cover_surface,
                "origin": origin,
                "size": size,
                "material": ent.get("material"),
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "cover_lines":
            target = str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
            if not target:
                return {"status": "failed", "error": "cover_lines requires assignment", "op": name}
            result = self._hfss.modeler.cover_lines(assignment=target)
            if not _truthy_api_result(result):
                return {"status": "failed", "error": f"cover_lines failed for {target}", "op": name}
            obj = next(
                (row for row in self.created_objects if str(row.get("plan_id") or row.get("object_name")) == target),
                None,
            )
            if obj is not None:
                obj["covered"] = True
            return {"status": "applied", "entity_ref": target, "covered": True}
        if name == "thicken_sheet":
            target = str(op.get("entity_id") or op.get("entity_ref") or op.get("assignment") or "")
            thickness = op.get("thickness")
            if not target or thickness in (None, ""):
                return {"status": "failed", "error": "thicken_sheet requires assignment and thickness", "op": name}
            both_sides = bool(op.get("both_sides", False))
            result = self._hfss.modeler.thicken_sheet(
                assignment=target,
                thickness=thickness,
                both_sides=both_sides,
            )
            if not _truthy_api_result(result):
                return {"status": "failed", "error": f"thicken_sheet failed for {target}", "op": name}
            obj = next(
                (row for row in self.created_objects if str(row.get("plan_id") or row.get("object_name")) == target),
                None,
            )
            if obj is not None:
                ent = entities.get(target, {})
                origin, size = _thickened_origin_size(
                    ent,
                    obj.get("origin"),
                    obj.get("size"),
                    thickness,
                    both_sides=both_sides,
                    normal_axis=op.get("normal_axis", ent.get("normal_axis")),
                )
                obj.update(
                    {
                        "thickened": True,
                        "thickness": thickness,
                        "both_sides": both_sides,
                        "origin": origin,
                        "size": size,
                    }
                )
            return {"status": "applied", "entity_ref": target, "thickness": thickness, "thickened": True}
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
                return {"status": "failed", "error": "lumped RLC requires entity_ref and an R, L or C value", "op": name}
            start = op.get("start_direction", plan_boundary.get("start_direction"))
            if start is None:
                start = op.get("integration_line", 0)
                if isinstance(start, str):
                    origin, size = _entity_origin_size(entities[entity_ref])
                    start = list(integration_line_endpoints(origin=origin, size=size, direction=start))
            boundary_name = op.get("name") or op.get("boundary_id") or plan_boundary.get("id")
            result = self._hfss.assign_lumped_rlc_to_sheet(
                assignment=entity_ref,
                start_direction=start,
                name=str(boundary_name) if boundary_name else None,
                rlc_type=op.get("rlc_type", plan_boundary.get("rlc_type", "Parallel")),
                resistance=float(resistance) if resistance is not None else None,
                inductance=inductance,
                capacitance=capacitance,
            )
            if not _truthy_api_result(result):
                return {"status": "failed", "error": "assign_lumped_rlc_to_sheet returned False/None", "op": name}
            boundary = {
                "id": op.get("boundary_id") or plan_boundary.get("id") or getattr(result, "name", None),
                "name": getattr(result, "name", boundary_name),
                "entity_ref": entity_ref,
                "type": "Lumped RLC",
                "resistance_ohm": resistance,
                "inductance_h": op.get("inductance_h", plan_boundary.get("inductance_h")),
                "capacitance_f": op.get("capacitance_f", plan_boundary.get("capacitance_f")),
                "rlc_type": op.get("rlc_type", plan_boundary.get("rlc_type", "Parallel")),
                "start_direction": start,
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        if name in {"create_box", "create_air_region"}:
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            size = ent.get("size") or {}
            obj = modeler.create_box(
                origin=[ent.get("origin_expr", origin).get(a, 0) for a in "xyz"],
                sizes=[ent.get("size_expr", size)[a] for a in "xyz"],
                name=str(ent["id"]),
                material=ent.get("material") or "vacuum",
            )
            if not _truthy_api_result(obj):
                return {"status": "failed", "error": "create_box returned False/None", "op": name}
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "box",
                "size": size,
                "origin": origin,
                "material": ent.get("material"),
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "create_cylinder":
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            axis = str(ent.get("axis") or "Z").upper()
            radius = float(ent["radius"])
            height = float(ent["height"])
            obj = modeler.create_cylinder(
                orientation=axis,
                origin=[ent.get("origin_expr", origin).get(a, 0) for a in "xyz"],
                radius=ent.get("radius_expr", radius),
                height=ent.get("height_expr", height),
                name=str(ent["id"]),
                material=ent.get("material") or "pec",
            )
            if not _truthy_api_result(obj):
                return {"status": "failed", "error": "create_cylinder returned False/None", "op": name}
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "cylinder",
                "axis": axis,
                "origin": origin,
                "radius": radius,
                "height": height,
                "material": ent.get("material") or "pec",
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "create_circle":
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            axis = str(ent.get("axis") or "Z").upper()
            plane = {"Z": "XY", "X": "YZ", "Y": "XZ"}.get(axis, axis)
            radius = float(ent["radius"])
            obj = modeler.create_circle(
                orientation=plane,
                origin=[ent.get("origin_expr", origin).get(a, 0) for a in "xyz"],
                radius=ent.get("radius_expr", radius),
                is_covered=True,
                name=str(ent["id"]),
            )
            if not _truthy_api_result(obj):
                return {"status": "failed", "error": "create_circle returned False/None", "op": name}
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "circle",
                "axis": axis,
                "plane": plane,
                "origin": origin,
                "radius": radius,
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "create_rectangle":
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            size = ent.get("size") or {}
            try:
                orientation, dims = rectangle_orientation_and_sizes(size)
            except ValueError as exc:
                return {"status": "failed", "error": str(exc), "op": name}
            obj = modeler.create_rectangle(
                orientation=orientation,
                origin=[ent.get("origin_expr", origin).get(a, 0) for a in "xyz"],
                sizes=[ent["size_expr"][a] for a in orientation.lower()] if "size_expr" in ent else dims,
                name=str(ent["id"]),
            )
            if not _truthy_api_result(obj):
                return {
                    "status": "failed",
                    "error": "create_rectangle returned False/None",
                    "op": name,
                }
            record = {
                "plan_id": ent["id"],
                "object_name": getattr(obj, "name", ent["id"]),
                "type": "rectangle",
                "size": size,
                "origin": origin,
                "orientation": orientation,
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
        if name == "subtract":
            modeler = self._hfss.modeler
            blank = op.get("blank")
            tools = op.get("tools") or op.get("tool_list") or []
            if isinstance(tools, str):
                tools = [tools]
            keep_originals = bool(op.get("keep_originals", False))
            ok = modeler.subtract(
                blank_list=blank,
                tool_list=list(tools),
                keep_originals=keep_originals,
            )
            if not _truthy_api_result(ok):
                return {"status": "failed", "error": f"subtract failed blank={blank} tools={tools}", "op": name}
            if not keep_originals:
                tool_set = {str(t) for t in tools}
                self.created_objects = [
                    o for o in self.created_objects if str(o.get("plan_id")) not in tool_set
                ]
            return {"status": "applied", "blank": blank, "tools": list(tools), "keep_originals": keep_originals}
        if name == "unite":
            modeler = self._hfss.modeler
            members = [str(m) for m in (op.get("entities") or op.get("assignment") or []) if m]
            if len(members) < 2:
                return {"status": "failed", "error": "unite requires at least 2 entities", "op": name}
            keep_originals = bool(op.get("keep_originals", False))
            res = modeler.unite(assignment=members, keep_originals=keep_originals)
            if not _truthy_api_result(res):
                return {"status": "failed", "error": f"unite failed entities={members}", "op": name}
            if not keep_originals:
                drop = set(members[1:])
                self.created_objects = [
                    o for o in self.created_objects if str(o.get("plan_id")) not in drop
                ]
            return {"status": "applied", "primary": members[0], "entities": members}
        if name == "assign_material":
            eid = str(op.get("entity_id"))
            mat = str(op.get("material"))
            result = self._hfss.assign_material(eid, mat)
            if not _truthy_api_result(result):
                return {
                    "status": "failed",
                    "error": "assign_material returned False/None",
                    "entity_id": eid,
                }
            return {"status": "applied", "entity_id": eid, "material": mat}
        if name == "assign_lumped_port":
            port_name = str(op.get("port_name"))
            sheet = str(op.get("entity_ref"))
            plan_ports = {p["name"]: p for p in plan.get("ports") or [] if p.get("name")}
            plan_port = plan_ports.get(port_name) or {}
            impedance = op.get("impedance_ohm", plan_port.get("impedance_ohm"))
            direction = op.get("integration_line", plan_port.get("integration_line"))
            if impedance is None or direction is None:
                return {
                    "status": "failed",
                    "error": "lumped port requires impedance_ohm and integration_line from plan",
                }
            ent = entities[sheet]
            origin = ent.get("origin") or {}
            size = ent.get("size") or {}
            try:
                start, end = direction if isinstance(direction, list) else integration_line_endpoints(
                    origin=origin, size=size, direction=str(direction)
                )
            except ValueError as exc:
                return {"status": "failed", "error": str(exc)}
            result = self._hfss.lumped_port(
                assignment=sheet,
                integration_line=[start, end],
                impedance=float(impedance),
                name=port_name,
                renormalize=True,
            )
            if not _truthy_api_result(result):
                return {
                    "status": "failed",
                    "error": "lumped_port returned False/None",
                    "port_name": port_name,
                }
            port = {
                "name": port_name,
                "entity_ref": sheet,
                "object_name": sheet,
                "impedance_ohm": float(impedance),
                "integration_line": [start, end],
                "integration_direction": str(direction),
            }
            self.ports.append(port)
            return {"status": "applied", "port": port}
        if name == "assign_wave_port":
            port_name = str(op.get("port_name"))
            sheet = str(op.get("entity_ref"))
            plan_ports = {p["name"]: p for p in plan.get("ports") or [] if p.get("name")}
            plan_port = plan_ports.get(port_name) or {}
            impedance = float(op.get("impedance_ohm", plan_port.get("impedance_ohm", 50.0)))
            deembed = float(op.get("deembed", plan_port.get("deembed", 0.0)))
            create_pec_cap = bool(op.get("create_pec_cap", plan_port.get("create_pec_cap", False)))
            line = op.get("integration_line", plan_port.get("integration_line"))
            if isinstance(line, str):
                origin, size = _entity_origin_size(entities[sheet])
                line = list(integration_line_endpoints(origin=origin, size=size, direction=line))
            result = self._hfss.wave_port(
                assignment=sheet,
                name=port_name,
                impedance=impedance,
                renormalize=True,
                deembed=deembed,
                create_pec_cap=create_pec_cap,
                **({"integration_line": line} if line is not None else {}),
            )
            if not _truthy_api_result(result):
                return {
                    "status": "failed",
                    "error": "wave_port returned False/None",
                    "port_name": port_name,
                }
            port = {
                "name": port_name,
                "type": "Wave Port",
                "entity_ref": sheet,
                "object_name": sheet,
                "impedance_ohm": impedance,
                **({"integration_line": line} if line is not None else {}),
            }
            self.ports.append(port)
            return {"status": "applied", "port": port}
        if name == "assign_radiation_boundary":
            eid = str(op.get("entity_ref"))
            result = self._hfss.assign_radiation_boundary_to_objects(eid)
            if not _truthy_api_result(result):
                return {
                    "status": "failed",
                    "error": "assign_radiation_boundary returned False/None",
                    "entity_ref": eid,
                }
            boundary = {"id": op.get("boundary_id"), "entity_ref": eid, "type": "Radiation"}
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        if name == "assign_perfect_e":
            refs = op.get("entity_refs") or ([op.get("entity_ref")] if op.get("entity_ref") else [])
            refs = [str(r) for r in refs if r]
            if not refs:
                return {"status": "failed", "error": "assign_perfect_e requires entity_ref(s)", "op": name}
            bname = op.get("boundary_id") or op.get("name")
            result = self._hfss.assign_perfecte_to_sheets(
                assignment=refs[0] if len(refs) == 1 else refs,
                name=str(bname) if bname else None,
            )
            if not _truthy_api_result(result):
                return {
                    "status": "failed",
                    "error": "assign_perfecte_to_sheets returned False/None",
                    "entity_refs": refs,
                }
            boundary = {
                "id": bname or getattr(result, "name", None),
                "entity_ref": refs[0] if len(refs) == 1 else refs,
                "type": "Perfect E",
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        return {"status": "unsupported", "op": name}

    def _apply_universal(self, op, entities, unit):
        kind = op["op"]
        try:
            if kind in CREATE_TYPES:
                ent = entities[op["entity_id"]]
                record = self._create_analytic(ent)
                return {"status": "applied", "object": record}
            if kind in GEOMETRY_OPS:
                return self._apply_cad_transform(op)
            record = self._apply_universal_em(op, unit)
            return {"status": "applied", "port" if kind == "assign_floquet_port" else "boundary": record}
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            return {"status": "failed", "op": kind, "error": f"{kind}: {exc}"}

    def _create_analytic(self, ent):
        m = self._hfss.modeler
        eid, kind = ent["id"], ent["type"]
        material = ent.get("material")
        axis = ent.get("axis", "Z").upper()
        origin = list(vector(ent["origin"])) if "origin" in ent else []
        common = {"name": eid, "material": material}
        if "origin_expr" in ent:
            origin = [ent["origin_expr"][a] for a in "xyz"]
        def dim(key, default=None):
            return ent.get(key + "_expr", ent.get(key, default))
        if kind == "cone":
            obj = m.create_cone(orientation=axis, origin=origin, bottom_radius=dim("radius"),
                                top_radius=dim("top_radius", 0), height=dim("height"), **common)
        elif kind == "sphere":
            obj = m.create_sphere(origin=origin, radius=dim("radius"), **common)
        elif kind == "torus":
            obj = m.create_torus(origin=origin, major_radius=dim("major_radius"),
                                 minor_radius=dim("minor_radius"), axis=axis, **common)
        elif kind == "spiral":
            obj = m.create_spiral(internal_radius=ent["radius"], spacing=ent["pitch"], faces=ent.get("faces", 8),
                                  turns=ent["turns"], width=ent["width"], thickness=ent["height"],
                                  elevation=ent.get("elevation", 0), **common)
        elif kind == "helix":
            obj = self._create_helix(ent, m, axis)
        else:
            obj = m.create_equationbased_surface(
                x_uv=ent["x_uv"], y_uv=ent["y_uv"], z_uv=ent["z_uv"], name=eid,
                u_start=dim("u_start", 0), u_end=dim("u_end", 1),
                v_start=dim("v_start", 0), v_end=dim("v_end", 1),
            )
        if not _truthy_api_result(obj):
            raise RuntimeError(f"PyAEDT failed creating {kind} {eid!r}")
        if getattr(obj, "name", eid) != eid:
            raise RuntimeError(f"PyAEDT changed the requested object name {eid!r}")
        record = {"plan_id": eid, "object_name": eid, "type": kind, "material": material}
        self.created_objects.append(record)
        return record

    @staticmethod
    def _create_helix(ent, modeler, axis):
        # PyAEDT 1.8 sweeps a named section in-place. Use a closed polygonal wire section.
        origin = list(vector(ent["origin"]))
        i = axis_index(axis)
        radial = (i + 1) % 3
        ring = []
        for j in range(24):
            point = origin.copy()
            theta = tau * j / 24
            point[radial] += ent["radius"] + ent["wire_radius"] * cos(theta)
            point[i] += ent["wire_radius"] * sin(theta)
            ring.append(point)
        profile = modeler.create_polyline(ring, name=ent["id"], material=ent["material"],
                                         close_surface=True, cover_surface=True)
        if not _truthy_api_result(profile):
            raise RuntimeError("could not create the helix cross-section")
        direction = [int(k == i) for k in range(3)]
        return modeler.create_helix(assignment=profile.name, origin=origin, x_start_dir=direction[0],
                                   y_start_dir=direction[1], z_start_dir=direction[2], turns=ent["turns"],
                                   right_hand=ent.get("right_hand", True),
                                   radius_increment=ent.get("radius_increment", 0), thread=ent["pitch"])

    def _apply_cad_transform(self, op):
        modeler = self._hfss.modeler
        kind = op["op"]
        source, *others = operation_targets(op)
        before = set(modeler.object_names)
        if source not in before or any(eid not in before for eid in others):
            raise ValueError(f"CAD operation references unavailable objects: {[source, *others]}")
        axis = op.get("axis", "Z").upper()
        remove, outputs = [], [source]
        if kind in DUPLICATIONS:
            outputs = op["result_ids"]
            options = {"assignment": source, "clones": len(outputs) + 1, "duplicate_assignment": False}
            if kind == "duplicate_along_line":
                ok, created = modeler.duplicate_along_line(vector=list(vector(op["vector"])), **options)
            else:
                ok, created = modeler.duplicate_around_axis(axis=axis, angle=op.get("angle", 90), **options)
            if not ok or len(created) != len(outputs) or len(set(created)) != len(outputs):
                raise RuntimeError("AEDT returned an unexpected duplicate count")
            self._name_cad_results(modeler, created, outputs, before)
            result = True
        elif kind == "connect":
            result = modeler.connect(assignment=[source, *others])
            remove = others
        elif kind == "intersect":
            keep = op.get("keep_originals", False)
            result = modeler.intersect(assignment=[source, *others], keep_originals=keep)
            if keep and _truthy_api_result(result):
                outputs = [op["result_id"]]
                self._name_cad_results(modeler, sorted(set(modeler.object_names) - before), outputs, before)
            else:
                remove = others
        elif kind == "sweep_around_axis":
            result = modeler.sweep_around_axis(assignment=source, axis=axis, sweep_angle=op.get("angle", 360))
        elif kind == "sweep_along_path":
            result = modeler.sweep_along_path(assignment=source, sweep_object=others[0])
            remove = others
        elif kind == "move":
            result = modeler.move(assignment=source, vector=list(vector(op["vector"])))
        elif kind == "rotate":
            result = modeler.rotate(assignment=source, axis=axis, angle=op.get("angle", 90))
        else:
            result = modeler.mirror(assignment=source, origin=list(vector(op["origin"])),
                                    vector=list(vector(op["vector"])))
        if not _truthy_api_result(result):
            raise RuntimeError("PyAEDT returned False/None or no objects")
        remaining = set(modeler.object_names)
        if set(remove) & remaining or not set(outputs) <= remaining:
            raise RuntimeError(f"unexpected CAD readback for {outputs}; expected consumed {remove}")
        prior = next((row for row in self.created_objects if row["plan_id"] == source), {})
        self.created_objects = [row for row in self.created_objects if row["plan_id"] not in remove]
        for eid in outputs:
            native = modeler[eid]
            origin, size = bbox_to_origin_size(native.bounding_box) or (None, None)
            record = next((row for row in self.created_objects if row["plan_id"] == eid), None)
            if record is None:
                record = {**prior, "plan_id": eid, "object_name": eid}
                self.created_objects.append(record)
            record.update(origin=origin, size=size)
        return {"status": "applied", "entities": outputs, "consumed": remove}

    @staticmethod
    def _name_cad_results(modeler, native, expected, before):
        if len(native) != len(expected) or set(native) & before or set(expected) & before:
            raise RuntimeError(f"could not identify new CAD objects for {expected}")
        for old, new in zip(native, expected):
            if old != new:
                modeler[old].name = new
        if not set(expected) <= set(modeler.object_names):
            raise RuntimeError(f"could not rename CAD results to {expected}")

    def _face_ids(self, ref, selectors):
        obj = self._hfss.modeler[ref]
        faces = list(obj.faces)
        if not faces:
            raise ValueError(f"{ref} has no selectable faces")
        if selectors is None:
            return [int(face.id) for face in faces]
        ids = []
        for selector in selectors:
            if type(selector) is int:
                matches = [face for face in faces if face.id == selector]
            else:
                axis = axis_index(selector[0])
                upper = selector.endswith("max")
                bbox = obj.bounding_box
                limit = float(bbox[axis + 3*upper])
                matches = [face for face in faces if face.center is not None and
                           abs(float(face.center[axis]) - limit) <= 1e-7]
            if len(matches) != 1:
                raise ValueError(f"{ref}.{selector} must resolve to exactly one face ID, found {len(matches)}")
            ids.append(int(matches[0].id))
        return ids

    def _apply_universal_em(self, op, unit):
        kind = op["op"]
        hfss = self._hfss
        row = em_record(op)
        ref = row["entity_ref"]
        refs = ref if isinstance(ref, list) else [ref]
        if kind == "assign_floquet_port":
            selector = op.get("face")
            if selector is None:
                ids = self._face_ids(ref, None)
                if len(ids) != 1:
                    raise ValueError("Floquet assignment on a multi-face entity requires a face selector")
            else:
                ids = self._face_ids(ref, [selector])
            options = {key: op[key] for key in ("lattice_origin", "lattice_a_end", "lattice_b_end",
                                                "renormalize", "deembed_distance") if key in op}
            result = hfss.create_floquet_port(assignment=ids, name=row["name"], modes=row["modes"], **options)
        elif kind == "assign_lattice_pair":
            owners = refs if len(refs) == 2 else refs * 2
            if len(owners) != 2:
                raise ValueError("lattice pair requires one or two face-owning entities")
            ids = [self._face_ids(owner, [selector])[0] for owner, selector in zip(owners, op["faces"])]
            if len(set(ids)) != 2:
                raise ValueError("lattice pair requires two distinct face IDs")
            options = {k: op[k] for k in ("reverse_v", "phase_delay", "phase_delay_param1", "phase_delay_param2") if k in op}
            result = hfss.assign_lattice_pair(assignment=ids, name=row["id"], **options)
        elif kind == "assign_finite_conductivity":
            assign = self._face_ids(ref, [op["face"]]) if "face" in op else refs
            thickness = op.get("thickness")
            options = {} if thickness is None else {"use_thickness": True, "thickness": f"{thickness}{unit}"}
            result = hfss.assign_finite_conductivity(assignment=assign, conductivity=op["conductivity"],
                                                     name=row["id"], **options)
        else:
            return self._apply_pml(op, row, unit)
        if not _truthy_api_result(result):
            raise RuntimeError("PyAEDT returned False/None")
        expected = row.get("name") or row.get("id")
        if getattr(result, "name", expected) != expected:
            raise RuntimeError(f"AEDT changed the requested boundary or port name {expected!r}")
        (self.ports if kind == "assign_floquet_port" else self.boundaries).append(row)
        return row

    def _apply_pml(self, op, row, unit):
        # The pinned PyAEDT has no assign_pml helper for existing faces.
        # HFSS 2026.1's native CreatePML wizard command returns no result.
        hfss = self._hfss
        modeler = hfss.modeler
        ref = row["entity_ref"]
        faces = self._face_ids(ref, op.get("faces"))
        native = getattr(getattr(hfss, "oboundary", None), "CreatePML", None)
        if not callable(native):
            raise RuntimeError("HFSS CreatePML is unavailable; PML requires native face IDs")
        freq = op["frequency_ghz"]
        from antenna_agent.modeling.preflight import C_MM_GHZ
        from antenna_agent.modeling.aedt_expression import LENGTH_MM

        pad = C_MM_GHZ / (4 * freq * LENGTH_MM[unit])
        thickness = op.get("thickness", pad / 2)
        rad_distance = op.get("rad_distance", pad)
        before = set(modeler.object_names)
        native(["NAME:PMLCreationSettings", "UserDrawnGroup:=", False, "PMLFaces:=", faces,
                "CreateJoiningObjs:=", True, "Thickness:=", f"{thickness}{unit}",
                "RadDist:=", f"{rad_distance}{unit}", "UseFreq:=", True,
                "MinFreq:=", f"{freq}GHz", "MinBeta:=", 0.0])
        modeler.refresh_all_ids()
        covers = sorted(set(modeler.object_names) - before)
        if len(covers) < len(faces):
            raise RuntimeError("CreatePML did not return a measurable PML cover for each selected face")
        row.update(native_objects=covers, native_faces=faces)
        self.boundaries.append(row)
        return row

    def save(self) -> dict[str, Any]:
        assert self._hfss is not None
        assert self.project_path is not None
        target = self._api_project_path or self._fs(self.project_path)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if Path(target).exists() or Path(target).is_symlink():
            raise PathSafetyError(f"refusing to overwrite existing project: {target}")
        ok = self._hfss.save_project(file_name=target, overwrite=False)
        if not ok:
            raise RuntimeError(f"save_project returned False for {target}")
        if self.workspace is not None:
            from antenna_agent.hfss.copy_guard import record_owned_work_copy

            record_owned_work_copy(self.workspace, self.project_path)
        return {
            "status": "saved",
            "project_path": str(self.project_path),
            "aedt_api_path": target,
        }

    def close_owned(self) -> dict[str, Any]:
        errors: list[str] = []
        if not self._owned:
            return {
                "status": "refused",
                "closed_owned_session": False,
                "errors": ["refuse to close foreign session"],
            }
        try:
            if self._hfss is not None:
                self._hfss.close_project(save=False)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"close_project {type(exc).__name__}: {exc}")
        try:
            if self._desktop is not None:
                self._desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"release {type(exc).__name__}: {exc}")
        process = finish_owned_process(self._pid, self._create_time)
        if process.get("error"):
            errors.append(process["error"])
        self._hfss = None
        self._desktop = None
        self._owned = False
        status = "reconcile_required" if process["reconcile_required"] else (
            "failed" if errors else "succeeded"
        )
        return {
            "status": status,
            **process,
            "closed_owned_session": True,
            "errors": errors,
        }

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        # New owned session for reopen verification.
        other = LiveBuildBackend(
            aedt_version=self.aedt_version,
            expected_executable=self.expected_executable,
            student_version=self.student_version,
            non_graphical=self.non_graphical,
            path_alias=self.path_alias,
            on_session_started=self.on_session_started,
        )
        from ansys.aedt.core import Desktop, Hfss, settings
        import psutil

        settings.enable_screen_logs = False
        api_path = other._fs(project_path)
        if not Path(api_path).is_file():
            return {"status": "failed", "reopened": False, "errors": ["saved project missing on reopen"]}
        baseline = {
            p.pid
            for p in psutil.process_iter(["name"])
            if (p.info["name"] or "").lower() == "ansysedt.exe"
        }
        desktop = Desktop(
            version=self.aedt_version,
            non_graphical=self.non_graphical,
            new_desktop=True,
            close_on_exit=False,
            student_version=self.student_version,
        )
        other._desktop = desktop
        pid = int(desktop.aedt_process_id)
        other._pid = pid
        other._create_time = process_create_time(pid)
        other._owned = bool(desktop.launched_by_pyaedt) and pid not in baseline
        if not other._owned:
            raise RuntimeError("unowned session on reopen; refuse")
        try:
            if other.on_session_started:
                other.on_session_started(pid)
            executable = Path(psutil.Process(pid).exe()).resolve()
            if executable != Path(self.expected_executable).resolve():
                raise RuntimeError(f"AEDT executable mismatch on reopen: {executable}")
            project = desktop.odesktop.OpenProject(api_path)
            if project is None:
                raise RuntimeError("saved project could not be opened")
            project_name = project.GetName()
            if design_name not in desktop.design_list(project_name):
                raise RuntimeError(f"requested design missing on reopen: {design_name!r}")
            hfss = Hfss(
                project=project_name,
                design=design_name,
                version=self.aedt_version,
                non_graphical=self.non_graphical,
                new_desktop=False,
                aedt_process_id=pid,
                close_on_exit=False,
            )
            other._hfss = hfss
            if hfss.design_name != design_name or not Path(hfss.project_file).samefile(project_path):
                raise RuntimeError("reopened project or design identity mismatch")
            names = list(hfss.modeler.object_names)
            objects = []
            face_owners: dict[str, str] = {}
            object_ids: dict[str, str] = {}
            for n in names:
                row: dict[str, Any] = {"plan_id": n, "object_name": n}
                try:
                    obj = hfss.modeler[n]
                    object_ids[str(obj.id)] = n
                    for face in obj.faces:
                        face_owners[str(face.id)] = n
                    mat = getattr(obj, "material_name", None)
                    if mat not in (None, ""):
                        row["material"] = str(mat)
                    if hasattr(obj, "bounding_box"):
                        bbox = list(obj.bounding_box)
                        row["bounding_box"] = bbox
                        parsed = bbox_to_origin_size(bbox)
                        if parsed is not None:
                            row["origin"], row["size"] = parsed
                except Exception as exc:  # noqa: BLE001
                    row["read_error"] = f"{type(exc).__name__}: {exc}"
                objects.append(row)
            port_rows = []
            boundaries = []
            try:
                for b in hfss.boundaries:
                    btype = str(getattr(b, "type", "") or "")
                    if btype.lower().replace(" ", "") == "floquetport":
                        btype = "Floquet Port"
                    props = getattr(b, "props", None)
                    assignment = None
                    if isinstance(props, dict):
                        for key in ("Objects", "Faces", "Assignment", "ObjectsList"):
                            raw = props.get(key)
                            if isinstance(raw, list) and raw:
                                owners = {
                                    (face_owners if key == "Faces" else object_ids).get(str(v), str(v))
                                    for v in raw
                                }
                                if len(owners) == 1:
                                    assignment = next(iter(owners))
                                elif owners:
                                    assignment = sorted(owners)
                                else:
                                    assignment = "unknown"
                                break
                            if isinstance(raw, str) and raw.strip():
                                assignment = raw.strip()
                                break
                    if assignment is None:
                        for attr in ("object_name", "assignment", "entity"):
                            val = getattr(b, attr, None)
                            if isinstance(val, str) and val.strip():
                                assignment = val.strip()
                                break
                            if isinstance(val, (list, tuple)) and val:
                                assignment = str(val[0])
                                break
                    if "Port" in btype:
                        line = None
                        modes = props.get("Modes", {}) if isinstance(props, dict) else {}
                        mode = modes.get("Mode1", {})
                        raw_line = mode.get("IntLine", {})
                        positions = raw_line.get("GeometryPosition")
                        if isinstance(positions, list) and len(positions) == 2:
                            # AEDT 2026 serializes attached endpoints as geometry
                            # positions in model units instead of Start/End.
                            try:
                                line = [[float(pos[f"{axis}Position"]) for axis in "XYZ"]
                                        for pos in positions if pos.get("hasXYZ") is True]
                                if len(line) != 2:
                                    line = None
                            except (KeyError, ValueError, TypeError):
                                line = None
                        if raw_line.get("Start") and raw_line.get("End"):
                            from ansys.aedt.core.generic.numbers_utils import Quantity
                            try:
                                line = [[float(Quantity(v).to(hfss.modeler.model_units).value)
                                         for v in raw_line[k]] for k in ("Start", "End")]
                            except (ValueError, TypeError, AttributeError):
                                line = None
                        port_rows.append(
                            {
                                "name": b.name,
                                "type": btype,
                                "object_name": b.name,
                                # Prefer assigned geometry sheet name when AEDT exposes it.
                                "entity_ref": assignment or "unknown",
                                "integration_line": line,
                                **({"modes": props.get("NumModes")} if btype == "Floquet Port" else {}),
                                "impedance_ohm": (
                                    props.get("Impedance")
                                    or props.get("Resistance")
                                    or props.get("RenormImp")
                                    or (mode.get("RenormImp") if isinstance(mode, dict) else None)
                                    if isinstance(props, dict)
                                    else None
                                ),
                            }
                        )
                    else:
                        boundary_row = {
                            "name": b.name,
                            "id": b.name,
                            "type": btype,
                            "entity_ref": assignment or "unknown",
                        }
                        if isinstance(props, dict) and btype.lower() == "lumped rlc":
                            for source_key, target_key in (
                                ("Resistance", "resistance_ohm"),
                                ("Inductance", "inductance_h"),
                                ("Capacitance", "capacitance_f"),
                            ):
                                if source_key in props:
                                    boundary_row[target_key] = props[source_key]
                            for direction_key in ("StartDirection", "Start Direction", "Direction"):
                                if direction_key in props:
                                    boundary_row["start_direction"] = props[direction_key]
                                    break
                        boundaries.append(boundary_row)
            except Exception as exc:  # noqa: BLE001
                boundaries.append({"read_error": f"{type(exc).__name__}: {exc}"})
            for row in self.boundaries:
                if row.get("type") == "PML" and row.get("native_objects"):
                    if set(row["native_objects"]) <= set(names) and all(
                        face_owners.get(str(fid)) == row["entity_ref"] for fid in row["native_faces"]
                    ):
                        boundaries.append({**row, "name": row["id"]})
            result = {
                "status": "reopened",
                "reopened": True,
                "design_name": hfss.design_name,
                "aedt_api_path": api_path,
                "objects": objects,
                "ports": port_rows,
                "boundaries": boundaries,
                "hfss_solved": False,
                "backend": "live",
                "reopen_diff_hint": {
                    "object_names": [o.get("object_name") for o in objects],
                    "port_names": [p.get("name") for p in port_rows],
                    "boundary_names": [b.get("name") for b in boundaries if b.get("name")],
                },
            }
            variables = _read_variables(hfss, project=False) or {}
            variables.update(_read_variables(hfss, project=True) or {})
            result["design_variables"] = variables
            missing = self.design_variables.keys() - variables.keys()
            if missing:
                raise RuntimeError(f"variables missing on reopen: {sorted(missing)}")
        except Exception as exc:  # noqa: BLE001 — report the failure with its actual release state
            result = {
                "status": "failed", "reopened": False, "backend": "live",
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        finally:
            release = other.close_owned()
        result["release"] = release
        if release.get("status") != "succeeded":
            result["reopened"] = False
            result["status"] = "reopen_release_failed"
        return result
