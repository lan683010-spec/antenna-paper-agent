"""Live PyAEDT build backend for whitelist center-fed dipole (no solve)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from antenna_agent.hfss.solver_paths import aedt_api_path, design_name_allowed
from antenna_agent.modeling.families import ALL_BUILDER_OPERATIONS, BUILDER_OPERATIONS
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
    """Build lumped-port integration endpoints from a declared direction token."""
    ox = float(origin.get("x", 0) or 0)
    oy = float(origin.get("y", 0) or 0)
    oz = float(origin.get("z", 0) or 0)
    sx = float(size.get("x", 0) or 0)
    sy = float(size.get("y", 0) or 0)
    sz = float(size.get("z", 0) or 0)
    axis = str(direction).strip().lower()
    if axis == "x":
        return [ox, oy + sy / 2, oz], [ox + sx, oy + sy / 2, oz]
    if axis == "y":
        return [ox + sx / 2, oy, oz], [ox + sx / 2, oy + sy, oz]
    if axis == "z":
        # Requires a non-zero sheet thickness axis; XY sheet cannot invent z span.
        if abs(sz) <= 0:
            raise ValueError("integration_line=z requires non-zero size.z on the port entity")
        return [ox + sx / 2, oy + sy / 2, oz], [ox + sx / 2, oy + sy / 2, oz + sz]
    raise ValueError(f"unsupported integration_line direction: {direction!r}")


def _truthy_api_result(result: Any) -> bool:
    if result is False or result is None:
        return False
    return True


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
        on_session_started: Callable[[int], None] | None = None,
    ) -> None:
        self.aedt_version = aedt_version
        self.expected_executable = expected_executable
        self.student_version = student_version
        self.non_graphical = non_graphical
        self.path_alias = path_alias
        self.on_session_started = on_session_started
        self._desktop = None
        self._hfss = None
        self._owned = False
        self._pid: int | None = None
        self.created_objects: list[dict[str, Any]] = []
        self.ports: list[dict[str, Any]] = []
        self.boundaries: list[dict[str, Any]] = []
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
        if name in {"create_box", "create_air_region"}:
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            size = ent.get("size") or {}
            obj = modeler.create_box(
                origin=[origin.get("x", 0), origin.get("y", 0), origin.get("z", 0)],
                sizes=[size["x"], size["y"], size["z"]],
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
                origin=[origin.get("x", 0), origin.get("y", 0), origin.get("z", 0)],
                radius=radius,
                height=height,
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
                origin=[origin.get("x", 0), origin.get("y", 0), origin.get("z", 0)],
                radius=radius,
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
                origin=[origin.get("x", 0), origin.get("y", 0), origin.get("z", 0)],
                sizes=dims,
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
                start, end = integration_line_endpoints(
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
            result = self._hfss.wave_port(
                assignment=sheet,
                name=port_name,
                impedance=impedance,
                renormalize=True,
                deembed=deembed,
                create_pec_cap=create_pec_cap,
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
        return {
            "status": "saved",
            "project_path": str(self.project_path),
            "aedt_api_path": target,
        }

    def close_owned(self) -> dict[str, Any]:
        import psutil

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
        exited = None
        terminated = False
        try:
            if self._pid is not None:
                if psutil.pid_exists(self._pid):
                    proc = psutil.Process(self._pid)
                    try:
                        proc.wait(timeout=45)
                    except psutil.TimeoutExpired:
                        try:
                            proc.terminate()
                            proc.wait(timeout=15)
                            terminated = True
                        except Exception as kill_exc:  # noqa: BLE001
                            try:
                                proc.kill()
                                proc.wait(timeout=10)
                                terminated = True
                            except Exception as kill2:  # noqa: BLE001
                                errors.append(
                                    f"wait_exit TimeoutExpired then kill failed: "
                                    f"{type(kill_exc).__name__}/{type(kill2).__name__}"
                                )
                exited = not psutil.pid_exists(self._pid)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wait_exit {type(exc).__name__}: {exc}")
        self._hfss = None
        self._desktop = None
        self._owned = False
        return {
            "status": "succeeded" if not errors else "failed",
            "closed_owned_session": True,
            "process_exited": exited,
            "terminated_after_timeout": terminated,
            "pid": self._pid,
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
                        boundaries.append(
                            {
                                "name": b.name,
                                "id": b.name,
                                "type": btype,
                                "entity_ref": assignment or "unknown",
                            }
                        )
            except Exception as exc:  # noqa: BLE001
                boundaries.append({"read_error": f"{type(exc).__name__}: {exc}"})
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
