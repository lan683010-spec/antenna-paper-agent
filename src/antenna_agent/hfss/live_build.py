"""Live PyAEDT build backend for whitelist center-fed dipole (no solve)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from antenna_agent.hfss.solver_paths import aedt_api_path, design_name_allowed
from antenna_agent.modeling.families import BUILDER_OPERATIONS
from antenna_agent.paths import PathSafetyError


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
        if name not in BUILDER_OPERATIONS:
            return {"status": "unsupported", "op": name}
        unit = plan.get("length_unit") or "mm"
        entities = {e["id"]: e for e in plan.get("entities") or [] if e.get("id")}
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
        if name == "create_rectangle":
            modeler = self._hfss.modeler
            ent = entities[str(op.get("entity_id"))]
            origin = ent.get("origin") or {}
            size = ent.get("size") or {}
            obj = modeler.create_rectangle(
                orientation="XY",
                origin=[origin.get("x", 0), origin.get("y", 0), origin.get("z", 0)],
                sizes=[size["x"], size["y"]],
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
                "unit": unit,
            }
            self.created_objects.append(record)
            return {"status": "applied", "object": record}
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
        try:
            if self._pid is not None:
                if psutil.pid_exists(self._pid):
                    psutil.Process(self._pid).wait(timeout=180)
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
            for n in names:
                row: dict[str, Any] = {"plan_id": n, "object_name": n}
                try:
                    obj = hfss.modeler[n]
                    mat = getattr(obj, "material_name", None)
                    if mat not in (None, ""):
                        row["material"] = str(mat)
                    if hasattr(obj, "bounding_box"):
                        row["bounding_box"] = list(obj.bounding_box)
                except Exception as exc:  # noqa: BLE001
                    row["read_error"] = f"{type(exc).__name__}: {exc}"
                objects.append(row)
            port_rows = []
            try:
                for b in hfss.boundaries:
                    btype = str(b.type)
                    if "Port" in btype:
                        port_rows.append(
                            {
                                "name": b.name,
                                "type": btype,
                                "object_name": b.name,
                                "entity_ref": "unknown",
                            }
                        )
            except Exception:
                port_rows = []
            boundaries = []
            try:
                for b in hfss.boundaries:
                    if "Port" not in str(b.type):
                        boundaries.append({"name": b.name, "type": str(b.type)})
            except Exception:
                boundaries = []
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
