"""Live PyAEDT backend. Import only on HFSS-capable interpreters; never on core import."""

from __future__ import annotations

from pathlib import Path
from typing import Any


PORT_TYPES = {"Lumped Port", "Wave Port", "Floquet Port", "Terminal", "Circuit Port"}


class LivePyaedtBackend:
    """Owned-session read-only backend adapted from lesson05 safety rules."""

    def __init__(
        self,
        *,
        aedt_version: str,
        expected_executable: str,
        student_version: bool = False,
        new_desktop: bool = True,
        path_alias: dict[str, Any] | None = None,
        injected_hfss: Any | None = None,
        injected_desktop: Any | None = None,
        injected_pid: int | None = None,
    ) -> None:
        self.aedt_version = aedt_version
        self.expected_executable = expected_executable
        self.student_version = student_version
        self.new_desktop = new_desktop
        self.path_alias = path_alias
        self._desktop = injected_desktop
        self._hfss = injected_hfss
        self._owned = injected_hfss is not None
        self._pid: int | None = injected_pid if injected_hfss is not None else None
        self._injected = injected_hfss is not None
        self._stages: dict[str, Any] = {
            "desktop": "injected" if injected_desktop is not None else "not_attempted",
            "ownership": "injected_owned" if injected_hfss is not None else "not_attempted",
            "project": "injected" if injected_hfss is not None else "not_attempted",
            "design": "injected" if injected_hfss is not None else "not_attempted",
        }

    def has_owned_resources(self) -> bool:
        return bool(self._owned and self._desktop is not None)

    def session_stages(self) -> dict[str, Any]:
        return dict(self._stages)

    def open_project(self, *, work_copy: str, design_name: str, non_graphical: bool) -> dict[str, Any]:
        import psutil
        from ansys.aedt.core import Desktop, Hfss, settings

        from antenna_agent.hfss.solver_paths import aedt_api_path, design_name_allowed

        if not design_name_allowed(design_name):
            raise ValueError("design_name must be non-empty (Chinese allowed)")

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
            non_graphical=non_graphical,
            new_desktop=bool(self.new_desktop),
            close_on_exit=False,
            student_version=self.student_version,
        )
        self._desktop = desktop
        self._stages["desktop"] = "created"
        pid = int(desktop.aedt_process_id)
        self._pid = pid
        actual = str(desktop.odesktop.GetVersion())
        executable = str(psutil.Process(pid).exe())
        owned = bool(desktop.launched_by_pyaedt) and pid not in baseline
        self._owned = owned
        self._stages["ownership"] = "owned" if owned else "foreign_or_unknown"
        self._stages["pid"] = pid
        self._stages["executable"] = executable
        if not owned or actual.split(".")[:2] != self.aedt_version.split(".")[:2]:
            raise RuntimeError("unowned session or AEDT version mismatch; refuse open")
        if Path(executable).resolve() != Path(self.expected_executable).resolve():
            raise RuntimeError(f"AEDT executable mismatch: {executable}")

        # HFSS project paths must be ASCII; design names may be Chinese.
        api_work_copy = aedt_api_path(Path(work_copy), self.path_alias)
        project = desktop.odesktop.OpenProject(api_work_copy)
        self._stages["project"] = "opened"
        self._stages["project_file"] = api_work_copy
        self._stages["project_file_logical"] = str(work_copy)
        names = list(desktop.design_list(project.GetName()))
        if design_name not in names:
            self._stages["design"] = "missing"
            raise ValueError(
                f"design {design_name!r} missing; refuse empty design creation; available={names}"
            )
        hfss = Hfss(
            project=api_work_copy,
            design=design_name,
            version=self.aedt_version,
            non_graphical=non_graphical,
            new_desktop=False,
            aedt_process_id=pid,
            close_on_exit=False,
        )
        if hfss.design_name != design_name or not Path(hfss.project_file).samefile(Path(work_copy)):
            self._stages["design"] = "mismatch"
            raise RuntimeError("opened project/design mismatch")
        self._hfss = hfss
        self._stages["design"] = "selected"
        return {
            "status": "selected",
            "project_file": str(hfss.project_file),
            "aedt_api_path": api_work_copy,
            "design_list": names,
            "actual_design_name": hfss.design_name,
            "non_graphical": non_graphical,
            "aedt_version": actual,
            "owned_by_this_read": owned,
            "pid": pid,
            "executable": executable,
            "stages": dict(self._stages),
        }

    def read_variables(self) -> dict[str, Any]:
        assert self._hfss is not None
        errors: list[str] = []
        manager = self._hfss.variable_manager
        try:
            design = dict(manager.design_variables)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"design_variables {type(exc).__name__}: {exc}")
            design = {}
        items = {}
        for name, value in design.items():
            try:
                items[name] = {
                    "expression": str(value.expression),
                    "entity_ref": "unknown",
                    "note": "variable→entity geometry mapping not verified",
                }
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} {type(exc).__name__}: {exc}")
                items[name] = None
        status = ("partial" if items else "failed") if errors else ("read" if items else "empty")
        return {"status": status, "count": len(items), "items": items, "errors": errors}

    def read_ports_and_boundaries(self) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self._hfss is not None
        errors: list[str] = []
        rows: list[dict[str, Any]] = []
        try:
            boundaries = list(self._hfss.boundaries)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"boundaries {type(exc).__name__}: {exc}")
            boundaries = []
        for boundary in boundaries:
            try:
                rows.append(
                    {
                        "name": boundary.name,
                        "type": boundary.type,
                        "position": "unknown",
                        "entity_ref": "unknown",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"boundary {type(exc).__name__}: {exc}")
                rows.append({"name": None, "type": None, "position": "unknown"})
        ports = [
            row
            for row in rows
            if str(row["type"]) in PORT_TYPES or str(row["type"]).endswith("Port")
        ]
        others = [row for row in rows if row not in ports]

        def pack(items: list[dict[str, Any]]) -> dict[str, Any]:
            status = ("partial" if items else "failed") if errors else ("read" if items else "empty")
            return {"status": status, "count": len(items), "items": items, "errors": list(errors)}

        return pack(ports), pack(others)

    def read_entities(self) -> dict[str, Any]:
        assert self._hfss is not None
        errors: list[str] = []
        items: list[dict[str, Any]] = []
        try:
            modeler = self._hfss.modeler
            names = list(getattr(modeler, "object_names", []) or [])
            solid_names = set(getattr(modeler, "solid_names", []) or [])
            sheet_names = set(getattr(modeler, "sheet_names", []) or [])
            line_names = set(getattr(modeler, "line_names", []) or [])
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "count": 0,
                "items": [],
                "errors": [f"modeler {type(exc).__name__}: {exc}"],
            }
        for name in names:
            row: dict[str, Any] = {
                "name": name,
                "type": "unknown",
                "material": "unknown",
                "bounding_box": "unknown",
                "history_ops": "unknown",
            }
            # Prefer group membership lists; object_type may hit flaky GetObjectsInGroup.
            if name in solid_names:
                row["type"] = "Solid"
            elif name in sheet_names:
                row["type"] = "Sheet"
            elif name in line_names:
                row["type"] = "Line"
            obj = None
            try:
                obj = modeler[name]
                if row["type"] == "unknown":
                    row["type"] = str(
                        getattr(obj, "object_type", None) or getattr(obj, "type", "unknown")
                    )
            except Exception as exc:  # noqa: BLE001
                if row["type"] == "unknown":
                    errors.append(f"{name} type {type(exc).__name__}: {exc}")
            # Prefer Object3d properties (PyAEDT Modeler3D has no get_object_material /
            # get_bounding_dimension(name) in this install).
            try:
                if obj is not None and hasattr(obj, "material_name"):
                    mat = getattr(obj, "material_name", None)
                    row["material"] = str(mat) if mat not in (None, "") else "unknown"
                else:
                    row["material"] = "not_available_in_api"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} material {type(exc).__name__}: {exc}")
            try:
                if obj is not None and hasattr(obj, "bounding_box"):
                    bbox = obj.bounding_box
                    row["bounding_box"] = list(bbox) if bbox is not None else "unknown"
                else:
                    row["bounding_box"] = "not_available_in_api"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} bbox {type(exc).__name__}: {exc}")
            try:
                if obj is not None and callable(getattr(obj, "history", None)):
                    hist = obj.history()
                    # Keep a compact, checkable summary; do not invent dimensions.
                    if hist is None:
                        row["history_ops"] = "unknown"
                    elif hasattr(hist, "children"):
                        children = getattr(hist, "children", None) or {}
                        row["history_ops"] = {
                            "status": "partial",
                            "command": getattr(hist, "command", None) or getattr(hist, "name", None),
                            "child_names": list(children.keys()) if isinstance(children, dict) else "unknown",
                        }
                    else:
                        row["history_ops"] = {
                            "status": "partial",
                            "repr": str(hist)[:500],
                        }
                else:
                    row["history_ops"] = "not_available_in_api"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} history {type(exc).__name__}: {exc}")
            items.append(row)
        status = ("partial" if items else "failed") if errors else ("read" if items else "empty")
        return {"status": status, "count": len(items), "items": items, "errors": errors}

    def read_materials(self) -> dict[str, Any]:
        assert self._hfss is not None
        errors: list[str] = []
        items: list[dict[str, Any]] = []
        try:
            names = list(getattr(self._hfss.modeler, "object_names", []) or [])
            seen: set[str] = set()
            for name in names:
                try:
                    obj = self._hfss.modeler[name]
                    mat_raw = getattr(obj, "material_name", None)
                    if mat_raw in (None, ""):
                        errors.append(f"{name} material unknown")
                        continue
                    mat = str(mat_raw)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{name} {type(exc).__name__}: {exc}")
                    continue
                if mat not in seen:
                    seen.add(mat)
                    items.append({"name": mat, "assigned_to": name})
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "count": 0,
                "items": [],
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        status = ("partial" if items else "failed") if errors else ("read" if items else "empty")
        return {"status": status, "count": len(items), "items": items, "errors": errors}

    def read_setups(self) -> dict[str, Any]:
        assert self._hfss is not None
        errors: list[str] = []
        items: list[dict[str, Any]] = []
        try:
            setups = list(self._hfss.setups)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"setups {type(exc).__name__}: {exc}")
            setups = []
        for setup in setups:
            try:
                props = dict(setup.props)
                # Sweeps: do not hardcode []; mark unknown when not enumerated.
                sweeps: dict[str, Any]
                try:
                    raw_sweeps = list(getattr(setup, "sweeps", []) or [])
                    if raw_sweeps:
                        sweeps = {
                            "status": "partial",
                            "items": [{"name": getattr(s, "name", None)} for s in raw_sweeps],
                            "note": "names only; full sweep props not verified",
                        }
                    else:
                        sweeps = {
                            "status": "unknown",
                            "items": None,
                            "note": "empty attribute does not prove zero sweeps configured",
                        }
                except Exception as exc:  # noqa: BLE001
                    sweeps = {
                        "status": "not_read",
                        "items": None,
                        "errors": [f"{type(exc).__name__}: {exc}"],
                    }
                items.append(
                    {
                        "name": setup.name,
                        "frequency": props.get("Frequency"),
                        "max_delta_s": props.get("MaxDeltaS"),
                        "maximum_passes": props.get("MaximumPasses"),
                        "sweeps": sweeps,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"setup {type(exc).__name__}: {exc}")
        status = ("partial" if items else "failed") if errors else ("read" if items else "empty")
        return {"status": status, "count": len(items), "items": items, "errors": errors}

    def analyze_setup(
        self,
        *,
        setup_name: str,
        action_id: str | None = None,
        max_cores: int | None = None,
        deadline_unix: float | None = None,
        max_wall_time_minutes: float | None = None,
    ) -> dict[str, Any]:
        """Call PyAEDT Analyze on an owned open design. Requires open_project first."""
        import inspect
        import time

        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": ["no owned HFSS session; open work copy first"],
            }
        if deadline_unix is not None and time.time() > float(deadline_unix):
            return {
                "ok": False,
                "analyze_called": False,
                "state": "unknown",
                "hfss_solved": False,
                "errors": ["deadline_unix already passed before analyze"],
                "budget": {"deadline_unix": deadline_unix},
            }
        setup = None
        try:
            for s in list(self._hfss.setups or []):
                if getattr(s, "name", None) == setup_name:
                    setup = s
                    break
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": [f"setup enumerate {type(exc).__name__}: {exc}"],
            }
        if setup is None:
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": [f"setup {setup_name!r} not found"],
            }
        # Pass trusted resource caps into SDK when the callable accepts them.
        analyze_kwargs: dict[str, Any] = {}
        if max_cores is not None:
            analyze_kwargs["cores"] = int(max_cores)
            analyze_kwargs["num_cores"] = int(max_cores)
        try:
            sig = inspect.signature(setup.analyze)
            params = sig.parameters
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if params and not has_var_kw:
                analyze_kwargs = {
                    k: v for k, v in analyze_kwargs.items() if k in params
                }
            # VAR_KEYWORD / empty signature (test doubles): keep cores kwargs as-is.
        except (TypeError, ValueError):
            pass
        try:
            import threading

            started = time.time()
            wall_s = (
                float(max_wall_time_minutes) * 60.0
                if max_wall_time_minutes is not None
                else None
            )
            # Join timeout: earliest of wall remaining / deadline remaining.
            join_timeout = wall_s
            if deadline_unix is not None:
                rem = float(deadline_unix) - started
                if rem <= 0:
                    return {
                        "ok": False,
                        "analyze_called": False,
                        "state": "unknown",
                        "hfss_solved": False,
                        "errors": ["deadline_unix already passed before analyze"],
                        "budget": {"deadline_unix": deadline_unix},
                    }
                join_timeout = rem if join_timeout is None else min(join_timeout, rem)

            box: dict[str, Any] = {"done": False, "result": None, "error": None}

            def _call() -> None:
                try:
                    box["result"] = (
                        setup.analyze(**analyze_kwargs)
                        if analyze_kwargs
                        else setup.analyze()
                    )
                except Exception as exc:  # noqa: BLE001
                    box["error"] = exc
                finally:
                    box["done"] = True

            thr = threading.Thread(target=_call, name=f"hfss-analyze-{setup_name}", daemon=True)
            thr.start()
            if join_timeout is not None and join_timeout > 0:
                thr.join(timeout=join_timeout)
            else:
                thr.join()
            elapsed = time.time() - started

            if not box["done"]:
                # Deadline/wall hit while SDK still running — unknown, keep identity for reconcile.
                job = f"live-job:{action_id or setup_name}:{self._pid}"
                self._stages["analyze"] = "unknown_timeout"
                return {
                    "ok": False,
                    "analyze_called": True,
                    "state": "unknown",
                    "hfss_solved": False,
                    "external_job_id": job,
                    "errors": [
                        "analyze join timeout (wall/deadline); do not assume success; "
                        "do not blind-retry"
                    ],
                    "analyze_kwargs": analyze_kwargs,
                    "elapsed_s": elapsed,
                    "budget": {
                        "max_wall_time_minutes": max_wall_time_minutes,
                        "deadline_unix": deadline_unix,
                        "max_cores": max_cores,
                        "join_timeout_s": join_timeout,
                    },
                    "owned_pid": self._pid,
                }

            if box["error"] is not None:
                exc = box["error"]
                return {
                    "ok": False,
                    "analyze_called": True,
                    "state": "failed",
                    "hfss_solved": False,
                    "errors": [f"Analyze {type(exc).__name__}: {exc}"],
                    "analyze_kwargs": analyze_kwargs,
                    "elapsed_s": elapsed,
                }

            result = box["result"]
            if wall_s is not None and elapsed > wall_s:
                return {
                    "ok": False,
                    "analyze_called": True,
                    "state": "unknown",
                    "hfss_solved": False,
                    "errors": [
                        f"analyze exceeded max_wall_time_minutes "
                        f"({elapsed:.4f}s > {wall_s:.4f}s); do not assume success"
                    ],
                    "analyze_kwargs": analyze_kwargs,
                    "elapsed_s": elapsed,
                    "budget": {
                        "max_wall_time_minutes": max_wall_time_minutes,
                        "deadline_unix": deadline_unix,
                        "max_cores": max_cores,
                    },
                }
            if deadline_unix is not None and time.time() > float(deadline_unix):
                return {
                    "ok": False,
                    "analyze_called": True,
                    "state": "unknown",
                    "hfss_solved": False,
                    "errors": ["deadline_unix passed during/after analyze"],
                    "analyze_kwargs": analyze_kwargs,
                    "elapsed_s": elapsed,
                }
            if result is False:
                return {
                    "ok": False,
                    "analyze_called": True,
                    "state": "failed",
                    "hfss_solved": False,
                    "sdk_result": "False",
                    "errors": ["SDK analyze returned False"],
                    "analyze_kwargs": analyze_kwargs,
                }
            job = f"live-job:{action_id or setup_name}:{self._pid}"
            self._stages["analyze"] = "submitted"
            return {
                "ok": True,
                "analyze_called": True,
                "state": "running",
                "hfss_solved": False,
                "external_job_id": job,
                "setup_name": setup_name,
                "sdk_result": str(result)[:200] if result is not None else None,
                "errors": [],
                "analyze_kwargs": analyze_kwargs,
                "elapsed_s": elapsed,
                "budget": {
                    "max_wall_time_minutes": max_wall_time_minutes,
                    "deadline_unix": deadline_unix,
                    "max_cores": max_cores,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "analyze_called": True,
                "state": "failed",
                "hfss_solved": False,
                "errors": [f"Analyze {type(exc).__name__}: {exc}"],
                "analyze_kwargs": analyze_kwargs,
            }

    def query_analyze(self, *, external_job_id: str | None, setup_name: str | None = None) -> dict[str, Any]:
        if self._hfss is None or not self._owned:
            return {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "errors": [],
                "note": "no owned session to query",
            }
        if not external_job_id or not str(external_job_id).startswith("live-job:"):
            return {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "errors": [],
                "note": "unowned or unknown job id",
            }
        name = setup_name
        if not name and ":" in str(external_job_id):
            parts = str(external_job_id).split(":")
            if len(parts) >= 2:
                name = parts[1]
        solved = False
        errors: list[str] = []
        try:
            for s in list(self._hfss.setups or []):
                if name and getattr(s, "name", None) != name:
                    continue
                props = getattr(s, "props", {}) or {}
                # Prefer explicit solved flags when present; else leave unknown.
                flag = props.get("IsSolved") or props.get("Solved") or getattr(s, "is_solved", None)
                if flag is True:
                    solved = True
                    break
                if flag is False:
                    solved = False
                if hasattr(s, "is_solved"):
                    try:
                        solved = bool(s.is_solved)
                        break
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"is_solved {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "errors": [f"query {type(exc).__name__}: {exc}"],
            }
        if errors and not solved:
            return {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "external_job_id": external_job_id,
                "errors": errors,
            }
        return {
            "ok": True,
            "state": "succeeded" if solved else "running",
            "hfss_solved": bool(solved),
            "analyze_called": False,
            "external_job_id": external_job_id,
            "errors": errors,
        }

    def export_sparams(
        self,
        *,
        port_order: list[str] | None = None,
        frequencies_ghz: list[float] | None = None,
        reference_impedance_ohm: float = 50.0,
        setup_name: str | None = None,
    ) -> dict[str, Any]:
        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "errors": ["no owned HFSS session for export"],
                "source_mode": "live",
            }
        try:
            import inspect
            import tempfile

            from antenna_agent.metrics.touchstone import import_touchstone_ri

            odesign = getattr(self._hfss, "odesign", None)
            if not hasattr(self._hfss, "export_touchstone"):
                return {
                    "ok": False,
                    "errors": ["PyAEDT export_touchstone unavailable; refuse synthetic S"],
                    "source_mode": "live",
                    "odesign_present": odesign is not None,
                }
            export_path = str(Path(tempfile.mkdtemp(prefix="aa_export_")) / "export.sNp")
            sweep = "LastAdaptive"
            # Locked signature: export_touchstone(setup, sweep, output_file, ...)
            fn = self._hfss.export_touchstone
            try:
                sig = inspect.signature(fn)
                params = list(sig.parameters)
            except (TypeError, ValueError):
                params = []
            if len(params) >= 3 or not params:
                result = fn(setup_name or "", sweep, export_path)
            else:
                # Older unexpected 2-arg forms — still refuse silent inventing.
                result = fn(setup_name or "", export_path)
            if result is False:
                return {
                    "ok": False,
                    "errors": ["export_touchstone returned False"],
                    "source_mode": "live",
                    "touchstone_path": export_path,
                }
            out = Path(export_path)
            if not out.is_file() or out.stat().st_size < 8:
                return {
                    "ok": False,
                    "errors": ["export_touchstone did not create a usable file"],
                    "source_mode": "live",
                    "touchstone_path": export_path,
                }
            try:
                data = import_touchstone_ri(
                    out.read_text(encoding="utf-8", errors="replace"),
                    port_order=list(port_order) if port_order else None,
                    source_mode="live",
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "errors": [f"touchstone parse failed: {type(exc).__name__}: {exc}"],
                    "source_mode": "live",
                    "touchstone_path": export_path,
                }
            data["ok"] = True
            data["touchstone_path"] = export_path
            data["solve_completed"] = True
            data["note"] = "Live Touchstone export parsed to sparam_v1"
            if frequencies_ghz:
                data["requested_frequencies_ghz"] = list(frequencies_ghz)
            data["reference_impedance_ohm"] = float(
                data.get("reference_impedance_ohm") or reference_impedance_ohm
            )
            data["odesign_present"] = odesign is not None
            return data
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "errors": [f"export {type(exc).__name__}: {exc}"],
                "source_mode": "live",
            }

    def cancel_analyze(self, *, external_job_id: str | None) -> dict[str, Any]:
        if not self._owned or self._hfss is None:
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": ["unowned session; cancel not confirmed"],
            }
        if not external_job_id or not str(external_job_id).startswith("live-job:"):
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": ["unowned job; cancel not confirmed"],
            }
        try:
            if hasattr(self._hfss, "stop_simulations"):
                self._hfss.stop_simulations()
                return {
                    "ok": True,
                    "cancel_requested": True,
                    "actually_cancelled": True,
                    "external_job_id": external_job_id,
                    "errors": [],
                }
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "external_job_id": external_job_id,
                "errors": ["stop_simulations API unavailable; cancel not confirmed"],
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": [f"cancel {type(exc).__name__}: {exc}"],
            }

    def close_owned(self) -> dict[str, Any]:
        import psutil

        errors: list[str] = []
        closed = None
        released = None
        exited: bool | None = None
        if not self._owned:
            return {
                "status": "refused",
                "project_closed": False,
                "closed_owned_session": False,
                "ownership": "unknown_or_foreign",
                "errors": ["refuse to close foreign/unowned session"],
            }
        try:
            if self._hfss is not None:
                closed = self._hfss.close_project(save=False)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"close_project {type(exc).__name__}: {exc}")
        try:
            if self._desktop is not None:
                released = self._desktop.release_desktop(
                    close_projects=True, close_on_exit=True
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"release {type(exc).__name__}: {exc}")
        try:
            if self._pid is not None:
                if psutil.pid_exists(self._pid):
                    # Large C01 designs can take >30s to exit after release_desktop.
                    psutil.Process(self._pid).wait(timeout=180)
                exited = not psutil.pid_exists(self._pid)
            else:
                exited = None
                errors.append("owned pid unknown; cannot confirm AEDT exit")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wait_exit {type(exc).__name__}: {exc}")
            exited = None
        self._hfss = None
        self._desktop = None
        ok = released is not False and not errors and closed is not False
        return {
            "status": "succeeded" if ok else "failed",
            "project_closed": closed,
            "closed_owned_session": True,
            "process_exited": exited,
            "pid": self._pid,
            "errors": errors,
            "note": "worker/process exit alone does not prove AEDT ended if pid unknown",
        }
