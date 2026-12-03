"""Live PyAEDT backend. Import only on HFSS-capable interpreters; never on core import."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from antenna_agent.hfss.owned_process import finish_owned_process, process_create_time


PORT_TYPES = {"Lumped Port", "Wave Port", "Floquet Port", "Terminal", "Circuit Port"}


def _sparam_v1_to_s11_series(data: dict[str, Any]) -> dict[str, Any]:
    """Derive frequencies_ghz + s11_db from a real antenna_agent.sparam_v1 payload."""
    freqs = list(data.get("frequencies") or [])
    s_ri = data.get("s_ri") or []
    unit = str(data.get("frequency_unit") or "GHz").lower()
    scale = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0}.get(unit, 1.0)
    freqs_ghz = [float(f) * scale for f in freqs]
    s11_db: list[float] = []
    for mat in s_ri:
        try:
            re_v, im_v = float(mat[0][0][0]), float(mat[0][0][1])
            mag = math.hypot(re_v, im_v)
            s11_db.append(20.0 * math.log10(mag) if mag > 0 else -120.0)
        except (TypeError, ValueError, IndexError):
            continue
    out: dict[str, Any] = {}
    if freqs_ghz and s11_db and len(freqs_ghz) == len(s11_db):
        out["frequencies_ghz"] = freqs_ghz
        out["s11_db"] = s11_db
    return out


_HFSS_PLAYBOOK_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("intersect", "overlap", "material override", "collision"),
        "hfss.2026_1.local_playbooks#conformal_via_subtract",
        "AEDT 2026.1 defaults Material Override OFF: drill dielectric layers with metal bodies via modeler.subtract(blank_list=[dielectric], tool_list=[via], keep_originals=True).",
    ),
    (
        ("wave port", "waveport", "pec cap", "renorm", "port mode"),
        "hfss.2026_1.local_playbooks#wave_port_renorm_and_cap",
        "Internal wave ports require a backing PEC cap (create_pec_cap=True); set per-mode renormalization at Modes.Mode1.RenormImp=50ohm.",
    ),
    (
        ("floquet", "primary", "secondary", "master", "slave", "boundary pair"),
        "hfss.2026_1.local_playbooks#primary_secondary_floquet",
        "Ensure Primary/Secondary U-V lattice vectors are co-directional and exact translations, and place Floquet port >= lambda0/4 above the aperture.",
    ),
    (
        ("lumped port", "integration line", "terminal"),
        "hfss.2026_1.technical_manual_core#lumped_port",
        "Lumped ports require an explicit integration line bridging ground/reference to signal conductor across a gap < lambda/10.",
    ),
    (
        ("radiation", "pml", "airbox", "absorbing"),
        "hfss.2026_1.technical_manual_core#radiation_boundary",
        "Keep radiation boundary faces at least lambda0/4 from all radiating surfaces at the lowest operating frequency (or use PML/FE-BI).",
    ),
    (
        ("converg", "delta s", "adaptive", "mesh"),
        "hfss.2026_1.technical_manual_core#adaptive_meshing",
        "Check solution frequency (set near upper band edge or enable Multi-Frequency Adaptive Meshing) and verify port modes / sliver geometry.",
    ),
)


def _playbook_hints_for_validation_errors(val_errors: list[str]) -> list[dict[str, str]]:
    """Map HFSS validate_full_design() error strings to local-verified playbook hints."""
    joined = " ".join(str(e or "") for e in (val_errors or [])).lower()
    if not joined:
        return []
    hints: list[dict[str, str]] = []
    for needles, card_ref, fix in _HFSS_PLAYBOOK_RULES:
        if any(n in joined for n in needles):
            hints.append(
                {
                    "card_ref": card_ref,
                    "fix": fix,
                    "evidence_kind": "local_verified",
                }
            )
    return hints


def _sweep_flags(frequencies: list[float], sweep: str) -> dict[str, Any]:
    count = len(set(frequencies))
    return {"unique_frequency_count": count,
            "sweep_completed": count >= 2 and sweep != "LastAdaptive",
            "single_point_fallback": count < 2}


def _read_solution_series(
    getter: Any,
    *,
    expr: str,
    setup_sweep: str,
    category: str,
    complex_data: bool,
) -> tuple[list[float], list[float], list[float]] | None:
    sol = getter(
        expressions=[expr],
        setup_sweep_name=setup_sweep,
        primary_sweep_variable="Freq",
        variations={"Freq": ["All"]},
        report_category=category,
        domain="Sweep",
    )
    if sol is False or sol is None:
        return None
    read = getattr(sol, "get_expression_data", None)
    if callable(read):
        xs, ys = read(expression=expr, formula="real")
        raw_f, real = list(xs), list(ys)  # NumPy arrays have no truth value.
        imag: list[Any] = []
        if complex_data:
            xi, yi = read(expression=expr, formula="imag")
            if list(xi) != raw_f:
                return None
            imag = list(yi)
    else:
        raw_f = list(sol.primary_sweep_values)
        real = list(sol.data_real(expr))
        imag = list(sol.data_imag(expr)) if complex_data else []
    if not raw_f or len(real) != len(raw_f):
        return None
    if complex_data and len(imag) != len(raw_f):
        return None
    unit = str((getattr(sol, "units_sweeps", {}) or {}).get("Freq", "GHz")).lower()
    scales = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0}
    freqs: list[float] = []
    for raw in raw_f:
        value = str(raw).strip().lower().replace(" ", "")
        explicit = next((u for u in ("ghz", "mhz", "khz", "hz") if value.endswith(u)), None)
        freqs.append(
            float(value[: -len(explicit)]) * scales[explicit]
            if explicit
            else float(value) * scales[unit]
        )
    real_f = [float(v) for v in real]
    imag_f = [float(v) for v in imag]
    if not all(math.isfinite(v) for v in freqs + real_f + imag_f):
        return None
    return freqs, real_f, imag_f


def _export_s11_via_solution_data(
    hfss: Any, *, setup_name: str, sweep_candidates: list[str],
    port_order: list[str] | None, reference_impedance_ohm: float,
) -> dict[str, Any]:
    """Export measured complex S-matrix (1-port or N-port), or explicitly amplitude-only data."""
    getter = getattr(getattr(hfss, "post", None), "get_solution_data", None)
    if not callable(getter):
        return {"ok": False, "errors": ["post.get_solution_data unavailable"], "source_mode": "live"}
    errors: list[str] = []
    ports = list(port_order or [])
    if not ports:
        # Auto-discover excitations when caller did not specify port_order.
        try:
            exc_names = list(getattr(hfss, "excitation_names", None) or [])
            if exc_names:
                ports = [str(p) for p in exc_names]
        except Exception:  # noqa: BLE001
            pass
    if not ports:
        ports = ["P1"]

    n_ports = len(ports)

    # Multi-port complex matrix path (N >= 2): read full N x N complex S(i,j)
    if n_ports >= 2:
        for sweep in sweep_candidates:
            setup_sweep = sweep if " : " in sweep else f"{setup_name} : {sweep}"
            for category in ("Modal Solution Data", "Standard"):
                for use_named in (True, False):
                    freqs_ref: list[float] | None = None
                    matrix_ri: dict[tuple[int, int], tuple[list[float], list[float]]] = {}
                    ok_all = True
                    for i in range(n_ports):
                        for j in range(n_ports):
                            pi = ports[i] if use_named else str(i + 1)
                            pj = ports[j] if use_named else str(j + 1)
                            expr = f"S({pi},{pj})"
                            try:
                                res = _read_solution_series(
                                    getter,
                                    expr=expr,
                                    setup_sweep=setup_sweep,
                                    category=category,
                                    complex_data=True,
                                )
                            except Exception as exc:  # noqa: BLE001
                                errors.append(f"{setup_sweep}/{expr}/{category}: {type(exc).__name__}: {exc}")
                                res = None
                            if res is None:
                                ok_all = False
                                break
                            f_ij, r_ij, im_ij = res
                            if freqs_ref is None:
                                freqs_ref = f_ij
                            elif len(f_ij) != len(freqs_ref) or any(abs(a - b) > 1e-9 for a, b in zip(f_ij, freqs_ref)):
                                ok_all = False
                                break
                            matrix_ri[(i, j)] = (r_ij, im_ij)
                        if not ok_all:
                            break
                    if ok_all and freqs_ref:
                        s_ri = [
                            [
                                [[matrix_ri[(i, j)][0][k], matrix_ri[(i, j)][1][k]] for j in range(n_ports)]
                                for i in range(n_ports)
                            ]
                            for k in range(len(freqs_ref))
                        ]
                        def _db_series(i_idx: int, j_idx: int) -> list[float]:
                            rr, ii = matrix_ri[(i_idx, j_idx)]
                            return [20.0 * math.log10(max(math.hypot(r, im), 1e-300)) for r, im in zip(rr, ii)]

                        s11_db = _db_series(0, 0)
                        s22_db = _db_series(1, 1)
                        s21_db = _db_series(1, 0)
                        s12_db = _db_series(0, 1)
                        return {
                            "ok": True,
                            "format": "antenna_agent.sparam_v1",
                            "phase_available": True,
                            "s_ri": s_ri,
                            "frequency_unit": "GHz",
                            "frequencies": freqs_ref,
                            "frequencies_ghz": freqs_ref,
                            "s11_db": s11_db,
                            "s22_db": s22_db,
                            "s21_db": s21_db,
                            "s12_db": s12_db,
                            "isolation_min_db": min(-v for v in s21_db) if s21_db else None,
                            "port_order": ports,
                            "n_ports": n_ports,
                            "reference_impedance_ohm": float(reference_impedance_ohm),
                            "source_mode": "live",
                            "solve_completed": True,
                            "export_method": "get_solution_data",
                            "setup_name": setup_name,
                            "sweep_name": sweep,
                            "setup_sweep_name": setup_sweep,
                            "report_category": category,
                            **_sweep_flags(freqs_ref, sweep),
                            "attempt_errors": errors,
                        }

    # Single-port path (or fallback when multi-port full matrix unavailable)
    expressions = list(dict.fromkeys([f"S({ports[0]},{ports[0]})", "S(1,1)"]))
    for sweep in sweep_candidates:
        setup_sweep = sweep if " : " in sweep else f"{setup_name} : {sweep}"
        for base in expressions:
            for complex_data in (True, False):
                expr = base if complex_data else f"dB({base})"
                for category in ("Modal Solution Data", "Standard"):
                    try:
                        res = _read_solution_series(
                            getter,
                            expr=expr,
                            setup_sweep=setup_sweep,
                            category=category,
                            complex_data=complex_data,
                        )
                        if res is None:
                            continue
                        freqs, real, imag = res
                        db = (
                            [20 * math.log10(max(math.hypot(r, i), 1e-300)) for r, i in zip(real, imag)]
                            if complex_data
                            else real
                        )
                        full_ri = complex_data and len(ports) == 1
                        return {
                            "ok": True,
                            "format": "antenna_agent.sparam_v1" if full_ri else "antenna_agent.s11_mag_db_v1",
                            "phase_available": full_ri,
                            "s_ri": [[[[r, i]]] for r, i in zip(real, imag)] if full_ri else None,
                            "frequency_unit": "GHz",
                            "frequencies": freqs,
                            "frequencies_ghz": freqs,
                            "s11_db": db,
                            "port_order": ports,
                            "n_ports": len(ports),
                            "reference_impedance_ohm": float(reference_impedance_ohm),
                            "source_mode": "live",
                            "solve_completed": True,
                            "export_method": "get_solution_data",
                            "setup_name": setup_name,
                            "sweep_name": sweep,
                            "setup_sweep_name": setup_sweep,
                            "expression": expr,
                            "report_category": category,
                            **_sweep_flags(freqs, sweep),
                            "attempt_errors": errors,
                        }
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{setup_sweep}/{expr}/{category}: {type(exc).__name__}: {exc}")
    return {"ok": False, "errors": errors or ["no solved report data"], "source_mode": "live"}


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
        workspace: Path | None = None,
        injected_hfss: Any | None = None,
        injected_desktop: Any | None = None,
        injected_pid: int | None = None,
    ) -> None:
        self.aedt_version = aedt_version
        self.expected_executable = expected_executable
        self.student_version = student_version
        self.workspace = workspace
        self._opened_work_copy: Path | None = None
        self.new_desktop = new_desktop
        self.path_alias = path_alias
        self._desktop = injected_desktop
        self._hfss = injected_hfss
        self._owned = injected_hfss is not None
        self._create_time = None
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

    def verify_mutation_target(self) -> None:
        if self.workspace is not None:
            from antenna_agent.hfss.copy_guard import verify_owned_work_copy

            if self._opened_work_copy is None:
                raise ValueError("no owned project open for mutation")
            verify_owned_work_copy(self.workspace, self._opened_work_copy)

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
        self._create_time = process_create_time(pid)
        actual = str(desktop.odesktop.GetVersion())
        executable = str(psutil.Process(pid).exe())
        owned = bool(desktop.launched_by_pyaedt) and pid not in baseline
        self._owned = owned
        self._stages["ownership"] = "owned" if owned else "foreign_or_unknown"
        self._stages["pid"] = pid
        self._stages["create_time"] = self._create_time
        self._stages["executable"] = executable
        if not owned or actual.split(".")[:2] != self.aedt_version.split(".")[:2]:
            raise RuntimeError("unowned session or AEDT version mismatch; refuse open")
        if Path(executable).resolve() != Path(self.expected_executable).resolve():
            raise RuntimeError(f"AEDT executable mismatch: {executable}")

        # HFSS project paths must be ASCII; design names may be Chinese.
        api_work_copy = aedt_api_path(Path(work_copy), self.path_alias)
        project = desktop.odesktop.OpenProject(api_work_copy)
        self._stages["project"] = "opened"
        self._opened_work_copy = Path(work_copy)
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

    def create_setup_and_sweep(
        self,
        *,
        setup_name: str,
        sweep_name: str = "Sweep1",
        fmin_ghz: float,
        fmax_ghz: float,
        count: int = 101,
        solution_freq_ghz: float | None = None,
        max_passes: int = 10,
        max_delta_s: float = 0.02,
        sweep_type: str = "Discrete",
        save_fields: bool = False,
        save_rad_fields: bool = False,
        infinite_sphere: dict[str, Any] | bool = False,
    ) -> dict[str, Any]:
        """Create a driven-modal setup + frequency sweep on an owned open design.

        PyAEDT 1.8 uses ``start_frequency`` / ``stop_frequency`` (not ``freqstart`` /
        ``freqstop``). A TypeError fallback that passes frequencies as the first
        positional args would bind them to ``unit`` and break InsertFrequencySweep.
        """
        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "hfss_solved": False,
                "errors": ["no owned HFSS session; open work copy first"],
            }
        try:
            self.verify_mutation_target()
            fmin = float(fmin_ghz)
            fmax = float(fmax_ghz)
            n = int(count)
            if not (fmin > 0 and fmax > fmin and n >= 2):
                return {
                    "ok": False,
                    "hfss_solved": False,
                    "errors": ["require 0 < fmin_ghz < fmax_ghz and count >= 2"],
                }
            sol = float(solution_freq_ghz) if solution_freq_ghz is not None else (fmin + fmax) / 2.0
            # Remove existing setup with same name if present (owned project only).
            for existing in self._hfss.setups or []:
                if existing.name == setup_name and existing.delete() is False:
                    raise RuntimeError(f"failed to delete existing setup {setup_name}")
            setup = self._hfss.create_setup(name=setup_name)
            if setup is False or setup is None:
                return {
                    "ok": False,
                    "hfss_solved": False,
                    "errors": ["create_setup returned False/None"],
                }
            props = {
                "Frequency": f"{sol}GHz",
                "MaximumPasses": int(max_passes),
                "MaxDeltaS": float(max_delta_s),
            }
            if setup.props.update(props) is False or setup.update() is False:
                raise RuntimeError(f"setup property update failed for {setup_name}")
            # BinaryTreeNode.properties reads the current AEDT object tree.
            # get_setup().props in PyAEDT 1.8 can still be the cached edit buffer.
            reader = getattr(self._hfss, "get_setup", None)
            current = reader(setup_name) if callable(reader) else setup
            actual = getattr(current, "properties", None)
            if actual is None:
                actual = current.props
            aliases = {
                "Frequency": ("Frequency", "Solution Freq", "Solution Frequency"),
                "MaximumPasses": ("MaximumPasses", "Maximum Passes", "Maximum Number of Passes"),
                "MaxDeltaS": ("MaxDeltaS", "Max Delta S", "Maximum Delta S"),
            }
            for key, expected in props.items():
                observed = next((actual[name] for name in aliases[key] if name in actual), None)
                if key == "Frequency":
                    import re

                    match = re.fullmatch(r"([+\-\d.eE]+)\s*(Hz|kHz|MHz|GHz)", str(observed).strip(), re.I)
                    scales = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0}
                    matches = match and math.isclose(float(match[1]) * scales[match[2].lower()], sol)
                else:
                    matches = observed is not None and float(observed) == expected
                if not matches:
                    raise RuntimeError(f"setup readback mismatch for {key}: {observed!r} vs {expected!r}")

            type_order = [sweep_type]
            sweep = None
            used_type = sweep_type
            attempt_errors: list[str] = []

            create_linear = getattr(self._hfss, "create_linear_count_sweep", None)
            if callable(create_linear):
                for st in type_order:
                    try:
                        sweep = create_linear(
                            setup=setup_name,
                            unit="GHz",
                            start_frequency=fmin,
                            stop_frequency=fmax,
                            num_of_freq_points=n,
                            name=sweep_name,
                            save_fields=save_fields,
                            save_rad_fields=save_rad_fields,
                            sweep_type=st,
                        )
                    except TypeError:
                        # Keep the unit in its positional slot. An older SDK that
                        # rejects field flags must not silently discard enabled fields.
                        try:
                            sweep = create_linear(
                                setup_name,
                                "GHz",
                                fmin,
                                fmax,
                                n,
                                name=sweep_name,
                                sweep_type=st,
                                **({"save_fields": save_fields, "save_rad_fields": save_rad_fields}
                                   if save_fields or save_rad_fields else {}),
                            )
                        except Exception as exc:  # noqa: BLE001
                            attempt_errors.append(
                                f"create_linear_count_sweep positional/{st}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            sweep = None
                            continue
                    except Exception as exc:  # noqa: BLE001
                        attempt_errors.append(
                            f"create_linear_count_sweep/{st}: {type(exc).__name__}: {exc}"
                        )
                        sweep = None
                        continue
                    if sweep is not False and sweep is not None:
                        used_type = st
                        break
                    attempt_errors.append(f"create_linear_count_sweep/{st} returned {sweep!r}")
                    sweep = None

            if sweep is False or sweep is None:
                create_sweep = getattr(setup, "create_frequency_sweep", None) or getattr(
                    setup, "add_sweep", None
                )
                if callable(create_sweep):
                    for st in type_order:
                        # PyAEDT 1.8 primary names first; legacy aliases only as fallback.
                        kw_attempts = (
                            {
                                "unit": "GHz",
                                "start_frequency": fmin,
                                "stop_frequency": fmax,
                                "num_of_freq_points": n,
                                "name": sweep_name,
                                "sweep_type": st,
                            },
                            {
                                "unit": "GHz",
                                "freqstart": fmin,
                                "freqstop": fmax,
                                "num_of_freq_points": n,
                                "name": sweep_name,
                                "sweep_type": st,
                            },
                        )
                        for kwargs in kw_attempts:
                            try:
                                if save_fields or save_rad_fields:
                                    kwargs.update(save_fields=save_fields, save_rad_fields=save_rad_fields)
                                sweep = create_sweep(**kwargs)
                            except TypeError:
                                continue
                            except Exception as exc:  # noqa: BLE001
                                attempt_errors.append(
                                    f"setup.create_frequency_sweep/{st}: "
                                    f"{type(exc).__name__}: {exc}"
                                )
                                sweep = None
                                break
                            if sweep is not False and sweep is not None:
                                used_type = st
                                break
                            attempt_errors.append(
                                f"setup.create_frequency_sweep/{st} returned {sweep!r}"
                            )
                            sweep = None
                        if sweep is not False and sweep is not None:
                            break

            if sweep is False or sweep is None:
                return {
                    "ok": False,
                    "hfss_solved": False,
                    "setup_name": setup_name,
                    "errors": attempt_errors
                    or ["frequency sweep creation returned False/None"],
                }
            sphere_detail = {}
            if infinite_sphere:
                from antenna_agent.hfss.farfield import sphere_options

                sphere_kwargs = sphere_options(infinite_sphere)
                sphere = self._hfss.insert_infinite_sphere(**sphere_kwargs)
                if sphere is False or sphere is None:
                    return {
                        "ok": False, "hfss_solved": False, "setup_name": setup_name,
                        "errors": ["insert_infinite_sphere returned False/None"],
                    }
                sphere_detail["infinite_sphere"] = {
                    "name": getattr(sphere, "name", None) or sphere_kwargs["name"], "created": True,
                }
            return {
                "ok": True,
                "hfss_solved": False,
                "setup_name": setup_name,
                "sweep_name": sweep_name,
                "save_fields": save_fields,
                "save_rad_fields": save_rad_fields,
                **sphere_detail,
                "fmin_ghz": fmin,
                "fmax_ghz": fmax,
                "count": n,
                "solution_freq_ghz": sol,
                "sweep_type": used_type,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "hfss_solved": False,
                "errors": [f"create_setup_and_sweep {type(exc).__name__}: {exc}"],
            }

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
        self.verify_mutation_target()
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
            analyze_fn = getattr(self._hfss, "analyze_setup", None)
            if callable(analyze_fn):
                analyze_kwargs["name"] = setup_name
                analyze_kwargs["blocking"] = True
            else:
                analyze_fn = setup.analyze
            sig = inspect.signature(analyze_fn)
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
                        analyze_fn(**analyze_kwargs)
                        if analyze_kwargs
                        else analyze_fn()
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
                val_errors: list[str] = ["SDK analyze returned False"]
                try:
                    vfn = getattr(self._hfss, "validate_full_design", None)
                    if callable(vfn):
                        verrs, _vok = vfn()
                        if isinstance(verrs, list):
                            val_errors.extend(str(e) for e in verrs[:20])
                except Exception:  # noqa: BLE001
                    pass
                playbook_hints = _playbook_hints_for_validation_errors(val_errors)
                out_fail: dict[str, Any] = {
                    "ok": False,
                    "analyze_called": True,
                    "state": "failed",
                    "hfss_solved": False,
                    "sdk_result": "False",
                    "errors": val_errors,
                    "analyze_kwargs": analyze_kwargs,
                }
                if playbook_hints:
                    out_fail["playbook_hints"] = playbook_hints
                return out_fail
            def _setup_is_solved() -> bool:
                try:
                    flag = getattr(setup, "is_solved", None)
                    if callable(flag):
                        return bool(flag())
                    if flag is not None:
                        return bool(flag)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    props = getattr(setup, "props", {}) or {}
                    return bool(props.get("IsSolved") or props.get("Solved"))
                except Exception:  # noqa: BLE001
                    return False

            # Some AEDT/PyAEDT builds return from analyze() before the sweep is
            # marked solved — poll until solved or wall/deadline.
            solved = _setup_is_solved()
            poll_deadline = None
            if wall_s is not None:
                poll_deadline = started + wall_s
            if deadline_unix is not None:
                poll_deadline = (
                    float(deadline_unix)
                    if poll_deadline is None
                    else min(poll_deadline, float(deadline_unix))
                )
            while not solved and poll_deadline is not None and time.time() < poll_deadline:
                time.sleep(5.0)
                solved = _setup_is_solved()
            elapsed = time.time() - started
            job = f"live-job:{action_id or setup_name}:{self._pid}"
            self._stages["analyze"] = "succeeded" if solved else "submitted"
            return {
                "ok": True,
                "analyze_called": True,
                "state": "succeeded" if solved else "running",
                "hfss_solved": bool(solved),
                "external_job_id": job,
                "setup_name": setup_name,
                "sdk_result": str(result)[:200] if result is not None else None,
                "errors": []
                if solved
                else [
                    "analyze returned but setup not marked solved within wall/deadline"
                ],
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

    def export_farfield(
        self, *, setup_name: str | None = None, sweep_name: str | None = None,
        sphere_name: str = "InfiniteSphere1", frequency_ghz: float | None = None,
        principal_phi_deg: tuple[float, ...] = (0.0, 90.0),
    ) -> dict[str, Any]:
        from antenna_agent.hfss.farfield import read_farfield

        if self._hfss is None or not self._owned:
            return {"ok": False, "source_mode": "live", "errors": ["no owned HFSS session for export"]}
        setup = setup_name or "Setup1"
        sweep = sweep_name or "LastAdaptive"
        setup_sweep = f"{setup} : {sweep}"
        return {
            **read_farfield(
                self._hfss.post.get_solution_data, setup_sweep_name=setup_sweep,
                sphere_name=sphere_name, frequency_ghz=frequency_ghz, principal_phi_deg=principal_phi_deg,
            ),
            "source_mode": "live", "setup_name": setup, "sweep_name": sweep,
            "sphere_name": sphere_name, "setup_sweep_name": setup_sweep,
        }

    def export_sparams(
        self,
        *,
        port_order: list[str] | None = None,
        frequencies_ghz: list[float] | None = None,
        reference_impedance_ohm: float = 50.0,
        setup_name: str | None = None,
        sweep_name: str | None = None,
    ) -> dict[str, Any]:
        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "errors": ["no owned HFSS session for export"],
                "source_mode": "live",
            }
        temp_dir = None
        try:
            import shutil
            import tempfile
            from uuid import uuid4

            from antenna_agent.metrics.touchstone import import_touchstone_ri

            odesign = getattr(self._hfss, "odesign", None)
            setup = str(setup_name or "").strip() or "Setup1"
            # Prefer the real frequency sweep (e.g. Sweep1). LastAdaptive alone often
            # raises ExportNetworkData on Discrete/Interpolating sweeps in AEDT 2026.1.
            sweep_candidates: list[str] = []
            for name in (sweep_name, "Sweep1", "LastAdaptive"):
                if name and str(name).strip() and str(name).strip() not in sweep_candidates:
                    sweep_candidates.append(str(name).strip())

            attempt_errors: list[str] = []

            # Prefer get_solution_data first: ExportNetworkData can hang/fail on AEDT 2026.1
            # Discrete sweeps even when the solve itself succeeded.
            sol = _export_s11_via_solution_data(
                self._hfss,
                setup_name=setup,
                sweep_candidates=sweep_candidates,
                port_order=list(port_order) if port_order else None,
                reference_impedance_ohm=reference_impedance_ohm,
            )
            if sol.get("ok"):
                sol["odesign_present"] = odesign is not None
                if frequencies_ghz:
                    sol["requested_frequencies_ghz"] = list(frequencies_ghz)
                return sol
            attempt_errors.extend(list(sol.get("errors") or []))

            touchstone_ok = False
            used_sweep: str | None = None
            if hasattr(self._hfss, "export_touchstone"):
                from antenna_agent.hfss.solver_paths import aedt_api_path

                parent = self._opened_work_copy.parent if self._opened_work_copy else self.workspace
                if parent is None and self.path_alias:
                    parent = Path(self.path_alias["from"])
                if parent is None and self._injected:
                    # Standalone SDK doubles have no project. Their temp workspace
                    # still passes the same ASCII path validation as a live copy.
                    parent = Path(tempfile.gettempdir())
                if parent is None:
                    raise ValueError("missing solver workspace for Touchstone export")
                directory = aedt_api_path(parent.absolute(), self.path_alias)
                candidate = Path(directory) / f"aa_export_{uuid4().hex}"
                candidate.mkdir()
                temp_dir = candidate
                export_path = str(temp_dir / "export.s1p")
                fn = self._hfss.export_touchstone
                for sweep in sweep_candidates:
                    try:
                        result = fn(setup, sweep, export_path)
                    except TypeError:
                        try:
                            result = fn(setup=setup, sweep=sweep, output_file=export_path)
                        except Exception as exc:  # noqa: BLE001
                            attempt_errors.append(
                                f"export_touchstone/{sweep}: {type(exc).__name__}: {exc}"
                            )
                            continue
                    except Exception as exc:  # noqa: BLE001
                        attempt_errors.append(
                            f"export_touchstone/{sweep}: {type(exc).__name__}: {exc}"
                        )
                        continue
                    out = Path(export_path)
                    if result is False or not out.is_file() or out.stat().st_size < 8:
                        if isinstance(result, str) and Path(result).is_file():
                            export_path = result
                            out = Path(export_path)
                        if not out.is_file() or out.stat().st_size < 8:
                            attempt_errors.append(
                                f"export_touchstone/{sweep} returned {result!r} / empty file"
                            )
                            continue
                    touchstone_ok = True
                    used_sweep = sweep
                    break
            else:
                attempt_errors.append("PyAEDT export_touchstone unavailable")

            if touchstone_ok:
                try:
                    data = import_touchstone_ri(
                        Path(export_path).read_text(encoding="utf-8", errors="replace"),
                        port_order=list(port_order) if port_order else None,
                        source_mode="live",
                    )
                except Exception as exc:  # noqa: BLE001
                    return {
                        "ok": False,
                        "errors": [f"touchstone parse failed: {type(exc).__name__}: {exc}"],
                        "source_mode": "live",
                        "touchstone_path": export_path,
                        "attempt_errors": attempt_errors,
                    }
                data["ok"] = True
                data["touchstone_path"] = export_path
                data["solve_completed"] = True
                data["note"] = "Live Touchstone export parsed to sparam_v1"
                data["setup_name"] = setup
                data["sweep_name"] = used_sweep
                data["export_method"] = "export_touchstone"
                data.update(_sparam_v1_to_s11_series(data))
                data.update(_sweep_flags(data.get("frequencies_ghz", []), str(used_sweep)))
                data["phase_available"] = True
                if frequencies_ghz:
                    data["requested_frequencies_ghz"] = list(frequencies_ghz)
                data["reference_impedance_ohm"] = float(
                    data.get("reference_impedance_ohm") or reference_impedance_ohm
                )
                data["odesign_present"] = odesign is not None
                data["attempt_errors"] = attempt_errors
                return data

            return {
                "ok": False,
                "errors": attempt_errors
                or ["get_solution_data and export_touchstone both failed"],
                "source_mode": "live",
                "odesign_present": odesign is not None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "errors": [f"export {type(exc).__name__}: {exc}"],
                "source_mode": "live",
            }

        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir)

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
        errors: list[str] = []
        closed = None
        released = None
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
        process = finish_owned_process(self._pid, self._create_time)
        if process.get("error"):
            errors.append(process["error"])
        self._hfss = None
        self._desktop = None
        self._owned = False
        status = "reconcile_required" if process["reconcile_required"] else (
            "failed" if errors or closed is False or released is False else "succeeded"
        )
        return {
            "status": status,
            **process,
            "project_closed": closed,
            "closed_owned_session": True,
            "errors": errors,
        }
