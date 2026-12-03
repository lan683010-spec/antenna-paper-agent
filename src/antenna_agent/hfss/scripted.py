"""Injectable HFSS backend for offline tests (no PyAEDT / no license)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScriptedHfssBackend:
    """Deterministic stand-in for live AEDT reads."""

    design_list: list[str] = field(default_factory=lambda: ["HFSSDesign8"])
    design_name: str = "HFSSDesign8"
    project_file: str = "work_copy.aedt"
    variables: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "read",
            "count": 2,
            "items": {"d1": "0.35mm", "d2": "0.15mm"},
            "errors": [],
        }
    )
    ports: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "read",
            "count": 1,
            "items": [{"name": "1", "type": "Lumped Port"}],
            "errors": [],
        }
    )
    boundaries: dict[str, Any] = field(
        default_factory=lambda: {"status": "empty", "count": 0, "items": [], "errors": []}
    )
    setups: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "read",
            "count": 1,
            "items": [
                {
                    "name": "Setup1",
                    "frequency": "28GHz",
                    "sweeps": {"status": "not_read", "items": None},
                    "note": "sweep details not synthesized; not an empty sweep list claim",
                }
            ],
            "errors": [],
        }
    )
    entities: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "not_read",
            "note": "scripted backend does not synthesize solid bodies",
        }
    )
    materials: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "not_read",
            "note": "scripted backend does not synthesize materials",
        }
    )
    aedt_version: str = "2024.2"
    owned_session: bool = True
    fail_on_open: str | None = None
    fail_on_release: str | None = None
    raise_on_release: str | None = None
    fail_after_desktop: str | None = None
    opened: bool = False
    desktop_created: bool = False
    project_opened: bool = False
    design_selected: bool = False
    released: bool = False
    closed_foreign: bool = False
    stages: dict[str, str] = field(default_factory=dict)

    def has_owned_resources(self) -> bool:
        return bool(self.owned_session and (self.opened or self.desktop_created))

    def session_stages(self) -> dict[str, str]:
        return dict(self.stages)

    def open_project(self, *, work_copy: str, design_name: str, non_graphical: bool) -> dict[str, Any]:
        if self.fail_on_open:
            raise RuntimeError(self.fail_on_open)
        # Stage tracking mirrors live backend: Desktop before design selection.
        self.desktop_created = True
        self.opened = True
        self.stages["desktop"] = "created"
        self.stages["ownership"] = "owned" if self.owned_session else "foreign"
        if self.fail_after_desktop:
            raise RuntimeError(self.fail_after_desktop)
        self.project_opened = True
        self.stages["project"] = "opened"
        self.stages["project_file"] = work_copy
        if design_name not in self.design_list:
            self.stages["design"] = "missing"
            raise ValueError(
                f"design {design_name!r} missing; refuse empty design creation; "
                f"available={self.design_list}"
            )
        self.design_selected = True
        self.stages["design"] = "selected"
        self.design_name = design_name
        self.project_file = work_copy
        return {
            "status": "selected",
            "project_file": work_copy,
            "design_list": list(self.design_list),
            "actual_design_name": design_name,
            "non_graphical": non_graphical,
            "aedt_version": self.aedt_version,
            "owned_by_this_read": self.owned_session,
            "stages": dict(self.stages),
            "pid": 4242 if self.owned_session else None,
        }

    def read_variables(self) -> dict[str, Any]:
        return dict(self.variables)

    def read_ports_and_boundaries(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return dict(self.ports), dict(self.boundaries)

    def read_setups(self) -> dict[str, Any]:
        return dict(self.setups)

    def read_entities(self) -> dict[str, Any]:
        return dict(self.entities)

    def read_materials(self) -> dict[str, Any]:
        return dict(self.materials)

    def close_owned(self) -> dict[str, Any]:
        if not self.owned_session:
            # Explicitly do NOT close foreign sessions; flag stays false.
            return {
                "status": "refused",
                "project_closed": False,
                "closed_owned_session": False,
                "errors": ["refuse to close foreign/unowned session"],
            }
        if self.raise_on_release:
            raise RuntimeError(self.raise_on_release)
        if self.fail_on_release:
            return {
                "status": "failed",
                "project_closed": False,
                "closed_owned_session": True,
                "errors": [self.fail_on_release],
            }
        self.released = True
        self.opened = False
        self.desktop_created = False
        return {
            "status": "succeeded",
            "project_closed": True,
            "closed_owned_session": True,
            "process_exited": True,
            "errors": [],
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
        """Controlled scripted Analyze success path (no PyAEDT / no license)."""
        names = [
            str(it.get("name"))
            for it in (self.setups.get("items") or [])
            if isinstance(it, dict)
        ]
        analyze_kwargs: dict[str, Any] = {}
        if max_cores is not None:
            analyze_kwargs["cores"] = int(max_cores)
            analyze_kwargs["num_cores"] = int(max_cores)
        if setup_name not in names:
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": [f"setup {setup_name!r} missing; available={names}"],
                "analyze_kwargs": analyze_kwargs,
            }
        job = f"scripted-job:{action_id or setup_name}:{self.design_name}"
        self.stages["analyze"] = "submitted"
        self.stages["last_setup"] = setup_name
        return {
            "ok": True,
            "analyze_called": True,
            "state": "running",
            "hfss_solved": False,
            "external_job_id": job,
            "setup_name": setup_name,
            "errors": [],
            "note": "scripted Analyze stand-in; not live HFSS",
            "analyze_kwargs": analyze_kwargs,
            "budget": {
                "max_cores": max_cores,
                "deadline_unix": deadline_unix,
                "max_wall_time_minutes": max_wall_time_minutes,
            },
        }

    def query_analyze(self, *, external_job_id: str | None) -> dict[str, Any]:
        if not external_job_id or not str(external_job_id).startswith("scripted-job:"):
            return {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "errors": [],
                "note": "unowned or unknown job id",
            }
        self.stages["analyze"] = "succeeded"
        return {
            "ok": True,
            "state": "succeeded",
            "hfss_solved": True,
            "analyze_called": False,
            "external_job_id": external_job_id,
            "convergence": {
                "numerically_converged": True,
                "physically_plausible": "unchecked",
                "paper_target_met": "unchecked",
            },
            "errors": [],
        }

    def create_setup_and_sweep(
        self, *, setup_name: str, sweep_name: str = "Sweep1",
        save_fields: bool = False, save_rad_fields: bool = False,
        infinite_sphere: dict[str, Any] | bool = False, **options: Any,
    ) -> dict[str, Any]:
        from antenna_agent.hfss.farfield import sphere_options

        if not (self.opened and self.design_selected and self.owned_session):
            return {"ok": False, "errors": ["open a work copy before creating a setup"]}
        self.setups["items"] = [
            item for item in self.setups.get("items", []) if item.get("name") != setup_name
        ] + [{"name": setup_name, "sweeps": {"items": [{"name": sweep_name}]}}]
        self.setups["count"] = len(self.setups["items"])
        result = {
            "ok": True, "hfss_solved": False, "source_mode": "scripted", "synthetic": True,
            "setup_name": setup_name, "sweep_name": sweep_name, **options,
            "save_fields": save_fields, "save_rad_fields": save_rad_fields,
        }
        if infinite_sphere:
            result["infinite_sphere"] = {"name": sphere_options(infinite_sphere)["name"], "created": True}
        return result

    def export_farfield(
        self, *, setup_name: str | None = None, sweep_name: str | None = None,
        sphere_name: str = "InfiniteSphere1", frequency_ghz: float | None = None,
        principal_phi_deg: tuple[float, ...] = (0.0, 90.0),
    ) -> dict[str, Any]:
        from antenna_agent.hfss.farfield import synthetic_farfield

        return synthetic_farfield(
            source_mode="scripted", setup_name=setup_name, sweep_name=sweep_name,
            sphere_name=sphere_name, frequency_ghz=frequency_ghz, principal_phi_deg=principal_phi_deg,
        )

    def export_sparams(
        self,
        *,
        port_order: list[str] | None = None,
        frequencies_ghz: list[float] | None = None,
        reference_impedance_ohm: float = 50.0,
        setup_name: str | None = None,
        sweep_name: str | None = None,
    ) -> dict[str, Any]:
        _ = setup_name, sweep_name
        from antenna_agent.solve.scripted import ScriptedSolveBackend

        ports = list(port_order or [str(p.get("name")) for p in (self.ports.get("items") or [])])
        freqs = list(frequencies_ghz or [10.0])
        if not ports:
            return {"ok": False, "errors": ["port_order required for export"], "source_mode": "scripted"}
        be = ScriptedSolveBackend()
        return be.export_sparams(
            {
                "design_name": self.design_name,
                "setup_name": (self.setups.get("items") or [{}])[0].get("name") or "Setup1",
                "port_order": ports,
                "frequencies_ghz": freqs,
                "reference_impedance_ohm": reference_impedance_ohm,
            }
        )

    def cancel_analyze(self, *, external_job_id: str | None) -> dict[str, Any]:
        if not external_job_id or not str(external_job_id).startswith("scripted-job:"):
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": ["unowned job; cancel not confirmed"],
            }
        self.stages["analyze"] = "cancelled"
        return {
            "ok": True,
            "cancel_requested": True,
            "actually_cancelled": True,
            "external_job_id": external_job_id,
            "errors": [],
        }
