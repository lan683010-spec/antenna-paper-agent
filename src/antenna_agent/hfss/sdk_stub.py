"""In-process SDK stand-in for production-path tests (not ScriptedSolveBackend).

Exercises LivePyaedtBackend-shaped open/analyze/query/export without AEDT.
Controlled via constructor flags or env ``ANTENNA_AGENT_SDK_STUB_*``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class _StubSetup:
    name: str
    analyze_result: Any = True
    is_solved: bool = False
    analyze_calls: int = 0

    def analyze(self) -> Any:
        self.analyze_calls += 1
        if self.analyze_result is False:
            return False
        if isinstance(self.analyze_result, Exception):
            raise self.analyze_result
        self.is_solved = True
        return True


@dataclass
class _StubHfss:
    setups: list[_StubSetup]
    design_name: str
    export_calls: int = 0
    last_export_args: tuple[Any, ...] | None = None
    export_ok: bool = True
    touchstone_text: str = (
        "# GHz S RI R 50\n"
        "10.0 0.2 0.0 0.05 0.01 0.05 -0.01 0.15 0.0\n"
    )

    def export_touchstone(self, setup: str, sweep: str, output_file: str, *args: Any, **kwargs: Any) -> bool:
        self.export_calls += 1
        self.last_export_args = (setup, sweep, output_file, args, kwargs)
        if not self.export_ok:
            return False
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        Path(output_file).write_text(self.touchstone_text, encoding="utf-8")
        return True


@dataclass
class SdkStubBackend:
    """Mirrors LivePyaedtBackend session lifecycle for bridge worker tests."""

    design_list: list[str] = field(default_factory=lambda: ["DipoleDemo", "HFSSDesign8"])
    design_name: str = "DipoleDemo"
    aedt_version: str = "2024.2"
    setups_named: list[str] = field(default_factory=lambda: ["Setup1"])
    analyze_result: Any = True
    export_ok: bool = True
    _owned: bool = False
    _hfss: _StubHfss | None = None
    _pid: int | None = 4242
    _stages: dict[str, Any] = field(default_factory=dict)
    open_calls: int = 0
    analyze_calls: int = 0
    query_calls: int = 0
    export_calls: int = 0

    def __post_init__(self) -> None:
        env_ar = os.environ.get("ANTENNA_AGENT_SDK_STUB_ANALYZE")
        if env_ar is not None:
            if env_ar.strip().lower() in {"0", "false", "no"}:
                self.analyze_result = False
            elif env_ar.strip().lower() in {"1", "true", "yes"}:
                self.analyze_result = True
        if os.environ.get("ANTENNA_AGENT_SDK_STUB_EXPORT", "").lower() in {"0", "false"}:
            self.export_ok = False

    def has_owned_resources(self) -> bool:
        return bool(self._owned and self._hfss is not None)

    def session_stages(self) -> dict[str, Any]:
        return dict(self._stages)

    def restore_solved_setups(self, names: list[str] | None = None) -> None:
        """Restore solved flags after a fresh process reopen (job ledger evidence)."""
        if self._hfss is None:
            return
        wanted = set(names or [s.name for s in self._hfss.setups])
        for s in self._hfss.setups:
            if s.name in wanted:
                s.is_solved = True

    def open_project(self, *, work_copy: str, design_name: str, non_graphical: bool) -> dict[str, Any]:
        self.open_calls += 1
        if design_name not in self.design_list:
            raise ValueError(f"design {design_name!r} missing; available={self.design_list}")
        setups = [
            _StubSetup(name=n, analyze_result=self.analyze_result) for n in self.setups_named
        ]
        # Carry solved state across reopen if previously analyzed successfully.
        if self._hfss is not None:
            for old in self._hfss.setups:
                for new in setups:
                    if new.name == old.name and old.is_solved:
                        new.is_solved = True
        self._hfss = _StubHfss(
            setups=setups,
            design_name=design_name,
            export_ok=self.export_ok,
        )
        self._owned = True
        self.design_name = design_name
        self._stages = {
            "desktop": "created",
            "ownership": "owned",
            "project": "opened",
            "design": "selected",
            "work_copy": work_copy,
            "non_graphical": non_graphical,
        }
        return {
            "status": "selected",
            "project_file": work_copy,
            "design_list": list(self.design_list),
            "actual_design_name": design_name,
            "owned_by_this_read": True,
            "pid": self._pid,
            "stages": dict(self._stages),
        }

    @property
    def setups(self) -> dict[str, Any]:
        items = [{"name": s.name} for s in (self._hfss.setups if self._hfss else [])]
        return {"status": "read", "count": len(items), "items": items, "errors": []}

    def analyze_setup(
        self,
        *,
        setup_name: str,
        action_id: str | None = None,
        max_cores: int | None = None,
        deadline_unix: float | None = None,
        max_wall_time_minutes: float | None = None,
    ) -> dict[str, Any]:
        self.analyze_calls += 1
        analyze_kwargs: dict[str, Any] = {}
        if max_cores is not None:
            analyze_kwargs["cores"] = int(max_cores)
            analyze_kwargs["num_cores"] = int(max_cores)
        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": ["no owned HFSS session; open work copy first"],
                "analyze_kwargs": analyze_kwargs,
            }
        setup = next((s for s in self._hfss.setups if s.name == setup_name), None)
        if setup is None:
            return {
                "ok": False,
                "analyze_called": False,
                "state": "failed",
                "hfss_solved": False,
                "errors": [f"setup {setup_name!r} not found"],
                "analyze_kwargs": analyze_kwargs,
            }
        result = setup.analyze(**analyze_kwargs) if analyze_kwargs else setup.analyze()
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
            "sdk_result": str(result)[:200],
            "errors": [],
            "analyze_kwargs": analyze_kwargs,
            "budget": {
                "max_cores": max_cores,
                "deadline_unix": deadline_unix,
                "max_wall_time_minutes": max_wall_time_minutes,
            },
        }

    def query_analyze(self, *, external_job_id: str | None, setup_name: str | None = None) -> dict[str, Any]:
        self.query_calls += 1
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
        if not name:
            parts = str(external_job_id).split(":")
            if len(parts) >= 2:
                name = parts[1]
        for s in self._hfss.setups:
            if name and s.name != name:
                continue
            if s.is_solved:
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
            return {
                "ok": True,
                "state": "running",
                "hfss_solved": False,
                "analyze_called": False,
                "external_job_id": external_job_id,
                "errors": [],
            }
        return {
            "ok": True,
            "state": "unknown",
            "hfss_solved": False,
            "analyze_called": False,
            "errors": [f"setup {name!r} not found after reopen"],
        }

    def create_setup_and_sweep(
        self, *, setup_name: str, sweep_name: str = "Sweep1",
        save_fields: bool = False, save_rad_fields: bool = False,
        infinite_sphere: dict[str, Any] | bool = False, **options: Any,
    ) -> dict[str, Any]:
        from antenna_agent.hfss.farfield import sphere_options

        if not (self._hfss is not None and self._owned):
            return {"ok": False, "errors": ["open a work copy before creating a setup"]}
        self._hfss.setups = [setup for setup in self._hfss.setups if setup.name != setup_name]
        self._hfss.setups.append(_StubSetup(name=setup_name, analyze_result=self.analyze_result))
        if setup_name not in self.setups_named:
            self.setups_named.append(setup_name)
        result = {
            "ok": True, "hfss_solved": False, "source_mode": "sdk_stub", "synthetic": True,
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
            source_mode="sdk_stub", setup_name=setup_name, sweep_name=sweep_name,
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
        self.export_calls += 1
        if self._hfss is None or not self._owned:
            return {
                "ok": False,
                "errors": ["no owned HFSS session for export"],
                "source_mode": "live",
            }
        import tempfile

        from antenna_agent.metrics.touchstone import import_touchstone_ri

        out = Path(tempfile.mkdtemp(prefix="aa_stub_export_")) / "export.s2p"
        ok = self._hfss.export_touchstone(
            setup_name or self.setups_named[0],
            sweep_name or "LastAdaptive",
            str(out),
        )
        if not ok or not out.is_file():
            return {
                "ok": False,
                "errors": ["export_touchstone failed or file missing"],
                "source_mode": "live",
            }
        try:
            data = import_touchstone_ri(
                out.read_text(encoding="utf-8"),
                port_order=list(port_order) if port_order else ["P1", "P2"],
                source_mode="live",
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "errors": [f"touchstone parse failed: {type(exc).__name__}: {exc}"],
                "source_mode": "live",
                "touchstone_path": str(out),
            }
        data["ok"] = True
        data["touchstone_path"] = str(out)
        data["solve_completed"] = True
        data["numerically_converged"] = True
        data["note"] = "SdkStub Touchstone export parsed to sparam_v1"
        if frequencies_ghz:
            data["requested_frequencies_ghz"] = list(frequencies_ghz)
        data["reference_impedance_ohm"] = float(
            data.get("reference_impedance_ohm") or reference_impedance_ohm
        )
        return data

    def cancel_analyze(self, *, external_job_id: str | None) -> dict[str, Any]:
        if not self._owned:
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": ["unowned session"],
            }
        return {
            "ok": True,
            "cancel_requested": True,
            "actually_cancelled": True,
            "external_job_id": external_job_id,
            "errors": [],
        }

    def close_owned(self) -> dict[str, Any]:
        if not self._owned:
            return {
                "status": "refused",
                "project_closed": False,
                "closed_owned_session": False,
                "errors": ["refuse to close foreign/unowned session"],
            }
        # Keep _hfss setup solved flags for reopen continuity via open_project copy.
        self._owned = False
        return {
            "status": "succeeded",
            "project_closed": True,
            "closed_owned_session": True,
            "process_exited": True,
            "pid": self._pid,
            "errors": [],
        }
