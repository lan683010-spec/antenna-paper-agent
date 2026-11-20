"""Scripted solve backend: deterministic synthetic S-parameters; never calls HFSS."""

from __future__ import annotations

import cmath
import math
from typing import Any


def _port_phase(i: int, j: int, f_ghz: float) -> complex:
    """Non-symmetric complex Sij for hand-checkable offline tests."""
    mag = 0.05 + 0.01 * abs(i - j) + 0.002 * f_ghz
    if i == j:
        mag = 0.2 + 0.01 * i + 0.003 * f_ghz
    mag = min(mag, 0.95)
    ang = (i + 1) * 0.3 + (j + 1) * 0.17 + f_ghz * 0.05
    return cmath.rect(mag, ang)


class ScriptedSolveBackend:
    """Offline stand-in. Does not invent designs/setups when missing from Spec."""

    def __init__(self, *, fail_submit: bool = False, hang_as_unknown: bool = False):
        self.fail_submit = fail_submit
        self.hang_as_unknown = hang_as_unknown
        self.submitted: list[str] = []
        self.exports: list[str] = []

    def validate_ready(self, spec: dict[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        if not spec.get("design_name"):
            errors.append("design_name required; refuse to invent default design")
        if not spec.get("setup_name"):
            errors.append("setup_name required; refuse to invent default setup")
        ports = list(spec.get("port_order") or [])
        if not ports:
            errors.append("port_order required")
        freqs = list(spec.get("frequencies_ghz") or [])
        band = spec.get("band_ghz")
        if not freqs and not band:
            errors.append("frequencies_ghz or band_ghz required")
        return {"ok": not errors, "errors": errors}

    def submit(self, spec: dict[str, Any], *, action_id: str) -> dict[str, Any]:
        ready = self.validate_ready(spec)
        if not ready["ok"]:
            return {"ok": False, "state": "failed", "errors": ready["errors"]}
        if self.hang_as_unknown:
            return {
                "ok": False,
                "state": "unknown",
                "errors": ["scripted hang_as_unknown: do not resubmit blindly"],
                "external_job_id": None,
            }
        if self.fail_submit:
            return {"ok": False, "state": "failed", "errors": ["scripted submit failure"]}
        self.submitted.append(action_id)
        return {
            "ok": True,
            "state": "running",
            "external_job_id": f"scripted:{action_id}",
            "errors": [],
        }

    def poll(self, spec: dict[str, Any], *, external_job_id: str | None) -> dict[str, Any]:
        if not external_job_id:
            return {"ok": False, "state": "unknown", "errors": ["missing external_job_id"]}
        if self.hang_as_unknown:
            return {"ok": False, "state": "unknown", "errors": ["still unknown"]}
        return {
            "ok": True,
            "state": "succeeded",
            "convergence": {
                "numerically_converged": True,
                "physically_plausible": "unchecked",
                "paper_target_met": "unchecked",
            },
            "errors": [],
        }

    def export_sparams(self, spec: dict[str, Any]) -> dict[str, Any]:
        ready = self.validate_ready(spec)
        if not ready["ok"]:
            return {"ok": False, "errors": ready["errors"]}
        ports = list(spec["port_order"])
        n = len(ports)
        freqs = list(spec.get("frequencies_ghz") or [])
        if not freqs and spec.get("band_ghz"):
            lo, hi = spec["band_ghz"]
            # Deterministic 5-point grid inclusive; not an extrapolation claim.
            freqs = [lo + (hi - lo) * k / 4 for k in range(5)]
        z0 = float(spec.get("reference_impedance_ohm") or 50.0)
        matrices: list[list[list[list[float]]]] = []
        for f in freqs:
            mat: list[list[list[float]]] = []
            for i in range(n):
                row: list[list[float]] = []
                for j in range(n):
                    s = _port_phase(i, j, float(f))
                    row.append([float(s.real), float(s.imag)])
                mat.append(row)
            matrices.append(mat)
        return {
            "ok": True,
            "format": "antenna_agent.sparam_v1",
            "frequency_unit": spec.get("frequency_unit") or "GHz",
            "frequencies": [float(f) for f in freqs],
            "port_order": ports,
            "reference_impedance_ohm": z0,
            "s_ri": matrices,  # [freq][i][j] = [re, im]
            "n_ports": n,
            "source_mode": "scripted",
            "solve_completed": True,
            "numerically_converged": True,
            "physically_plausible": "unchecked",
            "paper_target_met": False,
            "note": "Synthetic Scripted data for offline math tests; not HFSS results.",
        }

    def cancel(self, *, external_job_id: str | None) -> dict[str, Any]:
        # Request vs actual cancel are separate; scripted always can stop itself.
        return {
            "ok": True,
            "cancel_requested": True,
            "actually_cancelled": True,
            "external_job_id": external_job_id,
        }
