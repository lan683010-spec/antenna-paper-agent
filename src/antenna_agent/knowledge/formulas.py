"""Whitelist engineering estimators (no eval / no retrieved code execution)."""

from __future__ import annotations

import math
from typing import Any

C0_M_S = 299_792_458.0

LENGTH_TO_M = {
    "m": 1.0,
    "mm": 1e-3,
    "cm": 1e-2,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "mil": 25.4e-6,
    "in": 0.0254,
}

FREQ_TO_HZ = {
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
}


def _to_hz(value: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in FREQ_TO_HZ:
        raise ValueError(f"unsupported frequency unit: {unit}")
    hz = float(value) * FREQ_TO_HZ[key]
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("frequency must be a finite positive number")
    return hz


def _from_m(meters: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in LENGTH_TO_M:
        raise ValueError(f"unsupported length unit: {unit}")
    value = float(meters) / LENGTH_TO_M[key]
    if not math.isfinite(value):
        raise ValueError("length is outside the finite numerical range")
    return value


def free_space_wavelength(
    *,
    frequency: float,
    frequency_unit: str = "GHz",
    length_unit: str = "mm",
) -> dict[str, Any]:
    """λ0 = c / f in free space (εr=1, μr=1)."""
    hz = _to_hz(frequency, frequency_unit)
    meters = C0_M_S / hz
    value = _from_m(meters, length_unit)
    return {
        "formula_id": "free_space_wavelength",
        "expression": "lambda_0 = c0 / f",
        "symbols": {
            "c0": {"value": C0_M_S, "unit": "m/s", "meaning": "speed of light in vacuum"},
            "f": {"value": frequency, "unit": frequency_unit, "meaning": "frequency"},
            "lambda_0": {"value": value, "unit": length_unit, "meaning": "free-space wavelength"},
        },
        "assumptions": [
            "Free space (or vacuum): relative permittivity = 1",
            "Relative permeability = 1",
            "No dispersion / material loading",
        ],
        "scope": "theory_estimate",
        "result": {"value": value, "unit": length_unit},
        "ok": True,
        "paper_explicit": False,
    }


def half_wave_dipole_length(
    *,
    frequency: float,
    frequency_unit: str = "GHz",
    length_unit: str = "mm",
    velocity_factor: float = 1.0,
) -> dict[str, Any]:
    """Initial half-wave dipole total length L ≈ 0.5 * vf * λ0.

    This is an engineering starting value under free-space / thin-wire assumptions.
    It is not a paper-explicit dimension and does not authorize modeling/solve.
    """
    vf = float(velocity_factor)
    if not math.isfinite(vf) or vf <= 0 or vf > 1.0:
        raise ValueError("velocity_factor must be in (0, 1]")
    wl = free_space_wavelength(
        frequency=frequency,
        frequency_unit=frequency_unit,
        length_unit=length_unit,
    )
    length = 0.5 * vf * float(wl["result"]["value"])
    return {
        "formula_id": "half_wave_dipole_length",
        "expression": "L ≈ 0.5 * vf * lambda_0",
        "symbols": {
            "vf": {
                "value": vf,
                "unit": "1",
                "meaning": "velocity factor / effective shortening",
            },
            "lambda_0": wl["symbols"]["lambda_0"],
            "L": {"value": length, "unit": length_unit, "meaning": "approximate total dipole length"},
        },
        "assumptions": [
            *wl["assumptions"],
            "Thin straight center-fed dipole in free space",
            "End-effect / substrate / mutual coupling not included",
            "Use only as an initial estimate, never as paper_explicit",
        ],
        "scope": "theory_estimate",
        "result": {"value": length, "unit": length_unit},
        "depends_on": ["free_space_wavelength"],
        "ok": True,
        "paper_explicit": False,
    }


def microstrip_patch_estimate(
    *,
    frequency: float,
    frequency_unit: str = "GHz",
    er: float = 4.4,
    substrate_height_mm: float = 1.6,
    length_unit: str = "mm",
) -> dict[str, Any]:
    """Transmission-line patch sizing (Balanis-style; rectangular patch, thin substrate)."""
    hz = _to_hz(frequency, frequency_unit)
    er_val = float(er)
    h_mm = float(substrate_height_mm)
    h_m = h_mm * 1e-3
    if not (math.isfinite(er_val) and er_val > 1 and math.isfinite(h_m) and h_m > 0):
        raise ValueError("er must be finite and > 1, and substrate_height_mm finite and > 0")
    lambda0 = C0_M_S / hz
    w_m = (lambda0 / 2) * math.sqrt(2 / (er_val + 1))
    if not math.isfinite(w_m) or w_m <= 0:
        raise ValueError("patch width is outside the finite numerical range")
    u = w_m / h_m
    er_eff = (er_val + 1) / 2 + (er_val - 1) / 2 / math.sqrt(1 + 12 * (h_m / w_m))
    delta_l = (
        0.412
        * h_m
        * ((er_eff + 0.3) / (er_eff - 0.258))
        * (1 - 0.536 / (u + 0.8))
    )
    l_eff_m = lambda0 / (2 * math.sqrt(er_eff))
    l_m = l_eff_m - 2 * delta_l
    if not math.isfinite(l_m) or l_m <= 0:
        raise ValueError("patch estimate requires a finite positive length; check thin-substrate assumptions")
    return {
        "formula_id": "microstrip_patch_estimate",
        "expression": "rectangular patch transmission-line model",
        "symbols": {
            "eps_r": {"value": er_val, "unit": "1", "meaning": "substrate relative permittivity"},
            "eps_eff": {"value": er_eff, "unit": "1", "meaning": "effective permittivity"},
            "h": {"value": h_mm, "unit": "mm", "meaning": "substrate height"},
            "W": {"value": _from_m(w_m, length_unit), "unit": length_unit, "meaning": "patch width"},
            "L_eff": {"value": _from_m(l_eff_m, length_unit), "unit": length_unit, "meaning": "effective length"},
            "delta_L": {"value": _from_m(delta_l, length_unit), "unit": length_unit, "meaning": "fringing extension"},
            "L": {"value": _from_m(l_m, length_unit), "unit": length_unit, "meaning": "physical patch length"},
        },
        "assumptions": [
            "Thin single-layer rectangular microstrip patch",
            "Transmission-line / cavity hybrid (no finite ground truncation)",
            "No cover, no surface waves, no feed offset tuning",
            "paper_explicit=False — not a target-paper dimension",
        ],
        "scope": "theory_estimate",
        "result": {
            "W_mm": _from_m(w_m, "mm"),
            "L_mm": _from_m(l_m, "mm"),
            "W": _from_m(w_m, length_unit),
            "L": _from_m(l_m, length_unit),
            "unit": length_unit,
        },
        "ok": True,
        "paper_explicit": False,
    }


def array_grating_lobe_max_spacing(
    *,
    frequency: float,
    frequency_unit: str = "GHz",
    max_scan_deg: float = 30.0,
    length_unit: str = "mm",
) -> dict[str, Any]:
    """Max element spacing avoiding grating lobes: d_max = λ0 / (1 + sin θ_max)."""
    hz = _to_hz(frequency, frequency_unit)
    scan_deg = float(max_scan_deg)
    if not 0 <= scan_deg <= 90:
        raise ValueError("max_scan_deg must be in [0, 90] measured from broadside")
    theta = math.radians(scan_deg)
    lambda0 = C0_M_S / hz
    d_max = lambda0 / (1 + math.sin(theta))
    return {
        "formula_id": "array_grating_lobe_max_spacing",
        "expression": "d_max = lambda_0 / (1 + sin(theta_max))",
        "symbols": {
            "f": {"value": frequency, "unit": frequency_unit, "meaning": "frequency"},
            "lambda_0": {"value": _from_m(lambda0, length_unit), "unit": length_unit, "meaning": "free-space wavelength"},
            "theta_max": {"value": scan_deg, "unit": "deg", "meaning": "maximum scan angle from broadside"},
            "d_max": {"value": _from_m(d_max, length_unit), "unit": length_unit, "meaning": "max unit spacing"},
        },
        "assumptions": [
            "Uniform periodic array in free space, spacing evaluated along the scan axis",
            "Broadside or scanned beam; no mutual coupling correction",
            "Use spacing below this bound to exclude a replica at the visible-region edge",
            "paper_explicit=False",
        ],
        "scope": "theory_estimate",
        "result": {"value": _from_m(d_max, length_unit), "unit": length_unit},
        "ok": True,
        "paper_explicit": False,
    }


FORMULA_REGISTRY = {
    "free_space_wavelength": free_space_wavelength,
    "half_wave_dipole_length": half_wave_dipole_length,
    "microstrip_patch_estimate": microstrip_patch_estimate,
    "array_grating_lobe_max_spacing": array_grating_lobe_max_spacing,
}


def run_formula(formula_id: str, **kwargs: Any) -> dict[str, Any]:
    fn = FORMULA_REGISTRY.get(formula_id)
    if fn is None:
        return {
            "ok": False,
            "error": f"formula not on whitelist: {formula_id}",
            "paper_explicit": False,
        }
    try:
        return fn(**kwargs)
    except TypeError as exc:
        return {
            "ok": False,
            "error": f"missing or invalid arguments: {exc}",
            "formula_id": formula_id,
            "paper_explicit": False,
        }
    except ValueError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "formula_id": formula_id,
            "paper_explicit": False,
            "needs_evidence": True,
        }
