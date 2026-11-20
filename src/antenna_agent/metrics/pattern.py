"""Far-field / pattern / scan metrics from verified exports (no invented zeros)."""

from __future__ import annotations

import math
from typing import Any

from antenna_agent.metrics.indicators import active_reflection_db, validate_sparam_dataset

_SUPPORTED = frozenset(
    {
        "realized_gain_dbi",
        "directivity_dbi",
        "radiation_pattern",
        "scan_loss",
        "active_reflection_db",
    }
)


def refuse_unimplemented_farfield(
    *,
    metric: str,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Refuse gain/pattern claims when required export samples are absent."""
    return {
        "ok": False,
        "metric": metric,
        "case_id": case_id,
        "implemented": metric in _SUPPORTED,
        "errors": [
            f"far-field metric {metric!r} requires exported samples or parameters",
            "refuse to invent gain/pattern numbers",
            "pass farfield_export / pattern_samples / array_factor_spec",
        ],
        "value_db": None,
        "note": "unknown≠0; missing export ≠ pass",
    }


def capability_farfield() -> dict[str, Any]:
    return {
        "realized_gain_dbi": "from_farfield_export",
        "directivity_dbi": "from_farfield_export",
        "radiation_pattern": "from_pattern_samples",
        "scan_loss": "from_pattern_or_array_factor",
        "array_factor_scan_loss": "approximate_uniform_array_factor",
        "active_reflection_delta_db": "proxy_not_farfield",
        "active_reflection_db": "implemented_in_indicators",
    }


def _nearest_sample(
    samples: list[dict[str, Any]],
    *,
    theta_deg: float,
    phi_deg: float,
) -> dict[str, Any] | None:
    best = None
    best_d = None
    for s in samples:
        try:
            th = float(s["theta_deg"])
            ph = float(s["phi_deg"])
            gain = s.get("gain_dbi")
            if gain is None:
                continue
            d = (th - theta_deg) ** 2 + (ph - phi_deg) ** 2
        except (KeyError, TypeError, ValueError):
            continue
        if best_d is None or d < best_d:
            best_d = d
            best = s
    return best


def realized_gain_dbi(
    farfield: dict[str, Any] | None,
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Read realized gain from an exported far-field sample table (not invented)."""
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="realized_gain_dbi", case_id=case_id)
    if farfield.get("case_id") and case_id and farfield.get("case_id") != case_id:
        return {
            "ok": False,
            "metric": "realized_gain_dbi",
            "errors": [
                f"farfield case_id={farfield.get('case_id')!r} != requested {case_id!r}"
            ],
            "value_db": None,
        }
    samples = list(farfield.get("samples") or [])
    hit = _nearest_sample(samples, theta_deg=theta_deg, phi_deg=phi_deg)
    if hit is None:
        return refuse_unimplemented_farfield(metric="realized_gain_dbi", case_id=case_id)
    return {
        "ok": True,
        "metric": "realized_gain_dbi",
        "case_id": case_id or farfield.get("case_id"),
        "theta_deg": float(hit["theta_deg"]),
        "phi_deg": float(hit["phi_deg"]),
        "value_db": float(hit["gain_dbi"]),
        "source": farfield.get("source") or "farfield_export",
        "interpolation": "nearest_sample",
        "note": "Value from exported sample; not HFSS-live unless source says so",
    }


def _refuse_foreign_case(
    farfield: dict[str, Any], *, case_id: str | None, metric: str
) -> dict[str, Any] | None:
    if case_id and farfield.get("case_id") and farfield.get("case_id") != case_id:
        return {
            "ok": False,
            "metric": metric,
            "case_id": case_id,
            "errors": [
                f"farfield case_id={farfield.get('case_id')!r} != requested {case_id!r}"
            ],
            "value_db": None,
        }
    return None


def directivity_dbi(
    farfield: dict[str, Any] | None,
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="directivity_dbi", case_id=case_id)
    foreign = _refuse_foreign_case(farfield, case_id=case_id, metric="directivity_dbi")
    if foreign:
        return foreign
    samples = list(farfield.get("samples") or [])
    # Prefer explicit directivity field; else refuse (do not equate gain≈directivity).
    best = None
    best_d = None
    for s in samples:
        try:
            th = float(s["theta_deg"])
            ph = float(s["phi_deg"])
            d0 = s.get("directivity_dbi")
            if d0 is None:
                continue
            d = (th - theta_deg) ** 2 + (ph - phi_deg) ** 2
        except (KeyError, TypeError, ValueError):
            continue
        if best_d is None or d < best_d:
            best_d = d
            best = s
    if best is None:
        return {
            "ok": False,
            "metric": "directivity_dbi",
            "case_id": case_id,
            "errors": [
                "no directivity_dbi samples in export; refuse to substitute gain"
            ],
            "value_db": None,
        }
    return {
        "ok": True,
        "metric": "directivity_dbi",
        "case_id": case_id or farfield.get("case_id"),
        "theta_deg": float(best["theta_deg"]),
        "phi_deg": float(best["phi_deg"]),
        "value_db": float(best["directivity_dbi"]),
        "source": farfield.get("source") or "farfield_export",
        "interpolation": "nearest_sample",
    }


def radiation_pattern(
    farfield: dict[str, Any] | None,
    *,
    cut: str = "E",
    case_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="radiation_pattern", case_id=case_id)
    foreign = _refuse_foreign_case(farfield, case_id=case_id, metric="radiation_pattern")
    if foreign:
        return foreign
    samples = list(farfield.get("samples") or [])
    if not samples:
        return refuse_unimplemented_farfield(metric="radiation_pattern", case_id=case_id)
    cut_u = cut.upper()
    points: list[dict[str, Any]] = []
    for s in samples:
        try:
            th = float(s["theta_deg"])
            ph = float(s["phi_deg"])
            g = float(s["gain_dbi"])
        except (KeyError, TypeError, ValueError):
            continue
        if cut_u == "E" and abs(ph) > 1e-6 and abs(ph - 180) > 1e-6:
            # E-plane: phi≈0/180
            continue
        if cut_u == "H" and abs(ph - 90) > 1e-6 and abs(ph + 90) > 1e-6:
            continue
        points.append({"theta_deg": th, "phi_deg": ph, "gain_dbi": g})
    if cut_u not in {"E", "H", "ALL"}:
        return {
            "ok": False,
            "metric": "radiation_pattern",
            "errors": [f"unsupported cut {cut!r}; use E/H/ALL"],
            "value_db": None,
        }
    if cut_u == "ALL":
        points = [
            {
                "theta_deg": float(s["theta_deg"]),
                "phi_deg": float(s["phi_deg"]),
                "gain_dbi": float(s["gain_dbi"]),
            }
            for s in samples
            if "gain_dbi" in s
        ]
    if not points:
        return {
            "ok": False,
            "metric": "radiation_pattern",
            "errors": [f"no samples for cut={cut_u}"],
            "value_db": None,
        }
    peak = max(points, key=lambda p: p["gain_dbi"])
    return {
        "ok": True,
        "metric": "radiation_pattern",
        "case_id": case_id or farfield.get("case_id"),
        "cut": cut_u,
        "n_points": len(points),
        "peak_gain_dbi": peak["gain_dbi"],
        "peak_theta_deg": peak["theta_deg"],
        "points": points,
        "source": farfield.get("source") or "farfield_export",
    }


def array_factor_gain_db(
    *,
    n_elements: int,
    spacing_wavelength: float,
    scan_deg: float,
    theta_deg: float = 0.0,
) -> float:
    """Uniform linear array factor magnitude in dB (isotropic elements)."""
    if n_elements < 1:
        raise ValueError("n_elements must be >= 1")
    k = 2 * math.pi
    psi0 = k * spacing_wavelength * math.sin(math.radians(scan_deg))
    psi = k * spacing_wavelength * math.sin(math.radians(theta_deg)) - psi0
    if abs(psi) < 1e-12:
        af = float(n_elements)
    else:
        af = abs(math.sin(n_elements * psi / 2) / math.sin(psi / 2))
    # Normalize to peak n_elements → 0 dB relative AF; return 20log10(|AF|/N)
    rel = af / float(n_elements)
    if rel <= 0:
        return -120.0
    return 20.0 * math.log10(rel)


def scan_loss_db(
    *,
    farfield_boresight: dict[str, Any] | None = None,
    farfield_scanned: dict[str, Any] | None = None,
    array_factor_spec: dict[str, Any] | None = None,
    sparam: dict[str, Any] | None = None,
    excitations_boresight: list[complex] | list[list[float]] | None = None,
    excitations_scanned: list[complex] | list[list[float]] | None = None,
    port: str | int | None = None,
    frequency: float | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Scan loss from pattern peaks, array factor, or active-reflection change.

    Never returns 0 dB by default when inputs are missing.
    """
    # Path 1: two far-field exports
    if farfield_boresight and farfield_scanned:
        g0 = realized_gain_dbi(farfield_boresight, theta_deg=0.0, phi_deg=0.0, case_id=case_id)
        # scanned peak among samples
        pat = radiation_pattern(farfield_scanned, cut="ALL", case_id=case_id)
        if g0.get("ok") and pat.get("ok"):
            loss = float(g0["value_db"]) - float(pat["peak_gain_dbi"])
            return {
                "ok": True,
                "metric": "scan_loss",
                "value_db": loss,
                "method": "farfield_peak_delta",
                "boresight_gain_dbi": g0["value_db"],
                "scanned_peak_gain_dbi": pat["peak_gain_dbi"],
                "case_id": case_id,
            }

    # Path 2: analytic array factor at scan angle vs boresight
    if array_factor_spec:
        try:
            n = int(array_factor_spec["n_elements"])
            spacing = float(array_factor_spec["spacing_wavelength"])
            scan = float(array_factor_spec["scan_deg"])
            theta = float(array_factor_spec.get("theta_deg") or scan)
            af0 = array_factor_gain_db(
                n_elements=n, spacing_wavelength=spacing, scan_deg=0.0, theta_deg=0.0
            )
            afs = array_factor_gain_db(
                n_elements=n, spacing_wavelength=spacing, scan_deg=scan, theta_deg=theta
            )
            # Element pattern cos(theta)^q roll-off optional
            q = float(array_factor_spec.get("element_cos_power") or 0.0)
            elem = 0.0
            if q > 0:
                ct = max(math.cos(math.radians(theta)), 1e-12)
                elem = 10.0 * q * math.log10(ct)
            loss = (af0 - afs) - elem
            return {
                "ok": True,
                "metric": "array_factor_scan_loss",
                "value_db": loss,
                "method": "uniform_array_factor",
                "comparable_to_scan_loss": False,
                "ranking_board": "approximate_array_factor",
                "array_factor_boresight_db": af0,
                "array_factor_scanned_db": afs,
                "element_pattern_db": elem,
                "case_id": case_id,
                "note": (
                    "Approximate isotropic-element AF; not full-wave far-field scan_loss"
                ),
            }
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "ok": False,
                "metric": "scan_loss",
                "errors": [f"array_factor_spec invalid: {exc}"],
                "value_db": None,
            }

    # Path 3 removed from scan_loss: active-reflection delta is a separate proxy metric.
    return refuse_unimplemented_farfield(metric="scan_loss", case_id=case_id)


def active_reflection_delta_db(
    *,
    sparam: dict[str, Any],
    excitations_boresight: list[complex] | list[list[float]],
    excitations_scanned: list[complex] | list[list[float]],
    port: str | int,
    frequency: float | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Proxy match metric — must NOT be ranked as far-field scan_loss."""
    check = validate_sparam_dataset(sparam)
    if not check["ok"]:
        return {
            "ok": False,
            "metric": "active_reflection_delta_db",
            "errors": check["errors"],
            "value_db": None,
        }
    a0 = active_reflection_db(
        sparam, port=port, excitations=excitations_boresight, frequency=frequency
    )
    a1 = active_reflection_db(
        sparam, port=port, excitations=excitations_scanned, frequency=frequency
    )
    if not (a0.get("ok") and a1.get("ok")):
        return {
            "ok": False,
            "metric": "active_reflection_delta_db",
            "errors": list(a0.get("errors") or []) + list(a1.get("errors") or []),
            "value_db": None,
        }
    return {
        "ok": True,
        "metric": "active_reflection_delta_db",
        "value_db": float(a1["value_db"]) - float(a0["value_db"]),
        "method": "active_reflection_delta",
        "comparable_to_scan_loss": False,
        "ranking_board": "proxy_active_reflection",
        "boresight_active_reflection_db": a0["value_db"],
        "scanned_active_reflection_db": a1["value_db"],
        "case_id": case_id,
        "note": "Proxy only; refuse merge into scan_loss / far-field ranking",
    }


def axial_ratio_db(
    farfield: dict[str, Any] | None,
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Read axial_ratio_db from an exported sample. Missing data is refused, never filled with 0."""
    if not isinstance(farfield, dict):
        refused = refuse_unimplemented_farfield(metric="axial_ratio_db", case_id=case_id)
        refused["errors"] = ["farfield export missing; axial ratio is not filled with 0"]
        return refused
    if case_id is not None and farfield.get("case_id") not in (None, case_id):
        return {
            "ok": False,
            "metric": "axial_ratio_db",
            "case_id": case_id,
            "value_db": None,
            "errors": [f"farfield case_id {farfield.get('case_id')!r} != {case_id!r}"],
        }
    samples = farfield.get("samples")
    if not isinstance(samples, list) or not samples:
        refused = refuse_unimplemented_farfield(metric="axial_ratio_db", case_id=case_id)
        refused["errors"] = ["no farfield samples; refuse to compute or fill axial ratio"]
        return refused
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        try:
            th = float(sample.get("theta_deg"))
            ph = float(sample.get("phi_deg"))
        except (TypeError, ValueError):
            continue
        if abs(th - float(theta_deg)) > 1e-9 or abs(ph - float(phi_deg)) > 1e-9:
            continue
        if sample.get("axial_ratio_db") is None:
            return {
                "ok": False,
                "metric": "axial_ratio_db",
                "case_id": case_id or farfield.get("case_id"),
                "value_db": None,
                "errors": ["sample has no axial_ratio_db; refuse to fill 0"],
            }
        return {
            "ok": True,
            "metric": "axial_ratio_db",
            "theta_deg": float(theta_deg),
            "phi_deg": float(phi_deg),
            "value_db": float(sample["axial_ratio_db"]),
            "case_id": farfield.get("case_id"),
            "note": "Read from exported farfield sample; not recomputed.",
        }
    return {
        "ok": False,
        "metric": "axial_ratio_db",
        "case_id": case_id or farfield.get("case_id"),
        "value_db": None,
        "errors": [f"no sample at theta={theta_deg}, phi={phi_deg}"],
    }
