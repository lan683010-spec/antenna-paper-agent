"""Normalize PyAEDT far-field report samples and derive radiation metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

EXPRESSIONS = {
    "peak_realized_gain_dbi": "dB(RealizedGainTotal)",
    "peak_gain_dbi": "dB(GainTotal)",
    "peak_directivity_dbi": "dB(DirTotal)",
    "min_axial_ratio_db": "dB(AxialRatioValue)",
    "radiation_efficiency": "RadiationEfficiency",
    "total_efficiency": "TotalEfficiency",
}
FORMAT = "antenna_agent.farfield_v1"
Sample = tuple[float | None, float | None, float | None, float]


def sphere_options(overrides: dict[str, Any] | bool) -> dict[str, Any]:
    return {
        "definition": "Theta-Phi",
        "phi_start": 0, "phi_stop": 360, "phi_step": 15,
        "theta_start": -180, "theta_stop": 180, "theta_step": 5,
        "units": "deg", "name": "InfiniteSphere1",
        **(overrides if isinstance(overrides, dict) else {}),
    }


def _axis_value(raw: Any, units: Any, axis: str) -> float:
    scales = (
        {"ghz": 1.0, "mhz": 1e-3, "khz": 1e-6, "hz": 1e-9} if axis == "Freq"
        else {"deg": 1.0, "rad": 180.0 / math.pi}
    )
    raw = str(raw).strip().lower()
    explicit = next((unit for unit in scales if raw.endswith(unit)), None)
    if explicit:
        return float(raw[:-len(explicit)]) * scales[explicit]
    return float(raw) * scales[str(units.get(axis) or next(iter(scales))).lower()]


def _samples(solution: Any, expression: str) -> list[Sample]:
    units = getattr(solution, "units_sweeps", {}) or {}
    intrinsics = getattr(solution, "intrinsics", {}) or {}
    # PyAEDT 1.8 exposes one ndarray per expression. Columns are the design
    # variation, intrinsic coordinates in dictionary order, then the real value.
    matrices = getattr(solution, "full_matrix_real_imag", None)
    if matrices is not None:
        matrix = matrices[0].get(expression)
        if matrix is None:
            return []
        variation = getattr(solution, "active_variation", {}) or {}
        names = [*variation, *intrinsics]
        positions = {name: names.index(name) for name in ("Freq", "Theta", "Phi") if name in names}
        rows = []
        for row in matrix:
            if len(row) != len(names) + 1:
                raise ValueError("solution matrix columns do not match sweep axes")
            if any(float(row[i]) != float(value) for i, value in enumerate(variation.values())):
                continue
            coords = [
                _axis_value(row[positions[axis]], units, axis) if axis in positions else None
                for axis in ("Freq", "Theta", "Phi")
            ]
            rows.append((*coords, float(row[-1])))
        return rows

    # Older SDKs expose only one primary sweep at a time.
    reader = getattr(solution, "get_expression_data", None)
    active = getattr(solution, "active_intrinsic", {})
    primary = getattr(solution, "primary_sweep", None) or ("Theta" if "Theta" in intrinsics else "Freq")
    secondary = [axis for axis in ("Freq", "Phi") if axis in intrinsics and axis != primary]
    from itertools import product

    rows = []
    for values in product(*(intrinsics[axis] for axis in secondary)):
        fixed = dict(zip(secondary, values))
        active.update(fixed)
        if callable(reader):
            xs, ys = reader(expression=expression, formula="real")
        else:
            xs, ys = solution.primary_sweep_values, solution.data_real(expression)
        for x, y in zip(xs, ys, strict=True):
            coords = [
                _axis_value(x if axis == primary else fixed[axis], units, axis)
                if axis == primary or axis in fixed else None
                for axis in ("Freq", "Theta", "Phi")
            ]
            rows.append((*coords, float(y)))
    return rows


def summarize(
    series: dict[str, list[Sample]], *, frequency_ghz: float | None,
    principal_phi_deg: tuple[float, ...],
) -> dict[str, Any]:
    frequencies = sorted({
        freq for key in list(EXPRESSIONS)[:4] for freq, _, _, _ in series.get(key, [])
        if freq is not None and math.isfinite(freq)
    })
    selected = frequency_ghz if frequency_ghz is not None else (frequencies[0] if frequencies else None)

    def matches(freq: float | None) -> bool:
        if freq is None or selected is None:
            return freq is selected
        return math.isclose(freq, selected, rel_tol=1e-8, abs_tol=1e-9)

    points = {key: [row for row in series.get(key, []) if matches(row[0])] for key in EXPRESSIONS}
    extrema = {
        key: (min if key == "min_axial_ratio_db" else max)(rows, key=lambda row: row[3], default=None)
        for key, rows in points.items()
    }
    # Undefined beam angles remain null when no realized-gain direction is available.
    peak = extrema["peak_realized_gain_dbi"]
    cuts = []
    for phi in principal_phi_deg:
        rows = sorted(
            (theta, value) for _, theta, sample_phi, value in points["peak_realized_gain_dbi"]
            if theta is not None and sample_phi is not None
            and abs((sample_phi - phi + 180.0) % 360.0 - 180.0) <= 1e-6
        )
        # A sphere may contain both 0 and 360 degrees, the same principal plane.
        by_theta: dict[float, float] = {}
        for theta, value in rows:
            by_theta.setdefault(theta, value)
        if by_theta:
            cuts.append({
                "phi_deg": phi, "theta_deg": list(by_theta),
                "realized_gain_dbi": list(by_theta.values()),
            })
    ok = any(extrema[key] is not None for key in list(EXPRESSIONS)[:4])
    return {
        "ok": ok, "format": FORMAT, "frequency_ghz": selected,
        "available_frequencies_ghz": frequencies,
        **{key: row[3] if row is not None else None for key, row in extrema.items()},
        "beam_peak_theta_deg": peak[1] if peak is not None else None,
        "beam_peak_phi_deg": peak[2] if peak is not None else None,
        "principal_cuts": cuts,
    }


def efficiency_ratio(data: dict[str, Any], key: str) -> float:
    """Interpret the reported quantity using its declared unit."""
    units = data.get("efficiency_units")
    unit = units.get(key) if isinstance(units, Mapping) else units
    value = float(data[key])
    normalized = str(unit or "").strip().lower()
    if normalized in {"%", "percent"}:
        value /= 100.0
    elif normalized not in {"", "ratio", "1", "unitless", "dimensionless"}:
        raise ValueError(f"{key} has unsupported efficiency unit {unit!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"{key} outside [0, 1] ratio; percentage requires explicit percent unit")
    return value


def read_farfield(
    getter: Any, *, setup_sweep_name: str, sphere_name: str,
    frequency_ghz: float | None, principal_phi_deg: tuple[float, ...],
) -> dict[str, Any]:
    series: dict[str, list[Sample]] = {}
    errors: list[str] = []
    units: dict[str, Any] = {}
    for key, expr in EXPRESSIONS.items():
        directional = key not in {"radiation_efficiency", "total_efficiency"}
        try:
            solution = getter(
                expressions=[expr], setup_sweep_name=setup_sweep_name, domain="Sweep",
                variations={"Freq": ["All"], "Theta": ["All"], "Phi": ["All"]}
                if directional else {"Freq": ["All"]},
                primary_sweep_variable="Theta" if directional else "Freq",
                report_category="Far Fields" if directional else "Antenna Parameters",
                context=sphere_name,
            )
            if solution is False or solution is None:
                continue
            series[key] = [
                row for row in _samples(solution, expr)
                if all(value is None or math.isfinite(value) for value in row)
                and (not directional or (row[1] is not None and row[2] is not None))
            ]
            if not directional:
                units[key] = (getattr(solution, "units_data", {}) or {}).get(expr)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{expr}: {type(exc).__name__}: {exc}")
    result = summarize(series, frequency_ghz=frequency_ghz, principal_phi_deg=principal_phi_deg)
    result["efficiency_units"] = units
    result["efficiency_raw"] = {}
    for key, unit in units.items():
        if result.get(key) is None:
            continue
        result["efficiency_raw"][key] = {"value": result[key], "unit": unit}
        try:
            result[key] = efficiency_ratio(result, key)
            units[key] = "ratio"
        except ValueError as exc:
            result["ok"] = False
            result.setdefault("errors", []).append(str(exc))
    result["quantity_read_errors"] = errors
    if not result["ok"] and not result.get("errors"):
        result["errors"] = ["no directional far-field samples available at the selected frequency"]
    return result


def synthetic_farfield(
    *, source_mode: str, setup_name: str | None, sweep_name: str | None, sphere_name: str,
    frequency_ghz: float | None, principal_phi_deg: tuple[float, ...],
) -> dict[str, Any]:
    freq = frequency_ghz if frequency_ghz is not None else 10.0
    pattern = [(freq, theta, phi, gain) for phi in (0.0, 90.0)
               for theta, gain in ((-90.0, -5.0), (0.0, 4.0), (90.0, -5.0))]
    return {
        **summarize({"peak_realized_gain_dbi": pattern}, frequency_ghz=freq, principal_phi_deg=principal_phi_deg),
        "source_mode": source_mode, "setup_name": setup_name, "sweep_name": sweep_name,
        "sphere_name": sphere_name, "synthetic": True,
    }
