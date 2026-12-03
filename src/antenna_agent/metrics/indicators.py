"""Deterministic RF indicators from complex S matrices (hand-checkable)."""

from __future__ import annotations

import cmath
import math
from typing import Any

from antenna_agent.metrics.sparam import complex_matrix_at, validate_sparam_dataset


def _db(mag: float) -> float:
    if mag <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(mag)


def _port_index(data: dict[str, Any], port: str | int) -> int:
    ports = list(data["port_order"])
    if isinstance(port, int):
        if port < 0 or port >= len(ports):
            raise ValueError(f"port index out of range: {port}")
        return port
    if port not in ports:
        raise ValueError(f"port {port!r} not in port_order {ports}")
    return ports.index(port)


def _freq_index(
    data: dict[str, Any],
    frequency: float,
    *,
    tol: float = 1e-9,
) -> int:
    freqs = [float(f) for f in data["frequencies"]]
    for i, f in enumerate(freqs):
        if abs(f - float(frequency)) <= tol:
            return i
    raise ValueError(
        f"frequency {frequency} not in dataset (no interpolation / no extrapolation); "
        f"available={freqs}"
    )


def _resolve_frequency(
    data: dict[str, Any],
    *,
    frequency: float | None,
    freq_index: int | None,
    freq_tolerance: float | None,
) -> tuple[int, dict[str, Any]]:
    if freq_index is not None:
        return int(freq_index), {}
    if frequency is None:
        raise ValueError("frequency or freq_index is required")
    tol = 1e-9 if freq_tolerance is None else float(freq_tolerance)
    if freq_tolerance is None:
        return _freq_index(data, float(frequency), tol=tol), {}
    if tol <= 0:
        raise ValueError("freq_tolerance must be a positive number when set")
    freqs = [float(f) for f in data["frequencies"]]
    best_i = min(range(len(freqs)), key=lambda i: abs(freqs[i] - float(frequency)))
    offset = freqs[best_i] - float(frequency)
    if abs(offset) > tol:
        raise ValueError(
            f"frequency {frequency} not within freq_tolerance={tol}; nearest={freqs[best_i]}"
        )
    return best_i, {
        "requested_frequency": float(frequency),
        "matched_frequency": freqs[best_i],
        "frequency_offset": offset,
        "matched_via": "nearest_within_tolerance",
    }


def reflection_db(
    data: dict[str, Any],
    *,
    port: str | int,
    frequency: float | None = None,
    freq_index: int | None = None,
    freq_tolerance: float | None = None,
) -> dict[str, Any]:
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    i = _port_index(data, port)
    try:
        fi, match = _resolve_frequency(
            data, frequency=frequency, freq_index=freq_index, freq_tolerance=freq_tolerance
        )
    except ValueError as exc:
        if freq_tolerance is None:
            raise
        return {"ok": False, "errors": [str(exc)]}
    s = complex(*map(float, data["s_ri"][fi][i][i]))
    return {**reflection_sample(data, i, fi, s), **match}


def reflection_sample(data: dict, i: int, fi: int, s: complex) -> dict:
    mag = abs(s)
    return {
        "ok": True,
        "metric": "reflection_db",
        "port": data["port_order"][i],
        "frequency": data["frequencies"][fi],
        "frequency_unit": data.get("frequency_unit"),
        "sii_ri": [s.real, s.imag],
        "value_db": _db(mag),
        "note": "Pure math from dataset; not a paper-pass claim.",
    }


def coupling_db(
    data: dict[str, Any],
    *,
    port_i: str | int,
    port_j: str | int,
    frequency: float | None = None,
    freq_index: int | None = None,
    freq_tolerance: float | None = None,
) -> dict[str, Any]:
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    i = _port_index(data, port_i)
    j = _port_index(data, port_j)
    if i == j:
        return {"ok": False, "errors": ["coupling requires distinct ports"]}
    try:
        fi, match = _resolve_frequency(
            data, frequency=frequency, freq_index=freq_index, freq_tolerance=freq_tolerance
        )
    except ValueError as exc:
        if freq_tolerance is None:
            raise
        return {"ok": False, "errors": [str(exc)]}
    s = complex(*map(float, data["s_ri"][fi][i][j]))
    return {**coupling_sample(data, i, j, fi, s), **match}


def coupling_sample(data: dict, i: int, j: int, fi: int, s: complex) -> dict:
    return {
        "ok": True,
        "metric": "coupling_db",
        "port_i": data["port_order"][i],
        "port_j": data["port_order"][j],
        "frequency": data["frequencies"][fi],
        "frequency_unit": data.get("frequency_unit"),
        "sij_ri": [s.real, s.imag],
        "value_db": _db(abs(s)),
        "note": "Sij magnitude in dB; matrix order follows port_order.",
    }


def bandwidth_intervals_db(
    data: dict[str, Any],
    *,
    port: str | int,
    threshold_db: float = -10.0,
) -> dict[str, Any]:
    """Sampled bandwidth intervals where reflection_db <= threshold.

    Uses only sampled frequencies; boundary open if first/last sample meets
    threshold (no extrapolation beyond data).
    """
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    i = _port_index(data, port)
    samples = [complex(*map(float, mat[i][i])) for mat in data["s_ri"]]
    values = [_db(abs(s)) for s in samples]
    return bandwidth_from_curve(data, i, threshold_db, values)


def bandwidth_from_curve(data: dict, i: int, threshold_db: float, values: list[float]) -> dict:
    freqs = [float(f) for f in data["frequencies"]]
    intervals: list[dict[str, Any]] = []
    start: int | None = None
    for idx, v in enumerate(values):
        ok = v <= float(threshold_db)
        if ok and start is None:
            start = idx
        if not ok and start is not None:
            intervals.append(
                {
                    "f_start": freqs[start],
                    "f_end": freqs[idx - 1],
                    "start_index": start,
                    "end_index": idx - 1,
                    "bounded_low": start > 0,
                    "bounded_high": True,
                }
            )
            start = None
    if start is not None:
        intervals.append(
            {
                "f_start": freqs[start],
                "f_end": freqs[-1],
                "start_index": start,
                "end_index": len(freqs) - 1,
                "bounded_low": start > 0,
                "bounded_high": False,
                "note": "high edge open: last sample still meets threshold",
            }
        )
    return {
        "ok": True,
        "metric": "bandwidth_intervals_db",
        "port": data["port_order"][i],
        "threshold_db": float(threshold_db),
        "frequency_unit": data.get("frequency_unit"),
        "samples_db": values,
        "frequencies": freqs,
        "intervals": intervals,
        "interpolation": "none_sampled_only",
        "note": "No extrapolation outside sampled frequencies.",
    }


def active_reflection_db(
    data: dict[str, Any],
    *,
    port: str | int,
    excitations: list[complex] | list[list[float]],
    frequency: float | None = None,
    freq_index: int | None = None,
) -> dict[str, Any]:
    """Active reflection at one port given complex excitations a[].

    Gamma_act,m = (sum_n S_mn a_n) / a_m. Zero excitation at m is refused (no div0).
    """
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    n = len(data["port_order"])
    if len(excitations) != n:
        return {
            "ok": False,
            "errors": [f"excitations length {len(excitations)} != n_ports {n}"],
        }
    a: list[complex] = []
    for e in excitations:
        if isinstance(e, complex):
            a.append(e)
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            a.append(complex(float(e[0]), float(e[1])))
        else:
            return {"ok": False, "errors": ["excitation entries must be complex or [re,im]"]}
    m = _port_index(data, port)
    if abs(a[m]) == 0.0:
        return {
            "ok": False,
            "errors": [
                f"excitation at port {data['port_order'][m]!r} is zero; "
                "refuse active reflection (no division by zero)"
            ],
        }
    fi = freq_index if freq_index is not None else _freq_index(data, float(frequency))
    mat = complex_matrix_at(data, fi)
    num = sum(mat[m][k] * a[k] for k in range(n))
    gamma = num / a[m]
    return {
        "ok": True,
        "metric": "active_reflection_db",
        "port": data["port_order"][m],
        "frequency": data["frequencies"][fi],
        "frequency_unit": data.get("frequency_unit"),
        "gamma_ri": [gamma.real, gamma.imag],
        "value_db": _db(abs(gamma)),
        "excitations_ri": [[x.real, x.imag] for x in a],
        "note": "Active reflection from given excitations; not array pattern.",
    }


def vswr_at_frequency(
    data: dict[str, Any],
    *,
    port: str | int,
    frequency: float | None = None,
    freq_index: int | None = None,
    freq_tolerance: float | None = None,
) -> dict[str, Any]:
    """VSWR from |Sii|. |Sii|>=1 is unbounded, never a fabricated number."""
    reflected = reflection_db(
        data,
        port=port,
        frequency=frequency,
        freq_index=freq_index,
        freq_tolerance=freq_tolerance,
    )
    return vswr_from_reflection(reflected)


def vswr_from_reflection(reflected: dict) -> dict:
    if not reflected.get("ok"):
        return reflected
    mag = abs(complex(reflected["sii_ri"][0], reflected["sii_ri"][1]))
    if mag >= 1.0:
        return {
            "ok": False,
            "metric": "vswr",
            "errors": [f"|Sii|={mag} >= 1; VSWR is unbounded"],
            "sii_magnitude": mag,
        }
    vswr = (1.0 + mag) / (1.0 - mag)
    out = {
        "ok": True,
        "metric": "vswr",
        "port": reflected["port"],
        "frequency": reflected["frequency"],
        "frequency_unit": reflected.get("frequency_unit"),
        "sii_magnitude": mag,
        "value": vswr,
        "note": "VSWR=(1+|Sii|)/(1-|Sii|); not a paper-pass claim.",
    }
    for key in (
        "requested_frequency",
        "matched_frequency",
        "frequency_offset",
        "matched_via",
    ):
        if key in reflected:
            out[key] = reflected[key]
    return out


def resonance_summary(
    data: dict[str, Any],
    *,
    port: str | int,
    target_frequency: float | None = None,
) -> dict[str, Any]:
    """Deepest |Sii| sample. No interpolation."""
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    i = _port_index(data, port)
    samples = [complex(*map(float, mat[i][i])) for mat in data["s_ri"]]
    return resonance_from_curve(data, i, samples, target_frequency)


def resonance_from_curve(
    data: dict, i: int, samples: list[complex], target_frequency: float | None = None
) -> dict:
    freqs = [float(f) for f in data["frequencies"]]
    best_i = min(range(len(samples)), key=lambda index: abs(samples[index]))
    best_mag = abs(samples[best_i])
    out: dict[str, Any] = {
        "ok": True,
        "metric": "resonance",
        "port": data["port_order"][i],
        "f_res": freqs[best_i],
        "frequency_unit": data.get("frequency_unit"),
        "min_reflection_db": _db(best_mag),
        "sample_index": best_i,
        "note": "Deepest sampled |Sii|; not an interpolated resonance.",
    }
    if target_frequency is not None:
        delta = freqs[best_i] - float(target_frequency)
        out["target_frequency"] = float(target_frequency)
        out["delta_freq"] = delta
        out["delta_freq_pct"] = (
            None if float(target_frequency) == 0 else delta / float(target_frequency) * 100.0
        )
    return out


def fractional_bandwidth_pct(
    data: dict[str, Any],
    *,
    port: str | int,
    threshold_db: float = -10.0,
) -> dict[str, Any]:
    """FBW% = (f_high-f_low)/fc*100 on closed sampled intervals only."""
    bands = bandwidth_intervals_db(data, port=port, threshold_db=threshold_db)
    if not bands.get("ok"):
        return bands
    closed = [
        row
        for row in bands["intervals"]
        if row.get("bounded_low") and row.get("bounded_high")
    ]
    rows = []
    for row in closed:
        flow = float(row["f_start"])
        fhigh = float(row["f_end"])
        fc = (flow + fhigh) / 2.0
        width = fhigh - flow
        rows.append(
            {
                "f_low": flow,
                "f_high": fhigh,
                "fc": fc,
                "fbw_pct": None if fc == 0 else width / fc * 100.0,
                "open_edge": False,
            }
        )
    open_rows = [
        row
        for row in bands["intervals"]
        if not (row.get("bounded_low") and row.get("bounded_high"))
    ]
    return {
        "ok": True,
        "metric": "fractional_bandwidth_pct",
        "port": bands["port"],
        "threshold_db": float(threshold_db),
        "intervals": rows,
        "open_edge_intervals": len(open_rows),
        "note": "Closed sampled edges only; open edges are not extrapolated.",
    }
