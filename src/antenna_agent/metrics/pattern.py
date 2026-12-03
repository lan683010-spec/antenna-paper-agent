"""Far-field / pattern / scan metrics from verified exports (no invented zeros)."""

from __future__ import annotations

import math
from typing import Any

from antenna_agent.hashing import sha256_json
from antenna_agent.hfss.farfield import efficiency_ratio
from antenna_agent.metrics.indicators import active_reflection_db, validate_sparam_dataset

_SUPPORTED = frozenset(
    {
        "realized_gain_dbi",
        "directivity_dbi",
        "radiation_pattern",
        "scan_loss",
        "active_reflection_db",
        "axial_ratio_db",
        "radiation_efficiency",
        "total_efficiency",
    }
)

# ---------------------------------------------------------------------------
# antenna_agent.farfield_v1 contract (produced by hfss/farfield.py in Part 4)
# ---------------------------------------------------------------------------

FARFIELD_V1_FORMAT = "antenna_agent.farfield_v1"
FARFIELD_EXPORT_OWNER = "antenna_agent.farfield_export"
FARFIELD_SOURCE_MODES = frozenset({"scripted", "replay", "live", "mock", "sdk_stub", "synthetic"})
FARFIELD_LIVE_SOURCE_MODES = frozenset({"live", "replay"})
FARFIELD_SYNTHETIC_SOURCE_MODES = frozenset({"scripted", "mock", "sdk_stub", "synthetic"})
FARFIELD_DIRECTIONAL_KEYS = (
    "peak_realized_gain_dbi",
    "peak_gain_dbi",
    "peak_directivity_dbi",
    "min_axial_ratio_db",
)
FARFIELD_SCALAR_KEYS = FARFIELD_DIRECTIONAL_KEYS + ("radiation_efficiency", "total_efficiency")
# Scalar far-field metrics that verified comparison can rank directly.
FARFIELD_SCALAR_METRICS: dict[str, dict[str, Any]] = {
    "realized_gain_dbi": {"key": "peak_realized_gain_dbi", "unit": "dBi", "higher_is_better": True},
    "peak_gain_dbi": {"key": "peak_gain_dbi", "unit": "dBi", "higher_is_better": True},
    "directivity_dbi": {"key": "peak_directivity_dbi", "unit": "dBi", "higher_is_better": True},
    "axial_ratio_db": {"key": "min_axial_ratio_db", "unit": "dB", "higher_is_better": False},
    "radiation_efficiency": {"key": "radiation_efficiency", "unit": "ratio", "higher_is_better": True},
    "total_efficiency": {"key": "total_efficiency", "unit": "ratio", "higher_is_better": True},
}


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def is_farfield_v1(data: Any) -> bool:
    return isinstance(data, dict) and data.get("format") == FARFIELD_V1_FORMAT


def extract_farfield_payload(obj: Any, *, _depth: int = 0) -> dict[str, Any] | None:
    """Return the nested ``farfield_v1`` body from an export/bridge/CLI envelope."""
    if is_farfield_v1(obj):
        return obj
    if not isinstance(obj, dict) or _depth >= 3:
        return None
    for key in ("farfield", "result", "data", "export"):
        found = extract_farfield_payload(obj.get(key), _depth=_depth + 1)
        if found is not None:
            return found
    return None


def farfield_is_synthetic(data: dict[str, Any]) -> bool:
    mode = str(data.get("source_mode") or "").lower()
    return bool(data.get("synthetic")) or mode in FARFIELD_SYNTHETIC_SOURCE_MODES


def validate_farfield_dataset(data: Any) -> dict[str, Any]:
    """Strict ``antenna_agent.farfield_v1`` validator (mirrors ``validate_sparam_dataset``)."""
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["farfield dataset must be an object"], "format": None,
                "n_cuts": 0, "frequency_ghz": None, "source_mode": None, "synthetic": False}
    errors: list[str] = []
    fmt = data.get("format")
    if fmt != FARFIELD_V1_FORMAT:
        errors.append(f"format must be {FARFIELD_V1_FORMAT!r}, got {fmt!r}")
    if data.get("ok") is False:
        errors.append("export reports ok=false")
    freq = data.get("frequency_ghz")
    if freq is not None and (not _finite_number(freq) or float(freq) <= 0):
        errors.append("frequency_ghz must be positive finite or null")
    avail = data.get("available_frequencies_ghz")
    if avail is not None and (
        not isinstance(avail, list) or any(not _finite_number(f) or float(f) <= 0 for f in avail)
    ):
        errors.append("available_frequencies_ghz must be a list of positive finite numbers")
    for key in FARFIELD_SCALAR_KEYS:
        value = data.get(key)
        if value is not None and not _finite_number(value):
            errors.append(f"{key} must be finite or null (NaN/Inf refused)")
    ar = data.get("min_axial_ratio_db")
    if _finite_number(ar) and float(ar) < 0:
        errors.append("min_axial_ratio_db must be >= 0 dB")
    ratios = {}
    for key in ("radiation_efficiency", "total_efficiency"):
        if _finite_number(data.get(key)):
            try:
                ratios[key] = efficiency_ratio(data, key)
            except ValueError as exc:
                errors.append(str(exc))
    for key, limit in (("beam_peak_theta_deg", 180.0), ("beam_peak_phi_deg", 360.0)):
        value = data.get(key)
        if value is not None and (not _finite_number(value) or abs(float(value)) > limit + 1e-9):
            errors.append(f"{key} must be finite within +/-{limit:g} deg or null")
    cuts = data.get("principal_cuts", [])
    n_cuts = 0
    if cuts is None:
        cuts = []
    if not isinstance(cuts, list):
        errors.append("principal_cuts must be a list")
        cuts = []
    for i, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            errors.append(f"principal_cuts[{i}] must be an object")
            continue
        if not _finite_number(cut.get("phi_deg")):
            errors.append(f"principal_cuts[{i}].phi_deg must be finite")
        theta = cut.get("theta_deg")
        gain = cut.get("realized_gain_dbi")
        if not isinstance(theta, list) or not theta or any(not _finite_number(t) for t in theta):
            errors.append(f"principal_cuts[{i}].theta_deg must be a non-empty finite list")
            continue
        if not isinstance(gain, list) or any(not _finite_number(g) for g in gain):
            errors.append(f"principal_cuts[{i}].realized_gain_dbi must be a finite list")
            continue
        if len(theta) != len(gain):
            errors.append(f"principal_cuts[{i}] theta_deg/realized_gain_dbi length mismatch")
            continue
        n_cuts += 1
    if not any(data.get(k) is not None for k in FARFIELD_DIRECTIONAL_KEYS) and n_cuts == 0:
        errors.append("no directional far-field quantities or principal cuts")
    mode = data.get("source_mode")
    if mode is not None and str(mode) not in FARFIELD_SOURCE_MODES:
        errors.append(f"unsupported source_mode: {mode!r}")
    return {
        "ok": not errors,
        "errors": errors,
        "format": fmt,
        "n_cuts": n_cuts,
        "frequency_ghz": float(freq) if _finite_number(freq) else None,
        "source_mode": mode,
        "synthetic": farfield_is_synthetic(data),
        "efficiency_ratios": ratios,
    }


def farfield_data_hash(data: dict[str, Any]) -> str:
    """Canonical body hash of a far-field export (``data_hash`` itself excluded)."""
    body = {k: v for k, v in data.items() if k != "data_hash"}
    return sha256_json(body)


def stamp_farfield_export(data: dict[str, Any], *, case_id: str | None, run_id: str | None) -> dict[str, Any]:
    """Bind a validated far-field export to case/run identity and a canonical data hash."""
    payload = extract_farfield_payload(data)
    check = validate_farfield_dataset(payload)
    if not check["ok"]:
        raise ValueError(f"cannot stamp invalid farfield export: {check['errors']}")
    stamped = {k: v for k, v in dict(payload).items() if k != "data_hash"}
    stamped.update(owner=FARFIELD_EXPORT_OWNER, case_id=case_id, run_id=run_id)
    stamped["data_hash"] = farfield_data_hash(stamped)
    return stamped


def _normalize_phi(phi: float) -> float:
    p = float(phi) % 360.0
    return p - 360.0 if p > 180.0 + 1e-9 else p


def _at_beam_peak(
    data: dict[str, Any], theta_deg: float | None, phi_deg: float | None
) -> bool:
    if theta_deg is None or phi_deg is None:
        return True
    peak_t, peak_p = data.get("beam_peak_theta_deg"), data.get("beam_peak_phi_deg")
    return all(_finite_number(x) for x in (theta_deg, phi_deg, peak_t, peak_p)) and (
        abs(float(theta_deg) - float(peak_t)) <= 1e-6
        and abs(_normalize_phi(float(phi_deg) - float(peak_p))) <= 1e-6
    )


def _v1_samples(data: dict[str, Any]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for cut in data.get("principal_cuts") or []:
        phi = _normalize_phi(float(cut["phi_deg"]))
        for theta, gain in zip(cut["theta_deg"], cut["realized_gain_dbi"]):
            samples.append({"theta_deg": float(theta), "phi_deg": phi, "gain_dbi": float(gain)})
    return samples


def _v1_as_legacy(
    farfield: dict[str, Any], *, metric: str, case_id: str | None
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Convert farfield_v1 into the legacy ``samples`` table (realized gain only)."""
    check = validate_farfield_dataset(farfield)
    if not check["ok"]:
        return None, {"ok": False, "metric": metric, "case_id": case_id,
                      "errors": ["invalid farfield_v1 export", *check["errors"]], "value_db": None}
    legacy = {
        "case_id": farfield.get("case_id"),
        "source": f"farfield_v1:{farfield.get('source_mode') or 'unknown'}",
        "samples": _v1_samples(farfield),
        "source_format": FARFIELD_V1_FORMAT,
    }
    return legacy, None


def _v1_scalar(
    farfield: dict[str, Any], *, metric: str, key: str, case_id: str | None, unit: str
) -> dict[str, Any]:
    check = validate_farfield_dataset(farfield)
    if not check["ok"]:
        return {"ok": False, "metric": metric, "case_id": case_id,
                "errors": ["invalid farfield_v1 export", *check["errors"]],
                "value": None, "value_db": None}
    if case_id and farfield.get("case_id") and farfield.get("case_id") != case_id:
        return {"ok": False, "metric": metric, "case_id": case_id, "value": None, "value_db": None,
                "errors": [f"farfield case_id={farfield.get('case_id')!r} != requested {case_id!r}"]}
    value = check["efficiency_ratios"].get(key, farfield.get(key))
    if value is None:
        return {"ok": False, "metric": metric, "case_id": case_id or farfield.get("case_id"),
                "value": None, "value_db": None,
                "errors": [f"farfield_v1 has no {key}; refuse to fill 0"]}
    return {
        "ok": True,
        "metric": metric,
        "case_id": case_id or farfield.get("case_id"),
        "value": float(value),
        # Comparator reads ``value_db``; for ratio metrics the unit field is authoritative.
        "value_db": float(value),
        "unit": unit,
        "frequency": check["frequency_ghz"],
        "frequency_unit": "GHz",
        "theta_deg": farfield.get("beam_peak_theta_deg"),
        "phi_deg": farfield.get("beam_peak_phi_deg"),
        "basis": "min_over_sphere" if key == "min_axial_ratio_db" else (
            "beam_peak" if key.startswith("peak_") else "integrated"),
        "source": f"farfield_v1:{farfield.get('source_mode') or 'unknown'}",
        "source_mode": farfield.get("source_mode"),
        "synthetic": check["synthetic"],
    }


def farfield_scalar_metric(
    farfield: dict[str, Any] | None, *, metric: str, case_id: str | None = None
) -> dict[str, Any]:
    """Generic scalar far-field metric (gain/directivity/AR/efficiency) from farfield_v1."""
    spec = FARFIELD_SCALAR_METRICS.get(metric)
    if spec is None:
        return {"ok": False, "metric": metric, "value": None, "value_db": None,
                "errors": [f"unsupported far-field scalar metric {metric!r}"]}
    payload = extract_farfield_payload(farfield) if isinstance(farfield, dict) else None
    if payload is None:
        refused = refuse_unimplemented_farfield(metric=metric, case_id=case_id)
        refused["value"] = None
        return refused
    return _v1_scalar(payload, metric=metric, key=spec["key"], case_id=case_id, unit=spec["unit"])


def _half_power_beamwidth(theta: list[float], gain: list[float]) -> float | None:
    """-3 dB beamwidth around the cut peak via linear interpolation; None if unbounded."""
    pairs = sorted(zip((float(t) for t in theta), (float(g) for g in gain)))
    if len(pairs) < 3:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    peak = max(range(len(ys)), key=ys.__getitem__)
    level = ys[peak] - 3.0

    def edge(step: int) -> float | None:
        i = peak
        while 0 <= i + step < len(ys):
            j = i + step
            if ys[j] < level:
                frac = (ys[i] - level) / (ys[i] - ys[j]) if ys[i] != ys[j] else 0.0
                return xs[i] + (xs[j] - xs[i]) * frac
            i = j
        return None

    lo, hi = edge(-1), edge(1)
    if lo is None or hi is None:
        return None
    return abs(hi - lo)


def summarize_farfield_metrics(
    farfield: dict[str, Any] | None, *, case_id: str | None = None
) -> dict[str, Any]:
    """One-call radiation KPI summary. Missing quantities stay null (never 0)."""
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="farfield_summary", case_id=case_id)
    payload = extract_farfield_payload(farfield)
    if payload is not None:
        check = validate_farfield_dataset(payload)
        if not check["ok"]:
            return {"ok": False, "metric": "farfield_summary", "case_id": case_id,
                    "errors": ["invalid farfield_v1 export", *check["errors"]]}
        if case_id and payload.get("case_id") and payload.get("case_id") != case_id:
            return {"ok": False, "metric": "farfield_summary", "case_id": case_id,
                    "errors": [f"farfield case_id={payload.get('case_id')!r} != requested {case_id!r}"]}
        quantities = {k: (float(payload[k]) if payload.get(k) is not None else None)
                      for k in FARFIELD_SCALAR_KEYS}
        quantities.update(check["efficiency_ratios"])
        cuts = []
        for cut in payload.get("principal_cuts") or []:
            gains = [float(g) for g in cut["realized_gain_dbi"]]
            thetas = [float(t) for t in cut["theta_deg"]]
            k = max(range(len(gains)), key=gains.__getitem__)
            cuts.append({
                "phi_deg": float(cut["phi_deg"]),
                "n_points": len(gains),
                "peak_realized_gain_dbi": gains[k],
                "peak_theta_deg": thetas[k],
                "hpbw_deg": _half_power_beamwidth(thetas, gains),
            })
        return {
            "ok": True,
            "metric": "farfield_summary",
            "format": FARFIELD_V1_FORMAT,
            "case_id": case_id or payload.get("case_id"),
            "run_id": payload.get("run_id"),
            "frequency_ghz": check["frequency_ghz"],
            "source_mode": payload.get("source_mode"),
            "synthetic": check["synthetic"],
            **quantities,
            "beam_peak_theta_deg": payload.get("beam_peak_theta_deg"),
            "beam_peak_phi_deg": payload.get("beam_peak_phi_deg"),
            "cuts": cuts,
            "available_cuts": [cut["phi_deg"] for cut in cuts],
            "missing_quantities": [k for k, v in quantities.items() if v is None],
            "note": "Missing quantities stay null; never filled with 0.",
        }
    foreign = _refuse_foreign_case(farfield, case_id=case_id, metric="farfield_summary")
    if foreign:
        return foreign
    samples = [s for s in (farfield.get("samples") or []) if isinstance(s, dict)]
    if not samples:
        return refuse_unimplemented_farfield(metric="farfield_summary", case_id=case_id)

    def _extreme(field: str, fn: Any) -> float | None:
        vals = [float(s[field]) for s in samples if _finite_number(s.get(field))]
        return fn(vals) if vals else None

    quantities = {
        "peak_realized_gain_dbi": _extreme("gain_dbi", max),
        "peak_gain_dbi": None,
        "peak_directivity_dbi": _extreme("directivity_dbi", max),
        "min_axial_ratio_db": _extreme("axial_ratio_db", min),
        "radiation_efficiency": None,
        "total_efficiency": None,
    }
    return {
        "ok": True,
        "metric": "farfield_summary",
        "format": "legacy_samples",
        "case_id": case_id or farfield.get("case_id"),
        "frequency_ghz": None,
        "source_mode": farfield.get("source_mode"),
        "synthetic": farfield_is_synthetic(farfield),
        **quantities,
        "beam_peak_theta_deg": None,
        "beam_peak_phi_deg": None,
        "cuts": [],
        "missing_quantities": [k for k, v in quantities.items() if v is None],
        "note": "Legacy sample table; missing quantities stay null.",
    }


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
        "axial_ratio_db": "from_farfield_v1_min_or_samples",
        "radiation_efficiency": "from_farfield_v1",
        "total_efficiency": "from_farfield_v1",
        "farfield_v1": FARFIELD_V1_FORMAT,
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
    theta_deg: float | None = 0.0,
    phi_deg: float | None = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Read realized gain from an exported far-field (farfield_v1 or legacy samples).

    ``theta_deg=None`` (or ``phi_deg=None``) requests the beam-peak realized gain.
    """
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="realized_gain_dbi", case_id=case_id)
    v1 = extract_farfield_payload(farfield)
    if v1 is not None:
        if _at_beam_peak(v1, theta_deg, phi_deg):
            return farfield_scalar_metric(v1, metric="realized_gain_dbi", case_id=case_id)
        legacy, refused = _v1_as_legacy(v1, metric="realized_gain_dbi", case_id=case_id)
        if refused:
            return refused
        foreign = _refuse_foreign_case(v1, case_id=case_id, metric="realized_gain_dbi")
        if foreign:
            return foreign
        if _finite_number(theta_deg) and _finite_number(phi_deg):
            for sample in legacy["samples"]:
                if (
                    abs(sample["theta_deg"] - float(theta_deg)) <= 1e-6
                    and abs(_normalize_phi(sample["phi_deg"] - float(phi_deg))) <= 1e-6
                ):
                    return {
                        "ok": True,
                        "metric": "realized_gain_dbi",
                        "case_id": case_id or v1.get("case_id"),
                        "theta_deg": sample["theta_deg"],
                        "phi_deg": sample["phi_deg"],
                        "value_db": sample["gain_dbi"],
                        "frequency": v1.get("frequency_ghz"),
                        "frequency_unit": "GHz",
                        "source": legacy["source"],
                        "source_mode": v1.get("source_mode"),
                        "synthetic": farfield_is_synthetic(v1),
                        "interpolation": "none",
                    }
        return {
            "ok": False,
            "metric": "realized_gain_dbi",
            "value_db": None,
            "errors": [f"no principal cut sample at theta={theta_deg}, phi={phi_deg}"],
        }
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
    if theta_deg is None or phi_deg is None:
        gains = [s for s in samples if isinstance(s, dict) and _finite_number(s.get("gain_dbi"))]
        hit = max(gains, key=lambda s: float(s["gain_dbi"]), default=None)
    else:
        hit = _nearest_sample(samples, theta_deg=float(theta_deg), phi_deg=float(phi_deg))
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
    theta_deg: float | None = 0.0,
    phi_deg: float | None = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(farfield, dict):
        return refuse_unimplemented_farfield(metric="directivity_dbi", case_id=case_id)
    v1 = extract_farfield_payload(farfield)
    if v1 is not None:
        if not _at_beam_peak(v1, theta_deg, phi_deg):
            return {
                "ok": False,
                "metric": "directivity_dbi",
                "case_id": case_id,
                "value_db": None,
                "errors": [
                    "farfield_v1 exports only peak_directivity_dbi; pass theta_deg=None "
                    "for beam-peak directivity (refuse to substitute gain or interpolate)"
                ],
            }
        return farfield_scalar_metric(v1, metric="directivity_dbi", case_id=case_id)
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
            if theta_deg is None or phi_deg is None:
                d = -float(d0)
            else:
                d = (th - float(theta_deg)) ** 2 + (ph - float(phi_deg)) ** 2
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
    v1 = extract_farfield_payload(farfield)
    if v1 is not None:
        farfield, refused = _v1_as_legacy(v1, metric="radiation_pattern", case_id=case_id)
        if refused:
            return refused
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
        if cut_u == "E" and abs(ph) > 1e-6 and (v1 is not None or abs(ph - 180) > 1e-6):
            # E-plane: phi≈0/180
            continue
        if cut_u == "H" and abs(ph - 90) > 1e-6 and (v1 is not None or abs(ph + 90) > 1e-6):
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
    scan_theta_deg: float | None = None,
    scan_phi_deg: float = 0.0,
    array_factor_spec: dict[str, Any] | None = None,
    sparam: dict[str, Any] | None = None,
    excitations_boresight: list[complex] | list[list[float]] | None = None,
    excitations_scanned: list[complex] | list[list[float]] | None = None,
    port: str | int | None = None,
    frequency: float | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Scan loss from a requested far-field angle, pattern peaks, or array factor.

    Never returns 0 dB by default when inputs are missing.
    """
    # Path 1: two far-field exports
    if farfield_boresight and farfield_scanned:
        g0 = realized_gain_dbi(farfield_boresight, theta_deg=0.0, phi_deg=0.0, case_id=case_id)
        if scan_theta_deg is not None:
            gs = realized_gain_dbi(
                farfield_scanned, theta_deg=scan_theta_deg, phi_deg=scan_phi_deg, case_id=case_id
            )
            if not (g0.get("ok") and gs.get("ok")):
                return {
                    "ok": False,
                    "metric": "scan_loss",
                    "value_db": None,
                    "case_id": case_id,
                    "errors": [*(g0.get("errors") or []), *(gs.get("errors") or [])],
                }
            return {
                "ok": True,
                "metric": "scan_loss",
                "value_db": float(g0["value_db"]) - float(gs["value_db"]),
                "method": "farfield_angle_delta",
                "boresight_gain_dbi": g0["value_db"],
                "scanned_gain_dbi": gs["value_db"],
                "case_id": case_id,
            }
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
    theta_deg: float | None = 0.0,
    phi_deg: float | None = 0.0,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Read axial_ratio_db from an exported sample. Missing data is refused, never filled with 0.

    For farfield_v1, an unspecified angle or the beam peak selects the sphere minimum.
    """
    if not isinstance(farfield, dict):
        refused = refuse_unimplemented_farfield(metric="axial_ratio_db", case_id=case_id)
        refused["errors"] = ["farfield export missing; axial ratio is not filled with 0"]
        return refused
    v1 = extract_farfield_payload(farfield)
    if v1 is not None:
        if not _at_beam_peak(v1, theta_deg, phi_deg):
            return {
                "ok": False,
                "metric": "axial_ratio_db",
                "case_id": case_id,
                "value_db": None,
                "errors": [
                    "farfield_v1 exports only min_axial_ratio_db over the sphere; "
                    "request the beam peak or pass theta_deg=None"
                ],
            }
        return farfield_scalar_metric(v1, metric="axial_ratio_db", case_id=case_id)
    if theta_deg is None or phi_deg is None:
        values = [
            float(s["axial_ratio_db"]) for s in (farfield.get("samples") or [])
            if isinstance(s, dict) and _finite_number(s.get("axial_ratio_db"))
        ]
        if not values:
            return {"ok": False, "metric": "axial_ratio_db", "case_id": case_id, "value_db": None,
                    "errors": ["no axial_ratio_db samples; refuse to fill 0"]}
        return {"ok": True, "metric": "axial_ratio_db", "value_db": min(values),
                "basis": "min_over_samples", "case_id": farfield.get("case_id")}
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
