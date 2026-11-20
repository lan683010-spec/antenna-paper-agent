"""S-parameter dataset contract bound to source identity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace


def validate_sparam_dataset(data: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["sparam dataset must be an object"]}
    freqs = data.get("frequencies")
    if not isinstance(freqs, list) or not freqs:
        errors.append("frequencies missing or empty")
    elif any(not _finite(f) for f in freqs):
        errors.append("frequencies contain non-finite values")
    else:
        for i in range(1, len(freqs)):
            if float(freqs[i]) < float(freqs[i - 1]):
                errors.append("frequencies must be non-decreasing")
                break
            if float(freqs[i]) == float(freqs[i - 1]):
                errors.append("duplicate frequency values are refused")
                break
        if any(float(f) <= 0 for f in freqs):
            errors.append("frequencies must be positive")
    ports = data.get("port_order")
    if not isinstance(ports, list) or not ports:
        errors.append("port_order missing or empty")
    elif len(set(ports)) != len(ports):
        errors.append("port_order entries must be unique")
    n = len(ports) if isinstance(ports, list) else 0
    if data.get("n_ports") not in (None, n) and n:
        errors.append(f"n_ports {data.get('n_ports')!r} != len(port_order) {n}")
    z0 = data.get("reference_impedance_ohm")
    if z0 is None or not _finite(z0) or float(z0) <= 0:
        errors.append("reference_impedance_ohm must be positive finite")
    unit = data.get("frequency_unit")
    if unit not in (None, "Hz", "kHz", "MHz", "GHz"):
        errors.append(f"unsupported frequency_unit: {unit!r}")
    sri = data.get("s_ri")
    if not isinstance(sri, list) or not sri:
        errors.append("s_ri missing or empty")
    elif isinstance(freqs, list) and len(sri) != len(freqs):
        errors.append("s_ri length != frequencies length")
    else:
        for fi, mat in enumerate(sri or []):
            if not isinstance(mat, list) or len(mat) != n:
                errors.append(f"s_ri[{fi}] row count != n_ports")
                break
            for i, row in enumerate(mat):
                if not isinstance(row, list) or len(row) != n:
                    errors.append(f"s_ri[{fi}][{i}] col count != n_ports")
                    break
                for j, cell in enumerate(row):
                    if (
                        not isinstance(cell, (list, tuple))
                        or len(cell) != 2
                        or not _finite(cell[0])
                        or not _finite(cell[1])
                    ):
                        errors.append(
                            f"s_ri[{fi}][{i}][{j}] must be finite [re, im]"
                        )
                        break
    mode = data.get("source_mode")
    if mode not in (None, "scripted", "replay", "live", "mock", "touchstone"):
        errors.append(f"unsupported source_mode: {mode!r}")
    return {
        "ok": not errors,
        "errors": errors,
        "n_ports": n,
        "n_freq": len(freqs) if isinstance(freqs, list) else 0,
        "solve_completed": bool(data.get("solve_completed")),
        "numerically_converged": data.get("numerically_converged"),
        "physically_plausible": data.get("physically_plausible"),
        "paper_target_met": data.get("paper_target_met"),
    }


def load_sparam_dataset(workspace: Path, rel: str) -> dict[str, Any]:
    path = resolve_under_workspace(workspace, rel)
    data = json.loads(path.read_text(encoding="utf-8"))
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        raise ValueError(f"invalid sparam dataset: {check['errors']}")
    return data


def complex_matrix_at(data: dict[str, Any], freq_index: int) -> list[list[complex]]:
    mat = data["s_ri"][freq_index]
    return [[complex(float(c[0]), float(c[1])) for c in row] for row in mat]


def _finite(x: Any) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)
