"""Minimal Touchstone RI subset import/export (IBIS Touchstone 1.x).

2-port 1.x network order is S11, S21, S12, S22 (not row-major).
N-port (N!=2) uses row-major. Touchstone 2.x is refused until implemented.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from antenna_agent.metrics.sparam import validate_sparam_dataset


_OPTION = re.compile(
    r"^#\s*(?P<unit>HZ|KHZ|MHZ|GHZ)\s+S\s+(?P<fmt>RI|MA|DB)\s+R\s+(?P<z0>[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*$",
    re.I,
)
_VERSION = re.compile(r"^\[Version\]\s*(?P<ver>\S+)", re.I)


def _matrix_index_order(n: int) -> list[tuple[int, int]]:
    """Return (i,j) pairs in Touchstone 1.x stream order."""
    if n == 2:
        # IBIS Touchstone 1.x two-port special order: S11 S21 S12 S22
        return [(0, 0), (1, 0), (0, 1), (1, 1)]
    # N-port (N!=2): row-major S11 S12 ... S1N; S21 ...
    return [(i, j) for i in range(n) for j in range(n)]


def _infer_n_ports(token_count: int) -> int:
    """Infer N only when exactly one candidate in 1..16 fits; else refuse."""
    fits = [
        cand
        for cand in range(1, 17)
        if token_count % (1 + 2 * cand * cand) == 0
    ]
    if len(fits) == 1:
        return fits[0]
    if not fits:
        raise ValueError(
            "cannot infer port count from data length; pass port_order or n_ports"
        )
    raise ValueError(
        f"ambiguous port count from data length (candidates={fits}); "
        "pass port_order or n_ports — refuse smallest-N guess"
    )


def _pair_to_ri(fmt: str, a: float, b: float) -> tuple[float, float]:
    """Convert one Touchstone complex pair to real/imag.

    RI: (re, im). MA: (mag, angle_degrees) per IBIS Touchstone 1.x.
    DB is refused (ambiguous linearization without an explicit policy).
    """
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("non-finite S entry")
    if fmt == "RI":
        return a, b
    if fmt == "MA":
        # Magnitude may be zero; phase still accepted.
        if a < 0:
            raise ValueError("MA magnitude must be >= 0")
        rad = math.radians(b)
        return a * math.cos(rad), a * math.sin(rad)
    raise ValueError(f"format {fmt} not supported; only RI/MA (refuse DB guessing)")


def import_touchstone_ri(
    text: str,
    *,
    port_order: list[str] | None = None,
    n_ports: int | None = None,
    source_mode: str = "touchstone",
) -> dict[str, Any]:
    """Import N-port Touchstone 1.x S RI or MA (HFSS SDK default ComplexFormat=0=MA).

    DB and Touchstone 2.x are refused. Output is always antenna_agent.sparam_v1 RI.
    """
    raw_lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    lines: list[str] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("!"):
            continue
        vm = _VERSION.match(s)
        if vm:
            ver = vm.group("ver")
            major = ver.split(".")[0]
            if major != "1":
                raise ValueError(
                    f"Touchstone version {ver!r} not supported; "
                    "only 1.x RI/MA subset is implemented (refuse 2.x as 1.x)"
                )
            continue
        if s.startswith("[") and s.endswith("]"):
            raise ValueError(
                f"Touchstone keyword {s!r} not supported in this 1.x RI/MA subset"
            )
        lines.append(s)
    if not lines:
        raise ValueError("empty touchstone")
    m = _OPTION.match(lines[0])
    if not m:
        raise ValueError(
            "unsupported or missing option line; "
            "only '# <HZ|KHZ|MHZ|GHZ> S RI|MA R <z0>' is accepted this batch"
        )
    fmt = m.group("fmt").upper()
    if fmt not in {"RI", "MA"}:
        raise ValueError(f"format {fmt} not supported; only RI/MA (refuse DB guessing)")
    unit = m.group("unit").upper()
    unit_map = {"HZ": "Hz", "KHZ": "kHz", "MHZ": "MHz", "GHZ": "GHz"}
    freq_unit = unit_map[unit]
    z0 = float(m.group("z0"))
    if not math.isfinite(z0) or z0 <= 0:
        raise ValueError("invalid reference impedance")

    tokens: list[float] = []
    for ln in lines[1:]:
        for tok in ln.split():
            tokens.append(float(tok))
    if not tokens:
        raise ValueError("no numeric data rows")

    if port_order is not None:
        n = len(port_order)
    elif n_ports is not None:
        n = int(n_ports)
        if n < 1:
            raise ValueError("n_ports must be >= 1")
    else:
        n = _infer_n_ports(len(tokens))

    block = 1 + 2 * n * n
    if len(tokens) % block != 0:
        raise ValueError(
            f"data length {len(tokens)} not divisible by block size {block} for N={n}"
        )
    ports = list(port_order) if port_order else [f"P{i+1}" for i in range(n)]
    if len(ports) != n:
        raise ValueError("port_order length mismatch")
    if len(set(ports)) != len(ports):
        raise ValueError("port_order must be unique")

    order = _matrix_index_order(n)
    freqs: list[float] = []
    matrices: list[list[list[list[float]]]] = []
    for bi in range(0, len(tokens), block):
        chunk = tokens[bi : bi + block]
        freqs.append(chunk[0])
        vals = chunk[1:]
        mat: list[list[list[float]]] = [
            [[0.0, 0.0] for _ in range(n)] for _ in range(n)
        ]
        idx = 0
        for i, j in order:
            re_v, im_v = _pair_to_ri(fmt, vals[idx], vals[idx + 1])
            idx += 2
            mat[i][j] = [re_v, im_v]
        matrices.append(mat)

    data = {
        "format": "antenna_agent.sparam_v1",
        "frequency_unit": freq_unit,
        "frequencies": freqs,
        "port_order": ports,
        "reference_impedance_ohm": z0,
        "s_ri": matrices,
        "n_ports": n,
        "source_mode": source_mode,
        "solve_completed": False,
        "numerically_converged": "unknown",
        "physically_plausible": "unchecked",
        "paper_target_met": False,
        "touchstone_matrix_order": "2port_s11_s21_s12_s22" if n == 2 else "row_major",
        "touchstone_source_format": fmt,
        "note": (
            f"Imported Touchstone {fmt} → RI; not an HFSS solve claim."
            if fmt == "MA"
            else "Imported Touchstone RI subset; not an HFSS solve claim."
        ),
    }
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        raise ValueError(f"imported dataset invalid: {check['errors']}")
    return data


def export_touchstone_ri(data: dict[str, Any]) -> str:
    check = validate_sparam_dataset(data)
    if not check["ok"]:
        raise ValueError(f"cannot export invalid dataset: {check['errors']}")
    unit = str(data.get("frequency_unit") or "GHz").upper()
    if unit == "KHZ":
        unit = "KHZ"
    elif unit == "MHZ":
        unit = "MHZ"
    elif unit == "HZ":
        unit = "HZ"
    else:
        unit = "GHZ"
    z0 = float(data["reference_impedance_ohm"])
    lines = [f"# {unit} S RI R {z0:g}"]
    n = int(data["n_ports"])
    order = _matrix_index_order(n)
    for f, mat in zip(data["frequencies"], data["s_ri"]):
        row_toks = [f"{float(f):.8g}"]
        for i, j in order:
            re_v, im_v = mat[i][j]
            row_toks.append(f"{float(re_v):.8g}")
            row_toks.append(f"{float(im_v):.8g}")
        lines.append(" ".join(row_toks))
    return "\n".join(lines) + "\n"


def write_touchstone_ri(path: Path, data: dict[str, Any]) -> None:
    path.write_text(export_touchstone_ri(data), encoding="utf-8")
