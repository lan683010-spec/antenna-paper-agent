"""Deterministic SVG charts from verified exports (no plotting framework required).

Supported chart kinds (all offline, byte-for-byte deterministic):
- ``reflection``: ``|S(i,i)| dB`` vs frequency
- ``coupling``: ``|S(i,j)| dB`` vs frequency (isolation between distinct ports)
- ``farfield_pattern``: realized gain (dBi) vs theta for each ``farfield_v1`` principal cut
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace

SYNTHETIC_MODES = frozenset({"scripted", "mock", "touchstone", "sdk_stub", "synthetic"})
_PALETTE = ("#1a5f7a", "#c0392b", "#2e8b57", "#8e44ad", "#d35400", "#2c3e50")


def _mag_db(re: float, im: float) -> float:
    mag = math.hypot(float(re), float(im))
    if mag <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(mag)


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def reflection_curve_points(data: dict[str, Any], *, port: str) -> dict[str, Any]:
    ports = list(data.get("port_order") or [])
    if port not in ports:
        return {"ok": False, "errors": [f"port {port!r} not in port_order"]}
    idx = ports.index(port)
    freqs = list(data.get("frequencies") or [])
    sri = data.get("s_ri") or []
    xs: list[float] = []
    ys: list[float] = []
    for fi, f in enumerate(freqs):
        cell = sri[fi][idx][idx]
        db = _mag_db(cell[0], cell[1])
        if math.isfinite(db):
            xs.append(float(f))
            ys.append(db)
    return {
        "ok": True,
        "port": port,
        "frequency_unit": data.get("frequency_unit") or "GHz",
        "unit": "dB",
        "x": xs,
        "y": ys,
        "source_mode": data.get("source_mode"),
        "n_samples": len(xs),
        "boundary": "sample points only; not continuous contour claim",
    }


def coupling_curve_points(data: dict[str, Any], *, port_i: str, port_j: str) -> dict[str, Any]:
    """``|S(port_i, port_j)|`` in dB (row=port_i, column=port_j, following port_order)."""
    ports = list(data.get("port_order") or [])
    missing = [p for p in (port_i, port_j) if p not in ports]
    if missing:
        return {"ok": False, "errors": [f"port(s) {missing!r} not in port_order"]}
    if port_i == port_j:
        return {"ok": False, "errors": ["coupling requires distinct ports"]}
    i, j = ports.index(port_i), ports.index(port_j)
    xs: list[float] = []
    ys: list[float] = []
    sri = data.get("s_ri") or []
    for fi, f in enumerate(data.get("frequencies") or []):
        cell = sri[fi][i][j]
        db = _mag_db(cell[0], cell[1])
        if math.isfinite(db):
            xs.append(float(f))
            ys.append(db)
    return {
        "ok": True,
        "port_i": port_i,
        "port_j": port_j,
        "frequency_unit": data.get("frequency_unit") or "GHz",
        "unit": "dB",
        "x": xs,
        "y": ys,
        "source_mode": data.get("source_mode"),
        "n_samples": len(xs),
        "boundary": "sample points only; not continuous contour claim",
    }


def farfield_cut_curves(farfield: dict[str, Any]) -> dict[str, Any]:
    """Principal-cut curves (realized gain vs theta) from a validated farfield_v1 export."""
    from antenna_agent.metrics.pattern import (
        extract_farfield_payload,
        farfield_is_synthetic,
        validate_farfield_dataset,
    )

    payload = extract_farfield_payload(farfield)
    check = validate_farfield_dataset(payload)
    if not check["ok"]:
        return {"ok": False, "errors": check["errors"]}
    curves = []
    for cut in payload.get("principal_cuts") or []:
        pairs = sorted(zip((float(t) for t in cut["theta_deg"]),
                           (float(g) for g in cut["realized_gain_dbi"])))
        curves.append({
            "label": f"phi={float(cut['phi_deg']):g} deg",
            "phi_deg": float(cut["phi_deg"]),
            "x": [p[0] for p in pairs],
            "y": [p[1] for p in pairs],
        })
    if not curves:
        return {"ok": False, "errors": ["farfield_v1 export has no principal_cuts to plot"]}
    synthetic = farfield_is_synthetic(payload)
    return {
        "ok": True,
        "curves": curves,
        "x_unit": "deg",
        "unit": "dBi",
        "frequency_ghz": check["frequency_ghz"],
        "source_mode": payload.get("source_mode") or ("synthetic" if synthetic else None),
        "synthetic": synthetic,
        "n_cuts": len(curves),
        "boundary": "principal-cut sample points only; not a full-sphere claim",
    }


def _synthetic_banner(source_mode: Any, synthetic: bool, pad: int) -> str:
    if not synthetic and source_mode not in SYNTHETIC_MODES:
        return ""
    label = html.escape(str(source_mode or "synthetic"))
    return (
        f'<text x="{pad}" y="24" fill="#8a5a00" font-size="14" font-weight="bold">'
        f"SYNTHETIC / {label}</text>"
    )


def _axes_svg(
    *, xmin: float, xmax: float, ymin: float, ymax: float, pad: int, width: int, height: int
) -> str:
    """Axis frame plus min/mid/max tick labels on both axes."""
    left, right, top, bottom = pad, width - pad, pad, height - pad
    parts = [
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#888" stroke-width="1"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#888" stroke-width="1"/>',
    ]
    for frac in (0.0, 0.5, 1.0):
        xv = xmin + (xmax - xmin) * frac
        xp = left + (right - left) * frac
        parts.append(
            f'<text class="tick" x="{xp:.2f}" y="{bottom + 14}" font-size="10" '
            f'text-anchor="middle">{_fmt(xv)}</text>'
        )
        yv = ymin + (ymax - ymin) * frac
        yp = bottom - (bottom - top) * frac
        parts.append(
            f'<text class="tick" x="{left - 4}" y="{yp + 3:.2f}" font-size="10" '
            f'text-anchor="end">{_fmt(yv)}</text>'
        )
        if 0.0 < frac < 1.0:
            parts.append(
                f'<line x1="{left}" y1="{yp:.2f}" x2="{right}" y2="{yp:.2f}" '
                f'stroke="#e2e2e2" stroke-width="1"/>'
            )
    return "\n".join(parts)


def render_svg_polyline(
    curve: dict[str, Any],
    *,
    width: int = 640,
    height: int = 360,
    title: str = "S-parameter",
    threshold_y: float | None = None,
) -> str:
    if not curve.get("ok") or not curve.get("x"):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<text x="20" y="40">no curve data</text></svg>'
        )
    xs = curve["x"]
    ys = curve["y"]
    pad = 50
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if threshold_y is not None and math.isfinite(float(threshold_y)):
        ymin, ymax = min(ymin, float(threshold_y)), max(ymax, float(threshold_y))
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def px(x: float) -> float:
        return pad + (x - xmin) / (xmax - xmin) * (width - 2 * pad)

    def py(y: float) -> float:
        return height - pad - (y - ymin) / (ymax - ymin) * (height - 2 * pad)

    pts = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xs, ys))
    syn = _synthetic_banner(curve.get("source_mode"), bool(curve.get("synthetic")), pad)
    guide = ""
    if threshold_y is not None and math.isfinite(float(threshold_y)):
        ty = py(float(threshold_y))
        guide = (
            f'<line class="threshold" x1="{pad}" y1="{ty:.2f}" x2="{width - pad}" y2="{ty:.2f}" '
            f'stroke="#c0392b" stroke-width="1" stroke-dasharray="6,4"/>'
            f'<text x="{width - pad}" y="{ty - 4:.2f}" font-size="10" fill="#c0392b" '
            f'text-anchor="end">{_fmt(float(threshold_y))} {html.escape(str(curve.get("unit")))}</text>'
        )
    axes = _axes_svg(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, pad=pad, width=width, height=height)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}">
<title>{html.escape(title)}</title>
<rect width="100%" height="100%" fill="#fafafa"/>
{syn}
{axes}
{guide}
<text x="{pad}" y="{height - 16}" font-size="12">f ({html.escape(str(curve.get("frequency_unit")))})</text>
<text x="12" y="{pad - 8}" font-size="12">{curve.get("unit")}</text>
<polyline fill="none" stroke="#1a5f7a" stroke-width="2" points="{pts}"/>
<text x="{pad + 120}" y="{height - 16}" font-size="11" fill="#555">
n={curve.get("n_samples")}; {curve.get("boundary")}</text>
</svg>
"""


def render_multi_curve_svg(
    curves: list[dict[str, Any]],
    *,
    x_label: str,
    y_label: str,
    title: str,
    source_mode: str | None = None,
    synthetic: bool = False,
    threshold_y: float | None = None,
    mark_peak: bool = True,
    width: int = 640,
    height: int = 360,
) -> str:
    """Overlay several curves (e.g. E/H-plane cuts) with legend and optional peak marker."""
    usable = [c for c in curves if c.get("x") and len(c["x"]) == len(c.get("y") or [])]
    if not usable:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<text x="20" y="40">no curve data</text></svg>'
        )
    pad = 50
    all_x = [float(x) for c in usable for x in c["x"]]
    all_y = [float(y) for c in usable for y in c["y"]]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if threshold_y is not None and math.isfinite(float(threshold_y)):
        ymin, ymax = min(ymin, float(threshold_y)), max(ymax, float(threshold_y))
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def px(x: float) -> float:
        return pad + (x - xmin) / (xmax - xmin) * (width - 2 * pad)

    def py(y: float) -> float:
        return height - pad - (y - ymin) / (ymax - ymin) * (height - 2 * pad)

    lines: list[str] = []
    legend: list[str] = []
    for n, curve in enumerate(usable):
        color = _PALETTE[n % len(_PALETTE)]
        pts = " ".join(f"{px(float(x)):.2f},{py(float(y)):.2f}" for x, y in zip(curve["x"], curve["y"]))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        ly = pad + 4 + 14 * n
        legend.append(
            f'<line x1="{width - pad - 110}" y1="{ly}" x2="{width - pad - 90}" y2="{ly}" '
            f'stroke="{color}" stroke-width="2"/>'
            f'<text class="legend" x="{width - pad - 86}" y="{ly + 4}" font-size="11">'
            f"{html.escape(str(curve.get('label') or f'curve {n + 1}'))}</text>"
        )
    peak_svg = ""
    if mark_peak:
        best = max(
            ((float(x), float(y)) for c in usable for x, y in zip(c["x"], c["y"])),
            key=lambda p: p[1],
        )
        peak_svg = (
            f'<circle class="peak" cx="{px(best[0]):.2f}" cy="{py(best[1]):.2f}" r="4" fill="#c0392b"/>'
            f'<text x="{px(best[0]) + 6:.2f}" y="{py(best[1]) - 6:.2f}" font-size="11" fill="#c0392b">'
            f"peak {_fmt(best[1])} @ {_fmt(best[0])}</text>"
        )
    guide = ""
    if threshold_y is not None and math.isfinite(float(threshold_y)):
        ty = py(float(threshold_y))
        guide = (
            f'<line class="threshold" x1="{pad}" y1="{ty:.2f}" x2="{width - pad}" y2="{ty:.2f}" '
            f'stroke="#c0392b" stroke-width="1" stroke-dasharray="6,4"/>'
        )
    axes = _axes_svg(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, pad=pad, width=width, height=height)
    syn = _synthetic_banner(source_mode, synthetic, pad)
    body = "\n".join(lines + legend)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}">
<title>{html.escape(title)}</title>
<rect width="100%" height="100%" fill="#fafafa"/>
{syn}
{axes}
{guide}
<text x="{pad}" y="{height - 16}" font-size="12">{html.escape(x_label)}</text>
<text x="12" y="{pad - 8}" font-size="12">{html.escape(y_label)}</text>
{body}
{peak_svg}
</svg>
"""


def _write_chart_files(
    workspace: Path, *, rel: str, svg: str, data: dict[str, Any]
) -> tuple[str, str]:
    path = resolve_under_workspace(workspace, rel)
    data_rel = rel.rsplit(".", 1)[0] + "_data.json"
    data_path = resolve_under_workspace(workspace, data_rel)
    if path == data_path:
        raise PathSafetyError(f"chart and data paths must be distinct: {rel}")
    outputs = [(path, svg), (data_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")]
    for target, content in outputs:
        if target.exists() and target.read_text(encoding="utf-8") != content:
            raise PathSafetyError(f"chart path occupied: {target.relative_to(workspace)}")
    for target, content in outputs:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
    return rel.replace("\\", "/"), data_rel.replace("\\", "/")


def write_reflection_chart(
    workspace: Path,
    data: dict[str, Any],
    *,
    port: str,
    rel: str,
    threshold_db: float | None = -10.0,
) -> dict[str, Any]:
    curve = reflection_curve_points(data, port=port)
    if not curve.get("ok"):
        return {"ok": False, "errors": curve.get("errors")}
    svg = render_svg_polyline(curve, title=f"|S({port},{port})| dB", threshold_y=threshold_db)
    svg_rel, data_rel = _write_chart_files(workspace, rel=rel, svg=svg, data=curve)
    return {
        "ok": True,
        "chart_kind": "reflection",
        "svg": svg_rel,
        "data": data_rel,
        "svg_rel": svg_rel,
        "data_rel": data_rel,
        "source_mode": curve.get("source_mode"),
        "curve": curve,
    }


def write_coupling_chart(
    workspace: Path,
    data: dict[str, Any],
    *,
    port_i: str,
    port_j: str,
    rel: str,
    threshold_db: float | None = -10.0,
) -> dict[str, Any]:
    curve = coupling_curve_points(data, port_i=port_i, port_j=port_j)
    if not curve.get("ok"):
        return {"ok": False, "errors": curve.get("errors")}
    svg = render_svg_polyline(curve, title=f"|S({port_i},{port_j})| dB", threshold_y=threshold_db)
    svg_rel, data_rel = _write_chart_files(workspace, rel=rel, svg=svg, data=curve)
    return {
        "ok": True,
        "chart_kind": "coupling",
        "svg": svg_rel,
        "data": data_rel,
        "svg_rel": svg_rel,
        "data_rel": data_rel,
        "source_mode": curve.get("source_mode"),
        "curve": curve,
    }


def write_farfield_chart(workspace: Path, farfield: dict[str, Any], *, rel: str) -> dict[str, Any]:
    curves = farfield_cut_curves(farfield)
    if not curves.get("ok"):
        return {"ok": False, "errors": curves.get("errors")}
    freq = curves.get("frequency_ghz")
    title = "Realized gain principal cuts" + (f" @ {freq:g} GHz" if freq else "")
    svg = render_multi_curve_svg(
        curves["curves"],
        x_label="theta (deg)",
        y_label="dBi",
        title=title,
        source_mode=curves.get("source_mode"),
        synthetic=bool(curves.get("synthetic")),
    )
    svg_rel, data_rel = _write_chart_files(workspace, rel=rel, svg=svg, data=curves)
    return {
        "ok": True,
        "chart_kind": "farfield_pattern",
        "svg": svg_rel,
        "data": data_rel,
        "svg_rel": svg_rel,
        "data_rel": data_rel,
        "source_mode": curves.get("source_mode"),
        "synthetic": curves.get("synthetic"),
        "curve": curves,
    }
