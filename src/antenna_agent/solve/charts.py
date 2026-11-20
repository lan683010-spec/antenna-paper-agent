"""Deterministic SVG charts from verified S-param data (no new plotting framework required)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace


def _mag_db(re: float, im: float) -> float:
    mag = math.hypot(float(re), float(im))
    if mag <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(mag)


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


def render_svg_polyline(
    curve: dict[str, Any],
    *,
    width: int = 640,
    height: int = 360,
    title: str = "S-parameter",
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
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def px(x: float) -> float:
        return pad + (x - xmin) / (xmax - xmin) * (width - 2 * pad)

    def py(y: float) -> float:
        return height - pad - (y - ymin) / (ymax - ymin) * (height - 2 * pad)

    pts = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xs, ys))
    syn = ""
    if curve.get("source_mode") in {"scripted", "mock", "touchstone"}:
        syn = (
            f'<text x="{pad}" y="24" fill="#8a5a00" font-size="14" font-weight="bold">'
            f"SYNTHETIC / {curve.get('source_mode')}</text>"
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}">
<title>{title}</title>
<rect width="100%" height="100%" fill="#fafafa"/>
{syn}
<text x="{pad}" y="{height - 16}" font-size="12">f ({curve.get("frequency_unit")})</text>
<text x="12" y="{pad}" font-size="12">{curve.get("unit")}</text>
<polyline fill="none" stroke="#1a5f7a" stroke-width="2" points="{pts}"/>
<text x="{pad}" y="{height - 32}" font-size="11" fill="#555">
n={curve.get("n_samples")}; {curve.get("boundary")}</text>
</svg>
"""


def write_reflection_chart(
    workspace: Path,
    data: dict[str, Any],
    *,
    port: str,
    rel: str,
) -> dict[str, Any]:
    curve = reflection_curve_points(data, port=port)
    if not curve.get("ok"):
        return {"ok": False, "errors": curve.get("errors")}
    svg = render_svg_polyline(
        curve, title=f"|S({port},{port})| dB"
    )
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    data_rel = rel.rsplit(".", 1)[0] + "_data.json"
    data_path = resolve_under_workspace(workspace, data_rel)
    if path.exists() and path.read_text(encoding="utf-8") != svg:
        raise PathSafetyError(f"chart path occupied: {rel}")
    path.write_text(svg, encoding="utf-8")
    import json

    if not data_path.exists():
        data_path.write_text(
            json.dumps(curve, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return {
        "ok": True,
        "svg_rel": rel.replace("\\", "/"),
        "data_rel": data_rel.replace("\\", "/"),
        "curve": curve,
    }
