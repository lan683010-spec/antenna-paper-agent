"""Unit-approx solid boxes must not share 3D volume (face contact only)."""

from __future__ import annotations

from typing import Any

from antenna_agent.modeling.unit_approx import (
    build_me_dipole_unit_approx_plan,
    build_open_waveguide_unit_approx_plan,
    build_stacked_patch_unit_approx_plan,
)


def _box_extents(ent: dict[str, Any]) -> dict[str, tuple[float, float]]:
    origin = ent["origin"]
    size = ent["size"]
    out: dict[str, tuple[float, float]] = {}
    for axis in ("x", "y", "z"):
        lo = float(origin[axis])
        hi = lo + float(size[axis])
        out[axis] = (lo, hi)
    return out


def _volume_overlap(a: dict[str, Any], b: dict[str, Any], *, eps: float = 1e-9) -> bool:
    """True iff AABBs share positive volume on all three axes (face touch is OK)."""
    ea, eb = _box_extents(a), _box_extents(b)
    for axis in ("x", "y", "z"):
        lo = max(ea[axis][0], eb[axis][0])
        hi = min(ea[axis][1], eb[axis][1])
        if hi - lo <= eps:
            return False
    return True


def _assert_no_solid_volume_overlap(plan: dict[str, Any]) -> None:
    boxes = [
        e
        for e in plan["entities"]
        if e.get("type") == "box" and e.get("id") != "air_box"
    ]
    assert boxes, "expected solid boxes"
    overlaps: list[str] = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            if _volume_overlap(a, b):
                overlaps.append(f"{a['id']}∩{b['id']}")
    assert not overlaps, f"volume overlaps: {overlaps}"


def _assert_port_not_inside_pec_box(plan: dict[str, Any]) -> None:
    port = next(e for e in plan["entities"] if e["id"] == "port_sheet")
    pec_boxes = [
        e
        for e in plan["entities"]
        if e.get("type") == "box"
        and e.get("id") != "air_box"
        and str(e.get("material") or "").lower() in {"pec", "copper", "perfect conductor"}
    ]
    # A zero-thickness axis must lie strictly inside the solid; the other
    # axes need positive overlap. Contact on the PEC face/edge is allowed.
    size = dict(port["size"])
    for axis in ("x", "y", "z"):
        size.setdefault(axis, 0.0)
    sheet = {"origin": port["origin"], "size": size}
    def intersects_interior(box):
        es, eb = _box_extents(sheet), _box_extents(box)
        return all(
            eb[a][0] + 1e-9 < es[a][0] < eb[a][1] - 1e-9
            if abs(es[a][1] - es[a][0]) < 1e-9 else
            min(es[a][1], eb[a][1]) - max(es[a][0], eb[a][0]) > 1e-9
            for a in ("x", "y", "z")
        )
    buried = [b["id"] for b in pec_boxes if intersects_interior(b)]
    assert not buried, f"port_sheet volume inside PEC boxes: {buried}"


def test_zero_thickness_sheet_buried_in_pec_is_rejected():
    import pytest
    plan = {"entities": [
        {"id": "port_sheet", "type": "rectangle", "origin": {"x": 0.2, "y": 0.2, "z": 0.5}, "size": {"x": 0.5, "y": 0.5}},
        {"id": "metal", "type": "box", "material": "pec", "origin": {"x": 0, "y": 0, "z": 0}, "size": {"x": 1, "y": 1, "z": 1}},
    ]}
    with pytest.raises(AssertionError, match="inside PEC"):
        _assert_port_not_inside_pec_box(plan)


def test_me_dipole_unit_approx_no_volume_overlap():
    plan = build_me_dipole_unit_approx_plan(
        {
            "case_id": "MEUnitOverlap",
            "geometry": {
                "arm_length_mm": 2.0,
                "arm_width_mm": 0.4,
                "arm_thickness_mm": 0.1,
                "wall_height_mm": 1.0,
                "wall_thickness_mm": 0.1,
                "feed_gap_mm": 0.2,
                "substrate_side_mm": 6.0,
                "substrate_height_mm": 0.3,
                "air_padding_mm": 2.0,
            },
            "acknowledge_partial_patch": True,
        }
    )
    assert "probe" not in {e["id"] for e in plan["entities"]}
    _assert_no_solid_volume_overlap(plan)
    _assert_port_not_inside_pec_box(plan)


def test_stacked_patch_unit_approx_no_volume_overlap():
    plan = build_stacked_patch_unit_approx_plan(
        {
            "case_id": "StackOverlap",
            "geometry": {
                "lower_patch_side_mm": 2.0,
                "upper_patch_side_mm": 1.8,
                "substrate_side_mm": 4.0,
                "substrate_height_mm": 0.4,
                "spacer_height_mm": 0.2,
                "probe_size_mm": 0.15,
                "air_padding_mm": 1.5,
            },
            "acknowledge_partial_patch": True,
        }
    )
    ids = {e["id"] for e in plan["entities"]}
    assert "probe" not in ids
    assert "lower_patch" not in ids
    assert {"lower_patch_pos", "lower_patch_neg"} <= ids
    port = next(e for e in plan["entities"] if e["id"] == "port_sheet")
    assert set(port["size"]) == {"x", "y"}
    assert plan["ports"][0]["integration_line"] == "x"
    _assert_no_solid_volume_overlap(plan)
    _assert_port_not_inside_pec_box(plan)


def test_open_waveguide_unit_approx_no_volume_overlap():
    plan = build_open_waveguide_unit_approx_plan(
        {
            "case_id": "OEWGOverlap",
            "geometry": {
                "guide_a_mm": 4.0,
                "guide_b_mm": 2.0,
                "guide_length_mm": 5.0,
                "wall_thickness_mm": 0.3,
                "air_padding_mm": 2.0,
            },
            "acknowledge_partial_patch": True,
        }
    )
    ids = {e["id"] for e in plan["entities"]}
    assert "guide_body" not in ids
    assert {"back_short", "wall_left", "wall_right", "wall_bottom", "wall_top"} <= ids
    _assert_no_solid_volume_overlap(plan)
    _assert_port_not_inside_pec_box(plan)
