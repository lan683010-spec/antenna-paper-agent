"""Modeling families for declarative recipes and frozen synthetic baselines."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

FAMILY_CENTER_FED_DIPOLE = "center_fed_straight_dipole"
FAMILY_MICROSTRIP_PROBE_PATCH = "microstrip_probe_fed_patch"
FAMILY_ME_DIPOLE_UNIT = "me_dipole_unit_approx"
FAMILY_STACKED_PATCH_UNIT = "stacked_patch_unit_approx"
FAMILY_OPEN_WAVEGUIDE_UNIT = "open_waveguide_unit_approx"
FAMILY_UNIVERSAL_RECIPE = "universal_antenna_recipe"

# Keep retired IDs reserved so they cannot reintroduce per-paper builders.
_RETIRED_PAPER_FAMILY_IDS = frozenset({
    "dual_polarized_me_dipole_si",
    "vca_rl_time_domain",
    "u_slot_stacked_patch_array",
    "dual_pol_tgv_aip",
    "me_dipole_decoupled_linear_array",
    "me_dipole_stepped_ltcc",
    "me_dipole_hdi_sicl_aip",
    "coplanar_me_amc_hdi",
    "oewg_wband_active_array",
    "stacked_glass_eiml_aip",
})

# Operations the ModelingPlan schema may declare vs what builders actually run.
SCHEMA_OPERATIONS = frozenset(
    {
        "declare_entity",
        "declare_material",
        "declare_port",
        "declare_boundary",
        "declare_dependency",
        "create_box",
        "create_rectangle",
        "assign_material",
        "assign_lumped_port",
        "assign_radiation_boundary",
        "create_air_region",
    }
)

# Core 6 MVP operations (kept frozen for backward-compatible contract tests).
BUILDER_OPERATIONS = frozenset(
    {
        "create_box",
        "create_rectangle",
        "assign_material",
        "assign_lumped_port",
        "assign_radiation_boundary",
        "create_air_region",
    }
)

# Real-physics PCB/antenna CAD operations for multi-layer substrates, vias, cutouts, and probes.
ADVANCED_BUILDER_OPERATIONS = frozenset(
    {
        "define_material",
        "create_cylinder",
        "create_circle",
        "subtract",
        "unite",
        "assign_perfect_e",
        "assign_wave_port",
        "set_design_variable",
        "create_equationbased_curve",
        "create_polyline",
        "cover_lines",
        "thicken_sheet",
        "assign_lumped_rlc_to_sheet",
    }
)

UNIVERSAL_CAD_OPERATIONS = frozenset({
    "create_cone", "create_sphere", "create_torus", "create_helix", "create_spiral",
    "create_equationbased_surface", "connect", "sweep_around_axis", "sweep_along_path",
    "intersect", "move", "rotate", "mirror", "duplicate_along_line", "duplicate_around_axis",
    "assign_floquet_port", "assign_lattice_pair", "assign_finite_conductivity",
    "assign_pml_boundary",
})

ALL_BUILDER_OPERATIONS = BUILDER_OPERATIONS | ADVANCED_BUILDER_OPERATIONS | UNIVERSAL_CAD_OPERATIONS
ALL_SCHEMA_OPERATIONS = SCHEMA_OPERATIONS | ADVANCED_BUILDER_OPERATIONS | UNIVERSAL_CAD_OPERATIONS


@dataclass(frozen=True)
class AntennaFamilySpec:
    family_id: str
    title: str
    status: str
    note: str
    required_entities: tuple[str, ...]
    required_ports: int
    omitted: tuple[str, ...] = ()


_REGISTRY: dict[str, AntennaFamilySpec] = {}


def register_family(spec: AntennaFamilySpec) -> AntennaFamilySpec:
    if not isinstance(spec.family_id, str) or not spec.family_id or spec.family_id.strip() != spec.family_id:
        raise ValueError("family_id must be a non-empty string without surrounding whitespace")
    family_id = spec.family_id.lower()
    if re.match(r"p[0-9]|paper_", family_id) or family_id in _RETIRED_PAPER_FAMILY_IDS:
        raise ValueError("Per-paper modeling families are prohibited. Use antenna_recipe_v1 instead.")
    previous = _REGISTRY.get(spec.family_id)
    if previous is not None and previous != spec:
        raise ValueError(f"family already registered with a different definition: {spec.family_id}")
    _REGISTRY[spec.family_id] = spec
    return spec


def get_family(family_id: str) -> AntennaFamilySpec | None:
    return _REGISTRY.get(family_id)


def list_families() -> list[AntennaFamilySpec]:
    return [spec for _, spec in sorted(_REGISTRY.items())]


def _public_family(spec: AntennaFamilySpec) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": spec.family_id,
        "title": spec.title,
        "status": spec.status,
        "note": spec.note,
        "required_entities": list(spec.required_entities),
        "required_ports": spec.required_ports,
    }
    if spec.omitted:
        row["omitted"] = list(spec.omitted)
    return row


def describe_families() -> dict[str, Any]:
    return {
        "families": [_public_family(spec) for spec in list_families()],
        "schema_operations": sorted(SCHEMA_OPERATIONS),
        "builder_operations": sorted(BUILDER_OPERATIONS),
        "note": "schema declaration ≠ builder support ≠ geometry_created",
    }


def family_supported(family_id: str) -> bool:
    spec = get_family(family_id)
    return spec is not None and spec.status in {"supported_builder", "partial_builder"}


register_family(AntennaFamilySpec(
    family_id=FAMILY_UNIVERSAL_RECIPE,
    title="Universal declarative HFSS antenna recipe",
    status="supported_builder",
    note="Recipe-defined CAD, excitations and boundaries with offline preflight.",
    required_entities=(),
    required_ports=0,
))


register_family(
    AntennaFamilySpec(
        family_id=FAMILY_CENTER_FED_DIPOLE,
        title="Center-fed straight dipole",
        status="supported_builder",
        note=(
            "Synthetic EngineeringDemo validation family. "
            "Not a C01 ME-dipole array and not a C02 paper reproduction."
        ),
        required_entities=("arm_pos", "arm_neg", "feed_gap", "port_sheet", "air_box"),
        required_ports=1,
    )
)
register_family(
    AntennaFamilySpec(
        family_id=FAMILY_MICROSTRIP_PROBE_PATCH,
        title="Probe-fed microstrip patch (partial)",
        status="partial_builder",
        note=(
            "Box-approx patch+substrate+probe only. "
            "Does not model SRR rings or switches; never claims full C02 reproduction."
        ),
        required_entities=("ground", "substrate", "patch", "probe", "port_sheet", "air_box"),
        required_ports=1,
        omitted=("srr", "switches"),
    )
)
register_family(
    AntennaFamilySpec(
        family_id=FAMILY_ME_DIPOLE_UNIT,
        title="ME dipole unit box approximation (partial)",
        status="partial_builder",
        note=(
            "Single-unit E-arms + vertical walls + substrate + gap feed. "
            "Never a full phased array, dual-pol feed network, or blind-spot suppression network."
        ),
        required_entities=(
            "ground",
            "substrate",
            "arm_pos",
            "arm_neg",
            "wall_pos",
            "wall_neg",
            "port_sheet",
            "air_box",
        ),
        required_ports=1,
        omitted=("full_array", "blind_spot_network", "dual_pol_feed_network"),
    )
)
register_family(
    AntennaFamilySpec(
        family_id=FAMILY_STACKED_PATCH_UNIT,
        title="Stacked patch unit approximation (partial)",
        status="partial_builder",
        note=(
            "Two stacked patches + spacer + gap feed only. "
            "U-slot and multi-element arrays intentionally omitted."
        ),
        required_entities=(
            "ground",
            "substrate",
            "lower_patch_pos",
            "lower_patch_neg",
            "spacer",
            "upper_patch",
            "port_sheet",
            "air_box",
        ),
        required_ports=1,
        omitted=("u_slot", "full_2x8_array"),
    )
)
register_family(
    AntennaFamilySpec(
        family_id=FAMILY_OPEN_WAVEGUIDE_UNIT,
        title="Open waveguide unit approximation (partial)",
        status="partial_builder",
        note=(
            "Separate conducting walls + back short + aperture sheet. "
            "Not a full active-scanning OEWG array."
        ),
        required_entities=("back_short", "wall_left", "wall_right", "wall_bottom", "wall_top", "aperture", "port_sheet", "air_box"),
        required_ports=1,
        omitted=("hollow_cavity_boolean", "full_array", "active_scanning_network"),
    )
)
