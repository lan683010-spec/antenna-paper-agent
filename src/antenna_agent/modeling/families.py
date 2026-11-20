"""Declared structure families and builder-supported operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FAMILY_CENTER_FED_DIPOLE = "center_fed_straight_dipole"
FAMILY_MICROSTRIP_PROBE_PATCH = "microstrip_probe_fed_patch"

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
