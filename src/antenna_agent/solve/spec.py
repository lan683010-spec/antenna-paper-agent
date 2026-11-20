"""SolveSpec: frozen identity for a controlled solve attempt."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from antenna_agent.modeling.identity import canonical_json, sha256_text


@dataclass(frozen=True)
class SolveSpec:
    """Program-authored solve identity. Model text never authorizes budgets."""

    case_id: str
    run_id: str
    plan_hash: str | None = None
    dependency_hash: str | None = None
    work_copy_rel: str | None = None
    work_copy_sha256: str | None = None
    design_name: str | None = None
    setup_name: str | None = None
    sweep_name: str | None = None
    variation: str | None = None
    port_order: tuple[str, ...] = ()
    reference_impedance_ohm: float | None = 50.0
    frequency_unit: str = "GHz"
    frequencies_ghz: tuple[float, ...] = ()
    band_ghz: tuple[float, float] | None = None
    output_rel: str | None = None
    mode: str = "scripted"  # scripted | replay | live
    aedt_version: str | None = None
    pyaedt_version: str | None = None
    max_solve_seconds: int | None = None
    max_solve_attempts: int = 1
    solve_authorized: bool = False
    notes: tuple[str, ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["port_order"] = list(self.port_order)
        data["frequencies_ghz"] = list(self.frequencies_ghz)
        data["band_ghz"] = list(self.band_ghz) if self.band_ghz else None
        data["notes"] = list(self.notes)
        return data


def solve_spec_digest(spec: SolveSpec | dict[str, Any]) -> str:
    body = spec.to_dict() if isinstance(spec, SolveSpec) else dict(spec)
    # Digest excludes envelope / mutable bookkeeping if present on dict payloads.
    for key in ("spec_hash", "owner", "schema_version"):
        body.pop(key, None)
    return sha256_text(canonical_json(body))


def build_solve_spec(
    *,
    case_id: str,
    run_id: str,
    plan_hash: str | None = None,
    dependency_hash: str | None = None,
    work_copy_rel: str | None = None,
    work_copy_sha256: str | None = None,
    design_name: str | None = None,
    setup_name: str | None = None,
    sweep_name: str | None = None,
    variation: str | None = None,
    port_order: list[str] | tuple[str, ...] | None = None,
    reference_impedance_ohm: float | None = 50.0,
    frequency_unit: str = "GHz",
    frequencies_ghz: list[float] | tuple[float, ...] | None = None,
    band_ghz: tuple[float, float] | list[float] | None = None,
    output_rel: str | None = None,
    mode: str = "scripted",
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    max_solve_seconds: int | None = None,
    max_solve_attempts: int = 1,
    solve_authorized: bool = False,
    notes: list[str] | tuple[str, ...] | None = None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a SolveSpec dict with frozen digest. Defaults never invent designs."""
    if mode not in {"scripted", "replay", "live"}:
        raise ValueError(f"unsupported solve mode: {mode!r}")
    if mode == "live" and not solve_authorized:
        raise ValueError("live mode requires explicit program solve_authorized=True")
    band: tuple[float, float] | None = None
    if band_ghz is not None:
        if len(band_ghz) != 2:
            raise ValueError("band_ghz must be (f_low, f_high)")
        band = (float(band_ghz[0]), float(band_ghz[1]))
        if band[0] > band[1]:
            raise ValueError("band_ghz low > high")
    spec = SolveSpec(
        case_id=case_id,
        run_id=run_id,
        plan_hash=plan_hash,
        dependency_hash=dependency_hash,
        work_copy_rel=work_copy_rel,
        work_copy_sha256=work_copy_sha256,
        design_name=design_name,
        setup_name=setup_name,
        sweep_name=sweep_name,
        variation=variation,
        port_order=tuple(port_order or ()),
        reference_impedance_ohm=reference_impedance_ohm,
        frequency_unit=frequency_unit,
        frequencies_ghz=tuple(float(x) for x in (frequencies_ghz or ())),
        band_ghz=band,
        output_rel=output_rel,
        mode=mode,
        aedt_version=aedt_version,
        pyaedt_version=pyaedt_version,
        max_solve_seconds=max_solve_seconds,
        max_solve_attempts=int(max_solve_attempts),
        solve_authorized=bool(solve_authorized),
        notes=tuple(notes or ()),
        extras=dict(extras or {}),
    )
    payload = spec.to_dict()
    # Digest covers SolveSpec body only; owner/schema_version are envelope fields.
    digest = solve_spec_digest(spec)
    payload["spec_hash"] = digest
    payload["schema_version"] = 1
    payload["owner"] = "antenna_agent.solve_spec"
    return payload
