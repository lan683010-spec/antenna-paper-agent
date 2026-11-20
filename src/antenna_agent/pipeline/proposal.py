"""Structured model/scripted proposals → validated experiment/modeling plans."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_json
import math
import re
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_json_file


PROPOSAL_OWNER = "antenna_agent.structured_proposal"
_DIM_KEY = re.compile(
    r"^(arm_length|length|length_mm|gap|radius|width|height|thickness|"
    r"freq(?:uency)?(?:_ghz)?|frequencies_ghz|design_name|setup_name|port_order)$",
    re.I,
)


def _parse_answer_proposal(answer: Any) -> dict[str, Any] | None:
    if isinstance(answer, dict):
        for key in ("structured_proposal", "proposal", "experiment_proposal"):
            if isinstance(answer.get(key), dict):
                return dict(answer[key])
        if "variants" in answer or "modeling_plan" in answer:
            return dict(answer)
        return None
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if not text:
        return None
    if "```" in text:
        for chunk in text.split("```"):
            chunk = chunk.strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                text = chunk
                break
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    for key in ("structured_proposal", "proposal", "experiment_proposal"):
        if isinstance(data.get(key), dict):
            return dict(data[key])
    if "variants" in data or "modeling_plan" in data:
        return dict(data)
    return None


def _validate_variant(variant: Any, *, index: int) -> list[str]:
    errors: list[str] = []
    if not isinstance(variant, dict):
        return [f"variants[{index}] must be an object"]
    vid = variant.get("id")
    if vid is None or (isinstance(vid, str) and not vid.strip()):
        errors.append(f"variants[{index}].id required")
    params = variant.get("parameters")
    if params is not None:
        if not isinstance(params, dict):
            errors.append(f"variants[{index}].parameters must be an object")
        else:
            for key, val in params.items():
                if not isinstance(key, str) or not key.strip():
                    errors.append(f"variants[{index}] empty parameter key")
                    continue
                if isinstance(val, bool):
                    errors.append(f"variants[{index}].parameters[{key}] bool refused")
                elif isinstance(val, (int, float)):
                    if not math.isfinite(float(val)):
                        errors.append(
                            f"variants[{index}].parameters[{key}] non-finite"
                        )
                elif isinstance(val, str):
                    continue
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, (int, float)) and not math.isfinite(
                            float(item)
                        ):
                            errors.append(
                                f"variants[{index}].parameters[{key}] non-finite list item"
                            )
                elif isinstance(val, dict):
                    continue
                else:
                    errors.append(
                        f"variants[{index}].parameters[{key}] unsupported type "
                        f"{type(val).__name__}"
                    )
    return errors


def _validate_modeling_plan_shape(modeling: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if modeling.get("operations") is not None and not isinstance(
        modeling.get("operations"), list
    ):
        errors.append("modeling_plan.operations must be a list when present")
    if modeling.get("entities") is not None and not isinstance(
        modeling.get("entities"), list
    ):
        errors.append("modeling_plan.entities must be a list when present")
    # Refuse empty plan that claims to be complete.
    ops = modeling.get("operations") or []
    ents = modeling.get("entities") or []
    missing = modeling.get("missing")
    if not ops and not ents and not missing:
        errors.append(
            "modeling_plan needs entities, operations, or explicit missing[]"
        )
    return errors


def extract_structured_proposal(
    *,
    case_id: str,
    agent_report: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pull a typed proposal from agent report or explicit pipeline config.

    Model *name* alone is never treated as a decision. Missing/invalid proposals
    are returned with ok=False for the caller to refuse or skip.
    """
    cfg = dict(cfg or {})
    proposal = None
    source = None

    if isinstance(cfg.get("structured_proposal"), dict):
        proposal = dict(cfg["structured_proposal"])
        source = "pipeline_config"
    elif isinstance(agent_report, dict):
        for key in ("structured_proposal", "proposal", "experiment_proposal"):
            if isinstance(agent_report.get(key), dict):
                proposal = dict(agent_report[key])
                source = f"agent_report.{key}"
                break
        if proposal is None:
            # Tool action results may stash the last proposal.
            actions = agent_report.get("action_results") or {}
            if isinstance(actions, dict):
                for _aid, payload in actions.items():
                    if not isinstance(payload, dict):
                        continue
                    if isinstance(payload.get("structured_proposal"), dict):
                        proposal = dict(payload["structured_proposal"])
                        source = "agent_report.action_results.structured_proposal"
                        break
                    if payload.get("tool") == "submit_structured_proposal" and isinstance(
                        payload.get("proposal"), dict
                    ):
                        proposal = dict(payload["proposal"])
                        source = "agent_report.action_results.submit_structured_proposal"
                        break
        if proposal is None:
            final = agent_report.get("final_answer") or agent_report.get("answer")
            parsed = _parse_answer_proposal(final)
            if parsed is not None:
                proposal = parsed
                source = "agent_report.answer.proposal"

    if proposal is None:
        return {
            "ok": False,
            "skipped": True,
            "reason": "no structured proposal in agent report or config",
            "case_id": case_id,
        }

    errors: list[str] = []
    if proposal.get("case_id") and proposal.get("case_id") != case_id:
        errors.append(
            f"proposal case_id={proposal.get('case_id')!r} != pipeline {case_id!r}"
        )
    variants = proposal.get("variants")
    if variants is not None and not isinstance(variants, list):
        errors.append("proposal.variants must be a list when present")
    elif isinstance(variants, list):
        for i, variant in enumerate(variants):
            errors.extend(_validate_variant(variant, index=i))
    modeling = proposal.get("modeling_plan") or proposal.get("modeling")
    if modeling is not None and not isinstance(modeling, dict):
        errors.append("proposal.modeling_plan must be an object when present")
    elif isinstance(modeling, dict):
        errors.extend(_validate_modeling_plan_shape(modeling))
    # Require at least one actionable field when not skipped.
    if (
        not (isinstance(variants, list) and variants)
        and not isinstance(modeling, dict)
        and not proposal.get("notes")
        and not proposal.get("target_metric")
    ):
        errors.append(
            "proposal must include variants[], modeling_plan, notes, or target_metric"
        )
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "error": errors[0],
            "case_id": case_id,
            "source": source,
        }

    body = {
        "owner": PROPOSAL_OWNER,
        "case_id": case_id,
        "source": source,
        "variants": list(variants or []),
        "modeling_plan": modeling,
        "notes": list(proposal.get("notes") or []),
        "target_metric": proposal.get("target_metric"),
        "selected_variant_id": proposal.get("selected_variant_id"),
        "refuse_authorize_solve": bool(proposal.get("refuse_authorize_solve", True)),
    }
    digest = sha256_json(body, compact=False)
    body["proposal_hash"] = digest
    body["ok"] = True
    return body


def write_proposal(workspace: Path, proposal: dict[str, Any], *, rel: str) -> dict[str, Any]:
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(path, proposal)
    return {"ok": True, "rel": rel.replace("\\", "/"), "proposal_hash": proposal.get("proposal_hash")}


def apply_proposal_to_experiment_plan(
    plan: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Merge validated proposal variants into an experiment plan (still proposed-only)."""
    out = dict(plan)
    if not proposal.get("ok"):
        out["proposal_applied"] = False
        out["proposal_errors"] = proposal.get("errors") or [proposal.get("reason")]
        return out
    variants = list(proposal.get("variants") or [])
    # Replace proposed variants with proposal content when provided.
    if variants:
        out["variants"] = variants
    notes = list(out.get("notes") or [])
    notes.append(f"structured_proposal_hash={proposal.get('proposal_hash')}")
    notes.extend(list(proposal.get("notes") or []))
    out["notes"] = notes
    out["proposal_hash"] = proposal.get("proposal_hash")
    out["proposal_source"] = proposal.get("source")
    out["proposal_applied"] = True
    if proposal.get("target_metric"):
        out["target_metric"] = proposal["target_metric"]
    # Proposal never silently authorizes solve.
    if proposal.get("refuse_authorize_solve", True):
        out["authorize_solve"] = False
    return out


def proposal_modeling_plan(proposal: dict[str, Any]) -> dict[str, Any] | None:
    if not proposal.get("ok"):
        return None
    mp = proposal.get("modeling_plan")
    return dict(mp) if isinstance(mp, dict) else None


def select_proposal_variant(proposal: dict[str, Any]) -> dict[str, Any] | None:
    """Pick selected_variant_id or the first variant with parameters."""
    if not proposal.get("ok"):
        return None
    variants = list(proposal.get("variants") or [])
    if not variants:
        return None
    sid = proposal.get("selected_variant_id")
    if sid is not None:
        for v in variants:
            if isinstance(v, dict) and v.get("id") == sid:
                return dict(v)
        return None
    for v in variants:
        if isinstance(v, dict) and isinstance(v.get("parameters"), dict) and v["parameters"]:
            return dict(v)
    return dict(variants[0]) if isinstance(variants[0], dict) else None


def apply_variant_parameters_to_run_inputs(
    *,
    design_name: str | None,
    setup_name: str | None,
    port_order: list[str] | None,
    frequencies_ghz: list[float] | None,
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Overlay selected variant parameters onto concrete run inputs.

    Returns changed fields plus a stable parameters fingerprint. Unknown keys
    stay in run_parameters for audit; known keys mutate the returned inputs.
    """
    variant = select_proposal_variant(proposal)
    out: dict[str, Any] = {
        "design_name": design_name,
        "setup_name": setup_name,
        "port_order": list(port_order) if port_order else None,
        "frequencies_ghz": list(frequencies_ghz) if frequencies_ghz else None,
        "run_parameters": {},
        "variant_id": None,
        "applied": False,
        "changed_fields": [],
    }
    if variant is None:
        return out
    params = dict(variant.get("parameters") or {})
    out["variant_id"] = variant.get("id")
    out["run_parameters"] = dict(params)
    changed: list[str] = []

    if "design_name" in params and params["design_name"]:
        out["design_name"] = str(params["design_name"])
        changed.append("design_name")
    if "setup_name" in params and params["setup_name"]:
        out["setup_name"] = str(params["setup_name"])
        changed.append("setup_name")
    if "port_order" in params and isinstance(params["port_order"], list) and params["port_order"]:
        out["port_order"] = [str(p) for p in params["port_order"]]
        changed.append("port_order")

    freqs = params.get("frequencies_ghz")
    if freqs is None and params.get("frequency_ghz") is not None:
        freqs = [params["frequency_ghz"]]
    if freqs is None and params.get("freq_ghz") is not None:
        freqs = [params["freq_ghz"]]
    if freqs is not None:
        if isinstance(freqs, (int, float)) and not isinstance(freqs, bool):
            freqs = [float(freqs)]
        if isinstance(freqs, list) and freqs:
            out["frequencies_ghz"] = [float(f) for f in freqs]
            changed.append("frequencies_ghz")

    # Dimension-like keys are recorded so modeling/build sees them.
    dim_keys = [k for k in params if _DIM_KEY.match(k) and k not in {
        "design_name", "setup_name", "port_order", "frequencies_ghz",
        "frequency_ghz", "freq_ghz",
    }]
    if dim_keys:
        changed.append("dimensions")
        out["dimension_parameters"] = {k: params[k] for k in dim_keys}

    out["changed_fields"] = changed
    out["applied"] = bool(changed or params)
    out["parameters_hash"] = sha256_json(params, compact=False)
    return out


# Explicit bindings for center-fed dipole factory (never guess by entity name alone).
_DIPOLE_DIM_BINDINGS = {
    "arm_length": "arm_length",
    "length_mm": "arm_length",
    "length": "arm_length",
    "gap": "feed_gap",
    "feed_gap": "feed_gap",
    "arm_width": "arm_width",
    "width": "arm_width",
    "arm_thickness": "arm_thickness",
    "thickness": "arm_thickness",
    "port_width": "port_width",
    "air_padding": "air_padding",
}


def _parse_positive_dim(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) and v > 0 else None
    if isinstance(value, str):
        text = value.strip().lower()
        if text.endswith("mm"):
            text = text[:-2].strip()
        try:
            v = float(text)
        except ValueError:
            return None
        return v if math.isfinite(v) and v > 0 else None
    return None


def _mm_to_plan_units(value_mm: float, length_unit: str) -> float | None:
    """Convert a millimeter-labeled proposal value into the plan's length_unit."""
    u = str(length_unit or "").strip().lower()
    if u == "mm":
        return value_mm
    if u == "m":
        return value_mm / 1000.0
    if u == "cm":
        return value_mm / 10.0
    if u in {"um", "µm", "μm"}:
        return value_mm * 1000.0
    if u == "mil":
        return value_mm / 0.0254
    if u == "in":
        return value_mm / 25.4
    return None


def _dipole_geometry_from_plan(plan: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Recover factory geometry from a dipole plan's entities (no Demo fill)."""
    ents = {
        str(e.get("id")): e
        for e in (plan.get("entities") or [])
        if isinstance(e, dict) and e.get("id")
    }
    missing: list[str] = []
    for eid in ("arm_pos", "arm_neg", "feed_gap", "port_sheet", "air_box"):
        if eid not in ents:
            missing.append(f"missing_entity:{eid}")
    if missing:
        return {}, missing
    arm = ents["arm_pos"]
    gap = ents["feed_gap"]
    port = ents["port_sheet"]
    air = ents["air_box"]
    arm_size = dict(arm.get("size") or {})
    gap_size = dict(gap.get("size") or {})
    port_size = dict(port.get("size") or {})
    air_size = dict(air.get("size") or {})
    try:
        arm_l = float(arm_size["x"])
        gap_x = float(gap_size["x"])
        arm_w = float(arm_size.get("y") if arm_size.get("y") is not None else gap_size["y"])
        arm_t = float(arm_size.get("z") if arm_size.get("z") is not None else gap_size["z"])
        port_w = float(port_size["y"]) if port_size.get("y") is not None else arm_w
        air_x = float(air_size["x"])
    except (KeyError, TypeError, ValueError) as exc:
        return {}, [f"geometry_field_unreadable:{exc}"]
    if min(arm_l, gap_x, arm_w, arm_t, port_w, air_x) <= 0:
        return {}, ["geometry_non_positive"]
    pad = (air_x - (2 * arm_l + gap_x)) / 2
    if pad < 0:
        return {}, ["air_padding_negative"]
    # Prefer explicit geometry block when present and complete.
    explicit = plan.get("geometry") if isinstance(plan.get("geometry"), dict) else {}
    if explicit.get("air_padding") is not None:
        try:
            pad = float(explicit["air_padding"])
        except (TypeError, ValueError):
            return {}, ["air_padding_unreadable"]
        if pad <= 0:
            return {}, ["air_padding_non_positive"]
    return {
        "arm_length": arm_l,
        "arm_width": arm_w,
        "arm_thickness": arm_t,
        "feed_gap": gap_x,
        "port_width": port_w,
        "air_padding": pad,
    }, []


def _dipole_materials_from_plan(plan: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    ents = {
        str(e.get("id")): e
        for e in (plan.get("entities") or [])
        if isinstance(e, dict) and e.get("id")
    }
    errors: list[str] = []
    conductor = (ents.get("arm_pos") or {}).get("material")
    air = (ents.get("air_box") or {}).get("material") or (ents.get("feed_gap") or {}).get(
        "material"
    )
    if not conductor:
        errors.append("missing_conductor_material")
    if not air:
        errors.append("missing_air_material")
    if errors:
        return {}, errors
    return {"conductor": str(conductor), "air": str(air)}, []


def _dipole_port_from_plan(plan: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    ports = [p for p in (plan.get("ports") or []) if isinstance(p, dict)]
    if not ports:
        return {}, ["missing_port"]
    p0 = ports[0]
    name = p0.get("name")
    z0 = p0.get("impedance_ohm")
    line = p0.get("integration_line")
    if not name:
        return {}, ["missing_port_name"]
    try:
        z0_f = float(z0)
    except (TypeError, ValueError):
        return {}, ["missing_or_invalid_port_impedance"]
    if not math.isfinite(z0_f) or z0_f <= 0:
        return {}, ["invalid_port_impedance"]
    if not line:
        return {}, ["missing_port_integration_line"]
    return {
        "name": str(name),
        "impedance_ohm": z0_f,
        "integration_line": str(line),
    }, []


def _verify_dipole_contacts(plan: dict[str, Any]) -> list[str]:
    ents = {
        str(e.get("id")): e
        for e in (plan.get("entities") or [])
        if isinstance(e, dict) and e.get("id")
    }
    errors: list[str] = []
    arm_neg = ents.get("arm_neg")
    arm_pos = ents.get("arm_pos")
    feed = ents.get("feed_gap")
    if not (arm_neg and arm_pos and feed):
        return ["dipole contact check missing arm/feed entities"]
    gap = float((feed.get("size") or {}).get("x") or 0)
    neg_right = float((arm_neg.get("origin") or {}).get("x") or 0) + float(
        (arm_neg.get("size") or {}).get("x") or 0
    )
    pos_left = float((arm_pos.get("origin") or {}).get("x") or 0)
    feed_left = float((feed.get("origin") or {}).get("x") or 0)
    feed_right = feed_left + gap
    if abs(neg_right - (-gap / 2)) > 1e-9:
        errors.append(f"arm_neg right edge {neg_right} != -gap/2 {-gap/2}")
    if abs(pos_left - (gap / 2)) > 1e-9:
        errors.append(f"arm_pos left edge {pos_left} != gap/2 {gap/2}")
    if abs(feed_left - (-gap / 2)) > 1e-9 or abs(feed_right - (gap / 2)) > 1e-9:
        errors.append("feed_gap does not span [-gap/2, gap/2]")
    if abs(float((feed.get("size") or {}).get("x") or 0) - gap) > 1e-9:
        errors.append("feed_gap size.x mismatch")
    return errors


def apply_dimension_parameters_to_modeling_plan(
    plan: dict[str, Any],
    dimension_parameters: dict[str, Any],
) -> dict[str, Any]:
    """Apply proposal dimensions via supported family factories — never guess axes by name.

    Each input key is recorded as applied / rejected / unsupported. Geometry
    dependencies (origins, feed, port, air box) are recomputed by the factory.
    """
    from antenna_agent.modeling.families import FAMILY_CENTER_FED_DIPOLE
    from antenna_agent.modeling.identity import attach_plan_digest

    dims = dict(dimension_parameters or {})
    out = dict(plan)
    if not dims:
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = {}
        return out

    family = str(plan.get("family_id") or "")
    status: dict[str, str] = {}
    if family != FAMILY_CENTER_FED_DIPOLE:
        for key in dims:
            status[key] = "unsupported_family"
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = status
        out["proposal_dimension_errors"] = [
            f"dimension overlay unsupported for family_id={family!r}"
        ]
        return out

    from antenna_agent.modeling.dipole import build_center_fed_dipole_plan

    length_unit = plan.get("length_unit")
    if not length_unit:
        for key in dims:
            status[key] = "rejected"
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = status
        out["proposal_dimension_errors"] = ["missing_length_unit; refuse Demo fill"]
        return out

    geo, geo_errs = _dipole_geometry_from_plan(plan)
    mats, mat_errs = _dipole_materials_from_plan(plan)
    port, port_errs = _dipole_port_from_plan(plan)
    recover_errs = geo_errs + mat_errs + port_errs
    if recover_errs:
        for key in dims:
            status.setdefault(key, "rejected")
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = status
        out["proposal_dimension_errors"] = recover_errs
        return out

    if not plan.get("case_id") or not plan.get("design_name"):
        for key in dims:
            status[key] = "rejected"
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = status
        out["proposal_dimension_errors"] = [
            "missing_case_id_or_design_name; refuse Demo fill"
        ]
        return out

    applied: list[str] = []
    for key, value in dims.items():
        target = _DIPOLE_DIM_BINDINGS.get(key)
        if target is None:
            status[key] = "unsupported"
            continue
        parsed = _parse_positive_dim(value)
        if parsed is None:
            status[key] = "rejected"
            continue
        # Keys ending with _mm are millimeter values; convert into plan units.
        if str(key).endswith("_mm"):
            converted = _mm_to_plan_units(parsed, str(length_unit))
            if converted is None:
                status[key] = "rejected"
                continue
            parsed = converted
        geo[target] = parsed
        status[key] = "applied"
        applied.append(key)

    if not applied:
        out["proposal_dimensions_applied"] = False
        out["proposal_parameter_status"] = status
        out["proposal_dimension_errors"] = [
            "no supported dimension parameters applied"
        ]
        return out

    cfg = {
        "case_id": plan.get("case_id"),
        "family_id": FAMILY_CENTER_FED_DIPOLE,
        "design_name": plan.get("design_name"),
        "project_name": plan.get("project_name") or plan.get("design_name"),
        "length_unit": str(length_unit),
        "assumptions": list(plan.get("assumptions") or []),
        "geometry": geo,
        "materials": mats,
        "port": port,
    }
    rebuilt = build_center_fed_dipole_plan(cfg)
    # Preserve non-geometry provenance from the source plan.
    for key in (
        "source_kind",
        "paper_explicit",
        "config_hash",
        "evidence_refs",
        "paper_dims",
    ):
        if key in plan:
            rebuilt[key] = plan[key]
    contact_errors = _verify_dipole_contacts(rebuilt)
    rebuilt["proposal_dimensions_applied"] = not contact_errors
    rebuilt["proposal_parameter_status"] = status
    rebuilt["proposal_dimension_keys"] = sorted(dims.keys())
    rebuilt["proposal_dimensions_applied_keys"] = applied
    rebuilt["proposal_unsupported_keys"] = [
        k for k, st in status.items() if st == "unsupported"
    ]
    rebuilt["proposal_rejected_keys"] = [
        k for k, st in status.items() if st == "rejected"
    ]
    rebuilt["proposal_contact_errors"] = contact_errors
    rebuilt["proposal_preserved"] = {
        "materials": mats,
        "port": port,
        "length_unit": str(length_unit),
        "source_kind": rebuilt.get("source_kind"),
    }
    rebuilt["arm_length"] = geo["arm_length"]
    rebuilt["feed_gap"] = geo["feed_gap"]
    notes = list(rebuilt.get("notes") or [])
    notes.append(
        "proposal_dimensions_via_factory="
        + json.dumps(
            {"geo": geo, "status": status, "preserved": rebuilt["proposal_preserved"]},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    rebuilt["notes"] = notes
    if contact_errors:
        rebuilt["proposal_dimension_errors"] = contact_errors
    return attach_plan_digest(rebuilt)
