"""Constrained ExperimentPlan / VariantSpec (proposed only; never mutates projects)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from antenna_agent.modeling.identity import canonical_json, sha256_text
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file

PLAN_OWNER = "antenna_agent.experiment_plan"


def _validate_candidate_entry(
    *,
    name: str,
    entry: dict[str, Any],
    allowed: list[str],
    require_mapping: bool,
) -> list[dict[str, str]]:
    """Shared gates for mapped_parameters and doubts (reference/mapping/unit/source)."""
    blocked: list[dict[str, str]] = []
    if require_mapping and not entry.get("mapping_confirmed"):
        blocked.append(
            {
                "item": name,
                "reason": "mapping not confirmed; refuse unmapped geometry edit",
            }
        )
    if entry.get("reference_point_unknown"):
        blocked.append(
            {
                "item": name,
                "reason": "reference point unknown; geometry op blocked",
            }
        )
    op = entry.get("operation")
    if op and op not in allowed:
        blocked.append(
            {
                "item": name,
                "reason": f"operation {op!r} not in allowed_ops",
            }
        )
    if entry.get("candidate_values") or entry.get("conflict_values"):
        if not entry.get("unit"):
            blocked.append({"item": name, "reason": "unit missing for numeric candidates"})
        if not entry.get("source"):
            blocked.append({"item": name, "reason": "source missing for candidates"})
    return blocked


def build_experiment_plan(
    *,
    case_id: str,
    baseline_bundle_hash: str | None,
    baseline_plan_hash: str | None = None,
    target_metric: str,
    target_frequency_ghz: float | None,
    doubts: list[dict[str, Any]] | None = None,
    allowed_ops: list[str] | None = None,
    mapped_parameters: list[dict[str, Any]] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Propose one-parameter-at-a-time variants. Status is always proposed (not executed).

    ``allowed_ops=None`` → default ``vary_mapped_scalar``.
    Explicit empty ``allowed_ops=[]`` means no ops authorized (no silent fallback).
    """
    if allowed_ops is None:
        allowed = ["vary_mapped_scalar"]
    else:
        allowed = list(allowed_ops)
    doubts = list(doubts or [])
    mapped = list(mapped_parameters or [])
    variants: list[dict[str, Any]] = []
    blocked: list[dict[str, str]] = []
    gaps: list[dict[str, str]] = []

    for param in mapped:
        name = str(param.get("name") or "")
        if not name:
            blocked.append({"item": "anonymous parameter", "reason": "name required"})
            continue
        blocked.extend(
            _validate_candidate_entry(
                name=name, entry=param, allowed=allowed, require_mapping=True
            )
        )
        if any(b["item"] == name for b in blocked):
            continue
        orig = param.get("original_value")
        candidates = list(param.get("candidate_values") or [])
        if not candidates:
            gaps.append(
                {
                    "item": name,
                    "next_check": "supply candidate_values with units from evidence",
                }
            )
            continue
        if not allowed:
            blocked.append(
                {
                    "item": name,
                    "reason": "allowed_ops empty; no variant execution authorized",
                }
            )
            continue
        for cand in candidates:
            variants.append(
                {
                    "variant_id": f"var_{name}_{cand}",
                    "status": "proposed",
                    "control_variable": name,
                    "original_value": orig,
                    "candidate_value": cand,
                    "unit": param.get("unit"),
                    "geometry_definition": param.get("geometry_definition"),
                    "source": param.get("source"),
                    "observables": [target_metric],
                    "comparable_conditions": {
                        "frequency_ghz": target_frequency_ghz,
                        "metric": target_metric,
                        "one_parameter_change": True,
                    },
                    "discrimination_clue": param.get("discrimination_clue"),
                    "executed": False,
                    "executable": False,
                    "note": "proposed only; does not modify project or authorize solve",
                }
            )

    for d in doubts:
        name = str(d.get("name") or "doubt")
        blocked.extend(
            _validate_candidate_entry(
                name=name, entry=d, allowed=allowed, require_mapping=False
            )
        )
        # Unknown / missing numeric evidence stays unknown — never invent defaults.
        if d.get("value_unknown") or (
            d.get("conflict_values") in (None, [])
            and d.get("candidate_values") in (None, [])
            and d.get("original_value") is None
        ):
            gaps.append(
                {
                    "item": name,
                    "next_check": (
                        "no registered numeric candidates; keep unknown "
                        "(do not invent defaults or swap symbols)"
                    ),
                }
            )
        if d.get("conflict_values"):
            gaps.append(
                {
                    "item": name,
                    "next_check": (
                        f"design discriminating experiment for conflict "
                        f"{d.get('conflict_values')}; do not auto-select"
                    ),
                }
            )
            if (
                d.get("mapping_confirmed")
                and d.get("name")
                and not d.get("reference_point_unknown")
                and allowed
            ):
                for cand in d.get("conflict_values") or []:
                    variants.append(
                        {
                            "variant_id": f"conflict_{d.get('name')}_{cand}",
                            "status": "proposed",
                            "control_variable": d.get("name"),
                            "original_value": d.get("original_value"),
                            "candidate_value": cand,
                            "unit": d.get("unit"),
                            "source": d.get("source"),
                            "observables": [target_metric],
                            "comparable_conditions": {
                                "frequency_ghz": target_frequency_ghz,
                                "metric": target_metric,
                                "one_parameter_change": True,
                            },
                            "discrimination_clue": (
                                "Compare variants under identical conditions; "
                                "performance gain ≠ proof of paper typo"
                            ),
                            "executed": False,
                            "executable": False,
                            "preserves_conflict": True,
                        }
                    )
            elif d.get("conflict_values") and not d.get("mapping_confirmed"):
                gaps.append(
                    {
                        "item": name,
                        "next_check": "conflict retained as evidence only until mapping confirmed",
                    }
                )

    body = {
        "owner": PLAN_OWNER,
        "schema_version": 1,
        "case_id": case_id,
        "created_at": time.time(),
        "baseline_bundle_hash": baseline_bundle_hash,
        "baseline_plan_hash": baseline_plan_hash,
        "target_metric": target_metric,
        "target_frequency_ghz": target_frequency_ghz,
        "allowed_ops": allowed,
        "variants": variants,
        "blocked": blocked,
        "gaps": gaps,
        "doubts": doubts,
        "authorize_build": False,
        "authorize_solve": False,
        "notes": notes
        or [
            "ExperimentPlan is proposed only",
            "Changing baseline/bundle/mapping invalidates this plan",
            "proposed ≠ executable",
        ],
    }
    body["plan_hash"] = sha256_text(
        canonical_json({k: v for k, v in body.items() if k not in {"plan_hash", "created_at"}})
    )
    return body


def _resolve_case_evidence_path(workspace: Path, rel: str) -> Path | None:
    try:
        path = resolve_under_workspace(workspace, rel)
    except PathSafetyError:
        path = None
    if path is not None and path.is_file():
        return path
    alt = Path(__file__).resolve().parents[3] / rel
    if alt.is_file():
        return alt
    return None


def _numeric_candidates_from_row(row: dict[str, Any]) -> list[Any]:
    """Extract conflicting numeric candidates from a parameter_evidence row."""
    out: list[Any] = []
    seen: set[str] = set()

    def _push(val: Any, unit: Any = None) -> None:
        if val in (None, ""):
            return
        try:
            num = float(val)
        except (TypeError, ValueError):
            return
        key = f"{num}:{unit or ''}"
        if key in seen:
            return
        seen.add(key)
        out.append(num)

    for cand in row.get("candidates") or []:
        if isinstance(cand, dict):
            bv = cand.get("bound_value") or cand
            _push(bv.get("value") if isinstance(bv, dict) else cand.get("value"), cand.get("unit"))
        else:
            _push(cand)
    for mention in row.get("all_mentions") or []:
        if not isinstance(mention, dict):
            continue
        bv = mention.get("bound_value")
        if isinstance(bv, dict):
            _push(bv.get("value"), bv.get("unit"))
    if row.get("conflict_values"):
        for v in row["conflict_values"]:
            _push(v.get("value") if isinstance(v, dict) else v)
    return out


def _doubts_from_issue_list(issues: list[Any], *, source_rel: str) -> list[dict[str, Any]]:
    doubts: list[dict[str, Any]] = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        symbols = list(issue.get("symbols") or [])
        values = issue.get("conflict_values") or issue.get("numeric_candidates")
        for sym in symbols:
            entry: dict[str, Any] = {
                "name": sym,
                "mapping_confirmed": bool(issue.get("geometry_equivalence_verified")),
                "source": issue.get("issue_id") or source_rel,
                "unit": issue.get("unit"),
                "reference_point_unknown": not bool(
                    issue.get("geometry_equivalence_verified")
                ),
                "original_value": None,
            }
            if values:
                entry["conflict_values"] = list(values)
                entry["unit"] = entry.get("unit") or "mm"
                entry["value_unknown"] = False
            else:
                entry["value_unknown"] = True
                entry["conflict_values"] = None
            doubts.append(entry)
    return doubts


def _doubts_from_evidence_rows(rows: list[Any], *, source_rel: str) -> list[dict[str, Any]]:
    doubts: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("symbol") or row.get("field_id") or row.get("name")
        if not name:
            continue
        nums = _numeric_candidates_from_row(row)
        entry: dict[str, Any] = {
            "name": str(name),
            "mapping_confirmed": bool(row.get("geometry_equivalence_verified")),
            "source": source_rel,
            "unit": row.get("unit"),
            "original_value": row.get("value"),
            "reference_point_unknown": not bool(row.get("geometry_equivalence_verified")),
        }
        if row.get("status") == "conflict" and nums:
            entry["conflict_values"] = nums
            entry["unit"] = entry.get("unit") or "mm"
            entry["value_unknown"] = False
        elif nums and row.get("value") is None:
            entry["conflict_values"] = nums
            entry["unit"] = entry.get("unit") or "mm"
            entry["value_unknown"] = False
        elif row.get("value") is None or row.get("status") in {"missing", "gap"}:
            entry["value_unknown"] = True
            entry["conflict_values"] = None
        else:
            entry["value_unknown"] = False
            entry["conflict_values"] = None
        doubts.append(entry)
    return doubts


def load_case_doubt_evidence(
    workspace: Path,
    *,
    case_id: str,
) -> list[dict[str, Any]]:
    """Load case-local registered doubts; never invent numeric defaults.

    Merges structural known_doubts with numeric rows from parameter_evidence when
    present. Missing numerics stay unknown (never filled with zeros or swapped).
    """
    by_name: dict[str, dict[str, Any]] = {}

    def _merge(entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            name = str(entry["name"])
            cur = by_name.get(name)
            if cur is None:
                by_name[name] = dict(entry)
                continue
            # Prefer concrete conflict values over unknown placeholders.
            if entry.get("conflict_values") and not cur.get("conflict_values"):
                cur.update(entry)
            elif cur.get("value_unknown") and not entry.get("value_unknown"):
                cur.update(entry)
            else:
                for k, v in entry.items():
                    if cur.get(k) in (None, "", True) and v not in (None, ""):
                        if k == "value_unknown" and cur.get("conflict_values"):
                            continue
                        cur[k] = v

    structural_rels = [
        f"config/examples/cases/{case_id}/known_doubts.json",
        f"cases/{case_id}/known_doubts.json",
        f"reports/development/cases/{case_id}/known_doubts.json",
    ]
    numeric_rels = [
        f"reports/development/cases/{case_id}/paper_evidence.json",
        f"reports/development/cases/{case_id}/parameter_evidence.json",
        f"cases/{case_id}/paper_evidence.json",
        f"cases/{case_id}/parameter_evidence.json",
    ]

    for rel in structural_rels:
        path = _resolve_case_evidence_path(workspace, rel)
        if path is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        issues = data.get("issues") or data.get("doubt_issues") or []
        if issues:
            _merge(_doubts_from_issue_list(list(issues), source_rel=rel))

    for rel in numeric_rels:
        path = _resolve_case_evidence_path(workspace, rel)
        if path is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        if data.get("rows"):
            _merge(_doubts_from_evidence_rows(list(data["rows"]), source_rel=rel))
        if data.get("fields"):
            _merge(_doubts_from_evidence_rows(list(data["fields"]), source_rel=rel))
        issues = data.get("issues") or data.get("doubt_issues") or []
        if issues:
            _merge(_doubts_from_issue_list(list(issues), source_rel=rel))

    return list(by_name.values())


def doubts_from_registered_evidence(
    workspace: Path,
    *,
    case_id: str,
    symbol_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Merge registered evidence with optional explicit overrides (no hardcoded swaps)."""
    base = load_case_doubt_evidence(workspace, case_id=case_id)
    overrides = symbol_overrides or {}
    by_name: dict[str, dict[str, Any]] = {str(d["name"]): dict(d) for d in base}
    for name, ov in overrides.items():
        cur = by_name.get(name, {"name": name, "value_unknown": True, "source": "override"})
        cur.update({k: v for k, v in ov.items() if v is not None})
        by_name[name] = cur
    return list(by_name.values())


def demo_experiment_plan(workspace: Path, *, bundle_hash: str | None = None) -> dict[str, Any]:
    """Synthetic EngineeringDemo one-parameter plan (offline drill)."""
    return build_experiment_plan(
        case_id="EngineeringDemo",
        baseline_bundle_hash=bundle_hash,
        target_metric="reflection_db",
        target_frequency_ghz=10.0,
        mapped_parameters=[
            {
                "name": "dipole_length",
                "mapping_confirmed": True,
                "original_value": 15.0,
                "candidate_values": [14.5, 15.5],
                "unit": "mm",
                "geometry_definition": "half-wave arm length along axis",
                "source": "synthetic_demo",
                "operation": "vary_mapped_scalar",
                "discrimination_clue": "S11 shift vs length at fixed 10 GHz",
            }
        ],
        notes=["Demo constrained variant for offline rehearsal"],
    )


def case_doubt_experiment_plan(
    workspace: Path,
    *,
    case_id: str,
    bundle_hash: str | None = None,
    symbol_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generic case doubt plan from registered evidence — no fixed symbol branch."""
    doubts = doubts_from_registered_evidence(
        workspace, case_id=case_id, symbol_overrides=symbol_overrides
    )
    return build_experiment_plan(
        case_id=case_id,
        baseline_bundle_hash=bundle_hash,
        target_metric="reflection_db",
        target_frequency_ghz=None,
        doubts=doubts,
        mapped_parameters=[],
        notes=[
            f"Doubts loaded for case_id={case_id} from registered evidence when present",
            "Missing numerics stay unknown; do not invent or swap symbols",
            "proposed ≠ executable; authorize_solve remains false",
        ],
    )


def c01_doubt_experiment_plan(
    workspace: Path,
    *,
    bundle_hash: str | None = None,
    d2_evidence: dict[str, Any] | None = None,
    xf_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """C01 instance: Xf keeps 0.7/1.55 from evidence; d2 only reports registered values.

    Defaults no longer put 0.7/1.55 on d2. Prefer registered evidence; explicit
    overrides allowed for tests. No fixed-symbol core branch — this is a thin
    case wrapper over ``case_doubt_experiment_plan``.
    """
    base = load_case_doubt_evidence(workspace, case_id="C01")
    by_name = {str(d["name"]): d for d in base}
    overrides: dict[str, dict[str, Any]] = {}

    if xf_evidence is not None:
        overrides["Xf"] = xf_evidence
    elif by_name.get("Xf") and by_name["Xf"].get("conflict_values"):
        # Keep evidence values under Xf; do not relocate to d2.
        overrides["Xf"] = {
            **by_name["Xf"],
            "name": "Xf",
            "value_unknown": False,
        }
    else:
        # Registered feed-offset conflict when parameter_evidence is unavailable.
        overrides["Xf"] = {
            "name": "Xf",
            "conflict_values": [0.7, 1.55],
            "unit": "mm",
            "mapping_confirmed": False,
            "source": "registered_feed_offset_conflict",
            "reference_point_unknown": True,
            "original_value": None,
            "value_unknown": False,
        }

    if d2_evidence is not None:
        overrides["d2"] = d2_evidence
    elif by_name.get("d2") and by_name["d2"].get("conflict_values"):
        overrides["d2"] = {**by_name["d2"], "name": "d2"}
    else:
        # Do not invent d2 numerics — keep unknown unless evidence provides them.
        overrides["d2"] = {
            "name": "d2",
            "conflict_values": None,
            "value_unknown": True,
            "mapping_confirmed": False,
            "source": (by_name.get("d2") or {}).get("source")
            or "geometry_reference_ambiguity",
            "reference_point_unknown": True,
            "original_value": None,
            "unit": None,
        }
    return case_doubt_experiment_plan(
        workspace,
        case_id="C01",
        bundle_hash=bundle_hash,
        symbol_overrides=overrides,
    )


def write_experiment_plan(
    workspace: Path,
    plan: dict[str, Any],
    *,
    rel: str | None = None,
) -> dict[str, Any]:
    case_id = str(plan.get("case_id") or "unknown")
    out_rel = rel or f"reports/development/experiment_plans/{case_id}/plan.json"
    path = resolve_under_workspace(workspace, out_rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if plan.get("owner") != PLAN_OWNER:
        raise PathSafetyError("refuse foreign experiment plan")
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("plan_hash") == plan.get("plan_hash"):
            return {"ok": True, "reused": True, "rel": out_rel.replace("\\", "/")}
        raise PathSafetyError(f"experiment plan path occupied: {out_rel}")
    write_new_json_file(path, plan)
    return {"ok": True, "reused": False, "rel": out_rel.replace("\\", "/"), "plan": plan}
