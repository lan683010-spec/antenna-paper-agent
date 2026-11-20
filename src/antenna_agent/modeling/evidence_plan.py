"""Evidence-backed modeling suggestions (offline pure transforms + report IO).

Produces structure notes, field-level provenance, candidate ModelingPlan drafts,
dependency digests, and Chinese check reports. Does not create HFSS files or solve.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.modeling.families import (
    BUILDER_OPERATIONS,
    FAMILY_CENTER_FED_DIPOLE,
    describe_families,
    family_supported,
)
from antenna_agent.modeling.dependency_resolve import (
    load_dependency_snapshot,
    persist_dependency_snapshot,
    resolve_live_dependency_blocks,
)
from antenna_agent.modeling.identity import (
    attach_plan_digest,
    dependency_digest,
    plan_content_digest,
    verify_dependency_currency,
    verify_plan_identity,
)
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan
from antenna_agent.paths import PathSafetyError, resolve_output_path, resolve_under_workspace
from antenna_agent.report_io import (
    refuse_registered_inputs,
    write_new_json_file,
    write_new_text_file,
)


FIELD_GROUPS = (
    "geometry",
    "materials",
    "ports",
    "boundaries",
    "frequency_or_target",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _field_record(
    *,
    field_id: str,
    group: str,
    raw_expression: Any = None,
    unit: str | None = None,
    candidate_value: Any = None,
    adopted_value: Any = None,
    evidence_ids: list[str] | None = None,
    source_versions: list[str] | None = None,
    locators: list[str] | None = None,
    basis_role: str = "unknown",
    paper_explicit: bool = False,
    unconfirmed: list[str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    return {
        "field_id": field_id,
        "group": group,
        "raw_expression": raw_expression,
        "unit": unit,
        "geometry_definition_or_reference": None,
        "evidence_ids": list(evidence_ids or []),
        "source_versions": list(source_versions or []),
        "locators": list(locators or []),
        "basis_role": basis_role,
        "candidate_value": candidate_value,
        "adopted_value": adopted_value,
        "paper_explicit": bool(paper_explicit),
        "unconfirmed": list(unconfirmed or []),
        "notes": notes,
    }


def _load_json(workspace: Path, rel: str | None) -> dict[str, Any] | None:
    if not rel:
        return None
    path = resolve_under_workspace(workspace, rel)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _infer_family(
    task: str,
    evidence: dict[str, Any] | None,
    dipole_cfg: dict[str, Any] | None,
    *,
    trust_config_family: bool = False,
) -> dict[str, Any]:
    text = (task or "").lower()
    families = describe_families()
    # Task-level unsupported structures always win over config family_id claims.
    if any(
        tok in text
        for tok in ("1x8", "1×8", "array", "阵列", "me-dipole", "八单元", "multi-port", "多端口")
    ):
        return {
            "family_id": None,
            "supported": False,
            "basis": "unsupported_structure_hint",
            "missing_operations": [
                "array_lattice",
                "element_boolean",
                "multi_port_feed",
            ],
            "missing_mappings": ["array_element_lattice", "multi_port_feed_network"],
            "note": "Target appears outside supported structure families.",
        }
    if trust_config_family and dipole_cfg and str(
        dipole_cfg.get("family_id") or ""
    ) == FAMILY_CENTER_FED_DIPOLE:
        return {
            "family_id": FAMILY_CENTER_FED_DIPOLE,
            "supported": True,
            "basis": "engineering_demo_config",
            "note": "Synthetic EngineeringDemo family; not paper reproduction.",
        }
    if any(tok in text for tok in ("center-fed", "中心馈电", "直偶极", "straight dipole")) or (
        "dipole" in text and "array" not in text
    ) or ("偶极" in text and "阵列" not in text):
        return {
            "family_id": FAMILY_CENTER_FED_DIPOLE,
            "supported": True,
            "basis": "task_keyword",
            "note": "Keyword suggests center-fed dipole; still requires dimensions.",
        }
    _ = evidence
    return {
        "family_id": None,
        "supported": False,
        "basis": "unknown",
        "missing_operations": [],
        "missing_mappings": ["structure_family_confirmation"],
        "note": "Cannot assign a supported structure family from task/evidence alone.",
        "available_families": families,
    }


def fields_from_parameter_evidence(
    evidence: dict[str, Any],
    *,
    case_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Map parameter evidence rows into field records + conflicts + gaps."""
    fields: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    gaps: list[str] = []
    if evidence.get("case_id") and evidence.get("case_id") != case_id:
        gaps.append(
            f"evidence case_id {evidence.get('case_id')!r} != requested {case_id!r}"
        )
        return fields, conflicts, gaps

    params = list(evidence.get("parameters") or evidence.get("rows") or [])
    # Also accept issues/conflicts blocks (C01 style).
    for issue in evidence.get("issues") or []:
        symbols = list(issue.get("symbols") or [])
        cands = list(issue.get("candidates") or [])
        values = []
        eids = list(issue.get("evidence_ids") or [])
        locs: list[str] = []
        for hit in issue.get("hits") or issue.get("evidence") or []:
            if isinstance(hit, dict):
                if hit.get("evidence_id"):
                    eids.append(str(hit["evidence_id"]))
                if hit.get("locator") or hit.get("snippet"):
                    locs.append(str(hit.get("locator") or f"snippet:{hit.get('snippet')[:80]}"))
                val = hit.get("value") or (hit.get("parsed") or {}).get("value")
                raw = hit.get("raw") or hit.get("raw_expression")
                if val is not None or raw is not None:
                    values.append({"value": val, "raw": raw, "unit": hit.get("unit")})
        for cand in cands:
            if isinstance(cand, dict) and cand.get("value") is not None:
                values.append(cand)
        # Dedicated conflict extraction from value pairs in issue body.
        parsed_vals = []
        for block in issue.get("value_candidates") or []:
            if isinstance(block, dict):
                parsed_vals.append(block)
                if block.get("evidence_id"):
                    eids.append(str(block["evidence_id"]))
        if not parsed_vals and values:
            parsed_vals = values
        uniq = []
        for v in parsed_vals:
            key = (str(v.get("value")), str(v.get("unit") or v.get("raw") or ""))
            if key not in {(str(u.get("value")), str(u.get("unit") or u.get("raw") or "")) for u in uniq}:
                uniq.append(v)
        for sym in symbols or ["unknown"]:
            group = "geometry"
            if str(sym).lower() in {"xf", "df", "hf"} or "feed" in str(issue.get("kind") or ""):
                group = "ports" if str(sym).lower().startswith("x") else "geometry"
            fields.append(
                _field_record(
                    field_id=str(sym),
                    group=group,
                    raw_expression=(
                        uniq[0].get("raw") if len(uniq) == 1 else [u.get("raw") for u in uniq]
                    ),
                    unit=(uniq[0].get("unit") if len(uniq) == 1 else None),
                    candidate_value=(
                        uniq[0].get("value") if len(uniq) == 1 else [u.get("value") for u in uniq]
                    ),
                    evidence_ids=sorted(set(eids)),
                    locators=locs,
                    basis_role="paper_candidate",
                    paper_explicit=False,
                    unconfirmed=[
                        "geometry_equivalence_verified=false",
                        "correction_verified=false",
                    ],
                    notes=str(issue.get("current_conclusion") or issue.get("kind") or ""),
                )
            )
            if len(uniq) > 1:
                conflicts.append(
                    {
                        "field_id": str(sym),
                        "kind": issue.get("kind") or "value_conflict",
                        "candidates": uniq,
                        "evidence_ids": sorted(set(eids)),
                        "note": (
                            "Multiple paper candidates retained; engineering adopted "
                            "value does not prove which paper value is correct."
                        ),
                        "correction_verified": False,
                    }
                )
        for need in issue.get("needs_check") or []:
            gaps.append(f"{issue.get('issue_id')}: {need}")

    for row in params:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or row.get("name") or row.get("field_id") or "param")
        eids = []
        if row.get("evidence_id"):
            eids.append(str(row["evidence_id"]))
        eids.extend(str(x) for x in (row.get("evidence_ids") or []) if x)
        locs: list[str] = []
        for ref in row.get("evidence_refs") or []:
            if isinstance(ref, dict):
                if ref.get("evidence_id"):
                    eids.append(str(ref["evidence_id"]))
                if ref.get("page") is not None:
                    locs.append(f"page:{ref.get('page')}")
        cands = list(row.get("candidates") or [])
        cand_values = []
        for cand in cands:
            if not isinstance(cand, dict):
                continue
            cand_values.append(
                {
                    "value": cand.get("value"),
                    "raw": cand.get("raw_expression") or cand.get("raw"),
                    "unit": cand.get("unit"),
                }
            )
            for occ in cand.get("occurrences") or []:
                if isinstance(occ, dict) and occ.get("page") is not None:
                    locs.append(
                        f"page:{occ.get('page')}:{occ.get('raw_expression') or ''}"
                    )
        status = str(row.get("status") or "")
        conflict_flag = bool(row.get("conflict")) or bool(row.get("conflict_or_gap")) or status == "conflict"
        raw_expr = row.get("raw_expression") or row.get("raw")
        if conflict_flag and cand_values:
            raw_expr = [c.get("raw") for c in cand_values]
        fields.append(
            _field_record(
                field_id=sym,
                group=str(row.get("group") or ("ports" if sym.lower() in {"xf"} else "geometry")),
                raw_expression=raw_expr,
                unit=row.get("unit") if not conflict_flag else None,
                candidate_value=(
                    [c.get("value") for c in cand_values]
                    if conflict_flag and cand_values
                    else (row.get("value") or row.get("candidate_value"))
                ),
                adopted_value=row.get("adopted_value"),
                evidence_ids=sorted(set(eids)),
                source_versions=[
                    str(row.get("processing_version") or row.get("source_version") or "")
                ]
                if row.get("processing_version") or row.get("source_version")
                else [],
                locators=sorted(set(x for x in locs if x)),
                basis_role=str(row.get("basis_role") or "paper_candidate"),
                paper_explicit=bool(row.get("paper_explicit")),
                unconfirmed=list(row.get("unconfirmed") or [])
                + (
                    ["geometry_equivalence_verified=false", "value unresolved due to conflict"]
                    if conflict_flag
                    else []
                ),
                notes=row.get("note") or row.get("notes"),
            )
        )
        if conflict_flag:
            conflicts.append(
                {
                    "field_id": sym,
                    "kind": row.get("conflict_or_gap") or row.get("kind") or "value_conflict",
                    "candidates": cand_values or cands,
                    "evidence_ids": sorted(set(eids)),
                    "note": row.get("note")
                    or (
                        "Multiple paper candidates retained; engineering adopted "
                        "value does not prove which paper value is correct."
                    ),
                    "correction_verified": False,
                }
            )
        if row.get("conflict") and isinstance(row.get("conflict"), dict):
            conflicts.append(row["conflict"])
    return fields, conflicts, gaps


def fields_from_dipole_config(config: dict[str, Any]) -> list[dict[str, Any]]:
    geo = dict(config.get("geometry") or {})
    out: list[dict[str, Any]] = []
    for key, value in geo.items():
        out.append(
            _field_record(
                field_id=key,
                group="geometry",
                raw_expression=value,
                unit=str(config.get("length_unit") or "mm"),
                candidate_value=value,
                adopted_value=value,
                basis_role="engineering_demo_config",
                paper_explicit=False,
                notes="Synthetic EngineeringDemo dimension; not paper_explicit.",
            )
        )
    port = dict(config.get("port") or {})
    if port:
        out.append(
            _field_record(
                field_id="port.name",
                group="ports",
                raw_expression=port.get("name"),
                candidate_value=port.get("name"),
                adopted_value=port.get("name"),
                basis_role="engineering_demo_config",
                paper_explicit=False,
            )
        )
        out.append(
            _field_record(
                field_id="port.impedance_ohm",
                group="ports",
                raw_expression=port.get("impedance_ohm"),
                unit="ohm",
                candidate_value=port.get("impedance_ohm"),
                adopted_value=port.get("impedance_ohm"),
                basis_role="engineering_demo_config",
                paper_explicit=False,
            )
        )
    return out


def build_dependency_snapshot(
    *,
    fields: list[dict[str, Any]],
    knowledge_blocks: list[dict[str, Any]] | None = None,
    software: dict[str, Any] | None = None,
    authorization: dict[str, Any] | None = None,
    synthetic_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    deps: list[dict[str, Any]] = []
    for field in fields:
        # Only adopted/plan-driving evidence becomes a dependency; background
        # paper_candidate without adoption still recorded as field but optional.
        role = str(field.get("basis_role") or "")
        include = role in {
            "engineering_demo_config",
            "engineering_mapping",
            "theory_estimate",
            "plan_dependency",
        } or bool(field.get("adopted_value") not in (None, ""))
        # Knowledge/theory blocks cited for the plan are added separately.
        if not include and not (field.get("evidence_ids") and role == "paper_candidate"):
            # paper candidates with evidence still tracked when they are the only
            # dimensional basis for a gap plan field.
            if role != "paper_candidate":
                continue
        for eid in field.get("evidence_ids") or []:
            deps.append(
                {
                    "kind": "field_evidence",
                    "field_id": field.get("field_id"),
                    "evidence_id": eid,
                    "source_versions": field.get("source_versions") or [],
                    "locators": field.get("locators") or [],
                    "basis_role": field.get("basis_role"),
                }
            )
    for block in knowledge_blocks or []:
        # Only blocks explicitly marked as plan dependencies (not all retrieved).
        if not block.get("plan_dependency") and block.get("basis_role") not in {
            "plan_dependency",
            "theory_estimate",
        }:
            if not block.get("used_as_plan_dependency"):
                continue
        deps.append(
            {
                "kind": "knowledge_block",
                "evidence_id": block.get("evidence_id"),
                "revision_id": block.get("revision_id"),
                "source_hash": block.get("source_hash"),
                "processing_version": block.get("processing_version"),
                "source_id": block.get("source_id") or block.get("doc_id"),
                "locator": block.get("locator") or block.get("anchor"),
                "knowledge_role": block.get("knowledge_role"),
                "evidence_kind": block.get("evidence_kind"),
            }
        )
    snap = {
        "schema_version": 1,
        "dependencies": deps,
        "software": software or {},
        "authorization": authorization or {},
        "synthetic_config": synthetic_config or {},
        "note": (
            "Only actually used dependencies are tracked; unused library changes "
            "must not invalidate an independent plan."
        ),
    }
    snap["dependency_hash"] = dependency_digest(snap)
    return snap


def suggest_evidence_plan(
    *,
    workspace: Path,
    case_id: str,
    task: str,
    evidence_report_rel: str | None = None,
    geometry_map_rel: str | None = None,
    dipole_config_rel: str | None = None,
    knowledge_blocks: list[dict[str, Any]] | None = None,
    knowledge_snapshot: dict[str, Any] | None = None,
    software: dict[str, Any] | None = None,
    allow_engineering_demo_defaults: bool = False,
    persist_dependencies: bool = True,
) -> dict[str, Any]:
    """Evidence-backed suggestion. Model path args never authorize demo defaults."""
    from antenna_agent.modeling.dipole import config_hash, load_dipole_config

    evidence = _load_json(workspace, evidence_report_rel)
    geom = _load_json(workspace, geometry_map_rel)
    gaps: list[str] = []
    conflicts: list[dict[str, Any]] = []
    fields: list[dict[str, Any]] = []

    # Demo defaults are operator/program gated — never implied by a path string.
    authorized_demo = bool(
        allow_engineering_demo_defaults and case_id == "EngineeringDemo"
    )

    dipole_cfg = None
    cfg_path = None
    if dipole_config_rel:
        cfg_path = resolve_under_workspace(workspace, dipole_config_rel)
        if cfg_path.is_file():
            raw_cfg = load_dipole_config(cfg_path, merge_defaults=False)
            cfg_case = str(raw_cfg.get("case_id") or "")
            if cfg_case and cfg_case != case_id:
                gaps.append(
                    f"dipole config case_id {cfg_case!r} != trusted case_id {case_id!r}; "
                    "path parameter is not cross-case authorization"
                )
            elif authorized_demo or (
                case_id == "EngineeringDemo" and cfg_case in ("", "EngineeringDemo")
            ):
                dipole_cfg = load_dipole_config(cfg_path, merge_defaults=authorized_demo)
                if not dipole_cfg.get("case_id"):
                    dipole_cfg["case_id"] = case_id
            elif cfg_case == case_id:
                # Same-case complete config without demo merge.
                dipole_cfg = raw_cfg
            else:
                gaps.append(
                    "refusing to apply dipole config without matching case_id "
                    "and program authorization for demo defaults"
                )
        else:
            gaps.append(f"dipole config missing: {dipole_config_rel}")

    if evidence:
        if evidence.get("case_id") and evidence.get("case_id") != case_id:
            gaps.append(
                f"evidence case_id {evidence.get('case_id')!r} != trusted {case_id!r}"
            )
        else:
            f, c, g = fields_from_parameter_evidence(evidence, case_id=case_id)
            fields.extend(f)
            conflicts.extend(c)
            gaps.extend(g)
    elif evidence_report_rel:
        gaps.append(f"parameter evidence missing: {evidence_report_rel}")

    if geom:
        if geom.get("case_id") and geom.get("case_id") != case_id:
            gaps.append("geometry map case_id mismatch")
        else:
            for item in geom.get("mappings") or geom.get("ports") or []:
                if isinstance(item, dict):
                    fields.append(
                        _field_record(
                            field_id=str(item.get("name") or item.get("id") or "map"),
                            group="ports" if "port" in str(item).lower() else "geometry",
                            raw_expression=item.get("expression") or item.get("value"),
                            evidence_ids=[str(item["evidence_id"])]
                            if item.get("evidence_id")
                            else [],
                            basis_role="engineering_mapping",
                            paper_explicit=False,
                            unconfirmed=["geometry_equivalence_verified unknown"],
                            notes="Readonly engineering mapping; not paper proof.",
                        )
                    )

    trust_cfg = bool(dipole_cfg) and (
        authorized_demo or str(dipole_cfg.get("case_id") or "") == case_id
    )
    family = _infer_family(task, evidence, dipole_cfg, trust_config_family=trust_cfg)
    candidate_plan = None
    next_checks: list[str] = []
    structure_summary = {
        "case_id": case_id,
        "task": task,
        "family": family,
        "has_engineering_input": bool(geom or dipole_cfg),
        "has_paper_evidence": bool(evidence),
        "demo_defaults_authorized": authorized_demo,
    }

    syn_meta: dict[str, Any] = {}
    if family.get("supported") and family.get("family_id") == FAMILY_CENTER_FED_DIPOLE:
        if dipole_cfg is not None and trust_cfg and (
            authorized_demo or case_id == str(dipole_cfg.get("case_id") or "")
        ):
            from antenna_agent.modeling.dipole import build_center_fed_dipole_plan

            fields.extend(fields_from_dipole_config(dipole_cfg))
            candidate_plan = build_center_fed_dipole_plan(dipole_cfg)
            # Force trusted case_id onto plan (config cannot retarget case).
            candidate_plan["case_id"] = case_id
            candidate_plan["source_kind"] = "engineering_demo_config"
            candidate_plan["paper_explicit"] = False
            from antenna_agent.rag.documents import sha256_file

            candidate_plan["config_hash"] = config_hash(dipole_cfg)
            # file_sha256 = raw bytes; config_hash = normalized after merge_defaults rule.
            syn_meta = {
                "authorized": True,
                "case_id": case_id,
                "config_hash": candidate_plan["config_hash"],
                "config_rel": dipole_config_rel,
                "source_kind": "engineering_demo_config",
                "merge_defaults": bool(authorized_demo),
                "defaults_rule_version": "dipole_merge_v1",
                "file_sha256": sha256_file(cfg_path) if cfg_path is not None else None,
                "family_id": FAMILY_CENTER_FED_DIPOLE,
            }
        else:
            missing = [
                "arm_length",
                "arm_width",
                "arm_thickness",
                "feed_gap",
                "port_width",
                "air_padding",
            ]
            known = {f["field_id"] for f in fields}
            missing = [m for m in missing if m not in known]
            gaps.extend(f"missing dimension: {m}" for m in missing)
            candidate_plan = build_modeling_plan(
                case_id=case_id,
                design_name=None,
                missing=missing,
            )
            candidate_plan["family_id"] = FAMILY_CENTER_FED_DIPOLE
            candidate_plan["source_kind"] = "evidence_gap_draft"
            candidate_plan["paper_explicit"] = False
            next_checks.append("confirm dimensions before any build")
    else:
        gaps.append(family.get("note") or "unsupported or unknown structure family")
        for item in family.get("missing_operations") or []:
            gaps.append(f"missing modeling operation support: {item}")
        for item in family.get("missing_mappings") or []:
            gaps.append(f"missing geometry mapping: {item}")
        next_checks.append("obtain structure-family evidence or extend builder capability")

    # Only knowledge blocks marked for plan use become dependencies.
    plan_kb = [
        {**b, "used_as_plan_dependency": True}
        for b in (knowledge_blocks or [])
        if b.get("used_as_plan_dependency") or b.get("plan_dependency")
    ]
    dep_snap = build_dependency_snapshot(
        fields=fields,
        knowledge_blocks=plan_kb,
        software=software,
        authorization=knowledge_snapshot,
        synthetic_config=syn_meta,
    )
    snap_ref = None
    if persist_dependencies:
        try:
            snap_ref = persist_dependency_snapshot(
                workspace, dep_snap, case_id=case_id
            )
        except PathSafetyError as exc:
            gaps.append(f"dependency snapshot persist failed: {exc}")
            snap_ref = {
                "ok": False,
                "error": str(exc),
                "dependency_hash": dep_snap["dependency_hash"],
            }

    if candidate_plan is not None:
        candidate_plan["dependency_hash"] = dep_snap["dependency_hash"]
        candidate_plan["dependency_snapshot"] = {
            "dependency_hash": dep_snap["dependency_hash"],
            "count": len(dep_snap["dependencies"]),
            "snapshot_rel": (snap_ref or {}).get("snapshot_rel"),
        }
        candidate_plan.pop("plan_hash", None)
        candidate_plan = attach_plan_digest(candidate_plan)

    validation = validate_modeling_plan(candidate_plan) if candidate_plan else {
        "ok": False,
        "structure_valid": False,
        "information_complete": False,
        "executable": False,
        "errors": ["no candidate plan"],
        "warnings": [],
    }

    report = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "case_id": case_id,
        "task": task,
        "structure_summary": structure_summary,
        "fields": fields,
        "conflicts": conflicts,
        "unknowns": [g for g in gaps if "missing" in g or "unknown" in g.lower()],
        "gaps": gaps,
        "candidate_plan": candidate_plan,
        "plan_validation": validation,
        "dependency_snapshot": dep_snap,
        "dependency_snapshot_ref": snap_ref,
        "protected_inputs": [
            x
            for x in (evidence_report_rel, geometry_map_rel, dipole_config_rel)
            if x
        ],
        "next_checks": next_checks
        or [
            "re-retrieve if cited sources change",
            "keep physical/citation/plan/authorization checks separate",
        ],
        "judgments": {
            "paper_fact": bool(evidence),
            "theory_estimate": any(
                (b or {}).get("evidence_kind") == "theory_estimate"
                or (b or {}).get("knowledge_role") == "theory"
                for b in (knowledge_blocks or [])
            ),
            "software_basis": any(
                (b or {}).get("knowledge_role") in {"solver_manual", "api_doc", "api_reference"}
                for b in (knowledge_blocks or [])
            ),
            "model_suggestion": True,
            "hfss_file_created": False,
            "hfss_solved": False,
            "paper_reproduction_claimed": False,
        },
        "note": (
            "Candidate only. Unknown fields are not filled with zeros. "
            "Engineering adopted values do not prove paper correctness. "
            "Scripted precheck ≠ live modeling ≠ solve. "
            "Path parameters do not authorize demo defaults."
        ),
    }
    return report


def render_chinese_check_report(report: dict[str, Any]) -> str:
    """Deterministic Chinese Markdown distinguishing fact / estimate / conflict."""
    lines: list[str] = []
    lines.append(f"# 证据化建模检查报告（{report.get('case_id')}）")
    lines.append("")
    lines.append(f"- 生成时间：{report.get('generated_at_utc')}")
    lines.append(f"- 任务：{report.get('task')}")
    fam = (report.get("structure_summary") or {}).get("family") or {}
    lines.append(
        f"- 结构族判断：{fam.get('family_id') or '未确认'} "
        f"（supported={fam.get('supported')}, basis={fam.get('basis')}）"
    )
    lines.append("")
    lines.append("## 判断分层")
    j = report.get("judgments") or {}
    lines.append(f"- 论文事实材料：{'有' if j.get('paper_fact') else '无'}")
    lines.append(f"- 理论估计引用：{'有' if j.get('theory_estimate') else '无'}")
    lines.append(f"- 软件依据引用：{'有' if j.get('software_basis') else '无'}")
    lines.append("- 模型建议：是（候选，未授权执行）")
    lines.append(f"- 已创建几何：{'是' if j.get('hfss_file_created') else '否'}")
    lines.append(f"- 已求解：{'是' if j.get('hfss_solved') else '否'}")
    lines.append(
        f"- 声称论文复现：{'是' if j.get('paper_reproduction_claimed') else '否'}"
    )
    lines.append("")
    lines.append("## 字段依据")
    for field in report.get("fields") or []:
        lines.append(
            f"- `{field.get('field_id')}`（{field.get('group')}）"
            f" raw={field.get('raw_expression')!r} unit={field.get('unit')!r} "
            f"candidate={field.get('candidate_value')!r} "
            f"basis={field.get('basis_role')} paper_explicit={field.get('paper_explicit')}"
        )
        if field.get("evidence_ids"):
            lines.append(f"  - evidence_ids: {', '.join(field['evidence_ids'])}")
        if field.get("locators"):
            lines.append(f"  - locators: {', '.join(str(x) for x in field['locators'])}")
        if field.get("unconfirmed"):
            lines.append(f"  - 未确认: {', '.join(field['unconfirmed'])}")
    if not (report.get("fields") or []):
        lines.append("- （无字段记录）")
    lines.append("")
    lines.append("## 冲突")
    if report.get("conflicts"):
        for c in report["conflicts"]:
            lines.append(
                f"- `{c.get('field_id')}`: {c.get('kind')} — {c.get('note')}"
            )
            for cand in c.get("candidates") or []:
                lines.append(f"  - 候选: {cand}")
    else:
        lines.append("- （无显式冲突）")
    lines.append("")
    lines.append("## 缺口 / 未知")
    for g in report.get("gaps") or []:
        lines.append(f"- {g}")
    if not (report.get("gaps") or []):
        lines.append("- （无）")
    lines.append("")
    lines.append("## 候选计划")
    plan = report.get("candidate_plan")
    if plan:
        val = report.get("plan_validation") or plan.get("validation") or {}
        lines.append(f"- plan_hash: `{plan.get('plan_hash')}`")
        lines.append(
            f"- structure_valid={val.get('structure_valid')} "
            f"information_complete={val.get('information_complete')} "
            f"executable={val.get('executable')}"
        )
        lines.append(
            f"- dependency_hash: "
            f"`{(report.get('dependency_snapshot') or {}).get('dependency_hash')}`"
        )
        if plan.get("missing"):
            lines.append(f"- missing: {', '.join(plan['missing'])}")
    else:
        lines.append("- 无候选计划（结构族不支持或证据不足）")
    lines.append("")
    lines.append("## 下一步检查")
    for n in report.get("next_checks") or []:
        lines.append(f"- {n}")
    lines.append("")
    lines.append(f"> {report.get('note')}")
    lines.append("")
    return "\n".join(lines)


def _unique_report_rel(workspace: Path, rel: str) -> str:
    """If target exists, allocate a unique sibling under reports/development."""
    stem = Path(rel)
    parent = stem.parent.as_posix()
    name = stem.name
    base, ext = (name.rsplit(".", 1) + [""])[:2] if "." in name else (name, "")
    for i in range(0, 64):
        candidate = name if i == 0 else (
            f"{base}.{i}.{ext}" if ext else f"{base}.{i}"
        )
        rel_i = f"{parent}/{candidate}" if parent not in {".", ""} else candidate
        try:
            resolve_output_path(workspace, rel_i)
            return rel_i.replace("\\", "/")
        except PathSafetyError:
            continue
    raise PathSafetyError(f"unable to allocate unique report path near {rel}")


def write_evidence_plan_outputs(
    workspace: Path,
    report: dict[str, Any],
    *,
    output_rel: str | None = None,
    chinese_report_rel: str | None = None,
    protected_inputs: list[str] | None = None,
    allow_unique_on_conflict: bool = True,
) -> dict[str, Any]:
    """Write reports under reports/development without deleting inputs or priors.

    Both destinations are pre-checked before any write. Partial failure preserves
    already-written sibling and returns errors (never unlink-then-fail on inputs).
    """
    written: dict[str, Any] = {
        "json": None,
        "markdown": None,
        "errors": [],
        "ok": True,
    }
    inputs = list(protected_inputs or report.get("protected_inputs") or [])
    input_paths: list[Path] = []
    for rel in inputs:
        input_paths.append(resolve_under_workspace(workspace, rel))

    planned: list[tuple[str, str, str]] = []  # kind, rel, mode
    for kind, rel in (("json", output_rel), ("markdown", chinese_report_rel)):
        if not rel:
            continue
        # Outputs must live under reports/development.
        try:
            path = resolve_output_path(workspace, rel)
            planned.append((kind, rel.replace("\\", "/"), "exact"))
        except PathSafetyError as exc:
            msg = str(exc)
            if "refusing to overwrite" in msg and allow_unique_on_conflict:
                try:
                    alt = _unique_report_rel(workspace, rel)
                    planned.append((kind, alt, "unique"))
                    written["errors"].append(
                        f"{kind}: target exists; writing unique path {alt}"
                    )
                except PathSafetyError as exc2:
                    written["ok"] = False
                    written["errors"].append(f"{kind}: {exc2}")
                    return written
            elif "must be under reports/development" in msg:
                written["ok"] = False
                written["errors"].append(f"{kind}: {exc}")
                return written
            else:
                written["ok"] = False
                written["errors"].append(f"{kind}: {exc}")
                return written

    # Cross-check outputs vs inputs and vs each other before writing.
    out_paths: list[Path] = []
    for kind, rel, _mode in planned:
        path = resolve_under_workspace(workspace, rel)
        try:
            refuse_registered_inputs(path, *input_paths)
        except PathSafetyError as exc:
            written["ok"] = False
            written["errors"].append(str(exc))
            return written
        out_paths.append(path)
    if len(out_paths) == 2:
        try:
            refuse_registered_inputs(out_paths[0], out_paths[1])
        except PathSafetyError as exc:
            written["ok"] = False
            written["errors"].append(f"json/markdown collide: {exc}")
            return written

    md_text = render_chinese_check_report(report) if chinese_report_rel else None
    for kind, rel, mode in planned:
        path = resolve_under_workspace(workspace, rel)
        try:
            # Re-resolve exclusivity immediately before create.
            resolve_output_path(workspace, rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            if kind == "json":
                write_new_json_file(path, report)
                written["json"] = rel
            else:
                write_new_text_file(path, md_text or render_chinese_check_report(report))
                written["markdown"] = rel
            written[f"{kind}_mode"] = mode
        except (PathSafetyError, OSError) as exc:
            written["ok"] = False
            written["errors"].append(f"{kind} write failed: {exc}")
            # Keep any earlier sibling; do not delete anything.
            return written
    return written


def offline_precheck_plan(
    plan: dict[str, Any],
    *,
    workspace: Path,
    dependency_snapshot: dict[str, Any] | None = None,
    live_knowledge_blocks: list[dict[str, Any]] | None = None,
    expected_software: dict[str, Any] | None = None,
    knowledge_allow_shared: bool | None = None,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None = None,
    knowledge_snapshot: dict[str, Any] | None = None,
    policy: Any | None = None,
    resolve_live: bool = True,
) -> dict[str, Any]:
    """Scripted offline precheck with trusted current dependency resolution.

    ``live_knowledge_blocks`` from callers are treated as historical hints only;
    when ``resolve_live`` is true (default), current registry/corpus is authoritative.

    Current task policy must be injected via ``policy``, ``knowledge_snapshot``
    (current grant only), or explicit allow_shared/libraries. Historical
    ``dependency_snapshot.authorization`` never grants current access.
    ``knowledge_allow_shared=False`` / ``libraries=[]`` are explicit denials and
    must not OR-fallback to a frozen snapshot. ``None`` means unspecified.
    ``resolve_live=False`` may report historical consistency only; it never sets
    ``dependencies_valid=true`` or execution success.
    """
    from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan

    result: dict[str, Any] = {
        "checked_at_utc": _utc_now(),
        "schema_valid": False,
        "dependencies_valid": False,
        "operations_supported": False,
        "execution_allowed": False,
        "geometry_created": False,
        "hfss_solved": False,
        "ok": False,
        "errors": [],
        "warnings": [],
    }

    # Load full snapshot if plan only has a stub + snapshot_rel.
    dep = dependency_snapshot
    stub = plan.get("dependency_snapshot") if isinstance(plan.get("dependency_snapshot"), dict) else {}
    if dep is None or ("dependencies" not in (dep or {}) and stub.get("snapshot_rel")):
        try:
            loaded = load_dependency_snapshot(
                workspace,
                (dep or stub or {}).get("snapshot_rel") or stub.get("snapshot_rel"),
                expected_hash=plan.get("dependency_hash")
                or (dep or stub or {}).get("dependency_hash"),
                expected_case_id=str(plan.get("case_id") or ""),
            )
            if loaded is not None:
                dep = loaded
        except (ValueError, PathSafetyError, OSError, json.JSONDecodeError) as exc:
            result["errors"].append(f"dependency snapshot load failed: {exc}")
            result["dependency_check"] = {
                "ok": False,
                "status": "missing_or_invalid_snapshot",
                "errors": [str(exc)],
            }
            return result

    if dep is None or "dependencies" not in (dep or {}):
        result["errors"].append(
            "full dependency snapshot required; hash/count stub is not sufficient"
        )
        result["dependency_check"] = {
            "ok": False,
            "status": "missing_snapshot",
            "errors": list(result["errors"]),
        }
        return result

    identity = verify_plan_identity(
        plan,
        expected_dependency_hash=dep.get("dependency_hash"),
        dependency_snapshot=dep,
    )
    result["plan_identity"] = identity
    if not identity.get("ok"):
        result["errors"].extend(identity.get("errors") or [])
        return result

    validation = validate_modeling_plan(plan)
    result["schema_valid"] = bool(validation.get("structure_valid"))
    result["plan_validation"] = validation
    if not validation.get("structure_valid"):
        result["errors"].extend(validation.get("errors") or [])
        return result

    live_blocks: list[dict[str, Any]] = []
    if resolve_live:
        # Never OR-fallback to dep.authorization — that is a historical record only.
        resolved = resolve_live_dependency_blocks(
            workspace,
            dep,
            policy=policy,
            case_id=str(plan.get("case_id") or ""),
            knowledge_allow_shared=knowledge_allow_shared,
            knowledge_allowed_libraries=knowledge_allowed_libraries,
            knowledge_snapshot=knowledge_snapshot,
        )
        result["dependency_resolve"] = {
            "status": resolved.get("status"),
            "errors": resolved.get("errors"),
            "ok": resolved.get("ok"),
            "notes": resolved.get("notes"),
            "policy_allow_shared": resolved.get("policy_allow_shared"),
            "synthetic_config_check": resolved.get("synthetic_config_check"),
        }
        if not resolved.get("ok"):
            result["dependencies_valid"] = False
            result["dependency_check"] = resolved
            result["errors"].extend(resolved.get("errors") or [])
            result["answer_status"] = "needs_evidence"
            return result
        live_blocks = list(resolved.get("live_blocks") or [])
    else:
        # Diagnostic path: may report historical internal consistency only.
        result["warnings"].append(
            "resolve_live=False: historical diagnosis only; "
            "dependencies_valid stays false; not an execution gate"
        )
        hist_blocks = list(live_knowledge_blocks or [])
        historical = verify_dependency_currency(dep, hist_blocks) if hist_blocks else {
            "ok": False,
            "errors": [
                "resolve_live=False without caller blocks: "
                "snapshot internal hash may be checked separately but is not live currency"
            ],
            "recomputed_dependency_hash": dependency_digest(dep) if dep else None,
            "claimed_dependency_hash": (dep or {}).get("dependency_hash"),
        }
        if not hist_blocks and isinstance(dep, dict):
            # Snapshot self-hash only — not live validity.
            claimed = dep.get("dependency_hash")
            recomputed = dependency_digest(dep)
            historical = {
                "ok": claimed in (None, "") or str(claimed) == recomputed,
                "errors": []
                if claimed in (None, "") or str(claimed) == recomputed
                else ["dependency_hash mismatch: snapshot mutated after freeze"],
                "recomputed_dependency_hash": recomputed,
                "claimed_dependency_hash": claimed,
                "note": "historical snapshot self-consistency only",
            }
        result["historical_consistency"] = historical
        result["dependency_check"] = {
            "ok": False,
            "status": "historical_only",
            "historical_consistency": historical,
            "errors": [
                "resolve_live=False does not establish current dependencies_valid"
            ],
        }
        result["dependencies_valid"] = False
        result["execution_allowed"] = False
        result["answer_status"] = "needs_current_resolve"
        # Continue schema/ops checks for diagnosis, but never mark ok via deps.
        live_blocks = []

    if resolve_live:
        currency = verify_dependency_currency(dep, live_blocks)
        result["dependency_check"] = currency
        result["dependencies_valid"] = bool(currency.get("ok"))
        if not currency.get("ok"):
            result["errors"].extend(currency.get("errors") or [])
            result["answer_status"] = "needs_evidence"
            return result

    if expected_software:
        plan_sw = (dep or {}).get("software") if isinstance(dep, dict) else None
        plan_sw = plan_sw or plan.get("software") or {}
        for key, value in expected_software.items():
            if plan_sw.get(key) not in (None, "", value) and plan_sw.get(key) != value:
                result["errors"].append(
                    f"software mismatch {key}: plan={plan_sw.get(key)!r} expected={value!r}"
                )
                return result
            if plan_sw.get(key) in (None, "") and value not in (None, ""):
                result["errors"].append(f"software {key} unknown on plan; not a match")
                return result

    ops = [op.get("op") for op in (plan.get("operations") or [])]
    unsupported = [op for op in ops if op not in BUILDER_OPERATIONS]
    result["operations_supported"] = not unsupported and (
        bool(ops) or bool(plan.get("missing"))
    )
    if unsupported:
        result["errors"].append(f"unsupported operations: {unsupported}")
        return result

    family = plan.get("family_id")
    if family and not family_supported(str(family)):
        result["errors"].append(f"unsupported family: {family}")
        return result

    result["execution_allowed"] = False
    dry = execute_modeling_plan(
        plan,
        backend=ScriptedBuildBackend(),
        workspace=workspace,
        output_rel=f"reports/development/builds/_precheck_{plan.get('case_id')}.aedt",
        dry_run=True,
        expected_plan_hash=plan.get("plan_hash"),
    )
    result["scripted_dry_run"] = {
        "ok": dry.get("ok"),
        "structure_valid": dry.get("structure_valid"),
        "information_complete": (dry.get("validation") or {}).get("information_complete"),
        "geometry_created": dry.get("geometry_created"),
        "hfss_solved": dry.get("hfss_solved"),
        "error": dry.get("error"),
    }
    result["geometry_created"] = False
    result["hfss_solved"] = False
    result["ok"] = bool(
        result["schema_valid"]
        and result["dependencies_valid"]
        and not unsupported
        and dry.get("validation", {}).get("structure_valid", dry.get("structure_valid"))
    )
    if plan.get("missing"):
        result["warnings"].append("missing fields; dry-run not executable")
        result["ok"] = False
    return result
