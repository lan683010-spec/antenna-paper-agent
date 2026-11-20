"""Case baseline Chinese draft + second-case migration entry (no core hardcoding)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from antenna_agent.experiments.plan import (
    case_doubt_experiment_plan,
    load_case_doubt_evidence,
)
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file, write_new_text_file


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _try_rel(workspace: Path, rel: str) -> Path | None:
    try:
        p = resolve_under_workspace(workspace, rel)
    except PathSafetyError:
        return None
    return p if p.is_file() else None


def build_case_baseline_draft(
    workspace: Path,
    *,
    case_id: str,
    verified_run_id: str | None = None,
) -> dict[str, Any]:
    """Chinese baseline draft from registered PDF/evidence — not a performance verdict."""
    doubts = load_case_doubt_evidence(workspace, case_id=case_id)
    plan = case_doubt_experiment_plan(workspace, case_id=case_id)

    evidence = None
    evidence_rel = None
    for rel in (
        f"reports/development/cases/{case_id}/parameter_evidence.json",
        f"reports/development/cases/{case_id}/paper_evidence.json",
    ):
        p = _try_rel(workspace, rel)
        if p is None:
            repo = Path(__file__).resolve().parents[3] / rel
            if repo.is_file():
                p = repo
                evidence_rel = rel
        else:
            evidence_rel = rel
        if p is not None:
            evidence = _read_json(p)
            break

    geom = None
    geom_rel = None
    for rel in (
        f"reports/development/cases/{case_id}/geometry_mapping.json",
    ):
        p = _try_rel(workspace, rel)
        if p is None:
            repo = Path(__file__).resolve().parents[3] / rel
            if repo.is_file():
                p = repo
        if p is not None:
            geom = _read_json(p)
            geom_rel = rel
            break

    verified = None
    if verified_run_id:
        from antenna_agent.experiments.verified_results import resolve_verified_export

        verified = resolve_verified_export(
            workspace, case_id=case_id, run_id=verified_run_id
        )

    conflict_rows = []
    for d in doubts:
        conflict_rows.append(
            {
                "symbol": d.get("name"),
                "conflict_values": d.get("conflict_values"),
                "value_unknown": d.get("value_unknown"),
                "source": d.get("source"),
                "mapping_confirmed": d.get("mapping_confirmed"),
            }
        )

    draft = {
        "owner": "antenna_agent.case_baseline_draft",
        "schema_version": 1,
        "case_id": case_id,
        "created_at": time.time(),
        "language": "zh-CN",
        "structure_and_targets": {
            "case_id": case_id,
            "evidence_rel": evidence_rel,
            "geometry_mapping_rel": geom_rel,
            "target_metric": plan.get("target_metric"),
            "target_frequency_ghz": plan.get("target_frequency_ghz"),
            "note": "结构/目标来自登记证据；缺项保持 unknown",
        },
        "evidence_and_conflicts": conflict_rows,
        "geometry_unknowns": [
            {
                "item": d.get("name"),
                "reason": "reference_point_unknown or mapping not confirmed",
            }
            for d in doubts
            if d.get("reference_point_unknown") or not d.get("mapping_confirmed")
        ],
        "project_status": {
            "geometry_equivalence_verified": bool(
                (evidence or {}).get("geometry_equivalence_verified")
            ),
            "correction_verified": bool((evidence or {}).get("correction_verified")),
            "hfss_executed": False,
            "analyze_authorized": False,
            "mapping_summary": (geom or {}).get("summary")
            if isinstance(geom, dict)
            else None,
        },
        "planned_experiments": {
            "plan_hash": plan.get("plan_hash"),
            "authorize_solve": plan.get("authorize_solve"),
            "variants_proposed": len(plan.get("variants") or []),
            "blocked": plan.get("blocked"),
            "note": "proposed ≠ executable",
        },
        "metrics_not_yet_executed": [
            "live reflection_db / coupling_db vs paper targets",
            "numerically_converged judgment on live export",
        ],
        "verified_service": {
            "run_id": verified_run_id,
            "ledger_verified": (verified or {}).get("ledger_verified")
            if verified
            else None,
            "note": "仅采信可信服务解析结果；不信模型自报通过",
        },
        "ranking_note": "前三组仅同条件索引，不删除历史",
        "citations": {
            "evidence_rel": evidence_rel,
            "geometry_mapping_rel": geom_rel,
            "processing_version": (evidence or {}).get("processing_version"),
        },
        "disclaimer": (
            "性能优劣不能证明论文错字；未知值不以 0 填补；"
            "本草稿不是复现通过结论。"
        ),
    }
    return draft


def render_case_baseline_markdown(draft: dict[str, Any]) -> str:
    case_id = draft.get("case_id")
    lines = [
        f"# {case_id} 基准报告草稿",
        "",
        draft.get("disclaimer") or "",
        "",
        "## 结构与目标",
        "",
        f"- case_id: `{case_id}`",
        f"- 证据: `{((draft.get('structure_and_targets') or {}).get('evidence_rel'))}`",
        f"- 目标指标: `{(draft.get('structure_and_targets') or {}).get('target_metric')}`",
        "",
        "## 证据与冲突",
        "",
    ]
    for row in draft.get("evidence_and_conflicts") or []:
        vals = row.get("conflict_values")
        unk = row.get("value_unknown")
        lines.append(
            f"- **{row.get('symbol')}**: values={vals!r}, unknown={unk}, "
            f"source=`{row.get('source')}`, mapped={row.get('mapping_confirmed')}"
        )
    lines.extend(["", "## 几何未知", ""])
    for g in draft.get("geometry_unknowns") or []:
        lines.append(f"- {g.get('item')}: {g.get('reason')}")
    ps = draft.get("project_status") or {}
    lines.extend(
        [
            "",
            "## 工程状态",
            "",
            f"- geometry_equivalence_verified: `{ps.get('geometry_equivalence_verified')}`",
            f"- correction_verified: `{ps.get('correction_verified')}`",
            f"- hfss_executed: `{ps.get('hfss_executed')}`",
            "",
            "## 计划实验",
            "",
            f"- plan_hash: `{(draft.get('planned_experiments') or {}).get('plan_hash')}`",
            f"- authorize_solve: `{(draft.get('planned_experiments') or {}).get('authorize_solve')}`",
            f"- variants_proposed: `{(draft.get('planned_experiments') or {}).get('variants_proposed')}`",
            "",
            "## 尚未执行的指标",
            "",
        ]
    )
    for m in draft.get("metrics_not_yet_executed") or []:
        lines.append(f"- {m}")
    lines.extend(
        [
            "",
            "## 可信服务",
            "",
            f"- run_id: `{(draft.get('verified_service') or {}).get('run_id')}`",
            f"- ledger_verified: `{(draft.get('verified_service') or {}).get('ledger_verified')}`",
            "",
            (draft.get("verified_service") or {}).get("note") or "",
            "",
            draft.get("ranking_note") or "",
            "",
        ]
    )
    return "\n".join(lines)


def write_case_baseline_draft(
    workspace: Path,
    *,
    case_id: str,
    verified_run_id: str | None = None,
    json_rel: str | None = None,
    md_rel: str | None = None,
) -> dict[str, Any]:
    draft = build_case_baseline_draft(
        workspace, case_id=case_id, verified_run_id=verified_run_id
    )
    jrel = json_rel or f"reports/development/cases/{case_id}/W10_baseline_draft.json"
    mrel = md_rel or f"reports/development/cases/{case_id}/W10_baseline_draft.md"
    jp = resolve_under_workspace(workspace, jrel)
    mp = resolve_under_workspace(workspace, mrel)
    jp.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(jp, draft)
    write_new_text_file(mp, render_case_baseline_markdown(draft))
    return {"ok": True, "json": jrel.replace("\\", "/"), "markdown": mrel.replace("\\", "/"), "draft": draft}


def second_case_migration_preflight(
    workspace: Path,
    *,
    case_id: str,
    paper_rel: str | None = None,
    require_real_paper: bool = True,
) -> dict[str, Any]:
    """Same pipeline entry for a second case — no core symbol branches.

    If no legal real paper is registered, status is ``awaiting_real_paper``.
    Synthetic rename-only cases prove program reuse, not migration success.
    """
    paper_path = None
    license_note = None
    synthetic = False
    if paper_rel:
        try:
            paper_path = resolve_under_workspace(workspace, paper_rel)
        except PathSafetyError as exc:
            return {
                "ok": False,
                "case_id": case_id,
                "status": "invalid_path",
                "error": str(exc),
                "migration_success": False,
            }
    else:
        candidates = [
            f"cases/{case_id}/paper.pdf",
            f"cases/{case_id}/paper_en.txt",
            f"config/examples/cases/{case_id}/paper_en.txt",
            f"config/examples/cases/{case_id}/synthetic_alpha.pdf",
        ]
        repo = Path(__file__).resolve().parents[3]
        for rel in candidates:
            p = None
            try:
                cand = resolve_under_workspace(workspace, rel)
                if cand.is_file():
                    p = cand
            except PathSafetyError:
                p = None
            if p is None:
                alt = repo / rel
                if alt.is_file():
                    p = alt
            if p is not None and p.is_file():
                paper_path = p
                paper_rel = rel
                if "synthetic" in rel or case_id.startswith("Synth"):
                    synthetic = True
                break

    if paper_path is None or not paper_path.is_file():
        return {
            "ok": False,
            "case_id": case_id,
            "status": "awaiting_real_paper",
            "paper_rel": paper_rel,
            "migration_success": False,
            "solve_authorized": False,
            "pipeline_reusable": True,
            "notes": ["No registered paper found; do not claim second-case migration"],
        }

    # Heuristic: example/synthetic paths are not migration success.
    text_probe = ""
    if paper_path.suffix.lower() in {".txt", ".md"}:
        text_probe = paper_path.read_text(encoding="utf-8", errors="replace")[:2000]
    if synthetic or "synthetic" in (paper_rel or "").lower():
        return {
            "ok": True,
            "case_id": case_id,
            "status": "synthetic_reuse_only",
            "paper_rel": paper_rel,
            "license": license_note or "example/synthetic — not a publication license claim",
            "migration_success": False,
            "solve_authorized": False,
            "pipeline_reusable": True,
            "notes": [
                "Program entry accepts this case_id without core edits",
                "Synthetic evidence ≠ second real-paper migration success",
            ],
            "text_probe_len": len(text_probe),
        }

    if require_real_paper and case_id in {"case_alpha", "case_beta", "EngineeringDemo", "SynthDipole2Port"}:
        return {
            "ok": True,
            "case_id": case_id,
            "status": "awaiting_real_paper",
            "paper_rel": paper_rel,
            "migration_success": False,
            "solve_authorized": False,
            "pipeline_reusable": True,
            "notes": [
                "Example/fixture case registered; awaiting a legal real second paper",
            ],
        }

    # Generic real-paper path: register source/license placeholders for operator.
    return {
        "ok": True,
        "case_id": case_id,
        "status": "registered_for_migration_preflight",
        "paper_rel": paper_rel,
        "license": "operator_must_confirm",
        "migration_success": False,
        "solve_authorized": False,
        "pipeline_reusable": True,
        "no_solve": True,
        "notes": [
            "Preflight only — no solve, no Analyze",
            "Confirm license/source before claiming migration",
        ],
    }
