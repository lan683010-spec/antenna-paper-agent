"""Write Chinese Markdown + JSON parameter evidence reports under workspace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.papers.registry import load_case_source_manifest
from antenna_agent.hashing import sha256_file
from antenna_agent.report_io import write_new_json_file, write_new_text_file

REPORT_OWNER = "antenna_agent.parameter_evidence"


def _md_escape(text: str | None) -> str:
    if text is None:
        return ""
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_parameter_evidence_markdown(table: dict[str, Any]) -> str:
    lines = [
        f"# 案例 {table.get('case_id')} 参数证据表",
        "",
        "本报告仅依据已登记原文提取结果；**不**表示几何等价已验证，**不**授权求解或改参。",
        "",
        f"- schema_version: `{table.get('schema_version')}`",
        f"- geometry_equivalence_verified: `{table.get('geometry_equivalence_verified')}`（声明≠已核验）",
        f"- correction_verified: `{table.get('correction_verified')}`（声明≠已核验）",
        f"- hfss_executed: `{table.get('hfss_executed')}`",
        f"- source_hashes: `{table.get('source_hashes')}`",
        "",
        "| 符号 | 原写法 | 值 | 单位 | 原表达 | 状态 | 页 | 冲突/缺口 | 候选数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in table.get("rows") or []:
        n_cand = len(row.get("candidates") or [])
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_escape(row.get("symbol")),
                    _md_escape(row.get("symbol_raw")),
                    _md_escape(row.get("value")),
                    _md_escape(row.get("unit")),
                    _md_escape(row.get("raw_expression")),
                    _md_escape(row.get("status")),
                    _md_escape(str(row.get("source_page"))),
                    _md_escape(row.get("conflict_or_gap")),
                    _md_escape(str(n_cand)),
                ]
            )
            + " |"
        )
        if row.get("status") == "conflict":
            for cand in row.get("candidates") or []:
                lines.append(
                    f"  - 候选: {cand.get('raw_expression')} "
                    f"(occurrences={len(cand.get('occurrences') or [])})"
                )
    lines.extend(["", "## 已知开发疑点（案例本地；非盲测发现）", ""])
    doubts = table.get("doubt_issues") or []
    if not doubts:
        lines.append("（本案例未附带 known_doubts；通用案例不得默认注入 C01 疑点。）")
        lines.append("")
    for issue in doubts:
        lines.append(f"### {issue.get('issue_id')}")
        lines.append(f"- known_from_development: `{issue.get('known_from_development')}`")
        lines.append(f"- 当前结论: {issue.get('current_conclusion')}")
        lines.append(f"- correction_verified: `{issue.get('correction_verified')}`")
        lines.append(f"- geometry_equivalence_verified: `{issue.get('geometry_equivalence_verified')}`")
        needs = issue.get("needs_check") or []
        if needs:
            lines.append("- 需核对: " + "；".join(str(x) for x in needs))
        lines.append("")
    lines.append(str(table.get("note") or ""))
    lines.append("")
    return "\n".join(lines)


def write_parameter_evidence_reports(
    workspace: Path,
    table: dict[str, Any],
    *,
    json_rel: str | None = None,
    md_rel: str | None = None,
) -> dict[str, Any]:
    case_id = str(table.get("case_id") or "case")
    payload = dict(table)
    payload.setdefault("owner", REPORT_OWNER)
    json_rel = json_rel or f"reports/development/cases/{case_id}/parameter_evidence.json"
    md_rel = md_rel or f"reports/development/cases/{case_id}/parameter_evidence.md"
    json_path = resolve_under_workspace(workspace, json_rel)
    md_path = resolve_under_workspace(workspace, md_rel)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(json_path, payload)
    write_new_text_file(md_path, render_parameter_evidence_markdown(payload))
    return {
        "status": "ok",
        "json_rel": json_rel.replace("\\", "/"),
        "md_rel": md_rel.replace("\\", "/"),
        "case_id": case_id,
        "row_count": len(payload.get("rows") or []),
    }


def validate_parameter_evidence_report(
    workspace: Path,
    data: dict[str, Any],
    *,
    case_id: str,
) -> dict[str, Any]:
    """Re-validate owner/schema/case and current source hashes. Never trust JSON booleans alone."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["report is not an object"], "source_fresh": False}
    if data.get("case_id") is None:
        errors.append("missing required case_id")
    elif data.get("case_id") != case_id:
        errors.append(
            f"report case_id mismatch: report={data.get('case_id')!r} trusted={case_id!r}"
        )
    owner = data.get("owner")
    if owner not in (None, REPORT_OWNER):
        # Accept legacy schema_version 1 without owner only if case matches; still rehash.
        if data.get("schema_version", 1) >= 2 and owner != REPORT_OWNER:
            errors.append(f"foreign or invalid report owner: {owner!r}")
    schema = data.get("schema_version")
    if schema is not None and int(schema) < 1:
        errors.append(f"unsupported schema_version: {schema}")

    # geometry/correction flags in JSON are declarations only — never elevate trust.
    declared_geometry = bool(data.get("geometry_equivalence_verified"))
    declared_correction = bool(data.get("correction_verified"))

    manifest = load_case_source_manifest(workspace, case_id)
    source_fresh = True
    hash_checks: list[dict[str, Any]] = []
    reported_hashes = {
        str(h).lower() for h in (data.get("source_hashes") or []) if h
    }
    if manifest is None:
        source_fresh = False
        errors.append("case source manifest missing; cannot re-verify report sources")
    else:
        for record in manifest.get("sources") or []:
            rel = str(record.get("workspace_rel") or "")
            expected = str(record.get("sha256") or "").lower()
            try:
                path = resolve_under_workspace(workspace, rel)
                current = sha256_file(path).lower() if path.is_file() else None
            except Exception as exc:  # noqa: BLE001
                current = None
                errors.append(f"source path error {rel}: {exc}")
            check = {
                "doc_id": record.get("doc_id"),
                "workspace_rel": rel,
                "manifest_sha256": expected,
                "current_sha256": current,
                "matches_manifest": current == expected if current else False,
            }
            hash_checks.append(check)
            if not check["matches_manifest"]:
                source_fresh = False
                errors.append(
                    f"source hash stale or missing for {record.get('doc_id')}: "
                    f"current={current} manifest={expected}"
                )
            if reported_hashes and expected and expected not in reported_hashes:
                # Report may list a subset; if it lists hashes they must still be current.
                if current and current in reported_hashes and current != expected:
                    source_fresh = False
                    errors.append(
                        f"report source_hashes entry {current} no longer matches manifest"
                    )
        if reported_hashes:
            current_set = {c["current_sha256"] for c in hash_checks if c["current_sha256"]}
            for h in reported_hashes:
                if h not in current_set and h not in {c["manifest_sha256"] for c in hash_checks}:
                    source_fresh = False
                    errors.append(f"report source hash not in current manifest/files: {h}")
                elif h not in current_set:
                    source_fresh = False
                    errors.append(f"report source hash stale: {h}")

    ok = not errors and source_fresh
    return {
        "ok": ok,
        "errors": errors,
        "source_fresh": source_fresh,
        "hash_checks": hash_checks,
        "declared_geometry_equivalence_verified": declared_geometry,
        "declared_correction_verified": declared_correction,
        "trusted_geometry_equivalence_verified": False,
        "trusted_correction_verified": False,
        "note": (
            "JSON geometry_equivalence_verified/correction_verified are declarations only; "
            "they do not raise trust or permissions."
        ),
    }
