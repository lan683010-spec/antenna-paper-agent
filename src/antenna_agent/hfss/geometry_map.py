"""Map paper symbols / engineering variables to readonly HFSS entities (no edits)."""

from __future__ import annotations

from typing import Any


def build_geometry_mapping_report(
    *,
    case_id: str,
    readonly_report: dict[str, Any],
    parameter_evidence: dict[str, Any] | None = None,
    target_symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Correlate variables/ports/entities without claiming geometric equivalence."""
    symbols = target_symbols or ["d1", "d2", "Xf"]
    variables = (readonly_report.get("variables") or {}).get("items") or {}
    entities = readonly_report.get("entities") or {}
    ports = readonly_report.get("ports") or {}
    materials = readonly_report.get("materials") or {}

    evidence_rows = {
        str(r.get("symbol")): r for r in (parameter_evidence or {}).get("rows") or []
    }

    symbol_maps: list[dict[str, Any]] = []
    for symbol in symbols:
        var_payload = variables.get(symbol)
        expression = None
        if isinstance(var_payload, dict):
            expression = var_payload.get("expression")
            entity_ref = var_payload.get("entity_ref", "unknown")
        elif var_payload is not None:
            expression = str(var_payload)
            entity_ref = "unknown"
        else:
            entity_ref = "missing_variable"

        paper_row = evidence_rows.get(symbol) or {}
        symbol_maps.append(
            {
                "symbol": symbol,
                "engineering_expression": expression,
                "entity_ref": entity_ref,
                "history_ops": "unknown",
                "dimension_field": "unknown",
                "paper_status": paper_row.get("status"),
                "paper_value": paper_row.get("value"),
                "paper_unit": paper_row.get("unit"),
                "same_name_not_evidence": True,
                "geometry_equivalence_verified": False,
                "needs_check": [
                    "Confirm which solid/edge/face the variable drives",
                    "Confirm figure reference points before any edit",
                ],
            }
        )

    port_items = ports.get("items") or []
    port_maps = []
    for item in port_items:
        port_maps.append(
            {
                "port_name": item.get("name") if isinstance(item, dict) else None,
                "type": item.get("type") if isinstance(item, dict) else None,
                "entity_ref": item.get("entity_ref", "unknown")
                if isinstance(item, dict)
                else "unknown",
                "face_or_sheet": "unknown",
                "position": item.get("position", "unknown")
                if isinstance(item, dict)
                else "unknown",
                "normal": "unknown",
                "array_element": "unknown",
                "note": "Name and count do not prove spatial ordering",
            }
        )

    return {
        "case_id": case_id,
        "schema_version": 1,
        "language": "zh-CN",
        "entities": entities,
        "materials": materials,
        "symbol_maps": symbol_maps,
        "port_maps": port_maps,
        "port_count": len(port_maps),
        "geometry_equivalence_verified": False,
        "correction_verified": False,
        "hfss_solved": False,
        "solve_authorized": False,
        "source_unchanged": readonly_report.get("source_unchanged"),
        "release": readonly_report.get("release"),
        "gaps": [
            "Figure reference points not auto-confirmed",
            "Variable→entity history may be unavailable via public API",
            "Port-to-element spatial order may remain unknown",
        ],
        "note": (
            "Readonly mapping only. Identical names/numbers ≠ geometric equivalence. "
            "No parameter updates and no solve in this report."
        ),
    }


def render_geometry_mapping_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# 案例 {report.get('case_id')} 几何/端口只读映射",
        "",
        "只读对照；**不**表示几何等价已验证，**不**授权改参或求解。",
        "",
        f"- geometry_equivalence_verified: `{report.get('geometry_equivalence_verified')}`",
        f"- port_count: `{report.get('port_count')}`",
        f"- source_unchanged: `{report.get('source_unchanged')}`",
        "",
        "## 符号映射",
        "",
        "| 符号 | 工程表达式 | 实体引用 | 论文状态 | 论文值 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report.get("symbol_maps") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("symbol")),
                    str(row.get("engineering_expression")),
                    str(row.get("entity_ref")),
                    str(row.get("paper_status")),
                    str(row.get("paper_value")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## 端口映射", ""])
    for port in report.get("port_maps") or []:
        lines.append(
            f"- `{port.get('port_name')}` type={port.get('type')} "
            f"entity_ref={port.get('entity_ref')} position={port.get('position')} "
            f"array_element={port.get('array_element')}"
        )
    lines.extend(["", "## 缺口", ""])
    for gap in report.get("gaps") or []:
        lines.append(f"- {gap}")
    lines.append("")
    lines.append(str(report.get("note") or ""))
    lines.append("")
    return "\n".join(lines)
