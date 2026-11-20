"""Chinese experiment reports with traceable hashes and explicit untested items."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import refuse_registered_inputs, write_new_json_file, write_new_text_file


def render_chinese_experiment_report(payload: dict[str, Any]) -> str:
    lines = [
        "# 实验结果对比报告",
        "",
        f"- 生成时间（UTC）：{payload.get('generated_at_utc')}",
        f"- case_id：`{payload.get('case_id')}`",
        f"- 执行模式：`{payload.get('source_mode')}`（Scripted/数学数据 ≠ 真实 HFSS 求解）",
        f"- 运行状态：`{payload.get('run_state')}`",
        f"- 数据 hash：`{payload.get('data_hash')}`",
        f"- 配置/运行身份：spec=`{payload.get('spec_hash')}` run=`{payload.get('run_id')}`",
        "",
        "## 指标与目标",
        "",
    ]
    target = payload.get("target") or {}
    lines.append(
        f"- 目标指标：`{target.get('metric')}` @ `{target.get('frequency')}` "
        f"{target.get('frequency_unit')} / 端口 `{target.get('port') or target.get('port_i')}`"
    )
    lines.append(f"- 参考阻抗：{target.get('reference_impedance_ohm')} Ω")
    lines.append(f"- 目标值(dB)：{target.get('target_value_db')}；容差：{target.get('tolerance_db')}")
    cmp_ = payload.get("comparison") or {}
    lines.append(f"- 候选值(dB)：{cmp_.get('candidate_value_db')}")
    lines.append(f"- 条件可比：{cmp_.get('comparable')}；达目标：{cmp_.get('meets_target')}")
    lines.append(f"- 相对基线改进(dB)：{cmp_.get('improvement_vs_baseline_db')}")
    if cmp_.get("gaps"):
        lines.append("- 缺口/不一致：")
        for g in cmp_["gaps"]:
            lines.append(f"  - {g}")
    lines.extend(
        [
            "",
            "## 疑点与替代解释",
            "",
        ]
    )
    for item in payload.get("doubts") or []:
        lines.append(f"- {item}")
    if not payload.get("doubts"):
        lines.append("- （无额外疑点条目）")
    lines.extend(
        [
            "",
            "## 未测项 / 下一项",
            "",
        ]
    )
    for item in payload.get("untested") or []:
        lines.append(f"- 未测：{item}")
    for item in payload.get("next_checks") or []:
        lines.append(f"- 下一步：{item}")
    lines.extend(
        [
            "",
            "## 前三组选择（索引）",
            "",
        ]
    )
    sel = payload.get("selection") or {}
    for row in sel.get("selected") or []:
        lines.append(
            f"- 第{row.get('rank')}名：`{row.get('candidate_id')}` = {row.get('value_db')} dB "
            f"（{row.get('reason')}，mode={row.get('source_mode')}）"
        )
    if sel.get("insufficient"):
        lines.append("- 不足三组：已如实记录。")
    if sel.get("tie_beyond_k"):
        lines.append(f"- 截断处同分未入选：{len(sel['tie_beyond_k'])} 条")
    lines.extend(
        [
            "",
            "## 声明",
            "",
            "- 求解结束、数值收敛、物理合理性、论文达标为分开判断。",
            "- 未知/缺失未填 0；优化增益不证明论文错误已证实。",
            "- 本报告若标注 scripted/mock，则**不是**真实仿真通过。",
            "",
        ]
    )
    return "\n".join(lines)


def write_experiment_outputs(
    workspace: Path,
    payload: dict[str, Any],
    *,
    json_rel: str,
    markdown_rel: str,
    protected_inputs: list[str] | None = None,
) -> dict[str, Any]:
    payload = dict(payload)
    payload.setdefault(
        "generated_at_utc",
        datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    )
    md = render_chinese_experiment_report(payload)
    payload["chinese_report_markdown"] = md
    jp = resolve_under_workspace(workspace, json_rel)
    mp = resolve_under_workspace(workspace, markdown_rel)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    if protected_inputs:
        refuse_registered_inputs(
            jp, *[resolve_under_workspace(workspace, p) for p in protected_inputs]
        )
        refuse_registered_inputs(
            mp, *[resolve_under_workspace(workspace, p) for p in protected_inputs]
        )
    from antenna_agent.paths import PathSafetyError, resolve_output_path

    def _alloc(rel: str) -> tuple[str, Path]:
        try:
            path = resolve_output_path(workspace, rel)
            return rel.replace("\\", "/"), path
        except PathSafetyError as exc:
            if "refusing to overwrite" not in str(exc):
                raise
            stem = Path(rel)
            for i in range(1, 1000):
                alt = str(stem.with_name(f"{stem.stem}.{i}{stem.suffix}")).replace("\\", "/")
                try:
                    path = resolve_output_path(workspace, alt)
                    return alt, path
                except PathSafetyError:
                    continue
            raise PathSafetyError(f"unable to allocate unique report path near {rel}")

    j_rel, jp2 = _alloc(json_rel)
    m_rel, mp2 = _alloc(markdown_rel)
    jp2.parent.mkdir(parents=True, exist_ok=True)
    mp2.parent.mkdir(parents=True, exist_ok=True)
    write_new_json_file(jp2, payload)
    write_new_text_file(mp2, md)
    return {"ok": True, "json": j_rel, "markdown": m_rel}
