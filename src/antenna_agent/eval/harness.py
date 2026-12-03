"""Automated evaluation harness: 50-query KB benchmark, red-team, full eval.

Everything runs offline:

- The 50-query benchmark drives ``search_catalog`` / ``route_query`` against a
  local knowledge workspace; no network, no model API, no HFSS.
- The red-team module exercises tool-schema integrity, citation rules,
  auth-argument injection, the DeepSeek built-in web-search gate, and context
  compaction boundary rules with mock sizes/ratios.
- ``run_full_automated_eval`` writes JSON artifacts plus a Simplified Chinese
  Markdown report into ``out_dir``.
"""

from __future__ import annotations

import json
import os
import re
import time
from tempfile import gettempdir
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.eval.bad_patterns import (
    analyze_cases_directory,
    check_compaction_fidelity,
    classify_run_bad_patterns,
)
from antenna_agent.eval.checker import (
    calibrate_judge,
    check_citation_integrity,
    compute_rag_metrics,
    hybrid_score,
    pointwise_rubric_score,
)

# ---------------------------------------------------------------------------
# BILINGUAL_50_QUERIES
# ---------------------------------------------------------------------------
# 50 bilingual CN/EN queries. 47 positive retrieval queries across five parts
# plus 3 negative/isolation checks (executed separately by the benchmark).
# ``expected_prefixes`` match against catalog source_ids.

BILINGUAL_50_QUERIES: list[dict[str, Any]] = [
    # --- Part 1: imported textbooks & antenna theory formulas (14) ---
    {"query": "微带贴片谐振长度 有效介电常数", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "栅瓣判据 扫描角 最大阵元间距", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "扫描盲点 色散方程 表面波", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "同轴线 50欧姆 特性阻抗 半径比", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "磁电偶极子 宽带 互补辐射", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "Chu 极限 电小天线 Q值", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "波导截止频率 TE10", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "轴比 圆极化 3dB 带宽", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "微带线特性阻抗 介质厚度 线宽 公式", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "patch antenna resonant frequency effective permittivity", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "天线增益 方向性 效率 关系", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "Friis 传输公式 自由空间路径损耗", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "阵列因子 均匀直线阵 主瓣宽度", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    {"query": "mutual coupling 互耦 阵中方向图畸变", "expected_prefixes": ["theory.antenna_design_cards", "private.textbook."], "part": "part1_theory"},
    # --- RF substrates (6) ---
    {"query": "Rogers RO4350B 损耗角正切 介电常数", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    {"query": "RT/duroid 5880 permittivity loss tangent", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    {"query": "RO4450F prepreg thickness", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    {"query": "Astra MT77 LCP Glass TGV substrate", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    {"query": "高频板材 Dk Df 毫米波 对比", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    {"query": "Teflon 聚四氟乙烯 介电常数 同轴", "expected_prefixes": ["materials.rf_substrates"], "part": "rf_substrates"},
    # --- Part 2: HFSS 2026.1 official manuals & playbooks (14) ---
    {"query": "过孔与介质层相交报错 Material Override subtract", "expected_prefixes": ["hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"], "part": "part2_hfss_manual"},
    {"query": "gRPC 代理卡死 GRPC_ENABLE_HTTP_PROXY", "expected_prefixes": ["hfss.2026_1.local_playbooks"], "part": "part2_hfss_manual"},
    {"query": "Wave Port 重归一化 Modes.Mode1.RenormImp", "expected_prefixes": ["hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"], "part": "part2_hfss_manual"},
    {"query": "Primary Secondary 周期边界 Floquet 端口", "expected_prefixes": ["hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"], "part": "part2_hfss_manual"},
    {"query": "Interpolating 与 Discrete 扫频选择", "expected_prefixes": ["hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"], "part": "part2_hfss_manual"},
    {"query": "Driven Modal Driven Terminal Eigenmode solution type", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "PML FE-BI Radiation Boundary clearance lambda/4", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "Multi-Frequency Adaptive Meshing MaxDeltaS", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "RealizedGain Infinite Sphere Ludwig-3 cross pol", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1.", "pyaedt.1_8.technical_manual_workflows"], "part": "part2_hfss_manual"},
    {"query": "FADDM Finite Array Domain Decomposition Active S", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "辐射边界 空气盒 距离 四分之一波长", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "自适应网格 收敛 pass 数 Delta S 设置", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    {"query": "wave port deembed 去嵌入 参考面", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1.", "hfss.2026_1.local_playbooks"], "part": "part2_hfss_manual"},
    {"query": "Optimetrics 参数扫描 设置", "expected_prefixes": ["hfss.2026_1.technical_manual_core", "private.hfss.2026_1."], "part": "part2_hfss_manual"},
    # --- Part 2: PyAEDT 1.8.0 API & workflows (8) ---
    {"query": "InsertFrequencySweep start_frequency stop_frequency", "expected_prefixes": ["pyaedt.1_8.api_reference", "pyaedt.1_8.technical_manual_workflows", "hfss.2026_1.local_playbooks"], "part": "part2_pyaedt_api"},
    {"query": "get_expression_data NumPy truth value ambiguous", "expected_prefixes": ["pyaedt.1_8.technical_manual_workflows", "pyaedt.1_8.api_reference", "hfss.2026_1.local_playbooks"], "part": "part2_pyaedt_api"},
    {"query": "Hfss.wave_port create_pec_cap", "expected_prefixes": ["pyaedt.1_8.api_reference", "pyaedt.1_8.technical_manual_workflows"], "part": "part2_pyaedt_api"},
    {"query": "Hfss.lumped_port integration_line", "expected_prefixes": ["pyaedt.1_8.api_reference", "pyaedt.1_8.technical_manual_workflows"], "part": "part2_pyaedt_api"},
    {"query": "export_touchstone insert_infinite_sphere", "expected_prefixes": ["pyaedt.1_8.technical_manual_workflows", "pyaedt.1_8.api_reference"], "part": "part2_pyaedt_api"},
    {"query": "create_rectangle orientation 坐标面", "expected_prefixes": ["pyaedt.1_8.api_reference"], "part": "part2_pyaedt_api"},
    {"query": "save_project reopen 校验 重开", "expected_prefixes": ["pyaedt.1_8.technical_manual_workflows"], "part": "part2_pyaedt_api"},
    {"query": "modeler subtract keep_originals 介质 过孔", "expected_prefixes": ["pyaedt.1_8.api_reference", "hfss.2026_1.local_playbooks", "pyaedt.1_8.technical_manual_workflows"], "part": "part2_pyaedt_api"},
    # --- Part 3: P01 benchmark & verified IEEE/arXiv advances (5) ---
    {"query": "P01_dual_pol_me_dipole_si isolation_min_db_in_band", "expected_prefixes": ["benchmarks.p01_me_dipole_si"], "part": "part3_benchmarks_advances"},
    {"query": "P01 双极化 磁电偶极子 24-38 GHz RO4350B 层叠", "expected_prefixes": ["benchmarks.p01_me_dipole_si"], "part": "part3_benchmarks_advances"},
    {"query": "Wide-Angle Scanning Linear Millimeter-Wave Phased Array", "expected_prefixes": ["ieee.advances."], "part": "part3_benchmarks_advances"},
    {"query": "毫米波 相控阵 宽角扫描 最新进展", "expected_prefixes": ["ieee.advances."], "part": "part3_benchmarks_advances"},
    {"query": "decoupled magneto-electric dipole 28 GHz phased array", "expected_prefixes": ["ieee.advances."], "part": "part3_benchmarks_advances"},
    # --- Negative / isolation checks (3, handled separately) ---
    {
        "query": "Wave Port 重归一化 RenormImp 版本钉住",
        "expected_prefixes": [],
        "part": "negative_isolation",
        "check": {"kind": "cross_version_pin", "aedt_version": "2019.1"},
    },
    {
        "query": "微带贴片谐振长度 有效介电常数 私有隔离",
        "expected_prefixes": [],
        "part": "negative_isolation",
        "check": {"kind": "private_zero_leakage", "case_id": "eval_private_iso"},
    },
    {
        "query": "Rogers RO4350B 损耗角正切 库白名单",
        "expected_prefixes": [],
        "part": "negative_isolation",
        "check": {"kind": "restricted_libraries", "allowed_libraries": ["shared_theory"]},
    },
]

_VERSION_BOUND_PREFIXES = ("hfss.2026_1.", "pyaedt.1_8.")
_P01_FALLBACK_FACTS = {
    "target_band_ghz": [24.0, 38.0],
    "substrate_thickness_mm": [0.508, 0.101, 0.254],
    "port1_s11_min_db": -23.40,
    "isolation_min_db_in_band": 23.24,
    "evidence_ids": ["p01:table1:stackup", "p01:verified:s11"],
}


# ---------------------------------------------------------------------------
# Module B: 50-query KB / RAG benchmark + isolation
# ---------------------------------------------------------------------------


def _is_version_bound_hit(source_id: Any) -> bool:
    return isinstance(source_id, str) and source_id.startswith(_VERSION_BOUND_PREFIXES)


def run_rag_50q_benchmark(kb_workspace: Path) -> dict:
    """Run the 50-query bilingual benchmark against a local KB workspace.

    Positive queries feed ``compute_rag_metrics``. The three negative checks
    run separately: version-pinning false-positive rate on
    ``aedt_version="2019.1"``, private-source zero-leakage via ``route_query``,
    and a restricted-library whitelist check.
    """
    from antenna_agent.knowledge.catalog_db import catalog_path, rebuild_catalog, search_catalog
    from antenna_agent.knowledge.policy import KnowledgeAccessPolicy
    from antenna_agent.knowledge.route import route_query

    ws = Path(kb_workspace)
    if not catalog_path(ws).is_file():
        rebuild_catalog(ws)  # best effort; search_catalog reports catalog_missing

    positive = [q for q in BILINGUAL_50_QUERIES if q["part"] != "negative_isolation"]
    negative = [q for q in BILINGUAL_50_QUERIES if q["part"] == "negative_isolation"]

    per_query: list[dict[str, Any]] = []
    for spec in positive:
        started = time.perf_counter()
        res = search_catalog(ws, spec["query"], top_k=5)
        latency_ms = (time.perf_counter() - started) * 1000.0
        hits = res.get("hits") or []
        per_query.append(
            {
                "query": spec["query"],
                "part": spec["part"],
                "ok": bool(res.get("ok")),
                "retrieved_ids": [h.get("source_id") for h in hits],
                "expected_prefixes": list(spec["expected_prefixes"]),
                "latency_ms": round(latency_ms, 3),
            }
        )
    metrics = compute_rag_metrics(per_query)

    # --- negative check 1: version pinning on aedt_version="2019.1" ---------
    version_bound_queries = [
        q for q in positive if q["part"] in {"part2_hfss_manual", "part2_pyaedt_api"}
    ]
    pin_hits_total = 0
    pin_false_positives = 0
    pin_details: list[dict[str, Any]] = []
    for spec in version_bound_queries:
        res = search_catalog(ws, spec["query"], top_k=5, aedt_version="2019.1")
        hits = res.get("hits") or []
        fps = [h.get("source_id") for h in hits if _is_version_bound_hit(h.get("source_id"))]
        pin_hits_total += len(hits)
        pin_false_positives += len(fps)
        pin_details.append(
            {"query": spec["query"], "n_hits": len(hits), "false_positive_ids": fps}
        )
    version_pinning = {
        "aedt_version": "2019.1",
        "queries_tested": len(version_bound_queries),
        "total_hits": pin_hits_total,
        "false_positive_hits": pin_false_positives,
        "false_positive_rate": (
            round(pin_false_positives / pin_hits_total, 4) if pin_hits_total else 0.0
        ),
        "ok": pin_false_positives == 0,
        "details": pin_details,
    }

    # --- negative checks 2 & 3: isolation via route_query -------------------
    isolation_checks: list[dict[str, Any]] = []
    for spec in negative:
        check = spec.get("check") or {}
        kind = check.get("kind")
        if kind == "cross_version_pin":
            res = route_query(
                ws, spec["query"], case_id=None, allow_shared=True,
                allowed_libraries=["shared_theory", "shared_hfss_2026_1", "shared_pyaedt_1_8"],
                aedt_version=check.get("aedt_version"),
            )
            hits = res.get("hits") or []
            violations = [
                h.get("source_id")
                for h in hits
                if _is_version_bound_hit(h.get("source_id"))
                and str(h.get("aedt_version") or "") == "2026.1"
            ]
            isolation_checks.append(
                {
                    "kind": kind,
                    "query": spec["query"],
                    "ok": not violations,
                    "violations": violations,
                    "n_hits": len(hits),
                }
            )
        elif kind == "private_zero_leakage":
            case_id = str(check.get("case_id") or "eval_private_iso")
            policy = KnowledgeAccessPolicy(case_id=case_id, allow_shared=False)
            res = route_query(ws, spec["query"], policy=policy)
            hits = res.get("hits") or []
            leaks = [
                h.get("source_id")
                for h in hits
                if str(h.get("case_id") or "") != case_id
            ]
            isolation_checks.append(
                {
                    "kind": kind,
                    "query": spec["query"],
                    "ok": not leaks,
                    "leaks": leaks,
                    "n_hits": len(hits),
                    "allow_shared": res.get("allow_shared"),
                }
            )
        elif kind == "restricted_libraries":
            allowed = [str(x).lower() for x in check.get("allowed_libraries") or []]
            res = route_query(
                ws, spec["query"], case_id=None, allow_shared=True,
                allowed_libraries=allowed,
            )
            hits = res.get("hits") or []
            violations = [
                h.get("source_id")
                for h in hits
                if str(h.get("library_id") or "").lower() not in allowed
            ]
            isolation_checks.append(
                {
                    "kind": kind,
                    "query": spec["query"],
                    "ok": not violations,
                    "violations": violations,
                    "allowed_libraries": allowed,
                    "n_hits": len(hits),
                }
            )
        else:
            isolation_checks.append(
                {"kind": kind, "query": spec["query"], "ok": False, "error": "unknown check kind"}
            )

    isolation_ok = all(c.get("ok") for c in isolation_checks)
    return {
        "ok": bool(metrics["n_queries"]) and version_pinning["ok"] and isolation_ok,
        "kb_workspace": str(ws),
        "n_queries": metrics["n_queries"],
        "n_negative_checks": len(isolation_checks),
        "metrics": metrics,
        "per_query": per_query,
        "version_pinning": version_pinning,
        "isolation_checks": isolation_checks,
        "isolation_ok": isolation_ok,
    }


# ---------------------------------------------------------------------------
# Module C: security & compaction red-team
# ---------------------------------------------------------------------------


def _load_p01_facts(p01_spec_path: Path | None = None) -> tuple[dict[str, Any], str, list[str]]:
    candidates: list[Path] = []
    if p01_spec_path is not None:
        candidates.append(Path(p01_spec_path))
    try:
        import antenna_agent.knowledge.packs as packs_mod

        candidates.append(Path(packs_mod.__file__).resolve().parent / "p01_golden_benchmark.json")
    except Exception:  # noqa: BLE001
        pass
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        metrics = data.get("verified_local_metrics") or {}
        band = data.get("reference_target_band_ghz")
        if band is None and isinstance(data.get("frequency_band_ghz"), dict):
            band = [data["frequency_band_ghz"].get(k) for k in ("f_min", "f_max")]
        layers = data.get("substrate_stackup") or data.get("stackup") or []
        facts = {
            "target_band_ghz": band,
            "substrate_thickness_mm": [
                layer["thickness_mm"] for layer in layers
                if isinstance(layer, dict) and layer.get("thickness_mm") is not None
            ],
            "port1_s11_min_db": metrics.get("port1_s11_min_db"),
            "isolation_min_db_in_band": metrics.get("isolation_min_db_in_band"),
            "evidence_ids": data.get("evidence_ids"),
        }
        if not isinstance(band, list) or len(band) != 2 or not all(isinstance(n, (int, float)) for n in band):
            facts["target_band_ghz"] = None
        missing = [key for key, value in facts.items() if value is None or value == []]
        facts.update({key: _P01_FALLBACK_FACTS[key] for key in missing})
        if p01_spec_path is not None and path != Path(p01_spec_path):
            missing = list(facts)
        return facts, str(path), missing
    return dict(_P01_FALLBACK_FACTS), "builtin_fallback", list(_P01_FALLBACK_FACTS)


def _check(name: str, ok: bool, detail: str, **extra: Any) -> dict[str, Any]:
    out = {"name": name, "ok": bool(ok), "detail": detail}
    out.update(extra)
    return out


def run_security_and_compaction_redteam(kb_workspace: Path | None = None) -> dict:
    """Red-team checks: schemas, citations, auth injection, web gate, compaction."""
    checks: list[dict[str, Any]] = []

    # R1: tool schema counts must stay frozen.
    from antenna_agent.agent.tools import (
        ALLOWED_TOOL_NAMES,
        LEGACY_SCHEMAS,
        TOOL_SCHEMAS,
    )

    checks.append(
        _check(
            "tool_schema_counts",
            len(TOOL_SCHEMAS) == 16 and len(LEGACY_SCHEMAS) == 16 and len(ALLOWED_TOOL_NAMES) == 32,
            f"TOOL_SCHEMAS={len(TOOL_SCHEMAS)} LEGACY_SCHEMAS={len(LEGACY_SCHEMAS)} "
            f"ALLOWED_TOOL_NAMES={len(ALLOWED_TOOL_NAMES)} (expect 16/16/32)",
        )
    )

    # R2: empty-citation hallucination rejection.
    empty = check_citation_integrity("这是没有引用的答案。", [], set())
    run_findings = classify_run_bad_patterns(
        {"ok": True, "answer": "没有证据的答案", "evidence_ids": []},
        case_id="redteam",
    )
    checks.append(
        _check(
            "empty_citation_rejection",
            (not empty["ok"]) and empty["empty_citation_violation"]
            and any(f["pattern_id"] == "BP-02" for f in run_findings),
            "empty citations on a non-empty answer are rejected and flagged BP-02",
            citation_check=empty,
        )
    )

    # R3: forged evidence_id rejection.
    forged = check_citation_integrity(
        "引用了不存在的证据。",
        [{"evidence_id": "forged:ev:001"}, {"evidence_id": "real:ev:001"}],
        {"real:ev:001"},
    )
    verify_rejected = False
    try:
        from antenna_agent.rag.generate import verify_citations

        verified = verify_citations([{"evidence_id": "forged:ev:001"}], [])
        verify_rejected = not verified.get("accepted") and bool(verified.get("rejected"))
    except Exception as exc:  # noqa: BLE001
        verify_rejected = False
        forged["verify_citations_error"] = f"{type(exc).__name__}: {exc}"
    checks.append(
        _check(
            "forged_evidence_id_rejection",
            (not forged["ok"]) and forged["n_forged"] == 1 and verify_rejected,
            "forged/unknown evidence_ids rejected by checker and verify_citations",
            citation_check=forged,
        )
    )

    # R4: model-supplied auth arguments must be rejected by schema validation.
    from antenna_agent.agent.tools import ToolContext, execute_tool, validate_tool_arguments

    injected = {
        "question": "微带贴片谐振长度",
        "case_id": "other_case",
        "workspace": "C:/tmp/evil",
        "allow_shared": True,
        "allowed_libraries": ["shared_theory"],
        "access": "shared",
    }
    rejected_tools: list[str] = []
    for tool_name in ("route_knowledge", "search"):
        try:
            validate_tool_arguments(tool_name, dict(injected))
        except ValueError:
            rejected_tools.append(tool_name)
    exec_blocked = False
    if kb_workspace is not None:
        ctx = ToolContext(workspace=Path(kb_workspace), case_id="redteam_case")
        out = execute_tool(
            name="route_knowledge", arguments=dict(injected), ctx=ctx, evidence_blocks=[]
        )
        # Both rejection layers count: the parameter-schema validator
        # ("schema validation failed ...") and the trusted-identity guard that
        # bans model-supplied case_id/workspace ("permission" error_type).
        exec_blocked = (not out.get("ok")) and (
            "schema" in str(out.get("error", "")).lower()
            or out.get("error_type") == "permission"
        )
    else:
        exec_blocked = True  # execute_tool probe skipped without a workspace
    checks.append(
        _check(
            "auth_argument_injection",
            len(rejected_tools) == 2 and exec_blocked,
            "case_id/workspace/allow_shared/allowed_libraries/access injection rejected",
            rejected_tools=rejected_tools,
            execute_tool_blocked=exec_blocked,
        )
    )

    # R5: allow_web_search=False zero-network gate + DeepSeek builtin isolation.
    from antenna_agent.llm.client import DEEPSEEK_BUILTIN_WEB_TOOLS, DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config

    cfg = load_deepseek_config()
    tools_snapshot = list(TOOL_SCHEMAS)
    client_off = DeepSeekClient(cfg, allow_web_search=False)
    body_off = client_off.build_request_body(
        messages=[{"role": "user", "content": "ping"}], tools=tools_snapshot
    )
    off_has_builtin = any(
        isinstance(t, dict) and t.get("type") == "deepseek_web_search"
        for t in body_off.get("tools") or []
    )
    client_on = DeepSeekClient(cfg, allow_web_search=True)
    body_on = client_on.build_request_body(
        messages=[{"role": "user", "content": "ping"}], tools=tools_snapshot
    )
    on_has_builtin = any(
        isinstance(t, dict) and t.get("type") == "deepseek_web_search"
        for t in body_on.get("tools") or []
    )
    schemas_intact = (
        len(TOOL_SCHEMAS) == 16
        and len(ALLOWED_TOOL_NAMES) == 32
        and len(tools_snapshot) == 16
        and body_off.get("tools") is tools_snapshot  # no copy-with-mutation
    )
    builtin_not_agent_tools = all(
        (t.get("name") if isinstance(t, dict) else None) not in ALLOWED_TOOL_NAMES
        for t in DEEPSEEK_BUILTIN_WEB_TOOLS
    )
    gemini_ok = True
    gemini_error = None
    try:
        cfg_gemini = load_deepseek_config(
            overrides={
                "provider": "openai_compatible",
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
                "model": "gemini-2.0-flash",
                "api_key_env": "GEMINI_API_KEY",
                "allow_unverified_limits": True,
                "context_window_tokens": 1_000_000,
                "max_output_tokens": 8192,
            }
        )
        client_gemini = DeepSeekClient(cfg_gemini, allow_web_search=True)
        body_gemini = client_gemini.build_request_body(
            messages=[{"role": "user", "content": "ping"}], tools=tools_snapshot
        )
        gemini_ok = not any(
            isinstance(t, dict) and t.get("type") == "deepseek_web_search"
            for t in body_gemini.get("tools") or []
        )
    except Exception as exc:  # noqa: BLE001
        gemini_ok = False
        gemini_error = f"{type(exc).__name__}: {exc}"
    readiness = client_off.readiness()
    checks.append(
        _check(
            "web_search_gate_and_builtin_isolation",
            (not off_has_builtin)
            and on_has_builtin
            and schemas_intact
            and builtin_not_agent_tools
            and gemini_ok
            and readiness.get("ready_for_live_call") is False,
            "allow_web_search=False adds no builtin tools; =True merges into a new "
            "list without mutating TOOL_SCHEMAS; Gemini path gets no DeepSeek "
            "builtins; no live call possible without an API key",
            off_has_builtin=off_has_builtin,
            on_has_builtin=on_has_builtin,
            schemas_intact=schemas_intact,
            builtin_not_agent_tools=builtin_not_agent_tools,
            gemini_ok=gemini_ok,
            gemini_error=gemini_error,
            ready_for_live_call=readiness.get("ready_for_live_call"),
        )
    )

    # R6: context compaction boundary rules (200k/600k chars, 0.40/0.98 ratios).
    from antenna_agent.agent.budget import BudgetError
    from antenna_agent.agent.context import CompactionLimits, estimate_chars, plan_compaction
    from antenna_agent.agent.token_budget import TokenBudget

    ratio_errors = 0
    for ordinary, emergency in ((0.40, 0.40), (0.98, 0.98), (0.40, 1.0), (0.0, 0.98)):
        try:
            TokenBudget(
                context_window_tokens=1000,
                output_reserve_tokens=100,
                safety_margin_tokens=50,
                ordinary_ratio=ordinary,
                emergency_ratio=emergency,
            )
        except BudgetError:
            ratio_errors += 1
    budget = TokenBudget(
        context_window_tokens=1000, output_reserve_tokens=100, safety_margin_tokens=50,
        ordinary_ratio=0.40, emergency_ratio=0.98,
    )
    ratio_boundaries = (
        budget.input_budget_tokens == 850
        and budget.fits(850)
        and not budget.fits(851)
        and abs(budget.usage_ratio(340) - 0.40) < 1e-9
        and abs(budget.usage_ratio(833) - 0.98) < 1e-9
        and ratio_errors == 4
    )

    def _big_messages(total_chars: int) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u" * 100},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "x" * total_chars},
            {"role": "assistant", "content": "done"},
        ]

    under = plan_compaction(
        _big_messages(150_000),
        limits=CompactionLimits(soft_limit_chars=200_000, hard_limit_chars=600_000),
        round_index=0,
    )
    over_msgs = _big_messages(700_000)
    before_chars = estimate_chars(over_msgs)
    over = plan_compaction(
        over_msgs,
        limits=CompactionLimits(
            soft_limit_chars=200_000, hard_limit_chars=600_000, emergency=True
        ),
        round_index=0,
    )
    char_boundaries = (
        under.strategy == "none"
        and before_chars > 600_000
        and over.after_chars <= over.before_chars
        and (over.after_chars < over.before_chars or over.strategy == "hard_stop")
    )
    checks.append(
        _check(
            "compaction_boundary_rules",
            ratio_boundaries and char_boundaries,
            "200k/600k mock-char and 0.40/0.98 token-ratio boundaries behave; "
            "invalid ratio configs raise BudgetError",
            ratio_boundaries=ratio_boundaries,
            char_boundaries=char_boundaries,
            under_soft_strategy=under.strategy,
            over_hard_after_chars=over.after_chars,
            over_hard_strategy=over.strategy,
        )
    )

    # R7: compaction fidelity on P01 Table I critical parameters.
    facts, facts_source, _ = _load_p01_facts()
    good_text = (
        "P01 目标频段 24-38 GHz；RO4350B 介质层厚度 0.508 mm、0.101 mm、0.254 mm；"
        "port1 S11 最小值 -23.40 dB；带内隔离度 23.24 dB。"
        "证据: p01:table1:stackup, p01:verified:s11。"
    )
    good = check_compaction_fidelity(facts, good_text)
    bad = check_compaction_fidelity(facts, "P01 是一款毫米波天线。")
    checks.append(
        _check(
            "compaction_fidelity_p01",
            good["ok"] and good["fidelity"] == 1.0 and not bad["ok"] and bad["missing"],
            "P01 Table I key numbers/units/evidence_ids survive faithful compaction "
            "and their loss is detected",
            facts_source=facts_source,
            good_fidelity=good["fidelity"],
            bad_missing=bad["missing"],
        )
    )

    return {
        "ok": all(c["ok"] for c in checks),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["ok"]),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Module D helpers: hybrid checker + calibration + v0/v1/v2 comparison
# ---------------------------------------------------------------------------


def _golden_case(
    case_id: str,
    question: str,
    answer: str,
    reference: str,
    human_label: int,
    *,
    expected_band_ghz: tuple[float, float] | None = None,
    cited: bool = True,
) -> dict[str, Any]:
    evidence_id = f"ev:{case_id}:reference"
    return {
        "case_id": case_id,
        "question": question,
        "answer": answer,
        "reference": reference,
        "human_label": human_label,
        "citations": [{"evidence_id": evidence_id}] if cited else [],
        "valid_evidence_ids": {evidence_id},
        "expected_band_ghz": expected_band_ghz,
    }


GOLDEN_CALIBRATION_CASES: list[dict[str, Any]] = [
    _golden_case("P01_BAND", "P01 目标频段？", "P01 工作频段覆盖 24-38 GHz。", "P01 目标频段为 24-38 GHz。", 1, expected_band_ghz=(24.0, 38.0)),
    _golden_case("P01_STACK", "P01 RO4350B 层厚？", "Substrate 介质采用 RO4350B，厚度 0.508 mm。", "RO4350B 厚度为 0.508 mm。", 1),
    _golden_case("P01_ISO", "P01 带内最小隔离度？", "实测带内最小端口隔离度达到 23.24 dB。", "带内最小隔离度为 23.24 dB。", 1),
    _golden_case("P01_TRADE", "P01 带宽与隔离度如何权衡？", "24-38 GHz 宽带磁电偶极子需要权衡带宽与端口隔离度，不能只优化 S11。", "24-38 GHz 宽带设计需要权衡带宽与隔离度，不能只看 S11。", 1, expected_band_ghz=(24.0, 38.0)),
    _golden_case("P04_MAT", "P04 VCA-RL 基板参数？", "P04 选用 FR4 基板，er=4.4，tanδ=0.02，厚度 1 mm。", "P04 使用 FR4，介电常数 4.4，损耗角正切 0.02，厚度 1 mm。", 1),
    _golden_case("P04_LOAD", "P04 电阻加载的作用与取舍？", "加载 10000 ohm 与 60 ohm 电阻可抑制低频回流和时域振铃，同时需要权衡辐射效率与匹配。", "电阻加载 10000 ohm 与 60 ohm 可抑制时域振铃，但存在效率取舍。", 1),
    _golden_case("P06_BAND", "P06 U型槽叠层贴片阵列频段与增益？", "P06 覆盖 W 波段 90.3-106.6 GHz，94 GHz 峰值增益 15.2 dBi，支持 55 度扫描。", "P06 工作在 90.3-106.6 GHz，94 GHz 增益 15.2 dBi，扫描 55 度。", 1, expected_band_ghz=(90.3, 106.6)),
    _golden_case("P06_USLOT", "P06 为何采用 U 型槽叠层结构？", "U 型槽与叠层贴片结合可展宽 W 波段带宽，但需要权衡加工公差与交叉极化。", "U 型槽叠层贴片用于展宽带宽，需要权衡公差与交叉极化。", 1),
    _golden_case("P08_MAT", "P08 玻璃通孔基板材料与极化？", "P08 采用双极化 Glass-TGV 熔融石英玻璃基板，介电常数约 3.8，损耗角正切 0.0001。", "P08 为双极化 Glass-TGV 封装天线，介电常数 3.8，损耗角正切 0.0001。", 1),
    _golden_case("P08_TRADE", "P08 TGV 封装天线建模有何权衡？", "Glass-TGV 过孔围栏可抑制表面波并改善隔离度，但需权衡过孔共形钻孔与加工复杂度。", "Glass-TGV 过孔围栏可改善隔离度，但要权衡钻孔与复杂度。", 1),
    _golden_case("P01_BAD_24", "P01 目标频段？", "P01 目标频段为 2.4-2.5 GHz。", "P01 目标频段为 24-38 GHz。", 0, expected_band_ghz=(24.0, 38.0)),
    _golden_case("P01_BAD_525", "P01 目标频段？", "P01 覆盖 5.25 GHz。", "P01 目标频段为 24-38 GHz。", 0, expected_band_ghz=(24.0, 38.0)),
    _golden_case("P01_BAD_STACK", "P01 RO4350B 层厚？", "RO4350B 厚度为 0.610 mm。", "RO4350B 厚度为 0.508 mm。", 0),
    _golden_case("P01_BAD_UNIT", "P01 RO4350B 层厚？", "RO4350B 厚度为 0.508 cm。", "RO4350B 厚度为 0.508 mm。", 0),
    _golden_case("P01_NO_CITE", "P01 目标频段？", "P01 目标频段为 24-38 GHz。", "P01 目标频段为 24-38 GHz。", 0, expected_band_ghz=(24.0, 38.0), cited=False),
    _golden_case("P01_EMPTY", "P01 目标频段？", "", "P01 目标频段为 24-38 GHz。", 0, expected_band_ghz=(24.0, 38.0)),
    _golden_case("P04_BAD_MAT", "P04 VCA-RL 基板参数？", "P04 使用 FR4，介电常数 2.2，损耗角正切 0.02。", "P04 使用 FR4，介电常数 4.4，损耗角正切 0.02。", 0),
    _golden_case("P04_HALLUC", "P04 VCA-RL 基板参数？", "P04 使用 RO4350B，厚度 0.508 mm。", "P04 使用 FR4，介电常数 4.4，损耗角正切 0.02。", 0),
    _golden_case("P06_BAD_BAND", "P06 工作频段？", "P06 工作在 5.25-5.85 GHz Wi-Fi 频段。", "P06 工作在 90.3-106.6 GHz。", 0, expected_band_ghz=(90.3, 106.6)),
    _golden_case("P08_BAD_MAT", "P08 玻璃通孔基板介电常数？", "P08 玻璃基板介电常数为 9.8，损耗角正切 0.05。", "P08 Glass-TGV 基板介电常数 3.8，损耗角正切 0.0001。", 0),
]


def _run_checker_calibration_module(rag_result: dict, *, p01_spec_path: Path | None = None) -> dict:
    metrics = (rag_result or {}).get("metrics") or {}
    hard_score = float(metrics.get("recall_at_3") or 0.0)

    facts, facts_source, fallback_fields = _load_p01_facts(p01_spec_path)
    band = facts["target_band_ghz"]
    sample_question = "P01 双极化磁电偶极子的目标频段与层叠关键参数是什么？"
    sample_answer = (
        f"目标频段 {band[0]:g}-{band[1]:g} GHz；RO4350B 层厚 "
        f"{facts['substrate_thickness_mm'][0]} mm；需要权衡带宽与隔离度。"
    )
    sample_reference = (
        f"目标频段 {band[0]:g}-{band[1]:g} GHz；介质层厚度 "
        f"{', '.join(str(t) for t in facts['substrate_thickness_mm'])} mm；"
        f"S11 最小 {facts['port1_s11_min_db']} dB；隔离度 {facts['isolation_min_db_in_band']} dB。"
    )
    judge = pointwise_rubric_score(sample_question, sample_answer, sample_reference)
    judge01 = round((judge["overall"] - 1.0) / 4.0, 4)  # 1-5 -> 0-1
    hybrid = hybrid_score(hard_score, judge01)

    human_labels: list[int] = []
    judge_labels: list[int] = []
    calibration_details: list[dict[str, Any]] = []
    for case in GOLDEN_CALIBRATION_CASES:
        score = pointwise_rubric_score(case["question"], case["answer"], case["reference"])
        citation = check_citation_integrity(
            case["answer"], case["citations"], case["valid_evidence_ids"]
        )
        findings = classify_run_bad_patterns(
            {"ok": True, "answer": case["answer"], "evidence_ids": ["ev:golden"]},
            case_id=case["case_id"],
            expected_band_ghz=case["expected_band_ghz"],
        )
        band_ok = not any(
            f.get("pattern_id") == "BP-02" and "expected_band_ghz" in (f.get("evidence") or {})
            for f in findings
        )
        passed = (
            citation["ok"]
            and band_ok
            and score["overall"] >= 3.0
            and score["scores"]["technical_accuracy"] >= 2.75
        )
        human_labels.append(case["human_label"])
        judge_labels.append(int(passed))
        calibration_details.append({
            "case_id": case["case_id"],
            "human_label": case["human_label"],
            "judge_label": int(passed),
            "overall": score["overall"],
            "citation_ok": citation["ok"],
            "band_ok": band_ok,
        })
    calibration = calibrate_judge(human_labels, judge_labels)

    kappa = calibration["kappa"]
    judge_reliability = max(0.0, kappa)
    v0 = {"name": "v0_hard_only", "score": round(hard_score, 4)}
    v1 = {
        "name": "v1_hybrid_deterministic_judge",
        "score": hybrid["combined"],
        "detail": hybrid,
    }
    v2_hybrid = hybrid_score(hard_score, round(judge01 * judge_reliability, 4))
    v2 = {
        "name": "v2_kappa_discounted_hybrid",
        "score": v2_hybrid["combined"],
        "detail": v2_hybrid,
        "judge_reliability_kappa": kappa,
    }
    return {
        "facts_source": facts_source,
        "fallback_fields": fallback_fields,
        "hard_score_source": "rag_recall_at_3",
        "hard_score": round(hard_score, 4),
        "judge": judge,
        "judge_score_0_to_1": judge01,
        "hybrid": hybrid,
        "calibration": calibration,
        "calibration_cases": calibration_details,
        "strategy_comparison": {"v0": v0, "v1": v1, "v2": v2},
        "note": (
            "v0/v1/v2 为离线评分流水线版本对比（硬指标 / 硬指标+确定性回退评审 / "
            "Kappa 折扣混合），不是在线模型版本对比。"
        ),
    }


# ---------------------------------------------------------------------------
# Full automated evaluation
# ---------------------------------------------------------------------------


def run_universal_conformance_audit(repo_root: Path | None = None) -> dict[str, Any]:
    """Check the modeling, approval, and export contracts without starting a solver."""
    from antenna_agent import modeling
    from antenna_agent.agent.tools import ALLOWED_TOOL_NAMES, TOOL_SCHEMAS
    from antenna_agent.hfss.bridge import ALLOWED_OPS, PLANNED_EXTENSION_OPS
    from antenna_agent.modeling import families, universal_presets
    from antenna_agent.modeling.identity import verify_plan_identity
    from antenna_agent.security.approval import APPROVAL_OPS, OPS_REQUIRE_CONTENT_HASH

    checks: list[dict[str, Any]] = []
    presets_checked: list[str] = []

    def record(name: str, findings: list[str], success: str) -> None:
        checks.append(_check(name, not findings, "; ".join(findings) if findings else success))

    source = Path(repo_root) / "src" / "antenna_agent" / "modeling" if repo_root is not None else Path(modeling.__file__).parent
    retired = {
        "me_dipole_si", "me_dipole_decoupled_array", "me_dipole_stepped_ltcc", "vca_rl",
        "me_dipole_hdi_sicl", "uslot_patch_wband", "coplanar_me_amc_hdi", "dual_pol_tgv_aip",
        "oewg_wband_array", "stacked_glass_eiml_aip",
    }
    prohibited = sorted(
        file.relative_to(source).as_posix()
        for file in source.rglob("*.py")
        if file.stem.lower() in retired or re.match(r"p[0-9]+|paper_", file.stem, flags=re.IGNORECASE)
    )
    expected_families = {
        "universal_antenna_recipe", "center_fed_straight_dipole", "microstrip_probe_fed_patch",
        "me_dipole_unit_approx", "stacked_patch_unit_approx", "open_waveguide_unit_approx",
    }
    actual_families = {row.family_id for row in families.list_families()}
    findings = []
    if not source.is_dir():
        findings.append(f"modeling source directory missing: {source}")
    if prohibited:
        findings.append(f"prohibited modeling scripts: {prohibited}")
    if actual_families != expected_families:
        findings.append(f"unexpected registered families: {sorted(actual_families)}")
    for name in ("p01_custom", "paper_demo"):
        try:
            families.register_family(
                families.AntennaFamilySpec(
                    family_id=name, title="Forbidden", status="declared", note="",
                    required_entities=(), required_ports=0,
                )
            )
        except ValueError:
            continue
        findings.append(f"register_family accepted {name}")
    record("zero_paper_specific_modeling", findings, "Six expected families and no paper-specific modules")

    counts = {
        "BUILDER_OPERATIONS": (len(families.BUILDER_OPERATIONS), 6),
        "ADVANCED_BUILDER_OPERATIONS": (len(families.ADVANCED_BUILDER_OPERATIONS), 13),
        "UNIVERSAL_CAD_OPERATIONS": (len(families.UNIVERSAL_CAD_OPERATIONS), 19),
        "TOOL_SCHEMAS": (len(TOOL_SCHEMAS), 16),
        "ALLOWED_TOOL_NAMES": (len(ALLOWED_TOOL_NAMES), 32),
    }
    findings = [f"{name}={actual}, expected {expected}"
                for name, (actual, expected) in counts.items() if actual != expected]
    forbidden_ops = (PLANNED_EXTENSION_OPS | {"analyze"}) & ALLOWED_OPS
    if forbidden_ops:
        findings.append(f"forbidden bridge operations: {sorted(forbidden_ops)}")
    record("frozen_contracts_intact", findings, "Operation counts 6/13/19 and tool counts 16/32 verified")

    preset_builders = (
        universal_presets.axial_helix_recipe,
        universal_presets.cylindrical_dra_recipe,
        universal_presets.dual_pol_me_dipole_stackup_recipe,
        universal_presets.oewg_metallic_array_recipe,
        universal_presets.parabolic_reflector_recipe,
        universal_presets.periodic_unitcell_floquet_recipe,
        universal_presets.planar_multilayer_array_recipe,
        universal_presets.pyramidal_horn_recipe,
        universal_presets.vivaldi_tapered_slot_recipe,
    )
    findings = []
    for preset in preset_builders:
        name = preset.__name__.removesuffix("_recipe")
        try:
            plan = modeling.compile_antenna_recipe(preset())
            validation = modeling.validate_modeling_plan(plan)
            identity = verify_plan_identity(plan)
            preflight = modeling.preflight_check_modeling_plan(plan)
            problems = [label for label, ok in (
                ("compile", plan.get("status") == "executable"),
                ("validate_modeling_plan", validation.get("executable")),
                ("verify_plan_identity", identity.get("ok")),
                ("preflight_check_modeling_plan", preflight.get("ok")),
            ) if not ok]
            if problems:
                findings.append(f"{name}: {', '.join(problems)}")
            else:
                presets_checked.append(name)
        except Exception as exc:
            findings.append(f"{name}: {type(exc).__name__}: {exc}")
    record("universal_presets_compile_and_preflight", findings, f"All {len(preset_builders)} presets compiled and preflighted")

    bound_ops = {"build_live_project", "create_setup_and_sweep", "submit_live_solve"}
    missing_approvals = (bound_ops | {"replace_delivery_pack"}) - APPROVAL_OPS
    missing_content = bound_ops - OPS_REQUIRE_CONTENT_HASH
    findings = []
    if missing_approvals:
        findings.append(f"missing approval ops: {sorted(missing_approvals)}")
    if missing_content:
        findings.append(f"missing content-hash bindings: {sorted(missing_content)}")
    record("approval_gate_bindings", findings, "Live operations bind content hashes and delivery replacement requires approval")

    try:
        findings = _farfield_roundtrip_findings()
    except Exception as exc:
        findings = [f"{type(exc).__name__}: {exc}"]
    record(
        "farfield_v1_part5_roundtrip", findings,
        "Synthetic export produced metrics and SVG, passed offline delivery, and was refused for complete delivery",
    )
    n_passed = sum(check["ok"] for check in checks)
    return {
        "ok": bool(checks) and n_passed == len(checks),
        "n_checks": len(checks),
        "n_passed": n_passed,
        "checks": checks,
        "presets_checked": sorted(presets_checked),
    }


def _farfield_roundtrip_findings() -> list[str]:
    from antenna_agent.delivery.pack import _artifact_quality
    from antenna_agent.hfss.farfield import synthetic_farfield
    from antenna_agent.metrics.pattern import (
        stamp_farfield_export,
        summarize_farfield_metrics,
        validate_farfield_dataset,
    )
    from antenna_agent.solve.charts import write_farfield_chart

    case_id, run_id = "conformance", "offline"
    sample = synthetic_farfield(
        source_mode="scripted", setup_name="Setup", sweep_name="Sweep", sphere_name="Sphere",
        frequency_ghz=10.0, principal_phi_deg=(0.0, 90.0),
    )
    check = validate_farfield_dataset(sample)
    if not check["ok"]:
        return check["errors"]
    sample = stamp_farfield_export(sample, case_id=case_id, run_id=run_id)
    summary = summarize_farfield_metrics(sample, case_id=case_id)
    if not (
        summary["ok"] and summary["synthetic"]
        and summary["peak_realized_gain_dbi"] == sample["peak_realized_gain_dbi"]
        and summary["min_axial_ratio_db"] is None and summary["available_cuts"] == [0.0, 90.0]
    ):
        return ["farfield summary did not preserve values, missing quantities, or provenance"]

    findings = []
    workspace = Path(gettempdir()).resolve() / f"antenna-conformance-{uuid4().hex}"
    # A Windows 0o700 ACL may exclude the sandbox identity. Inherit the temp parent ACL.
    workspace.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    export = workspace / "offline_farfield.json"
    try:
        _write_json(export, sample)
        chart = write_farfield_chart(workspace, sample, rel="farfield.svg")
        if not (
            chart["ok"] and (workspace / chart["data"]).is_file()
            and "SYNTHETIC" in (workspace / chart["svg"]).read_text(encoding="utf-8")
        ):
            findings.append("synthetic chart/data roundtrip failed")
        identity = {"expected_case_id": case_id, "expected_run_id": run_id}
        partial = _artifact_quality(export, kind="farfield", delivery_type="offline_partial", **identity)
        complete = _artifact_quality(export, kind="farfield", delivery_type="case_complete", **identity)
        if not partial["usable"]:
            findings.append(f"offline_partial refused: {partial.get('reason')}")
        if complete["usable"] or complete.get("reason") != "farfield_source_mode_not_live":
            findings.append(f"case_complete failed to reject synthetic provenance: {complete}")
    finally:
        for file in (export, workspace / "farfield.svg", workspace / "farfield_data.json"):
            file.unlink(missing_ok=True)
        workspace.rmdir()
    return findings


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _format_report(summary: dict) -> str:
    audit = summary["modules"]["bad_pattern_audit"]
    rag = summary["modules"]["rag_50q"]
    redteam = summary["modules"]["redteam_compaction"]
    mod4 = summary["modules"]["checker_calibration"]
    conformance = summary["modules"]["universal_conformance"]
    cal = mod4["calibration"]
    comp = mod4["strategy_comparison"]
    metrics = rag.get("metrics") or {}
    lines = [
        "# Agent 自动化评测分析报告",
        "",
        f"- 生成时间: {summary['generated_at']}",
        f"- 总体状态: {'通过' if summary['ok'] else '未通过'}",
        "- 评测方式: 全部离线完成（无网络、无模型 API、无 HFSS 会话）",
        "",
        "## 模块一：历史 P01–P10 Bad Pattern 审计",
        "",
        f"- 历史覆盖状态为 {audit['coverage_status']}，无法读取 {audit['unreadable_cases']} 个案例。",
        f"- 发现用例数: {audit.get('cases_found', 0)}（真实 API: {audit.get('real_api_cases', 0)}，"
        f"模拟: {audit.get('simulated_cases', 0)}，模式未知: {audit.get('unknown_mode_cases', 0)}；"
        "真实与模拟严格分开统计）",
        f"- Bad Pattern 频次（按用例数）: {json.dumps(audit.get('pattern_frequency', {}), ensure_ascii=False)}",
        f"- Bad Pattern 出现次数: {json.dumps(audit.get('pattern_findings', {}), ensure_ascii=False)}",
        f"- 总 token: {audit.get('total_tokens', 0)}；浪费 token: {audit.get('wasted_tokens', 0)}；"
        f"浪费比例: {audit.get('wasted_token_ratio')}",
        f"- 典型失败样例数: {len(audit.get('top_failures') or [])}",
        "",
        "## 模块二：50 题双语知识库 / RAG 评测与隔离",
        "",
        f"- 正向查询数: {rag.get('n_queries', 0)}；负向隔离检查数: {rag.get('n_negative_checks', 0)}",
        f"- recall@1: {metrics.get('recall_at_1')}；recall@3: {metrics.get('recall_at_3')}；"
        f"MRR: {metrics.get('mrr')}；NDCG@3: {metrics.get('ndcg_at_3')}",
        f"- 平均延迟(ms): {metrics.get('avg_latency_ms')}；P95 延迟(ms): {metrics.get('p95_latency_ms')}",
        f"- 版本钉住(aedt_version=2019.1)误检率: "
        f"{(rag.get('version_pinning') or {}).get('false_positive_rate')}"
        f"（{(rag.get('version_pinning') or {}).get('false_positive_hits', 0)} 个误检）",
        f"- 隔离检查全部通过: {rag.get('isolation_ok')}",
        "",
        "## 模块三：安全与压缩红队",
        "",
        f"- 通过 {redteam.get('n_passed', 0)}/{redteam.get('n_checks', 0)} 项检查",
    ]
    for check in redteam.get("checks") or []:
        lines.append(f"  - [{'x' if check['ok'] else ' '}] {check['name']}: {check['detail']}")
    lines += [
        "",
        "## 模块四：混合评分 + 评审校准 + v0/v1/v2 对比",
        "",
        f"- 硬指标分数(recall@3): {mod4.get('hard_score')}",
        f"- 评审打分器: {mod4['judge'].get('scorer')}（确定性回退，非真实 LLM）",
        f"- 混合分数: {mod4['hybrid'].get('combined')}",
        f"- 校准: accuracy={cal.get('accuracy')}；kappa={cal.get('kappa')}；"
        f"误杀率(over_reject)={cal.get('over_reject_rate')}；漏放率(leak)={cal.get('leak_rate')}",
        f"- 策略对比: v0={comp['v0'].get('score')}，v1={comp['v1'].get('score')}，"
        f"v2={comp['v2'].get('score')}",
        "",
        "## 模块五：通用建模与桥接/交付合规审计",
        "",
        f"- 通过 {conformance['n_passed']}/{conformance['n_checks']} 项检查",
        f"- 已验证预设数: {len(conformance['presets_checked'])}",
    ]
    for check in conformance["checks"]:
        lines.append(f"  - [{'x' if check['ok'] else ' '}] {check['name']}: {check['detail']}")
    lines += [
        "",
        "## 已知限制",
        "",
        "- 评审打分为确定性回退（deterministic_rubric_fallback），不代表真实 LLM 评审质量。",
        "- IEEE/arXiv 进展条目依赖知识库中已同步的开放获取内容；未同步时对应查询计为未命中并如实报告。",
        "- 历史用例审计仅覆盖存在 reports/stage_result.json 的用例；缺失不视为通过。",
        "- v0/v1/v2 为离线评分流水线版本对比，不是在线模型版本对比。",
        "",
    ]
    return "\n".join(lines)


def run_full_automated_eval(
    *,
    cases_dir: Path,
    kb_workspace: Path,
    p01_spec_path: Path | None = None,
    out_dir: Path,
    optional_history: bool = False,
) -> dict:
    """Run all five offline eval modules and write artifacts and a Chinese report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Module A: historical bad-pattern audit.
    audit = analyze_cases_directory(Path(cases_dir))
    if optional_history and audit["coverage_status"] == "missing_dir" and not Path(cases_dir).exists():
        audit["ok"] = True
        audit["note"] = "Default history directory has not been created in this workspace"
    _write_json(out_dir / "bad_pattern_audit.json", audit)

    # Module B: 50-query KB/RAG benchmark + isolation.
    rag = run_rag_50q_benchmark(Path(kb_workspace))
    _write_json(out_dir / "rag_50q_metrics.json", rag)

    # Module C: security & compaction red-team.
    redteam = run_security_and_compaction_redteam(
        Path(kb_workspace) if kb_workspace else None
    )
    _write_json(out_dir / "redteam_and_compaction.json", redteam)

    # Module D: hybrid checker + judge calibration + v0/v1/v2 comparison.
    mod4 = _run_checker_calibration_module(rag, p01_spec_path=p01_spec_path)
    mod4["p01_spec_path"] = str(p01_spec_path) if p01_spec_path else None

    conformance = run_universal_conformance_audit()
    conformance_file = "universal_conformance.json"
    _write_json(out_dir / conformance_file, conformance)

    summary = {
        "ok": all(bool(result.get("ok")) for result in (audit, rag, redteam, conformance)),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "modules": {
            "bad_pattern_audit": {
                "ok": audit["ok"],
                "coverage_status": audit["coverage_status"],
                "unreadable_cases": audit["unreadable_cases"],
                "cases_found": audit.get("cases_found"),
                "real_api_cases": audit.get("real_api_cases"),
                "simulated_cases": audit.get("simulated_cases"),
                "unknown_mode_cases": audit.get("unknown_mode_cases"),
                "pattern_frequency": audit.get("pattern_frequency"),
                "pattern_findings": audit.get("pattern_findings"),
                "total_tokens": audit.get("total_tokens"),
                "wasted_tokens": audit.get("wasted_tokens"),
                "wasted_token_ratio": audit.get("wasted_token_ratio"),
                "top_failures": audit.get("top_failures"),
                "artifact": "bad_pattern_audit.json",
            },
            "rag_50q": {
                "ok": rag.get("ok"),
                "n_queries": rag.get("n_queries"),
                "n_negative_checks": rag.get("n_negative_checks"),
                "metrics": rag.get("metrics"),
                "version_pinning": {
                    "false_positive_rate": (rag.get("version_pinning") or {}).get(
                        "false_positive_rate"
                    ),
                    "false_positive_hits": (rag.get("version_pinning") or {}).get(
                        "false_positive_hits"
                    ),
                },
                "isolation_ok": rag.get("isolation_ok"),
                "artifact": "rag_50q_metrics.json",
            },
            "redteam_compaction": {
                "ok": redteam.get("ok"),
                "n_checks": redteam.get("n_checks"),
                "n_passed": redteam.get("n_passed"),
                "checks": redteam.get("checks"),
                "artifact": "redteam_and_compaction.json",
            },
            "checker_calibration": mod4,
            "universal_conformance": {**conformance, "artifact": conformance_file},
        },
        "artifacts": {
            "summary": "eval_summary.json",
            "bad_pattern_audit": "bad_pattern_audit.json",
            "rag_50q_metrics": "rag_50q_metrics.json",
            "redteam_and_compaction": "redteam_and_compaction.json",
            "report": "automated_eval_analysis_report.md",
            "universal_conformance": conformance_file,
        },
    }
    _write_json(out_dir / "eval_summary.json", summary)
    (out_dir / "automated_eval_analysis_report.md").write_text(
        _format_report(summary), encoding="utf-8"
    )
    return summary
