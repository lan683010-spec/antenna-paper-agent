"""Phase 3 bilingual 30-query evaluation benchmark across all knowledge pillars."""

from __future__ import annotations

import pytest

from antenna_agent.knowledge.catalog_db import rebuild_catalog, search_catalog
from antenna_agent.knowledge.ieee_sync import sync_ieee_advances_to_workspace
from antenna_agent.knowledge.packs import install_core_knowledge_packs

# 30 representative bilingual CN/EN queries spanning:
# - Antenna textbooks & design formulas
# - RF substrate datasheets
# - ANSYS HFSS 2026.1 technical manual & verified playbooks
# - PyAEDT 1.8.0 introspected API & workflows
# - P01 Golden Benchmark
# - Verified IEEE/arXiv literature advances
BENCHMARK_CASES: list[tuple[str, set[str]]] = [
    # --- Part 1: Antenna Theory & Formulas (8) ---
    ("微带贴片谐振长度 有效介电常数", {"theory.antenna_design_cards"}),
    ("栅瓣判据 扫描角 最大阵元间距", {"theory.antenna_design_cards"}),
    ("扫描盲点 色散方程 表面波", {"theory.antenna_design_cards", "hfss.2026_1.technical_manual_core"}),
    ("同轴线 50欧姆 特性阻抗 半径比", {"theory.antenna_design_cards"}),
    ("磁电偶极子 宽带 互补辐射", {"theory.antenna_design_cards"}),
    ("Chu 极限 电小天线 Q值", {"theory.antenna_design_cards"}),
    ("波导截止频率 TE10", {"theory.antenna_design_cards"}),
    ("轴比 圆极化 3dB 带宽", {"theory.antenna_design_cards", "hfss.2026_1.technical_manual_core"}),
    # --- RF Materials / Substrates (4) ---
    ("Rogers RO4350B 损耗角正切 介电常数", {"materials.rf_substrates"}),
    ("RT/duroid 5880 permittivity loss tangent", {"materials.rf_substrates"}),
    ("RO4450F prepreg thickness", {"materials.rf_substrates"}),
    ("Astra MT77 LCP Glass TGV substrate", {"materials.rf_substrates"}),
    # --- Part 2A: HFSS 2026.1 Technical Manual & Playbooks (10) ---
    ("过孔与介质层相交报错 Material Override subtract", {"hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"}),
    ("gRPC 代理卡死 GRPC_ENABLE_HTTP_PROXY", {"hfss.2026_1.local_playbooks", "pyaedt.1_8.technical_manual_workflows"}),
    ("Wave Port 重归一化 Modes.Mode1.RenormImp", {"hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"}),
    ("Primary Secondary 周期边界 Floquet 端口", {"hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"}),
    ("Interpolating 与 Discrete 扫频选择", {"hfss.2026_1.local_playbooks", "hfss.2026_1.technical_manual_core"}),
    ("Driven Modal Driven Terminal Eigenmode solution type", {"hfss.2026_1.technical_manual_core"}),
    ("PML FE-BI Radiation Boundary clearance lambda/4", {"hfss.2026_1.technical_manual_core"}),
    ("Multi-Frequency Adaptive Meshing MaxDeltaS", {"hfss.2026_1.technical_manual_core"}),
    ("RealizedGain Infinite Sphere Ludwig-3 cross pol", {"hfss.2026_1.technical_manual_core", "pyaedt.1_8.technical_manual_workflows"}),
    ("FADDM Finite Array Domain Decomposition Active S", {"hfss.2026_1.technical_manual_core"}),
    # --- Part 2B: PyAEDT 1.8.0 API & Workflows (5) ---
    ("InsertFrequencySweep start_frequency stop_frequency", {"pyaedt.1_8.api_reference", "hfss.2026_1.local_playbooks", "pyaedt.1_8.technical_manual_workflows"}),
    ("get_expression_data NumPy truth value ambiguous", {"hfss.2026_1.local_playbooks", "pyaedt.1_8.technical_manual_workflows", "pyaedt.1_8.api_reference"}),
    ("Hfss.wave_port create_pec_cap", {"pyaedt.1_8.api_reference", "pyaedt.1_8.technical_manual_workflows"}),
    ("Hfss.lumped_port integration_line", {"pyaedt.1_8.api_reference", "pyaedt.1_8.technical_manual_workflows"}),
    ("export_touchstone insert_infinite_sphere", {"pyaedt.1_8.technical_manual_workflows", "pyaedt.1_8.api_reference"}),
    # --- Part 3: Benchmarks & Open Advances (3) ---
    ("P01_dual_pol_me_dipole_si isolation_min_db_in_band", {"benchmarks.p01_me_dipole_si"}),
    ("release_desktop orphan ansysedt PID terminate", {"hfss.2026_1.local_playbooks"}),
    ("Wide-Angle Scanning Linear Millimeter-Wave Phased Array", {"ieee.advances."}),
]


def _mock_arxiv(url: str, headers: dict[str, str], timeout: float) -> bytes:
    return (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<feed xmlns="http://www.w3.org/2005/Atom">'
        b"<entry>"
        b"<id>http://arxiv.org/abs/2504.99999v1</id>"
        b"<published>2025-04-20T00:00:00Z</published>"
        b"<title>Wide-Angle Scanning Linear Millimeter-Wave Phased Array with Decoupled ME Dipole</title>"
        b"<summary>A miniaturized decoupled magneto-electric dipole phased array for 28 GHz wide-angle scanning.</summary>"
        b"<author><name>K. Wang</name></author>"
        b"</entry></feed>"
    )


def test_bilingual_30_query_eval_benchmark(make_workspace):
    ws = make_workspace(name="p3_eval_bench", seed_examples=False)
    assert install_core_knowledge_packs(ws)["ok"] is True
    sync_res = sync_ieee_advances_to_workspace(
        ws,
        "millimeter-wave phased array",
        providers=["arxiv"],
        transport=_mock_arxiv,
    )
    assert sync_res["verified_open_count"] == 1
    assert rebuild_catalog(ws)["ok"] is True

    assert len(BENCHMARK_CASES) == 30
    hits_top3 = 0
    misses: list[tuple[str, list[str]]] = []
    for query, expected_prefixes in BENCHMARK_CASES:
        res = search_catalog(ws, query, top_k=3)
        assert res["ok"] is True, query
        got = [str(h["source_id"]) for h in res.get("hits") or []]
        matched = any(
            any(sid == exp or sid.startswith(exp) for exp in expected_prefixes)
            for sid in got
        )
        if matched:
            hits_top3 += 1
        else:
            misses.append((query, got))

    hit_rate = hits_top3 / len(BENCHMARK_CASES)
    assert hit_rate >= 0.90, f"Top-3 hit rate {hit_rate:.1%} < 90%; misses={misses}"
