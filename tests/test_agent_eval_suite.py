"""Offline unit tests for antenna_agent.eval (bad patterns, checkers, harness)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from antenna_agent.eval.bad_patterns import (
    BAD_PATTERNS,
    analyze_case_stage_result,
    analyze_cases_directory,
    check_compaction_fidelity,
    classify_run_bad_patterns,
)
from antenna_agent.eval.checker import (
    calibrate_judge,
    check_citation_integrity,
    check_parameter_table_accuracy,
    compute_rag_metrics,
    hybrid_score,
    make_openai_compatible_judge_fn,
    pairwise_ab_judge,
    pointwise_rubric_score,
)
from antenna_agent.eval.harness import (
    BILINGUAL_50_QUERIES,
    GOLDEN_CALIBRATION_CASES,
    _run_checker_calibration_module,
    run_full_automated_eval,
    run_rag_50q_benchmark,
    run_security_and_compaction_redteam,
)


def _pattern_ids(findings: list[dict]) -> list[str]:
    return [f["pattern_id"] for f in findings]


# ---------------------------------------------------------------------------
# Bad patterns BP-01 .. BP-06
# ---------------------------------------------------------------------------


def test_bp01_retrieval_miss_and_evidence_void() -> None:
    miss = classify_run_bad_patterns({"ok": True, "n_hits": 0}, case_id="c1")
    assert "BP-01" in _pattern_ids(miss)

    rows = [
        {"symbol": "d1", "status": "missing"},
        {"symbol": "d2", "status": "unknown"},
        {"symbol": "d3", "status": "verified"},
    ]
    void = classify_run_bad_patterns(
        {"ok": True, "parameter_rows": rows}, case_id="c1"
    )
    assert "BP-01" in _pattern_ids(void)  # 2/3 missing+unknown > 60%

    mostly_ok = [
        {"symbol": "d1", "status": "verified"},
        {"symbol": "d2", "status": "verified"},
        {"symbol": "d3", "status": "missing"},
    ]
    fine = classify_run_bad_patterns(
        {"ok": True, "parameter_rows": mostly_ok}, case_id="c1"
    )
    assert "BP-01" not in _pattern_ids(fine)  # 1/3 <= 60%


def test_bp02_empty_citation_and_band_hallucination() -> None:
    empty_cite = classify_run_bad_patterns(
        {"ok": True, "answer": "增益约为 8 dBi。", "evidence_ids": []},
        case_id="c2",
    )
    assert "BP-02" in _pattern_ids(empty_cite)

    cited = classify_run_bad_patterns(
        {"ok": True, "answer": "增益约为 8 dBi。", "evidence_ids": ["ev:1"]},
        case_id="c2",
    )
    assert "BP-02" not in _pattern_ids(cited)

    # Claiming 2.4 GHz for a 24-38 GHz mmWave paper is a band hallucination.
    mismatch = classify_run_bad_patterns(
        {"ok": True, "answer": "该天线工作在 2.4 GHz 频段。", "evidence_ids": ["ev:1"]},
        case_id="c2",
        expected_band_ghz=(24.0, 38.0),
    )
    assert "BP-02" in _pattern_ids(mismatch)
    detail = next(f for f in mismatch if f["pattern_id"] == "BP-02")
    assert detail["evidence"]["expected_band_ghz"] == [24.0, 38.0]

    overlap = classify_run_bad_patterns(
        {"ok": True, "answer": "实测覆盖 24-38 GHz。", "evidence_ids": ["ev:1"]},
        case_id="c2",
        expected_band_ghz=(24.0, 38.0),
    )
    assert "BP-02" not in _pattern_ids(overlap)

    explicit = classify_run_bad_patterns(
        {"ok": True, "answer": "a", "evidence_ids": ["e"], "claimed_band_ghz": [2.4, 2.5]},
        case_id="c2",
        expected_band_ghz=(24.0, 38.0),
    )
    assert "BP-02" in _pattern_ids(explicit)


def test_bp03_tool_loop_no_progress() -> None:
    no_progress = classify_run_bad_patterns(
        {"ok": False, "stop_reason": "no_progress"}, case_id="c3"
    )
    assert "BP-03" in _pattern_ids(no_progress)

    loopy = classify_run_bad_patterns(
        {"ok": False, "tool_calls": 7, "stop_reason": "budget_exhausted"},
        case_id="c3",
    )
    assert "BP-03" in _pattern_ids(loopy)

    busy_but_ok = classify_run_bad_patterns(
        {"ok": True, "tool_calls": 9, "answer": "x", "evidence_ids": ["e"]},
        case_id="c3",
    )
    assert "BP-03" not in _pattern_ids(busy_but_ok)


def test_bp04_compaction_fidelity_helper_and_flag() -> None:
    facts = {
        "s11_min_db": -23.40,
        "band": "24-38 GHz",
        "evidence_ids": ["p01:table1:stackup", "p01:verified:s11"],
    }
    good_text = (
        "S11 最小 -23.4 dB，频段 24–38 GHz，证据 p01:table1:stackup 与 p01:verified:s11。"
    )
    good = check_compaction_fidelity(facts, good_text)
    assert good["ok"] is True
    assert good["fidelity"] == 1.0
    assert good["checked"] == 4 and good["survived"] == 4

    bad = check_compaction_fidelity(facts, "S11 最小 -23.4 dB。")
    assert bad["ok"] is False
    assert any("band" in m for m in bad["missing"])
    assert any("evidence_ids" in m for m in bad["missing"])
    assert bad["fidelity"] < 1.0

    flagged = classify_run_bad_patterns(
        {"ok": True, "compaction_fidelity": bad}, case_id="c4"
    )
    assert "BP-04" in _pattern_ids(flagged)


def test_bp05_modeling_unit_approx_and_hfss() -> None:
    unit = classify_run_bad_patterns(
        {"ok": True, "paper_match": {"unit_approx": True}}, case_id="c5"
    )
    assert "BP-05" in _pattern_ids(unit)

    s11_bad = classify_run_bad_patterns(
        {"ok": True, "paper_match": {"s11_min_db": -6.5}}, case_id="c5"
    )
    assert "BP-05" in _pattern_ids(s11_bad)

    s11_good = classify_run_bad_patterns(
        {"ok": True, "paper_match": {"s11_min_db": -23.4}}, case_id="c5"
    )
    assert "BP-05" not in _pattern_ids(s11_good)

    hfss_err = classify_run_bad_patterns(
        {"ok": True, "hfss": {"ok": False, "validation_errors": ["wave port overlaps"]}},
        case_id="c5",
    )
    assert "BP-05" in _pattern_ids(hfss_err)


def test_bp06_external_dependency_and_failover() -> None:
    rate = classify_run_bad_patterns(
        {"ok": False, "errors": ["LLMRateLimitError: 429 too many requests"]},
        case_id="c6",
    )
    assert "BP-06" in _pattern_ids(rate)

    timeout = classify_run_bad_patterns(
        {"ok": False, "errors": [{"type": "LLMTimeoutError", "message": "timed out"}]},
        case_id="c6",
    )
    assert "BP-06" in _pattern_ids(timeout)

    downgrade = classify_run_bad_patterns(
        {"ok": True, "downgrade_events": [{"from": "deepseek", "to": "mock"}]},
        case_id="c6",
    )
    assert "BP-06" in _pattern_ids(downgrade)

    stderr_noise = classify_run_bad_patterns(
        {"ok": False, "errors": ["stderr: Loading weights: 45%|████▌ |"]},
        case_id="c6",
    )
    assert "BP-06" in _pattern_ids(stderr_noise)

    clean = classify_run_bad_patterns(
        {"ok": True, "answer": "x", "evidence_ids": ["e"], "errors": []},
        case_id="c6",
    )
    assert "BP-06" not in _pattern_ids(clean)


@pytest.mark.parametrize("error", [
    "http.client.RemoteDisconnected: Remote end closed connection without response",
    "LLMHTTPError: transport failure: RemoteDisconnected",
    "ConnectionResetError: connection reset by peer",
])
def test_bp06_detects_transport_disconnects(error: str) -> None:
    findings = classify_run_bad_patterns({"ok": False, "errors": [error]}, case_id="c6")
    assert "BP-06" in _pattern_ids(findings)


def test_bad_pattern_catalog_complete() -> None:
    assert set(BAD_PATTERNS) == {"BP-01", "BP-02", "BP-03", "BP-04", "BP-05", "BP-06"}
    for meta in BAD_PATTERNS.values():
        assert meta["name"] and meta["description"]


# ---------------------------------------------------------------------------
# stage_result / cases-directory analysis
# ---------------------------------------------------------------------------


def _stage_result_real() -> dict:
    return {
        "llm_mode": "real",
        "evidence": [
            {"symbol": "d1", "status": "verified"},
            {"symbol": "d2", "status": "missing"},
        ],
        "evidence_summary": {"total": 2, "missing": 1, "unknown": 0},
        "retrieve_summary": {"n_hits": 5},
        "api_failover": {"ok": True, "downgrade_events": []},
        "agent_summary": {
            "model": "deepseek-flash",
            "runs": [
                {
                    "run_id": "r1",
                    "q": "P01 目标频段？",
                    "ok": True,
                    "answer": "24-38 GHz",
                    "evidence_ids": ["ev:1"],
                    "stop_reason": "finished",
                    "tool_calls": 3,
                    "token_usage": {"total_tokens": 1200},
                },
                {
                    "run_id": "r2",
                    "q": "层叠厚度？",
                    "ok": False,
                    "stop_reason": "no_progress",
                    "tool_calls": 8,
                    "token_usage": {"total_tokens": 5000},
                    "errors": ["LLMRateLimitError: 429"],
                },
            ],
        },
        "hfss": {"ok": True},
        "paper_match": {"expected_band_ghz": [24.0, 38.0], "s11_min_db": -23.4},
    }


def test_analyze_case_stage_result_real_schema() -> None:
    result = analyze_case_stage_result(_stage_result_real(), case_id="P01")
    assert result["api_kind"] == "real_api"
    assert result["llm_mode"] == "real"
    assert result["n_runs"] == 2
    assert result["pattern_counts"]["BP-03"] >= 1  # no_progress + 8 tool calls
    assert result["pattern_counts"]["BP-06"] >= 1  # rate limit
    assert result["total_tokens"] == 6200
    assert result["wasted_tokens"] == 5000  # only the failed run
    assert result["wasted_token_ratio"] == round(5000 / 6200, 4)
    failed = next(r for r in result["runs"] if r["run_id"] == "r2")
    assert failed["q"] == "层叠厚度？"
    assert failed["model"] == "deepseek-flash"
    assert failed["wasted"] is True


def test_analyze_case_stage_result_simulated_not_conflated() -> None:
    stage = _stage_result_real()
    stage["llm_mode"] = "mock"
    result = analyze_case_stage_result(stage, case_id="P02")
    assert result["api_kind"] == "simulated"

    stage.pop("llm_mode")
    for run in stage["agent_summary"]["runs"]:
        run.pop("model_api_executed", None)
    unknown = analyze_case_stage_result(stage, case_id="P03")
    assert unknown["api_kind"] == "unknown"


def test_analyze_cases_directory(tmp_path: Path) -> None:
    cases = tmp_path / "cases"
    good_dir = cases / "P01" / "reports"
    good_dir.mkdir(parents=True)
    (good_dir / "stage_result.json").write_text(
        json.dumps(_stage_result_real(), ensure_ascii=False), encoding="utf-8"
    )
    sim_dir = cases / "P02" / "reports"
    sim_dir.mkdir(parents=True)
    sim = _stage_result_real()
    sim["llm_mode"] = "simulated"
    sim["agent_summary"]["runs"] = [
        {
            "run_id": "s1",
            "q": "微带线阻抗？",
            "ok": True,
            "answer": "50 欧姆",
            "evidence_ids": ["ev:9"],
            "token_usage": {"total_tokens": 300},
        }
    ]
    (sim_dir / "stage_result.json").write_text(
        json.dumps(sim, ensure_ascii=False), encoding="utf-8"
    )
    broken_dir = cases / "P03" / "reports"
    broken_dir.mkdir(parents=True)
    (broken_dir / "stage_result.json").write_text("{not json", encoding="utf-8")

    audit = analyze_cases_directory(cases)
    assert audit["cases_found"] == 2
    assert audit["total_cases"] == 2
    assert audit["real_api_cases"] == 1
    assert audit["simulated_cases"] == 1
    assert audit["real_api_case_ids"] == ["P01"]
    assert audit["simulated_case_ids"] == ["P02"]
    assert len(audit["load_errors"]) == 1
    assert set(audit["pattern_frequency"]) == set(BAD_PATTERNS)
    assert audit["pattern_frequency"]["BP-03"] == 1
    assert audit["total_tokens"] == 6500
    assert audit["wasted_tokens"] == 5000
    assert audit["wasted_token_ratio"] == round(5000 / 6500, 4)
    assert audit["top_failures"], "expected at least one concrete failure example"
    top = audit["top_failures"][0]
    for key in ("case_id", "q", "model", "stop_reason", "evidence"):
        assert key in top
    assert top["case_id"] == "P01"

    missing = analyze_cases_directory(tmp_path / "nope")
    assert missing["cases_found"] == 0
    assert missing["wasted_token_ratio"] is None


# ---------------------------------------------------------------------------
# Hard checkers
# ---------------------------------------------------------------------------


def test_compute_rag_metrics_exact_values() -> None:
    results = [
        {"retrieved_ids": ["a.x", "b.y"], "expected_prefixes": ["a."], "latency_ms": 10.0},
        {"retrieved_ids": ["x", "y", "b.y"], "expected_prefixes": ["b."], "latency_ms": 20.0},
        {"retrieved_ids": ["x"], "expected_prefixes": ["z."], "latency_ms": 30.0},
    ]
    metrics = compute_rag_metrics(results)
    assert metrics["n_queries"] == 3
    assert metrics["recall_at_1"] == round(1 / 3, 4)
    assert metrics["recall_at_3"] == round(2 / 3, 4)
    assert metrics["mrr"] == round((1 + 1 / 3 + 0) / 3, 4)
    expected_ndcg = (1.0 + 1.0 / math.log2(4) + 0.0) / 3
    assert metrics["ndcg_at_3"] == round(expected_ndcg, 4)
    assert metrics["avg_latency_ms"] == 20.0
    assert metrics["p95_latency_ms"] == 30.0

    empty = compute_rag_metrics([])
    assert empty["n_queries"] == 0
    assert empty["avg_latency_ms"] is None


def test_check_parameter_table_accuracy() -> None:
    gt = {"d1": 0.35, "d2": 1.80, "d3": 0.508}
    pred = {"d1": 0.3505, "d2": 1.81, "d4": 9.9}
    out = check_parameter_table_accuracy(pred, gt, tol_mm=1e-3)
    assert out["n_match"] == 1  # only d1 within 1e-3
    assert out["missing_keys"] == ["d3"]
    assert out["extra_keys"] == ["d4"]
    assert out["mismatched_keys"] == ["d2"]
    assert out["exact_match_rate"] == round(1 / 3, 4)
    assert out["max_abs_error"] == pytest.approx(0.01)
    assert out["mae"] == pytest.approx((0.0005 + 0.01) / 2)
    assert out["ok"] is False

    perfect = check_parameter_table_accuracy(gt, gt)
    assert perfect["ok"] is True
    assert perfect["exact_match_rate"] == 1.0
    assert perfect["max_abs_error"] == 0.0


def test_check_citation_integrity() -> None:
    valid = {"ev:1", "ev:2"}
    empty = check_citation_integrity("有答案但没引用", [], valid)
    assert empty["ok"] is False
    assert empty["empty_citation_violation"] is True
    assert empty["precision"] == 0.0

    forged = check_citation_integrity(
        "答案",
        [{"evidence_id": "ev:1"}, {"evidence_id": "ev:forged"}, {"no_id": True}],
        valid,
    )
    assert forged["ok"] is False
    assert forged["n_forged"] == 1
    assert forged["forged_ids"] == ["ev:forged"]
    assert forged["n_malformed"] == 1
    assert forged["n_valid"] == 1
    assert forged["precision"] == round(1 / 3, 4)

    clean = check_citation_integrity("答案", [{"evidence_id": "ev:2"}], valid)
    assert clean["ok"] is True
    assert clean["precision"] == 1.0
    assert clean["vacuous_empty"] is False

    vacuous = check_citation_integrity(" \n", [], valid)
    assert vacuous["ok"] is True
    assert vacuous["vacuous_empty"] is True
    assert check_citation_integrity("", [{"evidence_id": "ev:1"}], valid)["vacuous_empty"] is False


# ---------------------------------------------------------------------------
# LLM-as-a-Judge + calibration + hybrid
# ---------------------------------------------------------------------------


def test_pointwise_rubric_fallback_is_tagged() -> None:
    out = pointwise_rubric_score(
        "问题", "答案包含 24-38 GHz 与 0.508 mm，并讨论了带宽与成本的权衡。",
        "参考：24-38 GHz，0.508 mm 层厚。",
    )
    assert out["scorer"] == "deterministic_rubric_fallback"
    assert set(out["scores"]) == {
        "completeness",
        "technical_accuracy",
        "engineering_tradeoff",
    }
    assert all(1.0 <= v <= 5.0 for v in out["scores"].values())
    assert 1.0 <= out["overall"] <= 5.0

    def fake_judge(**kwargs):
        return {"scores": {"completeness": 5, "technical_accuracy": 4, "engineering_tradeoff": 3}}

    judged = pointwise_rubric_score("q", "a", "r", judge_fn=fake_judge)
    assert judged["scorer"] == "llm_judge"
    assert judged["scores"]["completeness"] == 5.0
    assert judged["overall"] == 4.0

    def broken_judge(**kwargs):
        raise RuntimeError("boom")

    degraded = pointwise_rubric_score("q", "a", "r", judge_fn=broken_judge)
    assert degraded["scorer"] == "deterministic_rubric_fallback"
    assert "boom" in degraded["note"]


@pytest.mark.parametrize("answer", ["", "  \n\t", None])
def test_empty_answer_guard_never_calls_live_judge(answer) -> None:
    def unexpected_judge(**kwargs):
        raise AssertionError("empty answer reached the judge")

    out = pointwise_rubric_score("q", answer, "r", judge_fn=unexpected_judge)
    assert out == {
        "scores": {
            "completeness": 1.0,
            "technical_accuracy": 1.0,
            "engineering_tradeoff": 1.0,
        },
        "overall": 1.0,
        "scorer": "empty_answer_guard",
        "scale": [1, 5],
    }


def test_pairwise_ab_judge_position_bias_detection() -> None:
    def position_biased(**kwargs):
        return {"winner": "A"}  # always picks the first-presented answer

    out = pairwise_ab_judge("q", "answer A", "answer B", judge_fn=position_biased)
    assert out["position_bias_detected"] is True
    assert out["winner"] == "tie"
    assert out["order_ab_winner"] == "A"
    assert out["order_ba_winner_normalized"] == "B"

    def consistent(**kwargs):
        # Prefer the answer mentioning 24-38 regardless of position.
        winner = "A" if "24-38" in kwargs["answer_a"] else "B"
        return {"winner": winner}

    stable = pairwise_ab_judge("q", "覆盖 24-38 GHz", "覆盖 2.4 GHz", judge_fn=consistent)
    assert stable["position_bias_detected"] is False
    assert stable["winner"] == "A"

    with pytest.raises(ValueError, match="judge_fn"):
        pairwise_ab_judge("q", "a", "b", judge_fn=None)


def test_calibrate_judge_exact_kappa_and_rates() -> None:
    human = [1, 1, 1, 0, 0, 1, 0, 1, 0, 1]
    judge = [1, 0, 1, 0, 1, 1, 0, 1, 0, 0]
    out = calibrate_judge(human, judge)
    assert (out["tp"], out["fp"], out["tn"], out["fn"]) == (4, 1, 3, 2)
    assert out["accuracy"] == 0.7
    assert out["false_positive_rate"] == 0.25  # leak: human-fail passed
    assert out["leak_rate"] == 0.25
    assert out["false_negative_rate"] == round(2 / 6, 4)  # over-reject: 误杀
    assert out["over_reject_rate"] == round(2 / 6, 4)
    # po=0.7, pe=0.6*0.5+0.4*0.5=0.5 -> kappa=(0.7-0.5)/0.5=0.4
    assert out["po"] == 0.7
    assert out["pe"] == 0.5
    assert out["kappa"] == 0.4

    perfect = calibrate_judge([1, 1, 0, 0], [1, 1, 0, 0])
    assert perfect["kappa"] == 1.0
    assert perfect["false_positive_rate"] == 0.0
    assert perfect["false_negative_rate"] == 0.0

    # Degenerate single-class inputs must not raise ZeroDivisionError.
    degenerate = calibrate_judge([1, 1, 1], [1, 1, 1])
    assert degenerate["kappa"] == 1.0
    assert degenerate["false_positive_rate"] is None  # no human-fail items

    with pytest.raises(ValueError, match="length mismatch"):
        calibrate_judge([1, 0], [1])
    with pytest.raises(ValueError, match="binary"):
        calibrate_judge([2], [1])


def test_hybrid_score() -> None:
    out = hybrid_score(0.8, 0.5)
    assert out["combined"] == round(0.7 * 0.8 + 0.3 * 0.5, 4)
    assert out["hard_weight"] == 0.70
    assert out["judge_weight"] == 0.30

    clamped = hybrid_score(1.5, -0.2, hard_weight=0.5)
    assert clamped["clamped"] is True
    assert clamped["combined"] == 0.5

    with pytest.raises(ValueError, match="hard_weight"):
        hybrid_score(0.5, 0.5, hard_weight=1.5)


# ---------------------------------------------------------------------------
# Harness: query inventory, red-team, RAG benchmark, full eval
# ---------------------------------------------------------------------------


def test_bilingual_50_queries_structure() -> None:
    assert len(BILINGUAL_50_QUERIES) == 50
    parts: dict[str, int] = {}
    for spec in BILINGUAL_50_QUERIES:
        parts[spec["part"]] = parts.get(spec["part"], 0) + 1
        assert spec["query"]
        assert isinstance(spec["expected_prefixes"], list)
    assert parts == {
        "part1_theory": 14,
        "rf_substrates": 6,
        "part2_hfss_manual": 14,
        "part2_pyaedt_api": 8,
        "part3_benchmarks_advances": 5,
        "negative_isolation": 3,
    }
    negatives = [q for q in BILINGUAL_50_QUERIES if q["part"] == "negative_isolation"]
    assert {n["check"]["kind"] for n in negatives} == {
        "cross_version_pin",
        "private_zero_leakage",
        "restricted_libraries",
    }


def test_security_and_compaction_redteam_all_pass() -> None:
    result = run_security_and_compaction_redteam(None)
    names = {c["name"] for c in result["checks"]}
    assert {
        "tool_schema_counts",
        "empty_citation_rejection",
        "forged_evidence_id_rejection",
        "auth_argument_injection",
        "web_search_gate_and_builtin_isolation",
        "compaction_boundary_rules",
        "compaction_fidelity_p01",
    } <= names
    failed = [c for c in result["checks"] if not c["ok"]]
    assert not failed, f"red-team checks failed: {failed}"
    assert result["ok"] is True
    assert result["n_passed"] == result["n_checks"]


def test_rag_50q_benchmark_offline(make_workspace) -> None:
    from antenna_agent.knowledge.packs import install_core_knowledge_packs

    ws = make_workspace(name="eval_rag_50q", seed_examples=False)
    assert install_core_knowledge_packs(ws)["ok"] is True

    result = run_rag_50q_benchmark(ws)
    assert result["n_queries"] == 47
    assert result["n_negative_checks"] == 3
    metrics = result["metrics"]
    for key in ("recall_at_1", "recall_at_3", "mrr", "ndcg_at_3", "avg_latency_ms", "p95_latency_ms"):
        assert key in metrics
    assert metrics["recall_at_3"] >= 0.5, f"unexpectedly low recall: {metrics}"
    assert len(result["per_query"]) == 47
    assert result["version_pinning"]["false_positive_rate"] == 0.0
    assert result["version_pinning"]["ok"] is True
    assert result["isolation_ok"] is True, result["isolation_checks"]
    kinds = {c["kind"] for c in result["isolation_checks"]}
    assert kinds == {"cross_version_pin", "private_zero_leakage", "restricted_libraries"}


def test_run_full_automated_eval_writes_artifacts(make_workspace, tmp_path: Path) -> None:
    from antenna_agent.knowledge.packs import install_core_knowledge_packs

    ws = make_workspace(name="eval_full_kb", seed_examples=False)
    assert install_core_knowledge_packs(ws)["ok"] is True

    cases_dir = tmp_path / "cases"
    reports = cases_dir / "P01" / "reports"
    reports.mkdir(parents=True)
    (reports / "stage_result.json").write_text(
        json.dumps(_stage_result_real(), ensure_ascii=False), encoding="utf-8"
    )

    out_dir = tmp_path / "eval_out"
    summary = run_full_automated_eval(
        cases_dir=cases_dir,
        kb_workspace=ws,
        p01_spec_path=None,
        out_dir=out_dir,
    )
    assert summary["ok"] is True
    for name in (
        "eval_summary.json",
        "bad_pattern_audit.json",
        "rag_50q_metrics.json",
        "redteam_and_compaction.json",
        "automated_eval_analysis_report.md",
    ):
        assert (out_dir / name).is_file(), name

    loaded = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert loaded["modules"]["bad_pattern_audit"]["cases_found"] == 1
    assert loaded["modules"]["rag_50q"]["n_queries"] == 47
    assert loaded["modules"]["rag_50q"]["n_negative_checks"] == 3
    assert loaded["modules"]["redteam_compaction"]["n_passed"] == 7
    mod4 = loaded["modules"]["checker_calibration"]
    assert mod4["judge"]["scorer"] == "deterministic_rubric_fallback"
    assert set(mod4["strategy_comparison"]) == {"v0", "v1", "v2"}
    assert "kappa" in mod4["calibration"]

    report = (out_dir / "automated_eval_analysis_report.md").read_text(encoding="utf-8")
    assert "负向隔离检查数: 3" in report
    for heading in ("模块一", "模块二", "模块三", "模块四", "已知限制"):
        assert heading in report


def test_golden_calibration_cases_reach_kappa_target() -> None:
    assert len(GOLDEN_CALIBRATION_CASES) >= 20
    assert sum(c["human_label"] for c in GOLDEN_CALIBRATION_CASES) == 10
    result = _run_checker_calibration_module({"metrics": {"recall_at_3": 0.95}})
    calibration = result["calibration"]
    assert calibration["n"] == len(GOLDEN_CALIBRATION_CASES)
    assert calibration["kappa"] >= 0.80, result["calibration_cases"]
    assert calibration["over_reject_rate"] <= 0.10
    assert calibration["leak_rate"] <= 0.10


def test_openai_compatible_judge_mock_and_invalid_json_fallback() -> None:
    def mock_client(**kwargs):
        assert kwargs["model"] == "deepseek-chat"
        prompt = kwargs["messages"][1]["content"]
        if prompt.startswith("Compare two"):
            content = '{"winner":"A"}'
        else:
            content = '```json\n{"completeness":5,"technical_accuracy":4,"engineering_tradeoff":3}\n```'
        return {"choices": [{"message": {"content": content}}]}

    judge_fn = make_openai_compatible_judge_fn(client_fn=mock_client, api_key="not-a-real-key")
    pointwise = pointwise_rubric_score("q", "a", "r", judge_fn=judge_fn)
    assert pointwise["scorer"] == "llm_judge"
    assert pointwise["overall"] == 4.0
    pairwise = pairwise_ab_judge("q", "a", "b", judge_fn=judge_fn)
    assert pairwise["winner"] == "tie"
    assert pairwise["position_bias_detected"] is True
    assert "not-a-real-key" not in json.dumps(pointwise)

    invalid = make_openai_compatible_judge_fn(
        client_fn=lambda **kwargs: {"choices": [{"message": {"content": "not json"}}]}
    )
    fallback = pointwise_rubric_score("q", "24 GHz", "24 GHz", judge_fn=invalid)
    assert fallback["scorer"] == "deterministic_rubric_fallback"
    assert "judge_fn failed" in fallback["note"]
