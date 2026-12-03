"""Offline agent evaluation suite: bad patterns, checkers, harness."""

from antenna_agent.eval.bad_patterns import (
    BAD_PATTERNS,
    BP01,
    BP02,
    BP03,
    BP04,
    BP05,
    BP06,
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
    pairwise_ab_judge,
    pointwise_rubric_score,
)
from antenna_agent.eval.harness import (
    BILINGUAL_50_QUERIES,
    run_full_automated_eval,
    run_rag_50q_benchmark,
    run_security_and_compaction_redteam,
)

__all__ = [
    "BAD_PATTERNS",
    "BILINGUAL_50_QUERIES",
    "BP01",
    "BP02",
    "BP03",
    "BP04",
    "BP05",
    "BP06",
    "analyze_case_stage_result",
    "analyze_cases_directory",
    "calibrate_judge",
    "check_citation_integrity",
    "check_compaction_fidelity",
    "check_parameter_table_accuracy",
    "classify_run_bad_patterns",
    "compute_rag_metrics",
    "hybrid_score",
    "pairwise_ab_judge",
    "pointwise_rubric_score",
    "run_full_automated_eval",
    "run_rag_50q_benchmark",
    "run_security_and_compaction_redteam",
]
