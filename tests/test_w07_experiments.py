"""W07-D: experiment compare, Chinese report, keep_top_k dry-run."""

from __future__ import annotations

from antenna_agent.experiments.compare import build_target_spec, compare_to_target
from antenna_agent.experiments.ranking import keep_top_k, selection_index_dry_run
from antenna_agent.experiments.report import write_experiment_outputs


def test_incomparable_conditions_not_ranked():
    target = build_target_spec(
        case_id="Demo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        reference_impedance_ohm=50.0,
        target_value_db=-10.0,
        tolerance_db=1.0,
    )
    cand = {
        "ok": True,
        "metric": "reflection_db",
        "port": "P1",
        "frequency": 12.0,
        "frequency_unit": "GHz",
        "value_db": -15.0,
        "reference_impedance_ohm": 50.0,
    }
    cmp_ = compare_to_target(
        target=target,
        candidate_metric=cand,
        candidate_id="c1",
        verified=True,
        run_state="succeeded",
    )
    assert cmp_["comparable"] is False
    assert cmp_["rankable"] is False


def test_keep_top_k_excludes_unknown_and_dry_run_deletes_nothing():
    rows = []
    for i, val in enumerate([-20.0, -18.0, -15.0, -12.0, None]):
        rows.append(
            {
                "case_id": "Demo",
                "metric": "reflection_db",
                "candidate_id": f"c{i}",
                "candidate_value_db": val,
                "verified": True,
                "comparable": True,
                "rankable": True,
                "run_state": "succeeded" if val is not None else "unknown",
                "source_mode": "scripted",
            }
        )
    rows.append(
        {
            "case_id": "Demo",
            "metric": "reflection_db",
            "candidate_id": "failed",
            "candidate_value_db": -30.0,
            "verified": True,
            "comparable": True,
            "run_state": "failed",
            "source_mode": "scripted",
        }
    )
    sel = keep_top_k(rows, case_id="Demo", metric="reflection_db", k=3, higher_is_better=False)
    ids = [s["candidate_id"] for s in sel["selected"]]
    assert ids == ["c0", "c1", "c2"]
    assert "failed" not in ids
    dry = selection_index_dry_run(sel, all_candidate_ids=[r["candidate_id"] for r in rows])
    assert dry["deleted"] == []
    assert dry["dry_run"] is True


def test_chinese_report_written(make_workspace):
    ws = make_workspace(name="w07_exp_rep", seed_examples=False)
    target = build_target_spec(
        case_id="EngineeringDemo",
        metric="reflection_db",
        frequency=10.0,
        port="P1",
        target_value_db=-10.0,
        tolerance_db=2.0,
    )
    cmp_ = compare_to_target(
        target=target,
        candidate_metric={
            "ok": True,
            "metric": "reflection_db",
            "port": "P1",
            "frequency": 10.0,
            "frequency_unit": "GHz",
            "value_db": -12.0,
            "reference_impedance_ohm": 50.0,
        },
        candidate_id="syn_1",
        source_mode="scripted",
        run_state="succeeded",
        verified=True,
    )
    sel = keep_top_k(
        [{**cmp_, "metric": "reflection_db", "verified": True, "rankable": True}],
        case_id="EngineeringDemo",
        metric="reflection_db",
        k=3,
    )
    written = write_experiment_outputs(
        ws,
        {
            "case_id": "EngineeringDemo",
            "source_mode": "scripted",
            "run_state": "succeeded",
            "data_hash": "abc",
            "spec_hash": "def",
            "run_id": "r1",
            "target": target,
            "comparison": cmp_,
            "selection": sel,
            "doubts": ["合成数据"],
            "untested": ["live Analyze"],
            "next_checks": ["准备真实基准 SolveSpec"],
        },
        json_rel="reports/development/cases/EngineeringDemo/w07_exp.json",
        markdown_rel="reports/development/cases/EngineeringDemo/w07_exp.md",
    )
    assert written["ok"]
    md = (ws / written["markdown"]).read_text(encoding="utf-8")
    assert "实验结果对比报告" in md
    assert "不是**真实仿真" in md or "不是" in md
