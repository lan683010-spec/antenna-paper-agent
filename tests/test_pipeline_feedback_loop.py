"""76: controlled feedback loop stays single-pass unless explicitly enabled."""

from __future__ import annotations

from antenna_agent.pipeline.feedback_loop import run_feedback_loop
from antenna_agent.pipeline.mainline import _delegate_feedback_loop


def _runner(values):
    calls = {"n": 0}

    def _run(iteration, role, params, run_id):
        calls["n"] += 1
        return {
            "ok": True,
            "value_db": values[iteration - 1],
            "data_hash": f"hash-{iteration}",
            "hfss_solved": False,
            "board": "synthetic",
            "role": role,
            "run_id": run_id,
            "parameters": params,
        }

    return calls, _run


def test_three_rounds_stop_when_target_met(make_workspace):
    ws = make_workspace(name="fb_target", seed_examples=False)
    calls, runner = _runner([-8.0, -12.0, -21.0])

    def proposer(iteration, nominal, history):
        return {"length_mm": 10.0 + iteration}

    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "mode": "scripted",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 5,
                "patience": 3,
                "target_value_db": -20.0,
                "param_bounds": {"length_mm": [1.0, 30.0]},
            },
        },
        proposer=proposer,
        runner=runner,
    )
    assert report["stop_reason"] == "target_met"
    assert report["runner_calls"] == 3
    assert calls["n"] == 3
    assert report["rounds"][0]["role"] == "baseline"
    assert report["rounds"][0]["baseline_met"] is False
    assert report["rounds"][0]["data_hash"] == "hash-1"
    assert report["rounds"][-1]["role"] == "tuned_candidate"
    assert report["rounds"][-1]["tuned_met"] is True
    assert report["rounds"][-1]["data_hash"] == "hash-3"
    assert report["rounds"][-1]["drift_from_baseline"]["length_mm"]["absolute"] == 3.0
    assert report["paper_error_proven"] is False
    assert all(row["paper_error_proven"] is False for row in report["rounds"])
    assert report["hfss_solved"] is False
    evidence = ws / "reports/development/cases/LoopCase/parameter_evidence.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text('{"case_id":"LoopCase","rows":[]}\n', encoding="utf-8")
    before = evidence.read_bytes()
    again = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base2",
            "mode": "scripted",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 3,
                "patience": 3,
                "target_value_db": -20.0,
                "param_bounds": {"length_mm": [1.0, 30.0]},
            },
        },
        proposer=proposer,
        runner=runner,
    )
    assert again["stop_reason"] == "target_met"
    assert evidence.read_bytes() == before
    assert again["parameter_evidence_rewritten"] is False
    assert not (ws / "reports/development/cases/LoopCase/parameter_evidence.json").read_text(
        encoding="utf-8"
    ).startswith('{"case_id": "changed"')


def test_patience_stops_without_improvement(make_workspace):
    ws = make_workspace(name="fb_patience", seed_examples=False)
    _calls, runner = _runner([-5.0, -5.0, -4.0, -4.0])

    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 4,
                "patience": 2,
                "target_value_db": -20.0,
                "param_bounds": {"length_mm": [1.0, 30.0]},
            },
        },
        proposer=lambda iteration, nominal, history: {"length_mm": 11.0},
        runner=runner,
    )
    assert report["stop_reason"] == "patience_exhausted"
    assert report["iterations_run"] == 3
    assert report["paper_error_proven"] is False


def test_out_of_bounds_is_refused_without_clipping(make_workspace):
    ws = make_workspace(name="fb_bounds", seed_examples=False)
    calls, runner = _runner([-5.0, -5.0])
    seen = {}

    def proposer(iteration, nominal, history):
        seen["params"] = {"length_mm": 0.0}
        return seen["params"]

    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 3,
                "patience": 2,
                "param_bounds": {"length_mm": [1.0, 20.0]},
            },
        },
        proposer=proposer,
        runner=runner,
    )
    assert report["stop_reason"] == "bound_violation"
    assert calls["n"] == 1
    assert report["rounds"][-1]["sent_to_solver"] is False
    assert seen["params"]["length_mm"] == 0.0


def test_live_without_authorization_stops_before_runner(make_workspace):
    ws = make_workspace(name="fb_live", seed_examples=False)
    calls, runner = _runner([-5.0])
    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "mode": "live",
            "solve_authorized": False,
            "solve_policy": {"allow_live_analyze": False, "max_solve_attempts": 1},
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {"enabled": True, "max_iterations": 3, "patience": 2},
        },
        proposer=lambda iteration, nominal, history: {"length_mm": 11.0},
        runner=runner,
    )
    assert report["stop_reason"] == "live_unauthorized"
    assert calls["n"] == 0
    assert report["rounds"][0]["iteration"] == 1
    assert report["paper_error_proven"] is False
    assert report["hfss_solved"] is False


def test_live_approval_cannot_be_skipped(make_workspace):
    from antenna_agent.security.approval import set_approval_mode

    ws = make_workspace(name="fb_live_approval", seed_examples=False)
    set_approval_mode(ws, "balanced")
    calls, runner = _runner([-5.0, -6.0, -7.0])
    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "mode": "live",
            "solve_authorized": True,
            "solve_policy": {"allow_live_analyze": True, "max_solve_attempts": 3},
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {"enabled": True, "max_iterations": 3, "patience": 2},
        },
        proposer=lambda iteration, nominal, history: {"length_mm": 11.0},
        runner=runner,
    )
    assert report["stop_reason"] == "live_unauthorized"
    assert calls["n"] == 0
    assert report["hfss_solved"] is False
    assert report["paper_error_proven"] is False


def test_default_single_pass_does_not_enter_the_loop(tmp_path):
    assert _delegate_feedback_loop(tmp_path, {"case_id": "LoopCase", "run_id": "base"}) is None
    assert (
        _delegate_feedback_loop(
            tmp_path,
            {
                "case_id": "LoopCase",
                "run_id": "base",
                "feedback_loop": {"enabled": True, "max_iterations": 1},
            },
        )
        is None
    )


def test_default_runner_reads_real_pipeline_fields(monkeypatch, tmp_path):
    from antenna_agent.pipeline.feedback_loop import _pipeline_runner

    payloads = [
        {
            "ok": True,
            "hfss_solved": False,
            "status": "succeeded",
            "metric": {"value_db": -12.5, "ok": True},
            "comparison": {"candidate_value_db": -1.0},
            "artifacts": {"data_hash": "hash-from-artifacts"},
        },
        {
            "ok": True,
            "hfss_solved": False,
            "status": "succeeded",
            "metric": "reflection_db",
            "comparison": {"candidate_value_db": -18.0},
            "artifacts": {"data_hash": "hash-from-comparison"},
        },
    ]

    def _fake_pipeline(workspace, *, config=None, config_path=None, backend=None):
        return payloads.pop(0)

    monkeypatch.setattr(
        "antenna_agent.pipeline.mainline.run_production_pipeline",
        _fake_pipeline,
    )
    runner = _pipeline_runner(tmp_path, {"case_id": "LoopCase", "mode": "scripted", "run_id": "base"})
    first = runner(1, "baseline", {"length_mm": 10.0}, "base_iter1")
    second = runner(2, "tuned_candidate", {"length_mm": 11.0}, "base_iter2")
    assert first["value_db"] == -12.5
    assert first["data_hash"] == "hash-from-artifacts"
    assert second["value_db"] == -18.0
    assert second["data_hash"] == "hash-from-comparison"
    assert first["value_db"] is not None and first["data_hash"] is not None
    assert second["value_db"] is not None and second["data_hash"] is not None


def test_runner_failed_rounds_are_not_reported_ok(make_workspace):
    ws = make_workspace(name="fb_runner_failed", seed_examples=False)

    def _fail(iteration, role, params, run_id):
        return {"ok": False, "value_db": None, "error": "solve failed", "hfss_solved": False}

    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 2,
                "patience": 5,
                "target_value_db": -20.0,
                "param_bounds": {"length_mm": [1.0, 30.0]},
            },
        },
        proposer=lambda iteration, nominal, history: {"length_mm": 11.0},
        runner=_fail,
    )
    assert report["stop_reason"] == "max_iterations"
    assert all(row["status"] == "runner_failed" for row in report["rounds"])
    assert report["ok"] is False
    assert report["errors"]


def test_live_bound_violation_does_not_consume_approval(monkeypatch, make_workspace):
    from antenna_agent.hashing import sha256_json

    ws = make_workspace(name="fb_live_bounds", seed_examples=False)
    seen = []

    def _approval(op, *, workspace, target, content_hash=None, consume=True, **kwargs):
        seen.append({"op": op, "target": target, "content_hash": content_hash, "consume": consume})
        return {"ok": True, "skipped": "spy"}

    monkeypatch.setattr("antenna_agent.security.approval.require_approval", _approval)
    calls, runner = _runner([-8.0, -8.0])
    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "mode": "live",
            "solve_authorized": True,
            "solve_policy": {"allow_live_analyze": True, "max_solve_attempts": 3},
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 3,
                "patience": 2,
                "param_bounds": {"length_mm": [1.0, 20.0]},
            },
        },
        proposer=lambda iteration, nominal, history: {"length_mm": 0.0},
        runner=runner,
    )
    assert report["stop_reason"] == "bound_violation"
    assert calls["n"] == 1
    assert len(seen) == 1
    assert seen[0]["target"].endswith("/base_iter1_feedback_loop.json")
    assert seen[0]["content_hash"] == f"sha256:{sha256_json({'length_mm': 10.0})}"
    assert seen[0]["consume"] is True


def test_bool_is_rejected_and_both_evidence_files_stay_put(make_workspace):
    from antenna_agent.pipeline.feedback_loop import _as_float

    assert _as_float(True) is None
    assert _as_float(False) is None
    assert _as_float(1) == 1.0
    ws = make_workspace(name="fb_bool_evidence", seed_examples=False)
    root = ws / "reports" / "development" / "cases" / "LoopCase"
    root.mkdir(parents=True)
    original = root / "parameter_evidence.json"
    staged = root / "pipeline_parameter_evidence.json"
    original.write_text('{"rows":[]}\n', encoding="utf-8")
    staged.write_text('{"rows":[{"symbol":"L"}]}\n', encoding="utf-8")
    before = (original.read_bytes(), staged.read_bytes())
    calls, runner = _runner([-5.0])
    report = run_feedback_loop(
        ws,
        {
            "case_id": "LoopCase",
            "run_id": "base",
            "nominal_parameters": {"length_mm": 10.0},
            "feedback_loop": {
                "enabled": True,
                "max_iterations": 2,
                "patience": 2,
                "param_bounds": {"length_mm": [1.0, 30.0]},
            },
        },
        proposer=lambda iteration, nominal, history: {"length_mm": True},
        runner=runner,
    )
    assert report["stop_reason"] == "bound_violation"
    assert calls["n"] == 1
    assert "not a finite number" in report["rounds"][-1]["error"]
    assert (original.read_bytes(), staged.read_bytes()) == before
    assert report["parameter_evidence_rewritten"] is False
