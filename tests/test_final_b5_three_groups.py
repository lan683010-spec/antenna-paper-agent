"""b5 three-group contract tests: proposal→action, MA/budget, delivery integrity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from antenna_agent.agent.run import _public_result
from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.hfss import _bridge_worker
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.metrics.touchstone import import_touchstone_ri
from antenna_agent.pipeline.mainline import run_production_pipeline
from antenna_agent.pipeline.proposal import (
    apply_variant_parameters_to_run_inputs,
    extract_structured_proposal,
)

REPO = Path(__file__).resolve().parents[1]


def test_b5a_public_result_preserves_proposal():
    p = {"case_id": "EngineeringDemo", "variants": [{"id": "a", "parameters": {"length_mm": 5}}]}
    public = _public_result(
        {"status": "succeeded", "structured_proposal": p, "answer": "x"},
        thread_id="t1",
    )
    assert "structured_proposal" in public
    assert public["structured_proposal"]["variants"][0]["id"] == "a"
    extracted = extract_structured_proposal(
        case_id="EngineeringDemo", agent_report=public
    )
    assert extracted["ok"] is True

    public2 = _public_result(
        {
            "status": "succeeded",
            "answer": json.dumps({"proposal": p}, ensure_ascii=False),
        },
        thread_id="t2",
    )
    assert public2.get("structured_proposal", {}).get("variants")


def test_b5a_model_tool_proposal_changes_run_inputs(make_workspace):
    ws = make_workspace(name="b5a_tool", seed_examples=True)
    variants_a = [{"id": "va", "parameters": {"length_mm": 5.0, "frequencies_ghz": [8.0]}}]
    variants_b = [{"id": "vb", "parameters": {"length_mm": 9.0, "frequencies_ghz": [12.0]}}]

    # Tool contract without requiring langgraph persistence.
    from antenna_agent.agent.tools import ToolContext, execute_tool

    ctx = ToolContext(workspace=ws, case_id="EngineeringDemo")
    tool_out = execute_tool(
        name="submit_structured_proposal",
        arguments={
            "variants": variants_a,
            "notes": ["tool path"],
            "refuse_authorize_solve": True,
        },
        ctx=ctx,
        evidence_blocks=[],
    )
    assert tool_out["ok"] is True
    public_tool = _public_result(
        {
            "status": "succeeded",
            "action_results": {"k": tool_out},
            "structured_proposal": tool_out.get("structured_proposal"),
        },
        thread_id="tool-prop",
    )
    assert public_tool.get("structured_proposal")

    base = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    base["model"] = "same-model-name"
    # Proposal parameters must change run inputs even without a build stage.
    base["run_modeling_build"] = False
    cfg_a = dict(
        base,
        run_id="ra",
        structured_proposal={
            "case_id": "EngineeringDemo",
            "variants": variants_a,
            "notes": ["a"],
        },
    )
    cfg_b = dict(
        base,
        run_id="rb",
        structured_proposal={
            "case_id": "EngineeringDemo",
            "variants": variants_b,
            "notes": ["b"],
        },
    )
    out_a = run_production_pipeline(ws, config=cfg_a)
    out_b = run_production_pipeline(ws, config=cfg_b)
    assert out_a["ok"] and out_b["ok"]
    pa = out_a["artifacts"].get("proposal_run_parameters") or {}
    pb = out_b["artifacts"].get("proposal_run_parameters") or {}
    assert pa.get("parameters_hash") != pb.get("parameters_hash")
    assert pa.get("run_parameters", {}).get("length_mm") == 5.0
    assert pb.get("run_parameters", {}).get("length_mm") == 9.0
    # Bundle notes / prepare consume different frequencies from proposal.
    assert pa.get("run_parameters", {}).get("frequencies_ghz") == [8.0]
    assert pb.get("run_parameters", {}).get("frequencies_ghz") == [12.0]


def test_b5a_illegal_and_unsupported_proposal_refused():
    bad_case = extract_structured_proposal(
        case_id="C01",
        cfg={"structured_proposal": {"case_id": "Other", "variants": [{"id": "x"}]}},
    )
    assert bad_case["ok"] is False
    bad_empty = extract_structured_proposal(
        case_id="C01",
        cfg={"structured_proposal": {"case_id": "C01"}},
    )
    assert bad_empty["ok"] is False
    bad_nan = extract_structured_proposal(
        case_id="C01",
        cfg={
            "structured_proposal": {
                "case_id": "C01",
                "variants": [{"id": "x", "parameters": {"length_mm": float("nan")}}],
            }
        },
    )
    assert bad_nan["ok"] is False


def test_b5a_variant_overlay_mutates_dimensions():
    proposal = extract_structured_proposal(
        case_id="EngineeringDemo",
        cfg={
            "structured_proposal": {
                "case_id": "EngineeringDemo",
                "variants": [
                    {
                        "id": "long",
                        "parameters": {
                            "arm_length": 42.0,
                            "frequencies_ghz": [9.5],
                            "design_name": "DipoleLong",
                        },
                    }
                ],
            }
        },
    )
    assert proposal["ok"]
    overlay = apply_variant_parameters_to_run_inputs(
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1"],
        frequencies_ghz=[10.0],
        proposal=proposal,
    )
    assert overlay["design_name"] == "DipoleLong"
    assert overlay["frequencies_ghz"] == [9.5]
    assert overlay["dimension_parameters"]["arm_length"] == 42.0


def test_b5b_ma_touchstone_and_budget_cores_nan():
    ma = import_touchstone_ri("# GHz S MA R 50\n10 0.2 0\n", n_ports=1)
    assert ma["s_ri"][0][0][0][0] == pytest.approx(0.2)
    ok_cores, err_cores = _bridge_worker._budget_ok(
        {"execute_analyze": True, "max_cores": 1}
    )
    assert ok_cores is False
    assert err_cores and "max_cores" in err_cores
    ok_nan, err_nan = _bridge_worker._budget_ok(
        {"execute_analyze": True, "run_budget_remaining": "NaN"}
    )
    assert ok_nan is False
    assert err_nan and ("non-finite" in err_nan or "invalid" in err_nan)
    ok_good, _ = _bridge_worker._budget_ok(
        {"execute_analyze": True, "max_solve_attempts": 2, "max_cores": 4}
    )
    assert ok_good is True


def test_b5b_live_backend_injected_sdk_ma_export():
    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="unused",
        injected_hfss=SimpleNamespace(),
        injected_pid=99,
    )
    assert be._owned is True

    def export_touchstone(setup, sweep, output_file):
        Path(output_file).write_text("# GHz S MA R 50\n10 0.5 90\n", encoding="utf-8")
        return output_file

    be._hfss = SimpleNamespace(export_touchstone=export_touchstone, odesign=object())
    out = be.export_sparams(port_order=["P1"], setup_name="S")
    assert out.get("ok") is True, out
    assert out["touchstone_source_format"] == "MA"
    re_v, im_v = out["s_ri"][0][0][0]
    assert re_v == pytest.approx(0.0, abs=1e-9)
    assert im_v == pytest.approx(0.5, abs=1e-9)


def test_b5c_refuse_foreign_failed_fake_pack(make_workspace):
    ws = make_workspace(name="b5c_pack", seed_examples=False)
    case = "Demo"
    for rel, data in {
        f"reports/development/cases/{case}/parameter_evidence.json": {"case_id": "Other"},
        f"reports/development/pipeline/{case}/run_summary.json": {
            "case_id": "Other",
            "status": "failed",
        },
        f"reports/development/solve_runs/{case}/run_sparam.json": {
            "s_ri": [[[0.2, 0]]],
        },
    }.items():
        target = ws / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding="utf-8")
    (ws / "fake.aedt").write_bytes(b"FAKE NOT A PROJECT\n" * 30)
    pack = build_delivery_pack(ws, case_id=case, run_id="run", work_copy_rel="fake.aedt")
    assert pack["ok"] is False
    assert pack["pack"]["delivery_complete"] is False
    assert pack["pack"]["native_project"]["usable"] is False
    assert pack["missing_critical"] or pack["unusable"]


def test_b5c_relocatable_failure_persists_incomplete(make_workspace):
    ws = make_workspace(name="b5c_reloc", seed_examples=False)
    case = "Demo"
    # Minimal usable critical set so pack would otherwise be complete.
    for rel in (
        f"reports/development/cases/{case}/parameter_evidence.json",
        f"reports/development/pipeline/{case}/run_summary.json",
        f"reports/development/solve_runs/{case}/run_sparam.json",
        f"reports/development/cases/{case}/W10_baseline_draft.md",
    ):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / f"reports/development/cases/{case}/parameter_evidence.json").write_text(
        json.dumps({"case_id": case, "rows": [{"symbol": "x"}]}),
        encoding="utf-8",
    )
    (ws / f"reports/development/pipeline/{case}/run_summary.json").write_text(
        json.dumps({"case_id": case, "status": "succeeded", "ok": True}),
        encoding="utf-8",
    )
    (ws / f"reports/development/solve_runs/{case}/run_sparam.json").write_text(
        json.dumps(
            {
                "case_id": case,
                "format": "antenna_agent.sparam_v1",
                "frequency_unit": "GHz",
                "frequencies": [10.0],
                "port_order": ["P1"],
                "reference_impedance_ohm": 50.0,
                "s_ri": [[[[0.2, 0.0]]]],
                "n_ports": 1,
                "source_mode": "scripted",
            }
        ),
        encoding="utf-8",
    )
    (ws / f"reports/development/cases/{case}/W10_baseline_draft.md").write_text(
        "# Demo 报告\n\n中文交付说明，用于完整性校验。\n",
        encoding="utf-8",
    )
    work = ws / "work" / "copy.aedt"
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    occupied = ws / f"reports/development/delivery/{case}/relocatable_run"
    occupied.mkdir(parents=True)
    pack = build_delivery_pack(
        ws,
        case_id=case,
        run_id="run",
        work_copy_rel="work/copy.aedt",
        make_relocatable=True,
    )
    stored = json.loads((ws / pack["json"]).read_text(encoding="utf-8"))
    latest = json.loads(
        (ws / f"reports/development/delivery/{case}/delivery_pack_latest.json").read_text(
            encoding="utf-8"
        )
    )
    assert pack["ok"] is False
    assert pack["pack"]["delivery_complete"] is False
    assert stored["delivery_complete"] is False
    assert latest["pack"]["delivery_complete"] is False
