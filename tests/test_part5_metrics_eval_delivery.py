"""Offline Part 5 contracts from exported metrics through delivery and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from antenna_agent.cli import main
from antenna_agent.delivery.pack import _artifact_quality, build_delivery_pack
from antenna_agent.delivery.reopen_evidence import build_reopen_evidence
from antenna_agent.eval.harness import run_universal_conformance_audit
from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.experiments.verified_results import compare_run_to_target
from antenna_agent.hashing import sha256_file
from antenna_agent.hfss.farfield import synthetic_farfield
from antenna_agent.metrics.pattern import (
    axial_ratio_db,
    directivity_dbi,
    farfield_data_hash,
    radiation_pattern,
    realized_gain_dbi,
    scan_loss_db,
    stamp_farfield_export,
    summarize_farfield_metrics,
    validate_farfield_dataset,
)
from antenna_agent.solve.executor import canonical_export_body_hash
from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
from antenna_agent.solve.records import new_run_record, save_run_record

CASE = "CASE5"
RUN = "run5"
SOLVE = f"reports/development/solve_runs/{CASE}"
SREL, FREL = f"{SOLVE}/{RUN}_sparam.json", f"{SOLVE}/{RUN}_farfield.json"


def _write(workspace: Path, rel: str, content: str | bytes | dict) -> Path:
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def _farfield(*, mode: str = "scripted", synthetic: bool | None = None, **values) -> dict:
    data = synthetic_farfield(
        source_mode=mode, setup_name="Setup", sweep_name="Sweep", sphere_name="Sphere",
        frequency_ghz=10.0, principal_phi_deg=(0.0, 90.0),
    )
    data.update(
        spec_hash="fixture-spec", peak_directivity_dbi=6.0, peak_gain_dbi=5.0, min_axial_ratio_db=1.25,
        radiation_efficiency=0.8, total_efficiency=0.72,
        synthetic=mode == "scripted" if synthetic is None else synthetic,
    )
    data.update(values)
    return data


def _sparam(*, mode: str = "scripted") -> dict:
    data = {
        "format": "antenna_agent.sparam_v1",
        "owner": "antenna_agent.sparam_export",
        "case_id": CASE,
        "run_id": RUN,
        "source_mode": mode,
        "reference_impedance_ohm": 50.0,
        "frequency_unit": "GHz",
        "frequencies": [9.0, 10.0, 11.0],
        "n_ports": 2,
        "port_order": ["P1", "P2"],
        "s_ri": [
            [[[0.4, 0], [0.1, 0]], [[0.2, 0], [0.3, 0]]],
            [[[0.1, 0], [0.01, 0]], [[0.02, 0], [0.2, 0]]],
            [[[0.4, 0], [0.04, 0]], [[0.08, 0], [0.3, 0]]],
        ],
        "solve_completed": mode == "live",
        "spec_hash": "fixture-spec",
    }
    data["data_hash"] = canonical_export_body_hash(data)
    return data


def _stamp(data: dict) -> dict:
    return stamp_farfield_export(data, case_id=CASE, run_id=RUN)


def _record(workspace: Path, *, mode: str, export_rel=None, farfield_rel=None, farfield_hash=None) -> None:
    record = new_run_record(case_id=CASE, run_id=RUN, thread_id=None, spec={}, action_id="fixture")
    record.update(
        state="succeeded", mode_executed=mode, export_rel=export_rel,
        farfield_rel=farfield_rel, farfield_data_hash=farfield_hash,
        convergence={"numerically_converged": True},
    )
    save_run_record(workspace, record)


def _critical_files(workspace: Path) -> None:
    _write(workspace, f"reports/development/cases/{CASE}/W10_baseline_draft.md",
           f"# {CASE} 交付报告\n本次运行 {RUN} 的离线验证夹具说明。")
    _write(workspace, f"reports/development/cases/{CASE}/parameter_evidence.json",
           {"case_id": CASE, "source_hash": "fixture-hash", "rows": [{"value": 5.0}]})
    _write(workspace, f"reports/development/pipeline/{CASE}/{RUN}_summary.json",
           {"case_id": CASE, "run_id": RUN, "ok": True, "status": "succeeded"})


def _cli(workspace: Path, capsys, command: str, *args: str, code: int = 0) -> dict:
    assert main([command, "--workspace", str(workspace), *args]) == code
    result = json.loads(capsys.readouterr().out)
    assert result["hfss_executed"] is False
    assert result["model_api_executed"] is False
    return result


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_farfield_rejects_nonfinite_scalars_and_cuts(value):
    data = _farfield(peak_directivity_dbi=value)
    data["principal_cuts"][0]["realized_gain_dbi"][0] = value
    check = validate_farfield_dataset(data)
    assert not check["ok"]
    assert any("peak_directivity_dbi" in err for err in check["errors"])
    assert any("principal_cuts" in err for err in check["errors"])
    assert realized_gain_dbi(data)["value_db"] is None


def test_farfield_angle_scalar_cut_and_missing_semantics():
    data = _farfield()
    assert validate_farfield_dataset(data)["ok"]
    summary = summarize_farfield_metrics(data, case_id=CASE)
    assert summary["available_cuts"] == [0.0, 90.0]
    assert summary["radiation_efficiency"] == 0.8
    assert summary["frequency_ghz"] == 10.0
    assert summary["source_mode"] == "scripted" and summary["synthetic"]
    assert realized_gain_dbi(data)["value_db"] == 4.0
    assert realized_gain_dbi(data, theta_deg=-90, phi_deg=90)["value_db"] == -5.0
    assert realized_gain_dbi(data, theta_deg=9)["value_db"] is None
    assert directivity_dbi(data)["value_db"] == 6.0
    assert directivity_dbi(data, theta_deg=9)["value_db"] is None
    assert radiation_pattern(data, cut="H")["n_points"] == 3
    assert radiation_pattern(data, cut="ALL")["n_points"] == 6
    for angles in ({}, {"theta_deg": None, "phi_deg": 9}, {"theta_deg": 12, "phi_deg": None}):
        assert axial_ratio_db(data, **angles)["value_db"] == 1.25
    assert axial_ratio_db(data, theta_deg=30)["value_db"] is None
    data.pop("radiation_efficiency")
    data["min_axial_ratio_db"] = None
    assert axial_ratio_db(data)["value_db"] is None
    summary = summarize_farfield_metrics(data)
    assert summary["min_axial_ratio_db"] is None and summary["radiation_efficiency"] is None
    assert {"min_axial_ratio_db", "radiation_efficiency"} <= set(summary["missing_quantities"])
    assert not validate_farfield_dataset({"format": data["format"], "principal_cuts": []})["ok"]
    assert not validate_farfield_dataset({**data, "format": None})["ok"]
    assert not validate_farfield_dataset({**data, "source_mode": "unrecognized"})["ok"]
    data["principal_cuts"][0]["theta_deg"].append(30.0)
    assert any("length mismatch" in err for err in validate_farfield_dataset(data)["errors"])


def test_legacy_metrics_and_farfield_scan_loss():
    samples = {"samples": [{
        "theta_deg": 0, "phi_deg": 0, "gain_dbi": 4, "directivity_dbi": 6, "axial_ratio_db": 1,
    }]}
    assert realized_gain_dbi(samples)["value_db"] == 4.0
    assert directivity_dbi(samples)["value_db"] == 6.0
    assert axial_ratio_db(samples)["value_db"] == 1.0
    assert radiation_pattern(samples)["n_points"] == 1
    report = scan_loss_db(
        farfield_boresight=_farfield(), farfield_scanned=_farfield(), scan_theta_deg=90,
    )
    assert report["ok"] and report["value_db"] == pytest.approx(9.0)


@pytest.mark.parametrize("synthetic", [False, True])
def test_verified_farfield_boards_and_metric_directions(tmp_path, synthetic):
    data = _stamp(_farfield(mode="live", synthetic=synthetic))
    _write(tmp_path, FREL, data)
    _record(tmp_path, mode="live", farfield_hash=data["data_hash"])
    args = {"case_id": CASE, "run_id": RUN, "write_report": False, "tolerance_db": 0.0}
    board = "synthetic" if synthetic else "verified_real"
    for metric, expected, target, higher in (
        ("realized_gain_dbi", 4.0, 3.0, True),
        ("axial_ratio_db", 1.25, 1.5, False),
        ("radiation_efficiency", 0.8, 0.7, True),
    ):
        result = compare_run_to_target(tmp_path, metric=metric, target_value_db=target, **args)
        assert result["ok"]
        comparison = result["comparison"]
        assert comparison["verified"] is not synthetic
        assert comparison["meets_target"] and comparison["board"] == board
        assert comparison["candidate_value_db"] == expected
        assert result["selection"]["selected"][0]["value_db"] == expected
        assert result["selection"]["higher_is_better"] is higher
        better = {**comparison, "candidate_id": "better", "candidate_value_db": target + (3 if higher else -1)}
        foreign = {**better, "candidate_id": "other-board", "board": "synthetic" if not synthetic else "verified_real"}
        ranked = keep_top_k([comparison, foreign, better], case_id=CASE, metric=metric,
                            board=board, higher_is_better=higher)
        assert ranked["selected"][0]["candidate_id"] == "better"
        assert ranked["selected_count"] == 2

    mismatch = compare_run_to_target(tmp_path, metric="realized_gain_dbi", frequency=9.0, **args)
    assert not mismatch["ok"] and mismatch["selection"]["selected_count"] == 0
    assert any("frequency mismatch" in gap for gap in mismatch["comparison"]["gaps"])
    _write(tmp_path, FREL, _stamp(_farfield(mode="live", peak_realized_gain_dbi=5.0)))
    refused = compare_run_to_target(tmp_path, metric="realized_gain_dbi", **args)
    assert not refused["ok"]
    assert any("export/ledger data_hash mismatch" in err for err in refused["resolved"]["errors"])


def test_two_port_and_farfield_readonly_inspection(tmp_path):
    _write(tmp_path, SREL, _sparam())
    data = _stamp(_farfield())
    farfield_rel = f"{SOLVE}/companion.json"
    _write(tmp_path, farfield_rel, data)
    _record(tmp_path, mode="scripted", export_rel=SREL, farfield_rel=farfield_rel)
    payload = inspect_run(tmp_path, case_id=CASE, run_id=RUN, write_chart=True)
    assert payload["readonly"] and payload["farfield"]["available_cuts"] == [0.0, 90.0]
    coupling = [row for row in payload["metrics_table"] if row["metric"] == "coupling_db"]
    assert [row["port"] for row in coupling] == ["P1->P2"] * 3
    assert coupling[0]["value_db"] == pytest.approx(-20.0)
    assert payload["chart"]["svg"].endswith("_s11.svg")
    assert [chart["chart_kind"] for chart in payload["charts"]] == ["reflection", "coupling", "farfield_pattern"]
    for chart in payload["charts"]:
        assert chart["svg"] == chart["svg_rel"] and chart["data"] == chart["data_rel"]
        svg = (tmp_path / chart["svg"]).read_text(encoding="utf-8")
        ElementTree.fromstring(svg)
        assert "SYNTHETIC" in svg
        if chart["chart_kind"] == "farfield_pattern":
            assert svg.count("<polyline") == 2 and 'class="peak"' in svg
        else:
            assert 'class="threshold"' in svg and "-10" in svg

    html = write_inspect_html(
        tmp_path, inspect_run(tmp_path, case_id=CASE, run_id=RUN), rel="reports/development/view/inspect.html",
    )
    text = (tmp_path / html["rel"]).read_text(encoding="utf-8")
    assert text.count("<img ") == 3 and "../inspect/" in text
    assert "Far-field summary" in text and "radiation_efficiency" in text
    assert all(tag not in text.lower() for tag in ("<button", "<script", "<form", "onclick="))
    _write(tmp_path, farfield_rel, {**data, "radiation_efficiency": 0.9})
    refused = inspect_run(tmp_path, case_id=CASE, run_id=RUN)
    assert refused["farfield"] is None
    assert "data_hash" in refused["farfield_error"] and refused["blocked"]


@pytest.mark.parametrize(("kind", "bad", "expected"), [
    ("svg", b"\xff<svg></svg>", "svg_unreadable"),
    ("svg", "<svg/>", "svg_missing_document"),
    ("pdf", b"%PDF-1.4\n%%EOF", "pdf_too_small"),
    ("pdf", b"invalid" + b"x" * 64 + b"%%EOF", "pdf_invalid_signature"),
    ("pdf", b"%PDF-1.4" + b"x" * 64, "pdf_invalid_signature"),
])
def test_bad_rich_delivery_artifacts(tmp_path, kind, bad, expected):
    path = _write(tmp_path, f"bad.{kind}", bad)
    quality = _artifact_quality(path, kind=kind)
    assert quality["present"] and not quality["usable"] and quality["reason"] == expected


def test_farfield_delivery_identity_integrity_and_attestation(tmp_path):
    data = _stamp(_farfield(mode="live"))
    path = _write(tmp_path, FREL, data)
    check = lambda: _artifact_quality(path, kind="farfield", expected_case_id=CASE, expected_run_id=RUN)
    assert check()["usable"]
    _write(tmp_path, FREL, {**data, "peak_gain_dbi": 8.0})
    assert check()["reason"] == "farfield_data_hash_mismatch"
    _write(tmp_path, FREL, {**data, "case_id": "OTHER"})
    assert check()["reason"].startswith("foreign_case_id")
    _write(tmp_path, FREL, {key: val for key, val in data.items() if key != "data_hash"})
    assert check()["reason"] == "farfield_missing_data_hash"
    data.pop("spec_hash")
    data["data_hash"] = farfield_data_hash(data)
    _write(tmp_path, FREL, data)
    assert check()["reason"] == "farfield_missing_export_attestation"


@pytest.mark.parametrize("farfield", ["missing", "synthetic", "attested"])
def test_require_farfield_delivery_and_relocatable_hashes(tmp_path, farfield):
    _critical_files(tmp_path)
    _write(tmp_path, SREL, _sparam(mode="live"))
    if farfield != "missing":
        _write(tmp_path, FREL, _stamp(_farfield(mode="live", synthetic=farfield == "synthetic")))
    svg_rel, pdf_rel, project_rel = "chart.svg", "report.pdf", "work/project.aedt"
    _write(tmp_path, svg_rel, '<svg xmlns="http://www.w3.org/2000/svg"></svg>')
    _write(tmp_path, pdf_rel, b"%PDF-1.4\n" + b" " * 70 + b"\n%%EOF")
    project = _write(tmp_path, project_rel, b"$begin Ansoft " + b" " * 80)
    reopen = build_reopen_evidence(
        case_id=CASE, run_id=RUN, work_copy_rel=project_rel, work_copy_sha256=sha256_file(project),
        tool_result={"ok": True, "reopened": True}, source_tool="fixture", backend="live",
        aedt_version="2026.1",
    )
    _write(tmp_path, f"reports/development/cases/{CASE}/project_reopen.json", reopen)
    result = build_delivery_pack(
        tmp_path, case_id=CASE, run_id=RUN, require_farfield=True, make_relocatable=True,
        work_copy_rel=project_rel, include_rels=[svg_rel, pdf_rel],
    )
    artifact = next(row for row in result["pack"]["checklist"] if row["rel"] == FREL)
    assert artifact["critical"]
    assert result["pack"]["delivery_complete"] is (farfield == "attested")
    if farfield == "attested":
        zip_result = result["relocatable"]
        assert zip_result["ok"] and (tmp_path / zip_result["zip"]).is_file()
        unpacked = tmp_path / zip_result["verify_dir"]
        manifest = json.loads((unpacked / "MANIFEST.json").read_text(encoding="utf-8"))
        for rel in (FREL, SREL, svg_rel, pdf_rel, project_rel):
            assert sha256_file(unpacked / rel) == manifest["file_hashes"][rel]
    else:
        assert FREL in result["missing_critical"]
        assert artifact["reason"] == ("missing" if farfield == "missing" else "farfield_source_mode_not_live")


def test_cli_metrics_and_verified_compare(tmp_path, capsys):
    _write(tmp_path, SREL, _sparam())
    farfield_rel = "exports/custom_farfield.json"
    sample = _stamp(_farfield())
    _write(tmp_path, farfield_rel, sample)
    _record(tmp_path, mode="scripted")
    opts = ("--case-id", CASE, "--sparam-rel", SREL, "--farfield-rel", farfield_rel)
    result = _cli(tmp_path, capsys, "metrics-eval", *opts,
                  "--charts-dir-rel", "reports/development/charts", "--output-rel", "reports/development/metrics.json")
    assert result["sparam"]["ports"]["P1"]["reflection_db"]["value_db"] == pytest.approx(-20.0)
    assert result["sparam"]["ports"]["P1"]["bandwidth_intervals_db"]["threshold_db"] == -10.0
    assert result["sparam"]["ports"]["P1"]["resonance_summary"]["f_res"] == 10.0
    assert result["sparam"]["ports"]["P1"]["vswr_at_frequency"]["value"] == pytest.approx(1.1 / 0.9)
    assert len(result["sparam"]["coupling_db"]) == 2
    assert len(result["charts"]) == 5 and result["farfield"]["peak_gain_dbi"] == 5.0
    output = tmp_path / result["output_rel"]
    assert json.loads(output.read_text(encoding="utf-8")) == result
    denied = _cli(tmp_path, capsys, "metrics-eval", *opts, "--output-rel", result["output_rel"], code=1)
    assert "new .json" in denied["error"]

    result = _cli(tmp_path, capsys, "verified-compare", "--case-id", CASE, "--run-id", RUN,
                  "--farfield-rel", farfield_rel, "--metric", "axial_ratio_db")
    assert result["comparison"]["board"] == "synthetic"
    assert result["metric"]["value_db"] == 1.25


def test_cli_metrics_touchstone_and_invalid_arguments(tmp_path, capsys):
    base = ("--case-id", CASE)
    _write(tmp_path, "example.s1p", "# GHz S RI R 50\n10 0 0\n11 0.1 0\n")
    parsed = _cli(tmp_path, capsys, "metrics-eval", *base, "--touchstone-rel", "example.s1p")
    assert parsed["sparam"]["source_mode"] == "touchstone"
    assert "Infinity" not in json.dumps(parsed)
    assert parsed["sparam"]["ports"]["P1"]["reflection_db"]["value_db"] is None
    for content in ("# GHz S DB R 50\n10 -20 0\n", "[Version] 2.0\n# GHz S RI R 50\n10 0.1 0\n"):
        _write(tmp_path, "example.s1p", content)
        refused = _cli(tmp_path, capsys, "metrics-eval", *base, "--touchstone-rel", "example.s1p", code=1)
        assert "not supported" in refused["error"]
    assert "provide at least one" in _cli(tmp_path, capsys, "metrics-eval", *base, code=1)["error"]
    for rel in ("../outside.json", str(tmp_path / "absolute.json")):
        denied = _cli(tmp_path, capsys, "metrics-eval", *base, "--farfield-rel", rel, code=1)
        assert not denied["ok"]


def test_cli_delivery_pdf_and_preserves_latest_approval(tmp_path, capsys):
    _critical_files(tmp_path)
    _write(tmp_path, FREL, _stamp(_farfield()))
    _write(tmp_path, "reports/development/report.md", "# Offline report\n\nDelivery fixture.")
    args = ("--case-id", CASE, "--run-id", RUN, "--no-require-native-project",
            "--no-require-sparam", "--require-farfield")
    report = _cli(tmp_path, capsys, "deliver-pack", *args, "--make-relocatable",
                  "--pdf-markdown-rel", "reports/development/report.md")
    assert report["ok"] and not report["delivery_complete"]
    assert report["pdf"]["pdf"] in report["relocatable"]["manifest"]["files"]
    pointer = tmp_path / f"reports/development/delivery/{CASE}/delivery_pack_latest.json"
    before = pointer.read_bytes()
    _cli(tmp_path, capsys, "deliver-pack", *args, code=1)
    assert pointer.read_bytes() == before


def test_cli_delivery_stops_if_cjk_pdf_fails(tmp_path, capsys, monkeypatch):
    from antenna_agent.delivery import pdf_report

    monkeypatch.setattr(pdf_report, "markdown_to_cjk_pdf", lambda *a, **kw: {"ok": False, "error": "fixture CJK failure"})
    _write(tmp_path, "reports/development/fail.md", "# 中文报告")
    result = _cli(tmp_path, capsys, "deliver-pack", "--case-id", CASE,
                  "--pdf-markdown-rel", "reports/development/fail.md", code=1)
    assert result["error"] == "fixture CJK failure"
    assert not (tmp_path / f"reports/development/delivery/{CASE}").exists()


def test_conformance_audit_and_prohibited_file(tmp_path):
    result = run_universal_conformance_audit()
    assert result["ok"] and result["n_checks"] == result["n_passed"] == 5
    assert len(result["presets_checked"]) == 9
    assert result["presets_checked"] == sorted(result["presets_checked"])
    assert {r["name"] for r in result["checks"]} == {
        "zero_paper_specific_modeling", "frozen_contracts_intact",
        "universal_presets_compile_and_preflight", "approval_gate_bindings",
        "farfield_v1_part5_roundtrip",
    }
    _write(tmp_path, "src/antenna_agent/modeling/p33_disallowed.py", "# audit test fixture")
    report = run_universal_conformance_audit(repo_root=tmp_path)
    assert not report["ok"] and report["n_passed"] == 4
    assert "p33_disallowed.py" in report["checks"][0]["detail"]


def test_eval_cli_writes_conformance_and_full_report(tmp_path, capsys):
    from antenna_agent.knowledge.packs import install_core_knowledge_packs

    partial = _cli(tmp_path, capsys, "eval-run", "--conformance-only")
    default = tmp_path / "reports/development/eval/latest_run"
    assert partial["ok"] and not default.exists()
    out_rel = "reports/development/conformance"
    report = _cli(tmp_path, capsys, "eval-run", "--conformance-only", "--out-dir", out_rel)
    assert json.loads((tmp_path / out_rel / "universal_conformance.json").read_text(encoding="utf-8")) == report
    denied = _cli(tmp_path, capsys, "eval-run", "--out-dir", "../outside", code=1)
    assert "traversal" in denied["error"]

    assert install_core_knowledge_packs(tmp_path, init_trust_and_approve=True)["ok"]
    full = _cli(tmp_path, capsys, "eval-run")
    assert full["ok"] and full["modules"]["bad_pattern_audit"]["cases_found"] == 0
    assert full["modules"]["universal_conformance"]["n_passed"] == 5
    assert full["artifacts"]["universal_conformance"] == "universal_conformance.json"
    assert (default / "universal_conformance.json").is_file()
    assert (default / "eval_summary.json").is_file()
    text = (default / "automated_eval_analysis_report.md").read_text(encoding="utf-8")
    assert "## 模块五：通用建模与桥接/交付合规审计" in text
