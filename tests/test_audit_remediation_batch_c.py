"""Batch C audit regressions. All artifacts and bridge responses are offline fixtures."""

import json
from unittest.mock import Mock

import pytest

from antenna_agent.cli import build_parser
from antenna_agent.delivery import pack
from antenna_agent.eval import harness
from antenna_agent.eval.bad_patterns import analyze_cases_directory
from antenna_agent.experiments.verified_results import compare_run_to_target, resolve_verified_farfield
from antenna_agent.hfss import cli_commands
from antenna_agent.metrics import indicators, sparam
from antenna_agent.metrics.pattern import farfield_data_hash, farfield_scalar_metric, validate_farfield_dataset
from antenna_agent.metrics.touchstone import export_touchstone_ri
from antenna_agent.papers import registry, vision_extract
from antenna_agent.part5_cli import _sparam_summary
from antenna_agent.paths import PathSafetyError
from antenna_agent.pipeline.resume import open_resume_ledger
from antenna_agent.solve.executor import canonical_export_body_hash
from antenna_agent.solve.records import load_run_record, save_run_record
from test_part5_metrics_eval_delivery import CASE, RUN, FREL, SREL, _farfield, _record, _sparam, _stamp, _write
from test_vision_extract import response, spec, synthetic_pdf
from antenna_agent.llm.transport import ScriptedTransport


def test_p2_03_extraction_prefers_text_and_labels_both_observations(spec, synthetic_pdf, tmp_path):
    second = {"raw_vision_tables": spec["raw_vision_tables"], "unknowns": [],
              "geometry_mapping": {}, "stackup_bottom_to_top": []}
    client = vision_extract.OpenAICompatibleVisionClient(
        api_key="", transport=ScriptedTransport([response(spec), response(second)])
    )
    text = {"parameters": {"a": {**spec["parameters"]["a"], "value": 2.4, "source_ref": "prose"}}}
    merged, _ = vision_extract.extract_paper_modeling_spec(
        synthetic_pdf, case_id="offline-case", pages=[1], output_dir=tmp_path, client=client,
        text_spec=text, crop_regions={"table": (1, (0, 0, 1, 1))},
    )
    assert merged["parameters"]["a"]["value"] == 2.4
    conflict = next(item for item in merged["unknowns"] if item.get("path") == "parameters.a")
    assert conflict["text"]["source_ref"] == "prose"
    assert conflict["vision"]["value"] == 1.2


@pytest.mark.parametrize(("large", "small", "factor"), [("MΩ", "mΩ", 1e9), ("MHz", "mHz", 1e9)])
def test_p2_04_prefix_case_changes_magnitude(large, small, factor):
    first = {"value": 1, "unit": large}
    assert not vision_extract._quantities_agree(first, {"value": 1, "unit": small})
    assert vision_extract._quantities_agree(first, {"value": factor, "unit": small})


def test_p2_05_registration_locks_before_read_and_preserves_both_writers(tmp_path, monkeypatch):
    source = _write(tmp_path, "source.txt", "shared bytes")

    def register(doc):
        registry.register_case_source(tmp_path, case_id=CASE, doc_id=doc,
                                      workspace_rel=source.name, media_type="text/plain")

    load = registry.load_case_source_manifest
    with monkeypatch.context() as patch:
        def overlapping_read(workspace, case_id):
            with pytest.raises(PathSafetyError, match="another writer"):
                register("second")
            return load(workspace, case_id)

        patch.setattr(registry, "load_case_source_manifest", overlapping_read)
        register("first")
    register("second")
    assert [s["doc_id"] for s in load(tmp_path, CASE)["sources"]] == ["first", "second"]


def test_p1_17_cli_stamps_body_registers_hash_and_resolves_export(tmp_path, monkeypatch):
    _record(tmp_path, mode="scripted")
    _write(tmp_path, "work.aedt", "offline work copy")
    monkeypatch.setattr("antenna_agent.hfss.job_store.find_owned_solve",
                        lambda **kwargs: {"external_job_id": "job-5"})
    monkeypatch.setattr(cli_commands, "_call", lambda *args: {"business_ok": True, "result": _farfield()})
    args = build_parser().parse_args([
        "hfss-export", "--workspace", str(tmp_path), "--work-copy", "work.aedt", "--design-name", "D",
        "--backend-mode", "scripted", "--kind", "farfield", "--case-id", CASE, "--run-id", RUN,
    ])
    report, code = cli_commands.run_hfss_command(args, tmp_path)
    assert code == 0, report
    record = load_run_record(tmp_path, case_id=CASE, run_id=RUN)
    data = json.loads((tmp_path / record["farfield_rel"]).read_text(encoding="utf-8"))["farfield"]["result"]
    assert (data["case_id"], data["run_id"], data["external_job_id"]) == (CASE, RUN, "job-5")
    assert data["data_hash"] == record["farfield_data_hash"] == farfield_data_hash(data)
    assert resolve_verified_farfield(tmp_path, case_id=CASE, run_id=RUN)["ledger_verified"]


@pytest.mark.parametrize("mode", ["live", "scripted"])
def test_p1_17_unregistered_farfield_cannot_enter_real_board(tmp_path, mode):
    data = _stamp(_farfield(mode=mode))
    _write(tmp_path, FREL, data)
    _record(tmp_path, mode=mode, farfield_rel=FREL)
    resolved = resolve_verified_farfield(tmp_path, case_id=CASE, run_id=RUN)
    assert not resolved["ledger_verified"]
    result = compare_run_to_target(tmp_path, case_id=CASE, run_id=RUN, metric="realized_gain_dbi",
                                   write_report=False)
    if mode == "live":
        assert not result["ok"]
    else:
        assert result["ok"] and result["comparison"]["board"] == "synthetic"


@pytest.mark.parametrize("kind", ["sparam", "farfield"])
def test_p1_17_p1_18_complete_delivery_owner_hash_and_ledger(tmp_path, kind):
    data = _sparam(mode="live") if kind == "sparam" else _stamp(_farfield(mode="live"))
    rel = SREL if kind == "sparam" else FREL
    digest = canonical_export_body_hash if kind == "sparam" else farfield_data_hash

    def usable():
        path = _write(tmp_path, rel, data)
        return pack._artifact_quality(path, workspace=tmp_path, kind=kind,
                                      expected_case_id=CASE, expected_run_id=RUN)["usable"]

    assert usable()
    owner = data["owner"]
    data["owner"] = "antenna_agent.foreign"
    data["data_hash"] = digest(data)
    assert not usable()
    data["owner"] = owner
    data["data_hash"] = digest(data)
    if kind == "farfield":
        del data["spec_hash"]
        data["data_hash"] = digest(data)
        assert not usable()  # A named sphere alone is insufficient.
        data["external_job_id"] = "job-5"
        data["data_hash"] = digest(data)
        data["peak_gain_dbi"] += 1
    else:
        data["s_ri"][0][0][1] = [0.9, 0]
    assert not usable()
    old_hash = data["data_hash"]
    data["data_hash"] = digest(data)
    _record(tmp_path, mode="live", export_rel=SREL, farfield_rel=FREL, farfield_hash=old_hash)
    record = load_run_record(tmp_path, case_id=CASE, run_id=RUN)
    record["data_hash"] = old_hash
    save_run_record(tmp_path, record)
    assert not usable()
    record.update(data_hash=data["data_hash"], farfield_data_hash=data["data_hash"])
    save_run_record(tmp_path, record)
    assert usable()


@pytest.mark.parametrize(("port", "other", "expected"), [
    ("P2", None, -13.9794000867), ("P1", "P2", -20.0), ("P1", "P1", None),
])
def test_p1_19_verified_compare_orders_ports(tmp_path, port, other, expected):
    from antenna_agent.cli import _cmd_verified_compare

    data = _sparam()
    _record(tmp_path, mode="scripted", export_rel=SREL)
    rec = load_run_record(tmp_path, case_id=CASE, run_id=RUN)
    rec["data_hash"] = data["data_hash"]
    save_run_record(tmp_path, rec)
    _write(tmp_path, SREL, data)
    argv = ["verified-compare", "--workspace", str(tmp_path), "--case-id", CASE,
            "--run-id", RUN, "--metric", "coupling_db", "--port", port]
    if other is not None:
        argv.extend(["--port-j", other])
    result, code = _cmd_verified_compare(build_parser().parse_args(argv), tmp_path)
    if expected is None:
        assert code and not result["ok"]
    else:
        assert code == 0 and result["comparison"]["comparable"]
        assert result["metric"]["value_db"] == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["radiation_efficiency", "total_efficiency"])
@pytest.mark.parametrize("unit", ["%", "percent"])
def test_p1_20_efficiency_normalizes_only_explicit_percent(metric, unit):
    data = _farfield(**{metric: 75, "efficiency_units": {metric: unit}})
    reading = farfield_scalar_metric(data, metric=metric)
    assert reading["value"] == reading["value_db"] == 0.75 and reading["unit"] == "ratio"
    assert data[metric] == 75 and data["efficiency_units"][metric] == unit
    del data["efficiency_units"]
    assert not validate_farfield_dataset(data)["ok"]
    assert not farfield_scalar_metric(data, metric=metric)["ok"]


def test_p2_11_infer_port_count_and_require_frequency_unit():
    data = _sparam()
    del data["n_ports"]
    assert indicators.active_reflection_db(data, excitations=[1j, 1j], freq_index=0, port="P2")["ok"]
    assert export_touchstone_ri(data).startswith("# GHZ")
    for invalid in (None, ""):
        data["frequency_unit"] = invalid
        with pytest.raises(ValueError, match="frequency_unit"):
            export_touchstone_ri(data)
    del data["frequency_unit"]
    with pytest.raises(ValueError, match="frequency_unit"):
        export_touchstone_ri(data)


def test_p2_12_summary_validates_once_and_retains_direction_and_peak(monkeypatch):
    validate = Mock(wraps=sparam.validate_sparam_dataset)
    monkeypatch.setattr(sparam, "validate_sparam_dataset", validate)
    monkeypatch.setattr(indicators, "validate_sparam_dataset", validate)
    data = _sparam()
    summary = _sparam_summary(data, port=None, threshold_db=-10)
    validate.assert_called_once_with(data)
    for curve in summary["coupling_db"]:
        expected = [indicators.coupling_db(data, port_i=curve["port_i"], port_j=curve["port_j"],
                                           freq_index=i) for i in range(3)]
        assert curve["samples_db"] == [row["value_db"] for row in expected]
        assert curve["sij_ri"] == max(expected, key=lambda r: r["value_db"])["sij_ri"]


@pytest.mark.parametrize("missing", ["artifact.aedt", "stage.json"])
def test_p2_08_resume_checks_nested_and_declared_artifacts(tmp_path, missing):
    def ledger():
        return open_resume_ledger(tmp_path, case_id=CASE, run_id=RUN, cfg={})

    for name in ("artifact.aedt", "stage.json"):
        _write(tmp_path, name, "fixture")
    state = ledger()
    state.record("modeling", {"ok": True, "result": {"output_rel": "artifact.aedt"},
                              "artifact_rels": ["stage.json"]}, {})
    state.flush()
    assert ledger().reuse("modeling", {})["reused"]
    (tmp_path / missing).rename(tmp_path / "moved")
    assert ledger().reuse("modeling", {}) is None
    _write(tmp_path, missing, "replacement")
    assert ledger().reuse("modeling", {}) is None


@pytest.mark.parametrize("occupied", ["dir", "zip", "verify", "missing", "copy_failure"])
def test_p2_09_no_partial_or_overwritten_pack(tmp_path, occupied, monkeypatch):
    base = tmp_path / "reports/development/delivery" / CASE / f"relocatable_{RUN}"
    outputs = {"dir": base, "zip": base.with_suffix(".zip"), "verify": base.with_name(base.name + "_verify")}
    _write(tmp_path, "first.txt", "first")
    sources = ["first.txt"]
    if occupied in outputs:
        target = outputs[occupied]
        target.parent.mkdir(parents=True)
        if occupied == "zip":
            target.write_bytes(b"history")
        else:
            target.mkdir()
            (target / "prior").write_bytes(b"history")
    elif occupied == "missing":
        sources.append("absent.txt")
    else:
        monkeypatch.setattr(pack.shutil, "copyfileobj", Mock(side_effect=OSError("read failed")))
    result = pack.materialize_relocatable_pack(tmp_path, case_id=CASE, run_id=RUN, rels=sources)
    assert not result["ok"]
    for key, path in outputs.items():
        if key == occupied:
            assert (path if key == "zip" else path / "prior").read_bytes() == b"history"
        else:
            assert not path.exists()


def test_p2_10_coverage_distinguishes_all_five_states(tmp_path):
    root = tmp_path / "cases"

    def check(status, unreadable, ok):
        result = analyze_cases_directory(root)
        assert (result["coverage_status"], result["unreadable_cases"], result["ok"]) == (status, unreadable, ok)

    check("missing_dir", 0, False)
    root.mkdir()
    check("empty", 0, True)
    _write(root, "a/reports/stage_result.json", b"\xff")
    check("all_unreadable", 1, False)
    _write(root, "b/reports/stage_result.json", {})
    check("partial", 1, False)
    _write(root, "a/reports/stage_result.json", {})
    check("complete", 0, True)


def test_p2_13_full_eval_uses_requested_facts_and_reports_fallbacks(tmp_path, monkeypatch):
    spec_path = _write(tmp_path, "calibration.json", {"reference_target_band_ghz": [3.1, 4.2]})
    _write(tmp_path, "cases/A/reports/stage_result.json", "broken")
    monkeypatch.setattr(harness, "run_rag_50q_benchmark", lambda *_: {"ok": True})
    monkeypatch.setattr(harness, "run_security_and_compaction_redteam", lambda *_: {"ok": True})
    monkeypatch.setattr(harness, "run_universal_conformance_audit", lambda: {"ok": True})
    monkeypatch.setattr(harness, "_format_report", lambda *_: "")
    score = Mock(wraps=harness.pointwise_rubric_score)
    monkeypatch.setattr(harness, "pointwise_rubric_score", score)
    result = harness.run_full_automated_eval(cases_dir=tmp_path / "cases", kb_workspace=tmp_path,
                                             out_dir=tmp_path / "reports", p01_spec_path=spec_path)
    assert not result["ok"] and result["modules"]["bad_pattern_audit"]["coverage_status"] == "all_unreadable"
    calibration = result["modules"]["checker_calibration"]
    assert calibration["facts_source"] == str(spec_path)
    assert set(calibration["fallback_fields"]) == {"substrate_thickness_mm", "evidence_ids",
                                                   "port1_s11_min_db", "isolation_min_db_in_band"}
    assert "3.1-4.2 GHz" in score.call_args_list[0].args[1]
