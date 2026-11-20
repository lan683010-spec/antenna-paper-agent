"""75: VSWR, resonance, FBW, axial ratio, multi-metric compare, html kind, versions."""

from __future__ import annotations

import inspect

import pytest

from antenna_agent import __version__
from antenna_agent.delivery.pack import _artifact_quality, build_delivery_pack
from antenna_agent.experiments.compare import build_target_spec, compare_multi_metrics
from antenna_agent.mcp_server import SERVER_INFO
from antenna_agent.metrics.indicators import (
    fractional_bandwidth_pct,
    reflection_db,
    resonance_summary,
    vswr_at_frequency,
)
from antenna_agent.metrics.pattern import axial_ratio_db


def _sparam():
    return {
        "frequencies": [1.0, 2.0, 3.0, 4.0],
        "frequency_unit": "GHz",
        "port_order": ["P1"],
        "reference_impedance_ohm": 50.0,
        "source_mode": "scripted",
        "s_ri": [
            [[[0.9, 0.0]]],
            [[[0.1, 0.0]]],
            [[[0.1, 0.0]]],
            [[[0.9, 0.0]]],
        ],
    }


def test_vswr_from_sii_magnitude():
    data = _sparam()
    data["s_ri"] = [[[[0.2, 0.0]]]]
    data["frequencies"] = [2.45]
    out = vswr_at_frequency(data, port="P1", frequency=2.45)
    assert out["ok"] is True
    assert out["value"] == pytest.approx(1.5)


def test_vswr_unbounded_when_magnitude_reaches_one():
    data = _sparam()
    data["s_ri"] = [[[[1.0, 0.0]]]]
    data["frequencies"] = [2.45]
    out = vswr_at_frequency(data, port="P1", frequency=2.45)
    assert out["ok"] is False
    assert "value" not in out


def test_resonance_and_closed_fbw():
    data = _sparam()
    resonance = resonance_summary(data, port="P1", target_frequency=2.0)
    assert resonance["ok"] is True
    assert resonance["f_res"] == 2.0
    assert resonance["delta_freq"] == 0.0
    band = fractional_bandwidth_pct(data, port="P1", threshold_db=-10.0)
    assert band["ok"] is True
    assert band["intervals"][0]["fbw_pct"] == 40.0
    assert band["open_edge_intervals"] == 0


def test_freq_tolerance_is_explicit_and_does_not_interpolate():
    data = _sparam()
    exact = reflection_db(data, port="P1", frequency=2.0)
    assert exact["ok"] is True
    assert "matched_via" not in exact
    with pytest.raises(ValueError):
        reflection_db(data, port="P1", frequency=2.2)
    nearest = reflection_db(data, port="P1", frequency=2.2, freq_tolerance=0.3)
    assert nearest["ok"] is True
    assert nearest["matched_via"] == "nearest_within_tolerance"
    assert nearest["matched_frequency"] == 2.0
    assert nearest["frequency"] == 2.0


def test_axial_ratio_refuses_missing_samples():
    refused = axial_ratio_db(None, case_id="C01")
    assert refused["ok"] is False
    assert refused["value_db"] is None
    empty = axial_ratio_db({"case_id": "C01", "samples": []}, case_id="C01")
    assert empty["ok"] is False
    assert empty["value_db"] is None
    present = axial_ratio_db(
        {
            "case_id": "C01",
            "samples": [{"theta_deg": 0, "phi_deg": 0, "axial_ratio_db": 3.0}],
        },
        case_id="C01",
    )
    assert present["ok"] is True
    assert present["value_db"] == 3.0


def test_compare_multi_metrics_keeps_boards_separate():
    target = build_target_spec(
        case_id="demo",
        metric="reflection_db",
        frequency=2.0,
        port="P1",
        target_value_db=-10.0,
        tolerance_db=1.0,
    )
    other = build_target_spec(
        case_id="demo",
        metric="vswr",
        frequency=2.0,
        port="P1",
        target_value_db=2.0,
        tolerance_db=0.1,
    )
    summary = compare_multi_metrics(
        [
            {
                "target": target,
                "candidate_id": "a",
                "candidate_metric": {
                    "ok": True,
                    "metric": "reflection_db",
                    "value_db": -12.0,
                    "frequency": 2.0,
                    "frequency_unit": "GHz",
                    "port": "P1",
                    "reference_impedance_ohm": 50.0,
                    "case_id": "demo",
                },
            },
            {
                "target": other,
                "candidate_id": "b",
                "candidate_metric": {
                    "ok": True,
                    "metric": "vswr",
                    "value": 1.5,
                    "frequency": 2.0,
                    "frequency_unit": "GHz",
                    "port": "P1",
                    "reference_impedance_ohm": 50.0,
                    "case_id": "demo",
                },
            },
        ],
        source_mode="scripted",
        run_state="succeeded",
        data_hash="abc",
    )
    assert summary["all_targets_met"] is True
    assert summary["paper_error_proven"] is False
    assert summary["boards"] == ["synthetic"]
    documented = compare_multi_metrics(
        targets=[target],
        candidates_by_metric={
            "reflection_db": {
                "ok": True,
                "metric": "reflection_db",
                "value_db": -12.0,
                "frequency": 2.0,
                "frequency_unit": "GHz",
                "port": "P1",
                "reference_impedance_ohm": 50.0,
                "case_id": "demo",
                "candidate_id": "doc",
            }
        },
        source_mode="scripted",
        run_state="succeeded",
        data_hash="abc",
    )
    assert documented["n"] == 1
    assert documented["paper_error_proven"] is False
    assert documented["boards"] == ["synthetic"]


def test_html_kind_and_offline_partial_stays_partial(make_workspace):
    ws = make_workspace(name="html_kind", seed_examples=False)
    rel = "reports/development/inspect/Demo/run.html"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html><html><body><p>Demo run case Demo run_id=run</p></body></html>",
        encoding="utf-8",
    )
    quality = _artifact_quality(
        path,
        kind="html",
        expected_case_id="Demo",
        expected_run_id="run",
        delivery_type="case_complete",
        require_identity=True,
    )
    assert quality["usable"] is True
    assert quality["kind"] == "html"
    pack = build_delivery_pack(
        ws,
        case_id="Demo",
        run_id="run",
        include_rels=[rel],
        critical_rels=[],
        require_critical=False,
        require_native_project=False,
        require_sparam=False,
        delivery_type="offline_partial",
    )
    assert pack["pack"]["partial"] is True
    assert pack["pack"]["delivery_complete"] is False
    assert pack["pack"]["delivery_type"] == "offline_partial"
    complete = build_delivery_pack(
        ws,
        case_id="Demo",
        run_id="run",
        include_rels=[rel],
        critical_rels=[rel],
        require_critical=True,
        require_native_project=True,
        require_sparam=True,
        delivery_type="case_complete",
    )
    assert complete["pack"]["delivery_complete"] is False
    assert complete["pack"]["delivery_type"] == "case_complete"


def test_entry_versions_follow_package(tmp_path):
    import antenna_agent.http_api as http_api
    from fastapi.testclient import TestClient

    source = inspect.getsource(http_api.create_app)
    assert "version=__version__" in source
    assert "normalize_workspace" in source
    app = http_api.create_app(tmp_path)
    assert app.version == __version__
    assert SERVER_INFO["version"] == __version__
    client = TestClient(app)
    response = client.post(
        "/v1/validate-config",
        json={"config": "missing.json", "workspace": str(tmp_path / "not-a-dir")},
    )
    assert response.status_code == 400
