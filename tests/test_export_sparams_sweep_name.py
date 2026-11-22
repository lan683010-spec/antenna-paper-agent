"""export_sparams must prefer real Sweep1 over LastAdaptive (ExportNetworkData)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from antenna_agent.hfss.live_backend import LivePyaedtBackend, _sparam_v1_to_s11_series


def test_sparam_v1_to_s11_series_from_ri():
    data = {
        "frequency_unit": "GHz",
        "frequencies": [1.0, 2.0],
        "s_ri": [[[[0.1, 0.0]]], [[[0.01, 0.0]]]],
    }
    series = _sparam_v1_to_s11_series(data)
    assert series["frequencies_ghz"] == [1.0, 2.0]
    assert series["s11_db"][0] < -10
    assert series["s11_db"][1] < series["s11_db"][0]


def test_export_sparams_prefers_get_solution_data_over_touchstone():
    class _Sol:
        def get_expression_data(self, expression=None, formula="real", **kwargs):
            assert expression == "dB(S(1,1))"
            assert formula == "real"
            return [1.0, 2.0, 3.0], [-5.0, -15.0, -8.0]

    class _Post:
        def get_solution_data(self, **kwargs):
            assert "Setup1 : Sweep1" in str(kwargs.get("setup_sweep_name"))
            return _Sol()

        def export_touchstone(self, *a, **k):  # pragma: no cover
            raise AssertionError("touchstone must not be called when solution_data works")

    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="unused",
        injected_hfss=SimpleNamespace(),
        injected_pid=1,
    )
    be._hfss = SimpleNamespace(
        export_touchstone=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")),
        odesign=object(),
        post=_Post(),
    )
    out = be.export_sparams(port_order=["LumpPort1"], setup_name="Setup1", sweep_name="Sweep1")
    assert out.get("ok") is True, out
    assert out.get("export_method") == "get_solution_data"
    assert out.get("sweep_name") == "Sweep1"
    assert out["s11_db"] == [-5.0, -15.0, -8.0]
    assert out["frequencies_ghz"] == [1.0, 2.0, 3.0]


def test_export_sparams_tries_sweep1_before_last_adaptive(tmp_path, monkeypatch):
    calls: list[tuple[str, str]] = []

    def export_touchstone(setup, sweep, output_file):
        calls.append((setup, sweep))
        if sweep == "LastAdaptive":
            raise RuntimeError("ExportNetworkData failed for LastAdaptive")
        Path(output_file).write_text("# GHz S MA R 50\n1.5 0.2 0\n", encoding="utf-8")
        return output_file

    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="unused",
        injected_hfss=SimpleNamespace(),
        injected_pid=1,
    )
    # post unavailable → fall through to touchstone path
    be._hfss = SimpleNamespace(export_touchstone=export_touchstone, odesign=object(), post=None)
    out = be.export_sparams(port_order=["LumpPort1"], setup_name="Setup1", sweep_name="Sweep1")
    assert out.get("ok") is True, out
    assert calls[0] == ("Setup1", "Sweep1")
    assert out.get("sweep_name") == "Sweep1"
    assert out.get("frequencies_ghz")
    assert out.get("s11_db") is not None
    assert "LastAdaptive" not in [c[1] for c in calls] or calls[0][1] == "Sweep1"


def test_export_sparams_falls_back_when_preferred_sweep_fails():
    calls: list[str] = []

    def export_touchstone(setup, sweep, output_file):
        calls.append(sweep)
        if sweep != "LastAdaptive":
            raise RuntimeError(f"ExportNetworkData failed for {sweep}")
        Path(output_file).write_text("# GHz S MA R 50\n2.0 0.5 0\n", encoding="utf-8")
        return output_file

    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="unused",
        injected_hfss=SimpleNamespace(),
        injected_pid=1,
    )
    be._hfss = SimpleNamespace(export_touchstone=export_touchstone, odesign=object(), post=None)
    out = be.export_sparams(port_order=["P1"], setup_name="Setup1", sweep_name="Sweep1")
    assert out.get("ok") is True, out
    assert calls[0] == "Sweep1"
    assert "LastAdaptive" in calls
    assert out.get("sweep_name") == "LastAdaptive"
