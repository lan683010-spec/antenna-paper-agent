"""PyAEDT 1.8 sweep kwargs: start_frequency/stop_frequency, never unit=fmin."""

from __future__ import annotations

from types import SimpleNamespace

from antenna_agent.hfss.live_backend import LivePyaedtBackend


class _FakeSetup:
    def __init__(self, name: str = "Setup1"):
        self.name = name
        self.props: dict = {}
        self.sweeps: list = []
        self.freq_kwargs: list[dict] = []

    def update(self) -> None:
        return None

    def delete(self) -> None:
        return None

    def create_frequency_sweep(self, **kwargs):
        self.freq_kwargs.append(dict(kwargs))
        # Reject legacy freqstart/freqstop the way a strict signature would.
        if "freqstart" in kwargs or "freqstop" in kwargs:
            raise TypeError("unexpected keyword argument 'freqstart'")
        if "unit" in kwargs and not isinstance(kwargs.get("unit"), str):
            raise RuntimeError("unit must be a string frequency unit, not a float")
        if kwargs.get("start_frequency") is None or kwargs.get("stop_frequency") is None:
            raise RuntimeError("start_frequency/stop_frequency required")
        sweep = SimpleNamespace(name=kwargs.get("name") or "Sweep1", props=dict(kwargs))
        self.sweeps.append(sweep)
        return sweep


class _FakeHfssLinear:
    def __init__(self):
        self.setups: list = []
        self.linear_calls: list[dict] = []

    def create_setup(self, name: str = "Setup1"):
        setup = _FakeSetup(name=name)
        self.setups.append(setup)
        return setup

    def create_linear_count_sweep(self, **kwargs):
        self.linear_calls.append(dict(kwargs))
        assert isinstance(kwargs.get("unit"), str)
        assert kwargs["unit"] == "GHz"
        assert "start_frequency" in kwargs
        assert "stop_frequency" in kwargs
        assert "freqstart" not in kwargs
        assert "freqstop" not in kwargs
        return SimpleNamespace(name=kwargs.get("name") or "Sweep1", props=dict(kwargs))


class _FakeHfssSetupSweepOnly:
    """No create_linear_count_sweep — forces setup.create_frequency_sweep path."""

    def __init__(self):
        self.setups: list = []

    def create_setup(self, name: str = "Setup1"):
        setup = _FakeSetup(name=name)
        self.setups.append(setup)
        return setup


def test_create_setup_and_sweep_uses_start_stop_frequency_on_linear_api():
    hfss = _FakeHfssLinear()
    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="G:/ANSYS Inc/v261/AnsysEM/ansysedt.exe",
        injected_hfss=hfss,
        injected_desktop=object(),
        injected_pid=1,
    )
    out = be.create_setup_and_sweep(
        setup_name="Setup1",
        sweep_name="Sweep1",
        fmin_ghz=3.0,
        fmax_ghz=30.0,
        count=21,
        solution_freq_ghz=10.0,
        sweep_type="Interpolating",
    )
    assert out["ok"] is True
    assert out["sweep_type"] == "Discrete" or out["sweep_type"] == "Interpolating"
    assert hfss.linear_calls
    call = hfss.linear_calls[0]
    assert call["unit"] == "GHz"
    assert call["start_frequency"] == 3.0
    assert call["stop_frequency"] == 30.0
    assert call["num_of_freq_points"] == 21
    assert "freqstart" not in call
    assert "freqstop" not in call


def test_create_setup_and_sweep_setup_api_prefers_start_stop_not_freqstart():
    hfss = _FakeHfssSetupSweepOnly()
    be = LivePyaedtBackend(
        aedt_version="2026.1",
        expected_executable="G:/ANSYS Inc/v261/AnsysEM/ansysedt.exe",
        injected_hfss=hfss,
        injected_desktop=object(),
        injected_pid=1,
    )
    out = be.create_setup_and_sweep(
        setup_name="Setup1",
        sweep_name="Sweep1",
        fmin_ghz=2.0,
        fmax_ghz=4.0,
        count=11,
        solution_freq_ghz=3.0,
        sweep_type="Discrete",
    )
    assert out["ok"] is True
    setup = hfss.setups[0]
    assert setup.freq_kwargs
    first = setup.freq_kwargs[0]
    assert first["unit"] == "GHz"
    assert first["start_frequency"] == 2.0
    assert first["stop_frequency"] == 4.0
    assert "freqstart" not in first
