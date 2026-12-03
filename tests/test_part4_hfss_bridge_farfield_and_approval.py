"""Offline Part 4 acceptance. Live calls use SDK/constructor doubles only."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from antenna_agent.agent.tools import ALLOWED_TOOL_NAMES, TOOL_SCHEMAS
from antenna_agent.cli import main
from antenna_agent.hfss import _bridge_worker as worker, bridge
from antenna_agent.hfss.copy_guard import record_owned_work_copy
from antenna_agent.hfss.farfield import FORMAT
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.hfss.protocol import validate_worker_payload
from antenna_agent.hfss.request_identity import solve_content_hash
from antenna_agent.hfss.scripted import ScriptedHfssBackend
from antenna_agent.hfss.sdk_stub import SdkStubBackend
from antenna_agent.modeling import builder, preflight_check_modeling_plan, pyramidal_horn_recipe
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan
from antenna_agent.modeling.families import (
    ADVANCED_BUILDER_OPERATIONS, BUILDER_OPERATIONS, UNIVERSAL_CAD_OPERATIONS,
)
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.security.approval import (
    APPROVAL_OPS, OP_LEVEL, OPS_REQUIRE_CONTENT_HASH, issue_approval, revoke_approval, set_approval_mode,
)


@pytest.fixture(autouse=True)
def _job_store(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    monkeypatch.delenv("ANTENNA_AGENT_SDK_STUB_ANALYZE", raising=False)
    monkeypatch.delenv("ANTENNA_AGENT_SDK_STUB_EXPORT", raising=False)
    monkeypatch.delenv("ANTENNA_AGENT_HFSS_BACKEND", raising=False)
    monkeypatch.delenv("ANTENNA_AGENT_HFSS_SCRIPTED_DESIGNS", raising=False)
    monkeypatch.setenv("ANTENNA_AGENT_APPROVAL_TRUST_ROOT", str(tmp_path.with_name(tmp_path.name + "-trust")))


def _run(op, payload):
    return bridge.run_bridge(bridge_python=sys.executable, operation=op, payload=payload)


def _cli(capsys, workspace, op, *args, code=0):
    assert main([op, "--workspace", str(workspace), *args]) == code
    return json.loads(capsys.readouterr().out)


def _issue(workspace, op, target, digest):
    token = issue_approval(op, workspace=workspace, target=target, content_hash=digest, reason="Offline acceptance")
    assert token["ok"], token
    return token


def test_frozen_contracts():
    assert bridge.PLANNED_EXTENSION_OPS == frozenset({"add_parametric_setup", "create_report"})
    assert not (bridge.PLANNED_EXTENSION_OPS & bridge.ALLOWED_OPS)
    assert "analyze" not in bridge.ALLOWED_OPS
    assert "export_farfield" in bridge.ALLOWED_OPS
    assert bridge.bridge_timeout_seconds("export_farfield", max_wall_time_minutes=6) == 365.0
    assert tuple(map(len, (BUILDER_OPERATIONS, ADVANCED_BUILDER_OPERATIONS,
                          UNIVERSAL_CAD_OPERATIONS, TOOL_SCHEMAS, ALLOWED_TOOL_NAMES))) == (6, 13, 19, 16, 32)


@pytest.mark.parametrize(("operation", "worker_ok", "exit_code", "authorized", "expected"), [
    ("submit_analyze", True, 0, True, (True, True)),
    ("submit_analyze", True, 0, False, (True, False)),
    ("submit_analyze", False, 1, True, (False, False)),
    ("submit_analyze", True, 1, True, (False, False)),
    ("query_solve_status", True, 0, True, (True, False)),
    ("query_solve_status", False, 1, True, (False, False)),
    *((op, True, 0, True, (False, False)) for op in sorted(
        bridge.ALLOWED_OPS - {"submit_analyze", "query_solve_status"}
    )),
])
def test_bridge_top_level_solve_markers(monkeypatch, operation, worker_ok, exit_code, authorized, expected):
    output = {
        "protocol_version": 1, "operation": operation, "ok": worker_ok, "hfss_solved": True,
        "analyze_called": operation == "submit_analyze", "solve_authorized": True,
    }
    process = subprocess.CompletedProcess([], exit_code, json.dumps(output), "")
    monkeypatch.setattr(bridge.subprocess, "run", lambda *a, **kw: process)
    monkeypatch.setattr(bridge, "_run_build_process", lambda *a, **kw: process)
    report = _run(operation, {"solve_authorized": authorized})
    assert (report["hfss_solved"], report["solve_authorized"]) == expected


def _build_request(tmp_path, plan, **extra):
    return {
        "workspace": str(tmp_path), "project_rel": "hfss_work/demo.aedt",
        "plan": plan, "design_name": plan["design_name"], "backend_mode": "scripted", **extra,
    }


def _bad_geometry(plan, defect):
    plan = deepcopy(plan)
    if defect == "overlapping port sheets":
        plan["ports"].append({**plan["ports"][0], "name": "OverlappingPort"})
    elif defect == "undrilled conductor/dielectric":
        copper = next(ent for ent in plan["entities"] if ent["type"] == "box")
        plan["entities"].append({**deepcopy(copper), "id": "dielectric", "material": "FR4_epoxy"})
    else:
        plan["variables"] = {"rate": "0.02/mm"}
    return attach_plan_digest(plan)


@pytest.mark.parametrize("defect", ["overlapping port sheets", "undrilled conductor/dielectric", "design variable"])
@pytest.mark.parametrize("mode", ["scripted", "live"])
def test_build_preflight_refuses_before_constructing_backend(tmp_path, monkeypatch, defect, mode):
    from antenna_agent.hfss import live_build

    backend = Mock(side_effect=AssertionError("backend must not launch"))
    monkeypatch.setattr(builder, "ScriptedBuildBackend", backend)
    monkeypatch.setattr(live_build, "LiveBuildBackend", backend)
    plan = _bad_geometry(build_center_fed_dipole_plan(), defect)
    result, code = worker._handle_build_project(_build_request(tmp_path, plan, backend_mode=mode))
    assert code != 0 and result["status"] == "refused"
    assert result["aedt_pid"] is None and result["owned_by_this_build"] is False
    assert result["release"] == {"status": "not_attempted", "reason": "preflight_failed"}
    assert result["build_report"]["error"] == {"type": "preflight_failed", "message": "; ".join(result["errors"])}
    assert result["errors"] == result["build_report"]["preflight"]["errors"]
    assert any(defect in message for message in result["errors"]), result
    assert validate_worker_payload(result, operation="build_project", exit_code=code)["contract_ok"]
    backend.assert_not_called()
    assert not (tmp_path / "hfss_work").exists()


def test_valid_dipole_passes_bridge_preflight(tmp_path):
    plan = build_center_fed_dipole_plan()
    assert preflight_check_modeling_plan(plan)["ok"]
    result = _run("build_project", _build_request(tmp_path, plan))
    assert result["business_ok"] and result["result"]["build_report"]["preflight"]["ok"]


def test_skip_preflight_is_explicit_and_does_not_skip_builder_validation(tmp_path):
    plan = _bad_geometry(build_center_fed_dipole_plan(), "design variable")
    result = _run("build_project", _build_request(tmp_path, plan, skip_preflight=True))
    assert result["contract_ok"] and not result["business_ok"]
    assert result["result"]["build_report"]["validation"]["extensions_not_executed"] == ["variables"]


class _FarFieldSdk:
    """PyAEDT 1.8 shapes with NumPy arrays and explicit intrinsic units."""

    def __init__(self):
        self.setups = []
        self.post = self
        self.sweep_args = None
        self.sphere_args = None
        self.report_args = []
        self.reject_sphere = False

    def create_setup(self, name):
        setup = SimpleNamespace(name=name, props={}, update=lambda: True)
        self.setups.append(setup)
        return setup

    def create_linear_count_sweep(
        self, setup, unit, start_frequency, stop_frequency, num_of_freq_points, name,
        save_fields, save_rad_fields, sweep_type,
    ):
        self.sweep_args = (setup, unit, start_frequency, stop_frequency, num_of_freq_points,
                           name, save_fields, save_rad_fields, sweep_type)
        return object()

    def insert_infinite_sphere(
        self, definition="Theta-Phi", phi_start=0, phi_stop=180, phi_step=10, theta_start=0,
        theta_stop=180, theta_step=10, units="deg", custom_radiation_faces=None,
        custom_coordinate_system=None, use_slant_polarization=False, polarization_angle=45, name=None,
    ):
        self.sphere_args = (definition, phi_start, phi_stop, phi_step, theta_start, theta_stop, theta_step, units, name)
        return False if self.reject_sphere else SimpleNamespace(name=name)

    def get_solution_data(
        self, expressions, setup_sweep_name, domain, variations, primary_sweep_variable, report_category, context,
    ):
        expr = expressions[0]
        self.report_args.append((expr, setup_sweep_name, report_category, context, variations))
        if expr in {"dB(GainTotal)", "TotalEfficiency"}:
            return False
        if expr == "RadiationEfficiency":
            return SimpleNamespace(
                intrinsics={"Freq": np.array([10, 11])}, units_sweeps={"Freq": "GHz"},
                units_data={expr: "%"}, full_matrix_real_imag=({expr: np.array([[10, 75], [11, 80]])}, {}),
            )
        data = {
            "dB(RealizedGainTotal)": [-4, 2, 6, -2, 50, 51, 52, 53],
            "dB(DirTotal)": [0, 5, 9, 2, 50, 51, 52, 53],
            "dB(AxialRatioValue)": [6, 3, 1, 7, 50, 51, 52, 53],
        }[expr]
        coordinates = [(freq, theta, phi) for freq in (10e9, 11e9)
                       for phi in (0.0, np.pi / 2) for theta in (-np.pi / 6, np.pi / 6)]
        return SimpleNamespace(
            intrinsics={"Freq": np.array([10e9, 11e9]), "Theta": np.array([-np.pi / 6, np.pi / 6]),
                        "Phi": np.array([0.0, np.pi / 2])},
            units_sweeps={"Freq": "Hz", "Phi": "rad", "Theta": "rad"},
            full_matrix_real_imag=({expr: np.column_stack((coordinates, data))}, {}),
        )


def _live_double(sdk):
    backend = LivePyaedtBackend(aedt_version="2026.1", expected_executable="offline-double")
    backend._owned = True
    backend._hfss = sdk
    return backend


def test_live_sdk_setup_and_farfield_numpy():
    sdk = _FarFieldSdk()
    backend = _live_double(sdk)
    out = backend.create_setup_and_sweep(
        setup_name="Setup1", fmin_ghz=10, fmax_ghz=11, count=2, save_rad_fields=True, infinite_sphere=True,
    )
    assert out["infinite_sphere"] == {"name": "InfiniteSphere1", "created": True}
    assert sdk.sphere_args == ("Theta-Phi", 0, 360, 15, -180, 180, 5, "deg", "InfiniteSphere1")
    assert sdk.sweep_args == ("Setup1", "GHz", 10, 11, 2, "Sweep1", False, True, "Discrete")
    result = backend.export_farfield(setup_name="Setup1", sweep_name="Sweep1", frequency_ghz=10)
    assert result["ok"] and result["format"] == FORMAT and result["source_mode"] == "live"
    assert result["peak_realized_gain_dbi"] == 6 and result["peak_directivity_dbi"] == 9
    assert result["min_axial_ratio_db"] == 1 and result["radiation_efficiency"] == 0.75
    assert result["efficiency_raw"]["radiation_efficiency"] == {"value": 75, "unit": "%"}
    assert result["peak_gain_dbi"] is result["total_efficiency"] is None
    assert result["beam_peak_theta_deg"] == pytest.approx(-30.0)
    assert result["beam_peak_phi_deg"] == pytest.approx(90.0)
    assert result["principal_cuts"][0]["theta_deg"] == pytest.approx([-30.0, 30.0])
    assert result["principal_cuts"][1]["realized_gain_dbi"] == [6, -2]
    assert result["available_frequencies_ghz"] == [10.0, 11.0]
    assert sdk.report_args[0][1:4] == ("Setup1 : Sweep1", "Far Fields", "InfiniteSphere1")
    missing = backend.export_farfield(frequency_ghz=12)
    assert not missing["ok"] and missing["peak_realized_gain_dbi"] is None and missing["principal_cuts"] == []
    sdk.reject_sphere = True
    failed = backend.create_setup_and_sweep(
        setup_name="Setup2", fmin_ghz=10, fmax_ghz=11,
        infinite_sphere={"name": "CustomSphere", "theta_step": 8},
    )
    assert not failed["ok"] and "insert_infinite_sphere" in failed["errors"][0]
    assert sdk.sphere_args[-3:] == (8, "deg", "CustomSphere")


@pytest.mark.parametrize(("backend", "mode"), [(ScriptedHfssBackend, "scripted"), (SdkStubBackend, "sdk_stub")])
def test_offline_backends_and_worker_round_trip(tmp_path, backend, mode):
    work = tmp_path / "work.aedt"
    work.write_text("$begin 'AnsoftProject'", encoding="ascii")
    design = "HFSSDesign8"
    impl = backend()
    impl.open_project(work_copy=str(work), design_name=design, non_graphical=True)
    assert impl.create_setup_and_sweep(
        setup_name="Setup1", fmin_ghz=9, fmax_ghz=11, save_rad_fields=True, infinite_sphere=True,
    )["infinite_sphere"]["created"]
    assert impl.export_farfield()["source_mode"] == mode
    payload = {"work_copy": str(work), "backend_mode": mode, "design_name": design, "setup_name": "Setup1"}
    setup = _run("create_setup_and_sweep", {
        **payload, "fmin_ghz": 9, "fmax_ghz": 11, "save_rad_fields": True, "infinite_sphere": True,
    })
    assert setup["business_ok"] and setup["result"]["detail"]["save_rad_fields"]
    assert setup["result"]["detail"]["infinite_sphere"]["name"] == "InfiniteSphere1"
    assert not _run("export_farfield", payload)["business_ok"]
    result = _run("export_farfield", {**payload, "policy_allow_live_export": True, "frequency_ghz": 11})
    assert result["business_ok"] and result["aedt_release"]["status"] == "succeeded"
    assert result["result"]["source_mode"] == mode and result["result"]["format"] == FORMAT
    assert result["result"]["frequency_ghz"] == 11 and result["hfss_solved"] is False


def test_farfield_missing_setup_releases_session(tmp_path, monkeypatch):
    work = tmp_path / "work.aedt"
    work.touch()
    backend = ScriptedHfssBackend()
    monkeypatch.setattr(worker, "_make_backend", lambda payload: backend)
    out, code = worker._handle_export_farfield({
        "policy_allow_live_export": True, "work_copy": str(work), "design_name": "HFSSDesign8", "setup_name": "Absent",
    })
    assert code != 0 and not out["ok"] and "not found" in out["error"]
    assert out["release"]["status"] == "succeeded" and backend.released
    assert not validate_worker_payload(
        {"ok": False, "hfss_solved": True}, operation="export_farfield", exit_code=1,
    )["contract_ok"]


def test_live_build_approval_binds_actual_plan_and_is_single_use(tmp_path, monkeypatch):
    from antenna_agent.hfss import live_build

    plan = build_center_fed_dipole_plan()
    payload = _build_request(
        tmp_path, plan, backend_mode="live", enforce_approval=True, aedt_version="2026.1",
        expected_executable="offline-double",
    )
    factory = Mock()
    monkeypatch.setattr(live_build, "LiveBuildBackend", factory)
    monkeypatch.setattr(builder, "execute_modeling_plan", lambda *a, **kw: {"ok": True})
    assert {"build_live_project", "create_setup_and_sweep"} <= APPROVAL_OPS & OPS_REQUIRE_CONTENT_HASH
    assert OP_LEVEL["build_live_project"] == OP_LEVEL["create_setup_and_sweep"] == 3
    set_approval_mode(tmp_path, "off")
    denied, _ = worker._handle_build_project(payload)
    assert denied["status"] == "refused" and denied["error_type"] == "approval_untrusted"
    target = payload["project_rel"]
    wrong = _issue(tmp_path, "build_live_project", target, "0" * 64)
    mismatch, _ = worker._handle_build_project(payload)
    assert mismatch["error_type"] == "approval_hash_mismatch"
    revoke_approval(tmp_path, wrong["approval_id"])
    _issue(tmp_path, "build_live_project", target, plan["plan_hash"])
    tampered = {**plan, "case_id": "other"}
    result, _ = worker._handle_build_project({**payload, "plan": tampered})
    assert result["build_report"]["error"]["type"] == "plan_identity_mismatch"
    factory.assert_not_called()
    allowed, code = worker._handle_build_project(payload)
    assert code == 0 and allowed["ok"]
    replay, _ = worker._handle_build_project(payload)
    assert replay["error_type"] == "approval_consumed"
    factory.assert_called_once()


def test_submit_approval_recomputed_and_consumed_before_job_or_backend(tmp_path, monkeypatch):
    work = tmp_path / "work.aedt"
    work.write_bytes(b"first")
    record_owned_work_copy(tmp_path, work)
    digest = solve_content_hash(work, "DipoleDemo", "Setup1")
    payload = {
        "workspace": str(tmp_path), "target_rel": work.name, "work_copy": str(work),
        "content_hash": digest, "enforce_approval": True, "solve_authorized": True,
        "policy_allow_live_analyze": True, "backend_mode": "sdk_stub", "design_name": "DipoleDemo",
        "setup_name": "Setup1", "action_id": "part4", "max_solve_attempts": 1,
    }
    factory = Mock(side_effect=lambda payload: SdkStubBackend())
    monkeypatch.setattr(worker, "_make_backend", factory)
    denied, _ = worker._handle_submit_analyze(payload)
    assert denied["error_type"] == "approval_untrusted" and not denied["analyze_called"]
    wrong = _issue(tmp_path, "submit_live_solve", work.name, "0" * 64)
    mismatch, _ = worker._handle_submit_analyze(payload)
    assert mismatch["error_type"] == "approval_hash_mismatch"
    revoke_approval(tmp_path, wrong["approval_id"])
    _issue(tmp_path, "submit_live_solve", work.name, digest)
    work.write_bytes(b"edited")
    changed, _ = worker._handle_submit_analyze(payload)
    assert changed["error_type"] == "approval_hash_mismatch" and not changed["hfss_solved"]
    no_workspace, _ = worker._handle_submit_analyze({k: v for k, v in payload.items() if k != "workspace"})
    assert no_workspace["error_type"] == "approval_request_invalid"
    factory.assert_not_called()
    assert not (tmp_path / "jobs").exists()
    work.write_bytes(b"first")
    allowed, code = worker._handle_submit_analyze(payload)
    assert code == 0 and allowed["analyze_called"]
    replay, _ = worker._handle_submit_analyze(payload)
    assert replay["error_type"] == "approval_consumed" and not replay["analyze_called"]
    factory.assert_called_once()


def test_cli_build_solve_and_export_offline(tmp_path, capsys):
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(pyramidal_horn_recipe()), encoding="utf-8")
    work = "hfss_work/horn.aedt"
    built = _cli(capsys, tmp_path, "hfss-build", "--from-spec", recipe.name, "--output-rel", work,
                 "--design-name", "Part4Horn")
    assert built["preflight"]["ok"] and built["build_report"]["reopen_comparison"]["ok"]
    assert built["plan_hash"] and not built["hfss_solved"]
    options = ("--work-copy", work, "--design-name", "Part4Horn", "--backend-mode", "scripted")
    dry_run = _cli(capsys, tmp_path, "hfss-solve", *options)
    assert dry_run["result"]["setup_verified"] and not dry_run["analyze_called"]
    denied = _cli(capsys, tmp_path, "hfss-solve", *options, "--execute-solve", code=2)
    assert denied["status"] == "refused" and not denied["solve_authorized"]
    token = _cli(capsys, tmp_path, "approve", "--op", "submit_live_solve", "--target", work,
                 "--reason", "Offline acceptance", "--content-hash", dry_run["content_hash"])
    assert token["ok"]
    submitted = _cli(capsys, tmp_path, "hfss-solve", *options, "--execute-solve", "--action-id", "cli-acceptance")
    assert submitted["analyze_called"] and submitted["solve_authorized"] and not submitted["hfss_solved"]
    replay = _cli(capsys, tmp_path, "hfss-solve", *options, "--execute-solve", "--action-id", "cli-acceptance", code=2)
    assert replay["result"]["error_type"] == "approval_consumed"
    queried = _run("query_solve_status", {"external_job_id": submitted["result"]["external_job_id"]})
    assert queried["hfss_solved"] and not queried["solve_authorized"]
    for kind in ("sparams", "farfield", "both"):
        out_rel = f"reports/development/{kind}.json"
        exported = _cli(capsys, tmp_path, "hfss-export", *options, "--kind", kind, "--out-rel", out_rel)
        assert exported == json.loads((tmp_path / out_rel).read_text(encoding="utf-8"))
        assert not exported["hfss_solved"]
        assert ("sparams" in exported) == (kind != "farfield")
        assert ("farfield" in exported) == (kind != "sparams")
        if "farfield" in exported:
            assert exported["farfield"]["result"]["format"] == FORMAT
    _cli(capsys, tmp_path, "hfss-export", *options, "--out-rel", "../escape.json", code=2)
    _cli(capsys, tmp_path, "hfss-export", *options, "--out-rel", "reports/development/both.json", code=2)


def test_cli_build_preflight_refusal_and_bridge_flags(tmp_path, capsys, monkeypatch):
    from antenna_agent.hfss import cli_commands
    from antenna_agent.hfss.bridge_build import BridgeBuildBackend

    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}", encoding="utf-8")
    args = ("--from-spec", recipe.name, "--output-rel", "hfss_work/demo.aedt")
    missing = _cli(capsys, tmp_path, "hfss-build", *args, code=2)
    assert missing["status"] == "needs_evidence"
    recipe.write_text(json.dumps(pyramidal_horn_recipe()), encoding="utf-8")
    from antenna_agent.modeling import dispatcher

    real_compile = dispatcher.build_plan_from_spec

    def invalid_plan(*args, **kwargs):
        plan = real_compile(*args, **kwargs)
        plan = _bad_geometry(plan, "design variable")
        plan["preflight"] = preflight_check_modeling_plan(plan)
        return plan

    monkeypatch.setattr(dispatcher, "build_plan_from_spec", invalid_plan)
    refused = _cli(capsys, tmp_path, "hfss-build", *args, code=2)
    assert refused["status"] == "refused" and not (tmp_path / args[-1]).exists()
    monkeypatch.setattr(dispatcher, "build_plan_from_spec", real_compile)
    monkeypatch.setattr(cli_commands, "_config", lambda *a: {
        "bridge_python": sys.executable, "aedt_version": "2026.1", "expected_executable": "offline-double",
    })
    request = Mock(return_value={"status": "timeout", "state": "unknown"})
    monkeypatch.setattr(bridge, "run_bridge", request)
    _cli(capsys, tmp_path, "hfss-build", *args, "--backend-mode", "live", "--graphical", "--no-preflight", code=1)
    payload = request.call_args.kwargs["payload"]
    assert payload["enforce_approval"] and payload["skip_preflight"] and not payload["non_graphical"]
    assert payload["plan"]["plan_hash"] == payload["content_hash"]
    assert BridgeBuildBackend.executes_plan_at_once


def test_cli_live_setup_approval_and_dry_run_are_independent(tmp_path, capsys, monkeypatch):
    from antenna_agent.hfss import cli_commands

    work = tmp_path / "copy.aedt"
    work.write_text("$begin 'AnsoftProject'", encoding="utf-8")
    record_owned_work_copy(tmp_path, work)
    config = tmp_path / "hfss.json"
    config.write_text(json.dumps({
        "bridge_python": sys.executable, "aedt_version": "2026.1", "expected_executable": "offline-double",
    }), encoding="utf-8")
    mocked_backend = Mock(side_effect=lambda p: ScriptedHfssBackend(design_list=["DipoleDemo"]))
    monkeypatch.setattr(worker, "_make_backend", mocked_backend)
    calls = []

    def invoke(_interpreter, op, payload):
        calls.append(op)
        if op == "create_setup_and_sweep":
            body, code = worker._handle_create_setup_and_sweep(payload)
            return {"status": "ok" if not code else "failed", "business_ok": code == 0, "result": body}
        assert op == "validate_solve_ready"
        return _run(op, {**payload, "backend_mode": "scripted"})

    monkeypatch.setattr(cli_commands, "_call", invoke)
    args = ("--work-copy", work.name, "--design-name", "DipoleDemo", "--config", config.name,
            "--create-setup", "--fmin-ghz", "9", "--fmax-ghz", "11", "--save-rad-fields", "--infinite-sphere")
    denied = _cli(capsys, tmp_path, "hfss-solve", *args, code=2)
    assert denied["setup_result"]["result"]["error_type"] == "approval_untrusted"
    mocked_backend.assert_not_called()
    _issue(tmp_path, "create_setup_and_sweep", work.name, denied["setup_content_hash"])
    approved = _cli(capsys, tmp_path, "hfss-solve", *args)
    assert approved["setup_result"]["result"]["detail"]["infinite_sphere"]["created"]
    assert approved["dry_run"] and not approved["analyze_called"]
    assert calls == ["create_setup_and_sweep", "create_setup_and_sweep", "validate_solve_ready"]


def test_cli_sdk_stub_export_resolves_matching_owned_solve(tmp_path, capsys):
    work = tmp_path / "stub.aedt"
    work.write_text("$begin 'AnsoftProject'", encoding="utf-8")
    record_owned_work_copy(tmp_path, work)
    args = ("--work-copy", work.name, "--design-name", "DipoleDemo", "--backend-mode", "sdk_stub")
    digest = solve_content_hash(work, "DipoleDemo", "Setup1")
    _issue(tmp_path, "submit_live_solve", work.name, digest)
    run = _cli(capsys, tmp_path, "hfss-solve", *args, "--execute-solve")
    exported = _cli(capsys, tmp_path, "hfss-export", *args)
    assert exported["solve_status"]["hfss_solved"]
    assert exported["sparams"]["result"]["external_job_id"] == run["result"]["external_job_id"]
    assert exported["farfield"]["result"]["source_mode"] == "sdk_stub"
