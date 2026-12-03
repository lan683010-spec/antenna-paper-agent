"""Batch B audit regressions. All solver interactions use in-process doubles."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from antenna_agent.hfss import _bridge_worker as worker
from antenna_agent.hfss import job_store
from antenna_agent.hfss.bridge import ALLOWED_OPS
from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.hfss.live_build import LiveBuildBackend
from antenna_agent.hfss.protocol import validate_worker_payload
from antenna_agent.modeling.dispatcher import build_plan_from_spec
from antenna_agent.modeling.patch import build_microstrip_probe_patch_plan
from antenna_agent.modeling.preflight import preflight_check_modeling_plan
from antenna_agent.modeling.universal_presets import cylindrical_dra_recipe
from antenna_agent.pipeline.mainline import _stage_modeling
from antenna_agent.solve.live_adapter import LiveSolveAdapter


def test_p1_08_real_patch_needs_recipe(tmp_path):
    cfg = {"run_modeling_build": True, "acknowledge_partial_patch": True,
           "build_partial_patch": True, "family_id": "microstrip_probe_fed_patch"}
    for result in (_stage_modeling(tmp_path, case_id="Real", cfg=cfg),
                   build_microstrip_probe_patch_plan({"case_id": "Real", **cfg}),
                   build_microstrip_probe_patch_plan(cfg)):
        assert result["status"] == "needs_evidence"
        assert result["operations"] == [] and result["paper_exact"] is False
    cfg["antenna_recipe"] = {**cylindrical_dra_recipe(), "case_id": "Real"}
    result = _stage_modeling(tmp_path, case_id="Real", cfg=cfg)
    assert result["ok"] and result["plan_source"] == "antenna_recipe_v1", result


def test_p1_09_numeric_preflight_symbolic_sdk():
    recipe = cylindrical_dra_recipe()
    recipe["variables"] = {"$R": "6mm", "H": "5mm", "Offset": "0mm"}
    ceramic = next(row for row in recipe["parts"] if row["id"] == "Ceramic")
    ceramic.update(origin=["Offset", 0, 0], radius="$R", height="H")
    recipe["parts"].append({"type": "box", "id": "Block", "origin": [-11, 0, "Offset"],
                            "size": {"x": "H/5", "y": 1, "z": 1}, "material": "pec"})
    plan = build_plan_from_spec(recipe)
    assert plan["status"] == "executable", plan["missing"]
    assert preflight_check_modeling_plan(plan)["ok"]
    entities = {row["id"]: row for row in plan["entities"]}
    assert entities["Ceramic"]["radius"] == 6 and entities["Block"]["size"]["x"] == 1
    modeler = Mock()
    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable="offline")
    backend._hfss = SimpleNamespace(modeler=modeler)
    for name, eid in (("create_cylinder", "Ceramic"), ("create_box", "Block")):
        result = backend.apply_operation({"op": name, "entity_id": eid}, plan)
        assert result["status"] == "applied"
    args = modeler.create_cylinder.call_args.kwargs
    assert (args["origin"], args["radius"], args["height"]) == (["Offset", 0, 0], "$R", "H")
    assert modeler.create_box.call_args.kwargs["sizes"] == ["H/5", 1, 1]


@pytest.mark.parametrize(("name", "scope"), [("Width", "design_variables"), ("$Width", "project_variables")])
def test_p1_10_read_uses_declared_scope(name, scope):
    manager = SimpleNamespace(project_variables={}, design_variables={})
    backend = LiveBuildBackend(aedt_version="2026.1", expected_executable="offline")
    backend._hfss = SimpleNamespace(variable_manager=manager, __setitem__=lambda *args: True)
    operation = {"op": "set_design_variable", "name": name, "expression": "2mm"}
    wrong = manager.design_variables if scope == "project_variables" else manager.project_variables
    wrong[name] = "2mm"
    assert backend.apply_operation(operation, {})["status"] == "failed"
    getattr(manager, scope)[name] = "2mm"
    assert backend.apply_operation(operation, {})["status"] == "applied"


def test_p1_11_four_operations_share_session(tmp_path):
    work = tmp_path / "work.aedt"
    work.touch()
    requests = {}
    def runner(*, operation, payload):
        requests[operation] = payload
        return {"status": "ok", "result": {"ok": True, "model_verified": True, "setup_verified": True}}
    config = {"expected_executable": "C:/sdk/ansysedt.exe", "path_alias": {"from": "G:/a", "to": "G:/b"}}
    adapter = LiveSolveAdapter(workspace=tmp_path, bridge_runner=runner, hfss_config=config,
                               policy={"allow_live_analyze": True, "allow_live_export": True})
    spec = {"mode": "live", "work_copy_rel": work.name, "aedt_version": "2026.1", "setup_name": "S",
            "design_name": "D", "solve_authorized": True}
    adapter.validate_solve_ready(spec)
    adapter.submit(spec, action_id="A")
    adapter.poll(spec, external_job_id="J")
    adapter.export_sparams(spec)
    assert set(requests) == {"validate_solve_ready", "submit_analyze", "query_solve_status", "export_sparams"}
    for payload in requests.values():
        assert {key: payload[key] for key in config} == config


@pytest.mark.parametrize("field", ["work_copy", "design_name", "setup_name", "backend_mode",
                                    "content_hash", "request_digest"])
def test_p1_12_refuse_conflicting_action(tmp_path, monkeypatch, field):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    (tmp_path / "w.aedt").touch()
    payload = {"action_id": "same", "work_copy": str(tmp_path / "w.aedt"), "design_name": "DipoleDemo",
               "setup_name": "Setup1", "backend_mode": "sdk_stub", "content_hash": "digest",
               "request_digest": "request", "policy_allow_live_analyze": True, "solve_authorized": True,
               "max_solve_attempts": 1}
    first, code = worker._handle_submit_analyze(payload)
    assert code == 0, first
    replay, code = worker._handle_submit_analyze(payload)
    assert code == 0 and replay["idempotent_replay"]
    other = "scripted" if field == "backend_mode" else "different"
    refused, code = worker._handle_submit_analyze({**payload, field: other})
    assert code and "identity mismatch" in refused["error"]
    assert not refused.get("external_job_id")


def test_p2_14_concurrent_job_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path))
    ids = ["a:b", "a_b", "A" * 185 + "1", "A" * 185 + "2"]
    assert len({job_store.job_path(key) for key in ids}) == 4
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(lambda _: job_store.try_create_job("job", {"updated_at": -1}), range(8))) == 1
        list(pool.map(lambda i: job_store.save_job("job", {str(i): i, "updated_at": -1}), range(12)))
    row = job_store.load_job("job")
    assert all(row[str(i)] == i for i in range(12))
    assert row["updated_at"] >= row["created_at"] > 0
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob("*.lock"))


def test_p1_13_open_preserves_results_semaphore(tmp_path, monkeypatch):
    # Stop at OpenProject so no SDK objects beyond the desktop are needed.
    work = tmp_path / "owned.aedt"
    semaphore = tmp_path / "owned.aedtresults" / "active.semaphore"
    semaphore.parent.mkdir()
    semaphore.write_bytes(b"active")
    desktop = SimpleNamespace(aedt_process_id=13, launched_by_pyaedt=True,
                              odesktop=SimpleNamespace(GetVersion=lambda: "2026.1",
                                                       OpenProject=Mock(side_effect=LookupError)))
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", SimpleNamespace(
        Desktop=lambda **kw: desktop, Hfss=Mock(), settings=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        process_iter=lambda *args: [], Process=lambda pid: SimpleNamespace(
            create_time=lambda: 12, exe=lambda: "offline.exe")))
    backend = LivePyaedtBackend(aedt_version="2026.1", expected_executable="offline.exe")
    monkeypatch.setattr("antenna_agent.hfss.solver_paths.aedt_api_path", lambda path, alias: str(path))
    with pytest.raises(LookupError):
        backend.open_project(work_copy=str(work), design_name="D", non_graphical=True)
    assert backend.session_stages()["create_time"] == 12
    assert semaphore.read_bytes() == b"active"


@pytest.mark.parametrize("backend_type", [LiveBuildBackend, LivePyaedtBackend])
def test_p1_14_reused_pid_during_wait(backend_type, monkeypatch):
    class TimeoutExpired(Exception):
        pass
    original = Mock()
    original.create_time.return_value = 10
    original.wait.side_effect = TimeoutExpired
    foreign = Mock()
    foreign.create_time.return_value = 11
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        pid_exists=lambda pid: True, Process=Mock(side_effect=[original, foreign]), TimeoutExpired=TimeoutExpired))
    backend = backend_type(aedt_version="2026.1", expected_executable="offline")
    backend._owned, backend._pid, backend._create_time = True, 42, 10
    result = backend.close_owned()
    assert result["status"] == "reconcile_required"
    for process in (original, foreign):
        process.kill.assert_not_called()
        process.terminate.assert_not_called()


@pytest.mark.parametrize("fails_at", ["open_project", "query_analyze"])
def test_p1_15_query_uses_ledger_and_releases(tmp_path, monkeypatch, fails_at):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    work = tmp_path / "job.aedt"
    work.touch()
    job_store.save_job("j", {"record_kind": "solve_job", "owned": True, "work_copy": str(work),
                             "backend_mode": "sdk_stub", "setup_name": "S", "design_name": "D"})
    backend = Mock()
    backend.close_owned.return_value = {"status": "succeeded"}
    getattr(backend, fails_at).side_effect = RuntimeError("injected failure")
    factory = Mock(return_value=backend)
    monkeypatch.setattr(worker, "_make_backend", factory)
    query = {"external_job_id": "j"}
    assert not worker._handle_query_solve({**query, "work_copy": str(tmp_path / "other.aedt")})["ok"]
    factory.assert_not_called()
    result = worker._handle_query_solve(query)
    assert result["state"] == "unknown" and result["release"]["status"] == "succeeded"
    backend.open_project.assert_called_once_with(work_copy=str(work), design_name="D", non_graphical=True)
    backend.close_owned.assert_called_once()


@pytest.mark.parametrize("failure", ["return_false", "exception", "readback", "sweep"])
def test_p1_16_setup_fails_closed(failure):
    setup = SimpleNamespace(name="S", props={}, update=Mock(return_value=failure != "return_false"))
    if failure == "exception":
        setup.update.side_effect = ValueError("bad property")
    sdk = SimpleNamespace(setups=[], create_setup=lambda **kwargs: setup,
                          get_setup=lambda name: SimpleNamespace(props={}) if failure == "readback" else setup,
                          create_linear_count_sweep=Mock(return_value=False))
    backend = LivePyaedtBackend(aedt_version="2026.1", expected_executable="offline", injected_hfss=sdk)
    out = backend.create_setup_and_sweep(setup_name="S", fmin_ghz=1, fmax_ghz=2, sweep_type="Fast")
    assert out["ok"] is False
    if failure == "sweep":
        assert [call.kwargs["sweep_type"] for call in sdk.create_linear_count_sweep.call_args_list] == ["Fast"]
    else:
        sdk.create_linear_count_sweep.assert_not_called()


def test_p2_06_temp_path_only_for_touchstone(tmp_path, monkeypatch):
    import tempfile
    from antenna_agent.hfss import live_backend

    sdk = SimpleNamespace(export_touchstone=Mock(return_value=False))
    backend = LivePyaedtBackend(aedt_version="2026.1", expected_executable="offline",
                                workspace=tmp_path, injected_hfss=sdk)
    # Exercise path mapping independently of the test runner's Unicode basetemp.
    ascii_root = Path(tempfile.gettempdir())
    if not str(ascii_root).isascii():
        pytest.skip("requires an ASCII solver path")
    mapping = Mock(return_value=str(ascii_root))
    monkeypatch.setattr("antenna_agent.hfss.solver_paths.aedt_api_path", mapping)
    sol = Mock(side_effect=[{"ok": True}, {"ok": False}])
    monkeypatch.setattr(live_backend, "_export_s11_via_solution_data", sol)
    assert backend.export_sparams()["ok"]
    mapping.assert_not_called()
    sdk.export_touchstone.assert_not_called()
    assert not backend.export_sparams()["ok"]
    mapping.assert_called_once_with(tmp_path.absolute(), None)
    path = Path(sdk.export_touchstone.call_args.args[-1])
    assert path.parent.parent == ascii_root and not path.parent.exists()


@pytest.mark.parametrize("operation", sorted(ALLOWED_OPS))
@pytest.mark.parametrize("bad", [{"ok": "true"}, {"ok": 1}, {"protocol_version": 2},
                                 {"protocol_version": True}, {"operation": "different"}])
def test_p2_07_bad_envelope(operation, bad):
    body = {"ok": True, "protocol_version": 1, "operation": operation, **bad}
    result = validate_worker_payload(body, operation=operation, exit_code=0)
    assert not result["contract_ok"] and not result["business_ok"]


def test_p3_01_one_query_diagnostic():
    result = validate_worker_payload({"protocol_version": 1, "ok": True, "analyze_called": True},
                                     operation="query_solve_status", exit_code=0)
    assert result["errors"] == ["query_solve_status must not claim analyze_called=true"]
