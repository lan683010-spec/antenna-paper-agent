"""Bridge build channel, heavy-op timeouts, and family extension slots."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from antenna_agent.hfss.bridge import ALLOWED_OPS, PLANNED_EXTENSION_OPS, run_bridge
from antenna_agent.hfss.bridge_build import BridgeBuildBackend
from antenna_agent.modeling import families
from antenna_agent.modeling.builder import ScriptedBuildBackend
from antenna_agent.modeling.families import (
    BUILDER_OPERATIONS,
    AntennaFamilySpec,
    describe_families,
    family_supported,
    get_family,
    list_families,
    register_family,
)
from antenna_agent.modeling.identity import PLAN_DIGEST_FIELDS, attach_plan_digest, plan_content_digest
from antenna_agent.modeling.plan import SCHEMA_OPERATIONS, build_modeling_plan
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy


def _plan(entity_ids=("arm",)):
    entities = [
        {
            "id": eid,
            "type": "box",
            "size": {"x": 1, "y": 1, "z": 2},
            "origin": {"x": 0, "y": 0, "z": 0},
            "material": "pec",
        }
        for eid in entity_ids
    ]
    operations = [{"op": "create_box", "entity_id": eid} for eid in entity_ids]
    return attach_plan_digest({
        "schema_version": 2,
        "case_id": "bridge_case",
        "design_name": "BridgeDesign",
        "length_unit": "mm",
        "entities": entities,
        "materials": [],
        "ports": [],
        "boundaries": [],
        "dependencies": [],
        "operations": operations,
        "missing": [],
    })


def _payload(tmp_path: Path, plan: dict, rel: str = "hfss_work/demo.aedt", **extra):
    body = {
        "workspace": str(tmp_path),
        "plan": plan,
        "project_rel": rel,
        "design_name": "BridgeDesign",
        "backend_mode": "scripted",
    }
    body.update(extra)
    return body


def test_allowed_ops_include_build_not_planned():
    assert "build_project" in ALLOWED_OPS
    assert not (PLANNED_EXTENSION_OPS & ALLOWED_OPS)
    assert "create_report" not in BUILDER_OPERATIONS
    assert len(BUILDER_OPERATIONS) == 6


def test_t1_scripted_build_project(tmp_path: Path):
    plan = _plan()
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=_payload(tmp_path, plan),
        timeout_seconds=30,
    )
    result = bridge["result"]
    assert bridge["status"] == "ok", bridge
    assert result["status"] == "ok"
    assert len(result["operations"]) == len(plan["operations"])
    assert all(row["status"] == "applied" for row in result["operations"])


def test_t2_sdk_stub_created_objects_match_in_process(tmp_path: Path):
    plan = _plan(("arm", "gap"))
    rel = "hfss_work/stub.aedt"
    project = tmp_path / rel
    local = ScriptedBuildBackend()
    local.create_project(project_path=tmp_path / "in_process.aedt", design_name="BridgeDesign")
    for op in plan["operations"]:
        assert local.apply_operation(op, plan)["status"] == "applied"
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=_payload(tmp_path, plan, rel=rel, backend_mode="sdk_stub"),
        timeout_seconds=30,
    )
    remote = bridge["result"]["created_objects"]
    assert remote == local.created_objects
    assert project.is_file()


def test_t3_live_missing_aedt_version(tmp_path: Path):
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=_payload(tmp_path, _plan(), backend_mode="live"),
        timeout_seconds=30,
    )
    result = bridge["result"]
    assert result["status"] == "failed"
    assert "aedt_version" in result["error"]


def test_t4_existing_project_refused(tmp_path: Path):
    rel = "hfss_work/exists.aedt"
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("already", encoding="utf-8")
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=_payload(tmp_path, _plan(), rel=rel),
        timeout_seconds=30,
    )
    assert bridge["result"]["status"] == "refused"
    assert "refusing to overwrite existing project" in bridge["result"]["error"]


def test_t5_project_rel_escape_rejected(tmp_path: Path):
    for rel in ("../../escape.aedt", str(tmp_path / "abs.aedt")):
        bridge = run_bridge(
            bridge_python=sys.executable,
            operation="build_project",
            payload=_payload(tmp_path, _plan(), rel=rel),
            timeout_seconds=30,
        )
        assert "PathSafetyError" in bridge["result"]["error"]


def test_t6_failed_op_keeps_prefix(tmp_path: Path):
    plan = _plan(("arm", "missing"))
    plan["entities"] = [plan["entities"][0]]
    plan = attach_plan_digest(plan)
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=_payload(tmp_path, plan, rel="hfss_work/partial.aedt"),
        timeout_seconds=30,
    )
    result = bridge["result"]
    assert result["status"] == "failed"
    assert result["failed_op"] == "create_box"
    assert result["failed_op_index"] == 1
    assert result["operations"][0]["status"] == "applied"
    assert result["operations"][0]["op"] == "create_box"
    assert result["operations"][1]["status"] == "failed"


def test_t7_timeout_is_unknown_and_keeps_pid(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_BRIDGE_ALLOW_TEST_SLEEP", "1")
    payload = _payload(tmp_path, _plan(), rel="hfss_work/slow.aedt")
    payload["_test_sleep_seconds"] = 30
    bridge = run_bridge(
        bridge_python=sys.executable,
        operation="build_project",
        payload=payload,
        timeout_seconds=8,
    )
    assert bridge["status"] == "timeout"
    assert bridge["state"] == "unknown"
    assert bridge["aedt_release"]["status"] == "unknown"
    assert bridge["retried"] is False
    assert bridge["pid"]
    assert "release_desktop" in bridge["aedt_release"]["note"]


def test_heavy_timeout_not_clipped_to_120_seconds():
    adapter = LiveSolveAdapter(policy=SolvePolicy(max_wall_time_minutes=30))
    heavy = adapter._bridge_timeout_seconds("submit_analyze", {})
    build = adapter._bridge_timeout_seconds("build_project", {"max_wall_time_minutes": 30})
    fast = adapter._bridge_timeout_seconds("ping", {"max_wall_time_minutes": 30})
    readonly = adapter._bridge_timeout_seconds("read_readonly", {})
    assert heavy == 1805.0
    assert build == 1805.0
    assert fast <= 120.0
    assert readonly <= 120.0
    soon = adapter._bridge_timeout_seconds(
        "submit_analyze",
        {"deadline_unix": __import__("time").time() + 2},
    )
    assert soon <= 3.5


def test_family_registry_and_extension_slots_do_not_change_digest(monkeypatch):
    monkeypatch.setattr(families, "_REGISTRY", families._REGISTRY.copy())
    assert get_family("center_fed_straight_dipole") is not None
    assert family_supported("microstrip_probe_fed_patch") is True
    assert family_supported("not_a_family") is False
    described = describe_families()
    assert described["builder_operations"] == sorted(BUILDER_OPERATIONS)
    assert SCHEMA_OPERATIONS == __import__(
        "antenna_agent.modeling.plan", fromlist=["SUPPORTED_OPS"]
    ).SUPPORTED_OPS
    register_family(
        AntennaFamilySpec(
            family_id="test_only_family",
            title="Test",
            status="declared",
            note="not executable",
            required_entities=(),
            required_ports=0,
        )
    )
    assert any(spec.family_id == "test_only_family" for spec in list_families())
    assert family_supported("test_only_family") is False
    plain = build_modeling_plan(case_id="c", design_name="d", entities=[], operations=[])
    assert "variables" not in plain
    assert "optimetrics" not in plain
    assert "reports" not in plain
    digest = plan_content_digest(plain)
    with_ext = build_modeling_plan(
        case_id="c",
        design_name="d",
        entities=[],
        operations=[],
        variables={"arm_mm": 28},
        optimetrics=[{"name": "sweep"}],
        reports=[{"name": "s11"}],
    )
    assert plan_content_digest(with_ext) == digest
    assert "variables" not in PLAN_DIGEST_FIELDS
    assert with_ext["validation"]["extensions_pending"] == ["variables", "optimetrics", "reports"]
    assert with_ext["validation"]["executable"] is False
    assert "not executed" in " ".join(with_ext["validation"]["warnings"])


def test_bridge_backend_imports_without_pyaedt():
    source = """
import sys
class NoSdk:
    def find_spec(self, name, *args):
        if name == "ansys" or name.startswith(("ansys.", "pyaedt")):
            raise AssertionError("unexpected SDK import: " + name)
sys.meta_path.insert(0, NoSdk())
from antenna_agent.hfss.bridge_build import BridgeBuildBackend
from antenna_agent.hfss.live_build import LiveBuildBackend
from antenna_agent.modeling.builder import execute_modeling_plan
from antenna_agent.solve.live_adapter import LiveSolveAdapter
assert BridgeBuildBackend.executes_plan_at_once is True
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=30)


def test_t8_missing_bridge_python_does_not_fall_back(tmp_path: Path):
    from antenna_agent.pipeline.mainline import _stage_modeling

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        __import__("json").dumps(
            {
                "case_id": "BridgeOnly",
                "design_name": "D",
                "entities": [
                    {
                        "id": "arm",
                        "type": "box",
                        "size": {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 0, "y": 0, "z": 0},
                        "material": "pec",
                    }
                ],
                "operations": [{"op": "create_box", "entity_id": "arm"}],
                "missing": [],
                "length_unit": "mm",
            }
        ),
        encoding="utf-8",
    )
    stage = _stage_modeling(
        tmp_path,
        case_id="BridgeOnly",
        cfg={
            "run_modeling_build": True,
            "build_via_bridge": True,
            "modeling_plan_rel": "plan.json",
            "modeling_dry_run": True,
        },
    )
    assert stage["ok"] is False
    assert "bridge_python" in stage["error"]
    assert "LiveBuildBackend" in stage["error"]


def test_review_bridge_rejects_invalid_targets_and_existing_sidecar(tmp_path):
    from antenna_agent.hfss._bridge_worker import _handle_build_project

    for path in ("build.txt", "existing:stream.aedt", "con.aedt", "C:\\outside.aedt", "..\\escape.aedt"):
        reply, code = _handle_build_project(_payload(tmp_path, _plan(), rel=path))
        assert code == 1 and "PathSafetyError" in reply["error"], reply
    project = tmp_path / "build.aedt"
    sidecar = tmp_path / "build.aedt.build.json"
    sidecar.write_text("foreign artifact", encoding="utf-8")
    reply, code = _handle_build_project(_payload(tmp_path, _plan(), rel=project.name))
    assert code == 1 and reply["status"] == "refused"
    assert not project.exists()
    assert sidecar.read_text(encoding="utf-8") == "foreign artifact"


def test_review_worker_enforces_digest_extensions_and_operation_whitelist(tmp_path):
    from antenna_agent.hfss._bridge_worker import _handle_build_project
    from antenna_agent.paths import PathSafetyError

    plan = _plan()
    plan["entities"][0]["size"]["x"] = 42
    stale, _ = _handle_build_project(_payload(tmp_path, plan))
    assert stale["build_report"]["error"]["type"] == "plan_identity_mismatch"
    plain = _plan()
    for field, value in (("variables", {"L": 42}), ("optimetrics", [{"name": "scan"}]), ("reports", [{"name": "s11"}])):
        extended = {**plain, field: value}
        assert plan_content_digest(extended) == plan_content_digest(plain)
        reply, code = _handle_build_project(_payload(tmp_path, extended))
        assert code == 1 and reply["build_report"]["validation"]["extensions_not_executed"] == [field]
    draft = attach_plan_digest({**plain, "operations": [*plain["operations"], {"op": "create_report"}]})
    blocked, _ = _handle_build_project(_payload(tmp_path, draft))
    assert "create_report" in blocked["build_report"]["error"]["unsupported_operations"]
    expired, _ = _handle_build_project(_payload(tmp_path, plain, deadline_unix=time.time() - 1))
    assert "expired before build" in expired["error"]
    assert not (tmp_path / "hfss_work").exists()
    for operation in PLANNED_EXTENSION_OPS:
        with pytest.raises(PathSafetyError, match="not allowed"):
            run_bridge(bridge_python=sys.executable, operation=operation, payload={})


def test_review_worker_preserves_failed_prefix_from_exception(tmp_path, monkeypatch):
    from antenna_agent.hfss._bridge_worker import _handle_build_project

    real_apply = ScriptedBuildBackend.apply_operation

    def apply(backend, operation, plan):
        if operation["entity_id"] == "fails":
            raise RuntimeError("injected backend failure")
        return real_apply(backend, operation, plan)

    monkeypatch.setattr(ScriptedBuildBackend, "apply_operation", apply)
    result, code = _handle_build_project(_payload(tmp_path, _plan(("first", "fails", "later"))))
    assert code == 1 and result["error"] == "RuntimeError: injected backend failure"
    assert result["failed_op"] == "create_box" and result["failed_op_index"] == 1
    assert [(row["index"], row["status"]) for row in result["operations"]] == [(0, "applied"), (1, "failed")]
    assert [row["plan_id"] for row in result["created_objects"]] == ["first"]
    assert result["closed"] and not result["saved"]


def test_review_bridge_does_not_turn_creation_into_reopen_evidence(tmp_path, monkeypatch):
    from antenna_agent.hfss import live_build
    from antenna_agent.hfss._bridge_worker import _handle_build_project
    from antenna_agent.hfss.protocol import validate_worker_payload
    from antenna_agent.modeling.builder import execute_modeling_plan

    calls = []

    class DummyLive(ScriptedBuildBackend):
        def __init__(self, **kwargs):
            super().__init__()
            self.on_session_started = kwargs["on_session_started"]

        def create_project(self, **kwargs):
            self.on_session_started(12345)
            return super().create_project(**kwargs)

        def reopen_and_enumerate(self, **kwargs):
            calls.append("reopen")
            return {
                "status": "reopened", "reopened": True, "backend": "live",
                "objects": [], "ports": [], "boundaries": [], "release": {"status": "succeeded"},
            }

    def runner(*, operation, payload):
        calls.append(operation)
        response, code = _handle_build_project(payload)
        contract = validate_worker_payload(response, operation=operation, exit_code=code)
        return {**contract, "status": contract["bridge_status"], "result": response}

    monkeypatch.setattr(live_build, "LiveBuildBackend", DummyLive)
    plan = _plan()
    rel = "bridge.aedt"
    from antenna_agent.security.approval import issue_approval

    assert issue_approval("build_live_project", workspace=tmp_path, target=rel,
                          content_hash=plan["plan_hash"], reason="offline SDK double")["ok"]
    backend = BridgeBuildBackend(
        bridge_python=sys.executable, workspace=tmp_path, project_rel=rel, plan=plan,
        backend_mode="live", aedt_version="stub", expected_executable="stub", bridge_runner=runner,
    )
    report = execute_modeling_plan(plan, backend=backend, workspace=tmp_path, output_rel=rel)
    assert calls == ["build_project", "reopen"]
    assert report["saved"] and report["reopened"]
    assert not report["ok"] and report["error"]["type"] == "reopen_mismatch"
    assert report["created_objects"][0]["plan_id"] == "arm"
    assert report["reopen"]["objects"] == []


def test_review_live_save_does_not_overwrite_target_that_appeared(tmp_path):
    from antenna_agent.hfss.live_build import LiveBuildBackend
    from antenna_agent.paths import PathSafetyError

    class SaveSpy:
        calls = []

        def save_project(self, **kwargs):
            self.calls.append(kwargs)
            return True

    backend = LiveBuildBackend(aedt_version="fake", expected_executable="fake")
    backend._hfss = SaveSpy()
    backend.project_path = tmp_path / "out.aedt"
    backend._api_project_path = str(backend.project_path)
    backend.save()
    assert backend._hfss.calls == [{"file_name": str(backend.project_path), "overwrite": False}]
    backend.project_path.write_text("foreign", encoding="utf-8")
    with pytest.raises(PathSafetyError, match="overwrite"):
        backend.save()
    assert len(backend._hfss.calls) == 1


def test_review_timeout_before_first_worker_message_keeps_worker_pid(tmp_path, monkeypatch):
    from antenna_agent.hfss import bridge

    starts = []
    killed = []

    class TimedOutProcess:
        pid = 12345

        def __init__(self, *args, **kwargs):
            starts.append(args[0])

        def wait(self, *, timeout):
            if not killed:
                raise subprocess.TimeoutExpired("worker", timeout)
            return 1

        def kill(self):
            killed.append(self.pid)

    monkeypatch.setattr(bridge.subprocess, "Popen", TimedOutProcess)
    result = run_bridge(
        bridge_python=sys.executable, operation="build_project",
        payload=_payload(tmp_path, _plan()), timeout_seconds=0.5,
    )
    assert len(starts) == 1 and killed == [12345]
    assert result["state"] == "unknown" and not result["retried"]
    assert result["pid"] == result["worker_pid"] == 12345
    assert result["aedt_pid"] is None and result["aedt_release"]["status"] == "unknown"


def test_review_pipeline_actual_bridge_build_and_no_fallback(tmp_path):
    from antenna_agent.pipeline.mainline import _stage_modeling

    (tmp_path / "plan.json").write_text(json.dumps(_plan()), encoding="utf-8")
    cfg = {
        "run_modeling_build": True, "modeling_plan_rel": "plan.json",
        "build_via_bridge": True, "bridge_python": sys.executable, "modeling_dry_run": False,
    }
    unavailable = _stage_modeling(
        tmp_path, case_id="bridge_case", cfg={**cfg, "bridge_python": str(tmp_path / "missing.exe"),
                                             "modeling_dry_run": True},
    )
    assert not unavailable["ok"] and "bridge_python" in unavailable["error"]
    unauthorized = _stage_modeling(
        tmp_path, case_id="bridge_case", cfg={**cfg, "bridge_backend_mode": "live"},
    )
    assert not unauthorized["ok"] and "allow_live_build" in unauthorized["error"]
    stage = _stage_modeling(tmp_path, case_id="bridge_case", cfg=cfg)
    assert stage["ok"] and stage["build_backend"] == "bridge" and stage["reopened"]
    assert stage["geometry_created"] and not stage["hfss_solved"]
    assert (tmp_path / stage["result"]["output_rel"]).is_file()
    assert stage["operations"][0]["status"] == "applied"


def test_review_unknown_build_is_not_retried_on_resume(tmp_path, monkeypatch):
    from antenna_agent.hfss import bridge
    from antenna_agent.pipeline.mainline import _stage_modeling
    from antenna_agent.pipeline.resume import ResumeLedger

    calls = []

    def timeout(**kwargs):
        calls.append(kwargs)
        return {"status": "timeout", "state": "unknown", "pid": 12345, "worker_pid": 12345,
                "aedt_release": {"status": "unknown"}, "retried": False}

    monkeypatch.setattr(bridge, "run_bridge", timeout)
    (tmp_path / "plan.json").write_text(json.dumps(_plan()), encoding="utf-8")
    cfg = {
        "run_modeling_build": True, "modeling_plan_rel": "plan.json", "build_via_bridge": True,
        "bridge_python": sys.executable, "modeling_dry_run": False, "max_wall_time_minutes": 30,
    }
    stage = _stage_modeling(tmp_path, case_id="bridge_case", cfg=cfg)
    assert stage["state"] == "unknown" and stage["pid"] == 12345 and not stage["ok"]
    assert len(calls) == 1 and calls[0]["timeout_seconds"] == 1805
    ledger = ResumeLedger(tmp_path, "bridge_case", "test", "ledger.json", "initial")
    ledger.record("modeling", stage, cfg)
    held = ledger.reuse("modeling", cfg)
    assert held["reconciliation_required"] and held["state"] == "unknown"
    assert len(calls) == 1


def test_review_timeout_honors_tighter_budget_and_no_typeerror_retry():
    calls = []

    def runner(**kwargs):
        calls.append(kwargs)
        return {"status": "ok", "result": {"ok": True}}

    deadline = time.time() + 2
    adapter = LiveSolveAdapter(
        policy=SolvePolicy(max_wall_time_minutes=30, deadline_unix=deadline + 1000, allow_live_export=True),
        bridge_runner=runner,
    )
    adapter.export_sparams({"max_wall_time_minutes": 50, "deadline_unix": deadline})
    assert calls[0]["payload"]["deadline_unix"] == deadline
    assert calls[0]["payload"]["max_wall_time_minutes"] == 30
    assert 0.5 <= calls[0]["timeout_seconds"] <= 3
    assert adapter._bridge_timeout_seconds("read_readonly", {"deadline_unix": time.time() - 1}) == 0.5
    assert LiveSolveAdapter()._bridge_timeout_seconds("export_sparams", {"max_wall_time_minutes": float("inf")}) == 120

    def typeerror(**kwargs):
        calls.append(kwargs)
        raise TypeError("raised inside runner, after request")

    adapter.bridge_runner = typeerror
    with pytest.raises(TypeError, match="inside runner"):
        adapter._run_bridge("submit_analyze", {})
    assert len(calls) == 2


def test_review_family_registration_cannot_silently_replace_builtin():
    from dataclasses import replace

    built_in = get_family("center_fed_straight_dipole")
    assert register_family(built_in) == built_in
    with pytest.raises(ValueError, match="already registered"):
        register_family(replace(built_in, status="declared"))
    assert get_family(built_in.family_id) == built_in
