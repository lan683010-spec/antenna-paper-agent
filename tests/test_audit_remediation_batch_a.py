"""Offline regression cases for the thirteen Batch A findings."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from antenna_agent.hashing import sha256_file, sha256_json
from antenna_agent.hfss import _bridge_worker as worker
from antenna_agent.hfss.bridge_build import BridgeBuildBackend
from antenna_agent.hfss.copy_guard import copy_content_hash, prepare_work_copy, verify_owned_work_copy
from antenna_agent.hfss.request_identity import solve_content_hash
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan
from antenna_agent.paths import PathSafetyError
from antenna_agent.security import approval


@pytest.mark.parametrize("flag", [{}, {"enforce_approval": False}])
@pytest.mark.parametrize("op", ["build_project", "create_setup_and_sweep", "submit_analyze"])
def test_live_worker_requires_token_before_backend(tmp_path, monkeypatch, flag, op):
    """P0-01. No operation reaches an SDK constructor even with mode off."""
    from antenna_agent.hfss.copy_guard import record_owned_work_copy
    from antenna_agent.hfss.request_identity import setup_content_hash, setup_options

    plan = build_center_fed_dipole_plan()
    work = tmp_path / "copy.aedt"
    work.write_bytes(b"fixture")
    record_owned_work_copy(tmp_path, work)
    plan_name = plan["design_name"]
    payload = {
        "workspace": str(tmp_path), "plan": plan, "project_rel": "new.aedt",
        "design_name": plan_name, "backend_mode": "live", "target_rel": work.name,
        "work_copy": str(work), "setup_name": "S", "fmin_ghz": 1, "fmax_ghz": 2,
        "policy_allow_live_analyze": True, "solve_authorized": True,
        "aedt_version": "2026.1", "expected_executable": "offline", **flag,
    }
    payload["content_hash"] = {
        "build_project": plan["plan_hash"], "submit_analyze": solve_content_hash(work, plan_name, "S"),
        "create_setup_and_sweep": setup_content_hash(work, plan_name, setup_options(payload)),
    }[op]
    approval.set_approval_mode(tmp_path, "off")
    constructor = Mock(side_effect=AssertionError("SDK boundary crossed"))
    monkeypatch.setattr(worker, "_make_backend", constructor)
    monkeypatch.setattr("antenna_agent.hfss.live_build.LiveBuildBackend", constructor)
    result, code = getattr(worker, "_handle_" + op)(payload)
    assert code and result["error_type"] == "approval_untrusted"
    constructor.assert_not_called()


def test_live_preflight_and_bridge_default(tmp_path, monkeypatch):
    plan = build_center_fed_dipole_plan()
    backend = BridgeBuildBackend(bridge_python=sys.executable, workspace=tmp_path,
                                 plan=plan, project_rel="new.aedt", backend_mode="live")
    assert backend.enforce_approval
    check = Mock(return_value={"ok": False, "errors": ["invalid geometry"]})
    monkeypatch.setattr("antenna_agent.modeling.preflight.preflight_check_modeling_plan", check)
    result, code = worker._handle_build_project({
        "workspace": str(tmp_path), "project_rel": "new.aedt", "backend_mode": "live",
        "plan": plan, "design_name": plan["design_name"], "skip_preflight": True, "preflight": False,
    })
    assert code and result["error_type"] == "preflight_failed"
    check.assert_called_once_with(plan)


def test_modeling_entry_points_require_bridge(tmp_path, monkeypatch):
    """P0-02. Exercise both callers with otherwise valid live inputs."""
    from argparse import Namespace
    from antenna_agent.cli import _cmd_modeling_build
    from antenna_agent.pipeline.mainline import _stage_modeling

    plan = build_center_fed_dipole_plan()
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    cfg = {"run_modeling_build": True, "mode": "live", "allow_live_build": True,
           "use_live_build": True, "modeling_plan_rel": "plan.json", "aedt_version": "2026.1",
           "expected_aedt_executable": "offline"}
    stage = _stage_modeling(tmp_path, case_id=plan["case_id"], cfg=cfg)
    assert not stage["ok"] and "bridge_python" in stage["error"]
    (tmp_path / "hfss.json").write_text(json.dumps({
        "aedt_version": "2026.1", "expected_executable": "offline", "non_graphical": True,
        "new_desktop": True, "student_version": False, "source_project": "original.aedt",
    }))
    args = Namespace(backend="live", config="plan.json", hfss_config="hfss.json",
                     non_graphical=True, dry_run=False, output_rel="new.aedt")
    monkeypatch.setattr("antenna_agent.modeling.dipole.load_dipole_config", lambda _: {})
    monkeypatch.setattr("antenna_agent.modeling.dipole.build_center_fed_dipole_plan", lambda _: plan)
    result, code = _cmd_modeling_build(args, tmp_path)
    assert code and result["error_type"] == "bridge_configuration_invalid"
    assert not (tmp_path / args.output_rel).exists()


def test_copy_ownership_and_content_binding(tmp_path):
    """P0-03, P1-02. Neither equal contents nor a token establishes ownership alone."""
    src = tmp_path / "source.aedt"
    src.write_bytes(b"one")
    dest = "copy.aedt"
    digest = copy_content_hash(sha256_file(src), dest)
    assert {"delete_native_project", "create_work_copy"} <= approval.OPS_REQUIRE_CONTENT_HASH
    approval.issue_approval("create_work_copy", workspace=tmp_path, target=dest,
                            reason="test", content_hash=digest)
    src.write_bytes(b"two")
    with pytest.raises(approval.ApprovalDenied):
        prepare_work_copy(source=src, workspace=tmp_path, dest_rel=dest)
    src.write_bytes(b"one")
    assert prepare_work_copy(source=src, workspace=tmp_path, dest_rel=dest)["created"]
    assert verify_owned_work_copy(tmp_path, Path(dest)) == tmp_path / dest
    with pytest.raises(PathSafetyError):
        verify_owned_work_copy(tmp_path, src)
    foreign = tmp_path / "equal.aedt"
    foreign.write_bytes(src.read_bytes())
    with pytest.raises(PathSafetyError):
        prepare_work_copy(source=src, workspace=tmp_path, dest_rel=foreign.name)
    foreign.replace(tmp_path / dest)
    with pytest.raises(PathSafetyError):
        verify_owned_work_copy(tmp_path, Path(dest))


def test_worker_dispatch_uses_shared_allowlist(monkeypatch, capsys):
    """P1-01. Even a mistakenly registered handler cannot expand the protocol."""
    assert "analyze" not in worker.OP_HANDLERS
    monkeypatch.setitem(worker.OP_HANDLERS, "analyze", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"operation": "analyze"})))
    assert worker.main() != 0 and not json.loads(capsys.readouterr().out)["ok"]


def test_external_trust_requires_isolated_valid_anchor(tmp_path, monkeypatch):
    """P1-03."""
    monkeypatch.setenv(approval._TRUST_ROOT_ENV, str(tmp_path / "inside"))
    assert not approval.ensure_approval_trust(tmp_path)["ok"]
    assert not approval.operator_trust_isolated(tmp_path)
    root = tmp_path.with_name(tmp_path.name + "-operator")
    monkeypatch.setenv(approval._TRUST_ROOT_ENV, str(root))
    assert approval.ensure_approval_trust(tmp_path)["ok"]
    assert approval.operator_trust_isolated(tmp_path)
    anchor = next(root.glob("*/trust_anchor.json"))
    anchor.write_text("{}")
    assert not approval.trust_established(tmp_path) and not approval.operator_trust_isolated(tmp_path)


def test_solve_content_identity(tmp_path):
    """P2-01."""
    work = tmp_path / "copy.aedt"
    work.write_bytes(b"project")
    assert solve_content_hash(work, "ab", "c") != solve_content_hash(work, "a", "bc")
    assert solve_content_hash(work, "ab", "c") == sha256_json({
        "kind": "submit_live_solve", "work_copy_sha256": sha256_file(work),
        "design_name": "ab", "setup_name": "c",
    })


def test_later_valid_token_selected(tmp_path, monkeypatch):
    """P2-02. Force deterministic filename order."""
    from uuid import UUID

    ids = iter([UUID("1" * 32), UUID("2" * 32)])
    # Scoped replacement leaves UUID generation used by atomic writes intact.
    monkeypatch.setattr(approval, "uuid", Mock(uuid4=lambda: next(ids)))
    req = {"workspace": tmp_path, "target": "new.aedt"}
    wrong = approval.issue_approval("build_live_project", **req, content_hash="old", reason="old")
    valid = approval.issue_approval("build_live_project", **req, content_hash="new", reason="new")
    result = approval.require_approval("build_live_project", **req, content_hash="new")
    assert result["ok"] and result["approval_id"] == valid["approval_id"]
    assert json.loads(Path(wrong["path"]).read_text())["consumed_at"] is None


def test_ui_session_keys_and_legacy_redaction(tmp_path):
    """P1-06."""
    from antenna_agent.ui.settings import UISettingsStore

    ws = tmp_path / "ws"
    ws.mkdir()
    path = tmp_path / "profiles.json"
    store = UISettingsStore(ws, secret_store_path=path)
    secret = "offline-fixture-key"
    store.update(api_key=secret)
    assert store.get_runtime_api_key() == secret and secret not in path.read_text()
    raw = json.loads(path.read_text())
    raw["keys"] = {store.public_dict()["llm_api_key_env"]: secret}
    path.write_text(json.dumps(raw))
    assert UISettingsStore(ws, secret_store_path=path).get_runtime_api_key() is None
    assert secret not in path.read_text()

