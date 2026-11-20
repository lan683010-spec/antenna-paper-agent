"""A1–A10: operator approval tokens and workspace-relative I/O."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import write_new_file_in
from antenna_agent.security.approval import (
    ApprovalGrant,
    get_approval_mode,
    issue_approval,
    list_approvals,
    require_approval,
    revoke_approval,
    set_approval_grant,
    set_approval_mode,
)


def test_a1_balanced_l2_without_token(make_workspace) -> None:
    ws = make_workspace(name="apr_a1", seed_examples=False, approval_mode="balanced")
    out = require_approval(
        "replace_index_pointer",
        workspace=ws,
        target="indexes/chunks/case_alpha/pointer.json",
    )
    assert out["ok"] is False
    assert out["error_type"] == "approval_required"


def test_a2_issue_then_consume(make_workspace) -> None:
    ws = make_workspace(name="apr_a2", seed_examples=False, approval_mode="balanced")
    target = "indexes/chunks/demo/pointer.json"
    content_hash = "sha256:demo-bind"
    issued = issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target=target,
        reason="test",
        ttl_minutes=10,
        content_hash=content_hash,
    )
    assert issued["ok"]
    ok1 = require_approval(
        "replace_index_pointer", workspace=ws, target=target, content_hash=content_hash
    )
    assert ok1["ok"]
    rows = list_approvals(ws, include_consumed=True)
    assert any(r.get("consumed_at") for r in rows)
    ledger = resolve_under_workspace(ws, "reports/development/approvals/ledger.jsonl")
    assert "consumed" in ledger.read_text(encoding="utf-8")


def test_a3_double_consume_rejected(make_workspace) -> None:
    ws = make_workspace(name="apr_a3", seed_examples=False, approval_mode="balanced")
    target = "indexes/chunks/demo/pointer.json"
    bind = "sha256:a3"
    issue_approval("replace_index_pointer", workspace=ws, target=target, reason="t", content_hash=bind)
    require_approval("replace_index_pointer", workspace=ws, target=target, content_hash=bind)
    out = require_approval("replace_index_pointer", workspace=ws, target=target, content_hash=bind)
    assert out["ok"] is False
    assert out["error_type"] == "approval_consumed"


def test_a4_expired(make_workspace, monkeypatch) -> None:
    ws = make_workspace(name="apr_a4", seed_examples=False, approval_mode="balanced")
    target = "indexes/chunks/demo/pointer.json"
    issued = issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target=target,
        reason="t",
        ttl_minutes=1,
        content_hash="sha256:a4",
    )
    path = resolve_under_workspace(ws, issued["rel"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["expires_at"] = "2000-01-01T00:00:00Z"
    from antenna_agent.security.approval import _sign, _signing_key

    data["signature"] = _sign(data, _signing_key(ws))
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out = require_approval(
        "replace_index_pointer", workspace=ws, target=target, content_hash="sha256:a4"
    )
    assert out["ok"] is False
    assert out["error_type"] == "approval_expired"


def test_a5_target_mismatch(make_workspace) -> None:
    ws = make_workspace(name="apr_a5", seed_examples=False, approval_mode="balanced")
    issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target="indexes/chunks/a/pointer.json",
        reason="t",
        content_hash="sha256:a5",
    )
    out = require_approval(
        "replace_index_pointer",
        workspace=ws,
        target="indexes/chunks/b/pointer.json",
        content_hash="sha256:a5",
    )
    assert out["ok"] is False
    assert out["error_type"] == "approval_target_mismatch"


def test_a6_target_hash_mismatch(make_workspace) -> None:
    ws = make_workspace(name="apr_a6", seed_examples=False, approval_mode="balanced")
    target = "indexes/chunks/demo/pointer.json"
    issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target=target,
        reason="t",
        target_hash="sha256:dead",
        content_hash="sha256:a6",
    )
    out = require_approval(
        "replace_index_pointer",
        workspace=ws,
        target=target,
        target_hash="sha256:beef",
        content_hash="sha256:a6",
    )
    assert out["ok"] is False
    assert out["error_type"] == "approval_hash_mismatch"


def test_a7_off_mode(make_workspace) -> None:
    ws = make_workspace(name="apr_a7", seed_examples=False)
    set_approval_mode(ws, "off")
    out = require_approval(
        "replace_index_pointer",
        workspace=ws,
        target="indexes/chunks/demo/pointer.json",
    )
    assert out["ok"] is True
    assert out.get("warning")


def test_a8_ledger(make_workspace) -> None:
    ws = make_workspace(name="apr_a8", seed_examples=False)
    issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target="indexes/chunks/demo/pointer.json",
        reason="ledger",
    )
    ledger = resolve_under_workspace(ws, "reports/development/approvals/ledger.jsonl")
    assert ledger.is_file()
    lines = ledger.read_text(encoding="utf-8").strip().splitlines()
    assert any("issued" in ln for ln in lines)


def test_a9_sandbox_escape(make_workspace) -> None:
    ws = make_workspace(name="apr_a9", seed_examples=False, approval_mode="balanced")
    with pytest.raises(PathSafetyError):
        require_workspace_relative("../escape.txt")
    with pytest.raises(PathSafetyError):
        require_workspace_relative("C:/tmp/evil.txt")
    with pytest.raises(PathSafetyError):
        write_new_file_in(ws, "../outside_escape.bin", b"evil")
    outside = (ws.parent / "outside_escape.bin")
    assert not outside.is_file()


def test_a10_for_test_only_outside_pytest(monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with pytest.raises(RuntimeError, match="test-only"):
        ApprovalGrant.for_test("replace_index_pointer", "x.json")


def test_pytest_marker_alone_does_not_grant(make_workspace, monkeypatch) -> None:
    ws = make_workspace(name="apr_env", seed_examples=False)
    set_approval_mode(ws, "balanced")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with pytest.raises(RuntimeError, match="test-only"):
        ApprovalGrant.for_test("replace_index_pointer", "indexes/x.json")
    set_approval_grant(None)


def test_revoke(make_workspace) -> None:
    ws = make_workspace(name="apr_revoke", seed_examples=False, approval_mode="balanced")
    issued = issue_approval(
        "cleanup_sidecar",
        workspace=ws,
        target="indexes/chroma/sidecar.json",
        reason="revoke",
    )
    assert revoke_approval(ws, issued["approval_id"])["ok"]
    out = require_approval(
        "cleanup_sidecar",
        workspace=ws,
        target="indexes/chroma/sidecar.json",
    )
    assert out["error_type"] == "approval_required"


def test_signature_tamper_rejected(make_workspace) -> None:
    ws = make_workspace(name="apr_sig", seed_examples=False)
    set_approval_mode(ws, "balanced")
    target = "indexes/chunks/demo/pointer.json"
    issued = issue_approval(
        "replace_index_pointer",
        workspace=ws,
        target=target,
        reason="t",
        content_hash="sha256:sig",
    )
    path = resolve_under_workspace(ws, issued["rel"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["reason"] = "tampered"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out = require_approval(
        "replace_index_pointer", workspace=ws, target=target, content_hash="sha256:sig"
    )
    assert out["error_type"] == "approval_required"