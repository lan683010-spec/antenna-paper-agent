"""Balanced-mode gates on real submission APIs (59)."""

from __future__ import annotations

import json

import pytest

from antenna_agent.knowledge.registry import register_source
from antenna_agent.rag.documents import POINTER_OWNER, activate_chunk_pointer
from antenna_agent.security.approval import (
    ApprovalDenied,
    ApprovalGrant,
    issue_approval,
    set_approval_grant,
)
from antenna_agent.security.approval import assert_approval  # noqa: F401 — re-export check
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run
from antenna_agent.solve.records import load_run_record, run_record_rel


def test_activate_chunk_pointer_balanced_rejects_replace(make_workspace) -> None:
    ws = make_workspace(name="ap_act_chunk", seed_examples=False, approval_mode="balanced")
    from antenna_agent.rag.documents import current_pointer_relative

    ptr = current_pointer_relative("EngineeringDemo")
    (ws / ptr).parent.mkdir(parents=True, exist_ok=True)
    (ws / ptr).write_text(
        json.dumps(
            {"owner": POINTER_OWNER, "case_id": "EngineeringDemo", "manifest_rel": "old.json"}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ApprovalDenied) as exc:
        activate_chunk_pointer(
            workspace=ws,
            registered_inputs=[],
            case_id="EngineeringDemo",
            manifest_rel="reports/development/cases/EngineeringDemo/manifest_new.json",
            processing_version="pv1",
            source_hashes=("sha256:aa",),
            chunk_count=1,
        )
    assert exc.value.payload.get("error_type") == "approval_required"
    data = json.loads((ws / ptr).read_text(encoding="utf-8"))
    assert data.get("manifest_rel") == "old.json"


def test_activate_chunk_pointer_after_approve(make_workspace) -> None:
    ws = make_workspace(name="ap_act_ok", seed_examples=False, approval_mode="balanced")
    from antenna_agent.rag.documents import current_pointer_relative

    ptr = current_pointer_relative("EngineeringDemo")
    (ws / ptr).parent.mkdir(parents=True, exist_ok=True)
    (ws / ptr).write_text(
        json.dumps({"owner": POINTER_OWNER, "case_id": "EngineeringDemo", "manifest_rel": "old.json"}),
        encoding="utf-8",
    )
    import hashlib

    old = (ws / ptr).read_bytes()
    digest = hashlib.sha256(old).hexdigest()
    manifest = "reports/development/cases/EngineeringDemo/manifest_new.json"
    bind = hashlib.sha256(f"pv1|{manifest}|2".encode()).hexdigest()
    issue_approval(
        "replace_chunk_pointer",
        workspace=ws,
        target=ptr,
        reason="test",
        target_hash=f"sha256:{digest}",
        content_hash=f"sha256:{bind}",
    )
    activate_chunk_pointer(
        workspace=ws,
        registered_inputs=[],
        case_id="EngineeringDemo",
        manifest_rel=manifest,
        processing_version="pv1",
        source_hashes=("sha256:bb",),
        chunk_count=2,
    )
    data = json.loads((ws / ptr).read_text(encoding="utf-8"))
    assert "manifest_new" in data.get("manifest_rel", "")
    assert old != (ws / ptr).read_bytes()


def test_register_source_requires_mutate_registry(make_workspace) -> None:
    ws = make_workspace(name="ap_reg", seed_examples=False, approval_mode="balanced")
    with pytest.raises(ApprovalDenied):
        register_source(
            ws,
            {
                "source_id": "caseonly.note",
                "knowledge_role": "supplement",
                "scope": "case",
                "case_id": "EngineeringDemo",
                "status": "registered",
                "title": "case supplement",
            },
        )


def test_register_source_with_grant(make_workspace) -> None:
    ws = make_workspace(name="ap_reg_ok", seed_examples=False, approval_mode="balanced")
    set_approval_grant(
        ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json")
    )
    out = register_source(
        ws,
        {
            "source_id": "caseonly.grant",
            "knowledge_role": "supplement",
            "scope": "case",
            "case_id": "EngineeringDemo",
            "status": "registered",
            "title": "granted register",
        },
    )
    assert out.get("source_id") == "caseonly.grant"
    set_approval_grant(None)


class _CountingBackend:
    def __init__(self) -> None:
        self.submit_calls = 0

    def validate_ready(self, spec):  # noqa: ANN001
        return {"ok": True}

    def submit(self, spec, action_id):  # noqa: ANN001
        self.submit_calls += 1
        return {"state": "running", "ok": True}


def test_live_submit_denied_without_side_effects(make_workspace) -> None:
    ws = make_workspace(name="ap_live_deny", seed_examples=False, approval_mode="balanced")
    wc_rel = "hfss_work/x.aedt"
    wc = ws / wc_rel.replace("/", "\\")
    wc.parent.mkdir(parents=True, exist_ok=True)
    wc.write_bytes(b"STUB")
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="live_r1",
        mode="live",
        solve_authorized=True,
        design_name="D",
        setup_name="S",
        work_copy_rel=wc_rel,
        aedt_version="2024.2",
    )
    assert prep.get("ok")
    rec_before = load_run_record(ws, case_id="EngineeringDemo", run_id="live_r1")
    assert rec_before is not None
    be = _CountingBackend()
    out = submit_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="live_r1",
        backend=be,
        allow_live_analyze=True,
    )
    assert out.get("ok") is False
    assert be.submit_calls == 0
    rec_after = load_run_record(ws, case_id="EngineeringDemo", run_id="live_r1")
    assert rec_after.get("state") == "prepared"
    assert int(rec_after.get("submit_attempts") or 0) == 0


def test_live_submit_after_approval_resumes(make_workspace) -> None:
    ws = make_workspace(name="ap_live_ok", seed_examples=False, approval_mode="balanced")
    wc_rel = "hfss_work/y.aedt"
    wc = ws / wc_rel.replace("/", "\\")
    wc.parent.mkdir(parents=True, exist_ok=True)
    wc.write_bytes(b"STUB2")
    prep = prepare_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="live_r2",
        mode="live",
        solve_authorized=True,
        design_name="D",
        setup_name="S",
        work_copy_rel=wc_rel,
        aedt_version="2024.2",
    )
    spec_hash = prep["run_record"]["spec_hash"]
    target = run_record_rel("EngineeringDemo", "live_r2")
    issue_approval(
        "submit_live_solve",
        workspace=ws,
        target=target,
        reason="live",
        content_hash=str(spec_hash),
    )
    be = _CountingBackend()
    out = submit_solve_run(
        ws,
        case_id="EngineeringDemo",
        run_id="live_r2",
        backend=be,
        allow_live_analyze=True,
    )
    assert out.get("ok") is True
    assert be.submit_calls == 1
    from antenna_agent.security.approval import require_approval

    dup = require_approval(
        "submit_live_solve",
        workspace=ws,
        target=target,
        content_hash=str(spec_hash),
    )
    assert dup.get("error_type") == "approval_consumed"