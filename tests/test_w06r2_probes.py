"""W06-R2: three Codex counterexamples + snapshot ownership + resume policy."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.policy import operator_policy, policy_snapshot
from antenna_agent.knowledge.route import route_query
from antenna_agent.modeling.dependency_resolve import (
    SNAPSHOT_OWNER,
    load_dependency_snapshot,
    persist_dependency_snapshot,
    resolve_live_dependency_blocks,
)
from antenna_agent.modeling.evidence_plan import (
    build_dependency_snapshot,
    offline_precheck_plan,
    suggest_evidence_plan,
)
from antenna_agent.modeling.identity import dependency_digest
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)


REPO = Path(__file__).resolve().parents[1]


def _seed_demo(ws: Path) -> str:
    rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dst = ws / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((REPO / rel).read_bytes())
    return rel


def test_w06r01_config_change_and_delete_invalidate(make_workspace):
    ws = make_workspace(name="w06r2_01", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    plan = report["candidate_plan"]
    dep = report["dependency_snapshot"]
    assert dep.get("synthetic_config", {}).get("config_rel") == rel
    assert dep["synthetic_config"].get("file_sha256")
    assert dep["synthetic_config"].get("merge_defaults") is True

    unchanged = offline_precheck_plan(
        plan, workspace=ws, dependency_snapshot=dep, resolve_live=True
    )
    assert unchanged.get("ok") is True
    assert unchanged.get("dependencies_valid") is True

    path = ws / rel
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["geometry"]["arm_length"] = 999
    path.write_text(json.dumps(cfg), encoding="utf-8")
    changed = offline_precheck_plan(
        plan, workspace=ws, dependency_snapshot=dep, resolve_live=True
    )
    assert changed.get("ok") is False
    assert changed.get("dependencies_valid") is False
    assert (changed.get("dependency_resolve") or {}).get("status") != "synthetic_config_only" or (
        changed.get("dependency_resolve") or {}
    ).get("ok") is False
    errs = " ".join(changed.get("errors") or [])
    assert "config" in errs.lower() or "hash" in errs.lower()

    path.unlink()
    deleted = offline_precheck_plan(
        plan, workspace=ws, dependency_snapshot=dep, resolve_live=True
    )
    assert deleted.get("ok") is False
    assert deleted.get("dependencies_valid") is False
    status = (deleted.get("dependency_resolve") or {}).get("status")
    assert status in {
        "config_deleted_or_missing",
        "config_stale_or_mismatch",
        "config_path_missing",
    }


def test_w06r02_explicit_deny_overrides_snapshot_authorization(make_workspace):
    ws = make_workspace(name="w06r2_02", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    policy = operator_policy(ws, case_id="EngineeringDemo")
    blocks = route_query(ws, "wavelength", policy=policy, roles=["theory"])[
        "context_blocks"
    ]
    assert blocks
    for b in blocks:
        b["used_as_plan_dependency"] = True
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=blocks,
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    assert any(
        d.get("evidence_id")
        for d in (report["dependency_snapshot"].get("dependencies") or [])
    )
    # Explicit close: False / [] must not OR back to dep.authorization.
    closed = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        knowledge_allow_shared=False,
        knowledge_allowed_libraries=[],
        knowledge_snapshot=None,
        resolve_live=True,
    )
    assert closed.get("ok") is False
    assert closed.get("dependencies_valid") is False
    assert (closed.get("dependency_resolve") or {}).get("ok") is False

    # Still valid under current matching grant.
    open_ok = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=list(policy.allowed_libraries),
        knowledge_snapshot=policy_snapshot(policy, ws),
        resolve_live=True,
    )
    assert open_ok.get("dependencies_valid") is True

    # resolve_live=False must not set dependencies_valid true.
    hist = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        live_knowledge_blocks=blocks,
        resolve_live=False,
    )
    assert hist.get("dependencies_valid") is False
    assert hist.get("ok") is False
    assert hist.get("historical_consistency") is not None


def test_w06r03_case_paper_evidence_resolves(make_workspace):
    ws = make_workspace(name="w06r2_03", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    case = "case_alpha"
    paperrel = f"config/examples/cases/{case}/paper_en.txt"
    dest = ws / paperrel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes((REPO / paperrel).read_bytes())
    pages = load_text_pages(ws, paperrel, case_id=case, doc_id=f"{case}_en")
    chunks = chunk_pages(pages)
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunks,
        registered_inputs=[dest],
        case_id=case,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    out = execute_tool(
        name="keyword_search",
        arguments={"query": "port count prototype", "top_k": 3},
        ctx=ToolContext(workspace=ws, case_id=case),
        evidence_blocks=[],
    )
    blocks = out["context_blocks"]
    assert blocks
    eid = blocks[0]["evidence_id"]
    snap = build_dependency_snapshot(
        fields=[
            {
                "field_id": "ports.count",
                "evidence_ids": [eid],
                "adopted_value": 1,
                "basis_role": "paper_fact",
            }
        ]
    )
    resolved = resolve_live_dependency_blocks(ws, snap, case_id=case)
    assert resolved.get("ok") is True, resolved
    assert resolved.get("dependencies_valid") is True
    assert any(b.get("evidence_id") == eid for b in resolved.get("live_blocks") or [])

    # Cross-case refuse.
    cross = resolve_live_dependency_blocks(ws, snap, case_id="other_case")
    assert cross.get("ok") is False


def test_w06r2_persist_reuse_checks_content(make_workspace):
    ws = make_workspace(name="w06r2_persist", seed_examples=False)
    snap = {
        "schema_version": 1,
        "dependencies": [{"kind": "field_evidence", "evidence_id": "kb|x"}],
        "software": {},
        "authorization": {},
        "synthetic_config": {},
    }
    snap["dependency_hash"] = dependency_digest(snap)
    first = persist_dependency_snapshot(ws, snap, case_id="EngineeringDemo")
    assert first.get("reused") is False
    second = persist_dependency_snapshot(ws, snap, case_id="EngineeringDemo")
    assert second.get("reused") is True

    path = ws / first["snapshot_rel"]
    foreign = json.loads(path.read_text(encoding="utf-8"))
    foreign["dependencies"] = [{"kind": "field_evidence", "evidence_id": "kb|y"}]
    # Keep same filename (hash path) but different content — must refuse reuse claim.
    path.write_text(json.dumps(foreign), encoding="utf-8")
    with pytest.raises(PathSafetyError):
        persist_dependency_snapshot(ws, snap, case_id="EngineeringDemo")

    # Strict load: missing owner refused.
    good = {
        "schema_version": 1,
        "dependencies": [],
        "software": {},
        "authorization": {},
        "synthetic_config": {"authorized": False},
        "owner": SNAPSHOT_OWNER,
        "case_id": "EngineeringDemo",
    }
    good["dependency_hash"] = dependency_digest(good)
    rel = f"reports/development/plan_dependencies/EngineeringDemo/{good['dependency_hash']}_load.json"
    # Write via persist-compatible path
    p2 = persist_dependency_snapshot(ws, good, case_id="EngineeringDemo")
    loaded = load_dependency_snapshot(
        ws, p2["snapshot_rel"], expected_case_id="EngineeringDemo"
    )
    assert loaded is not None

    bare_rel = "reports/development/plan_dependencies/EngineeringDemo/unowned.json"
    bare = ws / bare_rel
    bare.parent.mkdir(parents=True, exist_ok=True)
    bare.write_text(
        json.dumps({"dependencies": [], "dependency_hash": "x"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="foreign|unowned|missing"):
        load_dependency_snapshot(ws, bare_rel, expected_case_id="EngineeringDemo")


def test_w06r2_resume_policy_narrow_rejects_cached_plan(make_workspace):
    """Same-thread new-process: explicit policy narrow invalidates prior KB plan."""
    ws = make_workspace(name="w06r2_resume", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    policy = operator_policy(ws, case_id="EngineeringDemo")
    blocks = route_query(ws, "wavelength", policy=policy, roles=["theory"])[
        "context_blocks"
    ]
    assert blocks
    for b in blocks:
        b["used_as_plan_dependency"] = True
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=blocks,
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    payload = {
        "plan": report["candidate_plan"],
        "dep": report["dependency_snapshot"],
        "libs": list(policy.allowed_libraries),
    }
    state = ws / "reports/development/w06r2_resume_state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(payload), encoding="utf-8")

    script = f"""
import json, sys
from pathlib import Path
ws = Path({str(ws)!r})
sys.path.insert(0, {str(REPO / 'src')!r})
from antenna_agent.modeling.evidence_plan import offline_precheck_plan
data = json.loads((ws / 'reports/development/w06r2_resume_state.json').read_text(encoding='utf-8'))
# New process: continue with matching grant
ok = offline_precheck_plan(
    data['plan'], workspace=ws, dependency_snapshot=data['dep'],
    knowledge_allow_shared=True, knowledge_allowed_libraries=data['libs'],
    resolve_live=True,
)
# New process: explicit narrow
narrow = offline_precheck_plan(
    data['plan'], workspace=ws, dependency_snapshot=data['dep'],
    knowledge_allow_shared=False, knowledge_allowed_libraries=[],
    resolve_live=True,
)
print('RESUME_JSON', json.dumps({{
    'continue_ok': bool(ok.get('ok')),
    'continue_deps': bool(ok.get('dependencies_valid')),
    'narrow_ok': bool(narrow.get('ok')),
    'narrow_deps': bool(narrow.get('dependencies_valid')),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_JSON ")][-1]
    out = json.loads(line[len("RESUME_JSON ") :])
    assert out["continue_ok"] is True
    assert out["continue_deps"] is True
    assert out["narrow_ok"] is False
    assert out["narrow_deps"] is False

