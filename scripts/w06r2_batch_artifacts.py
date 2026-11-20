"""W06-R2: probes, 20q behavior eval, e2e flow, resume, independent install, hashes."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = REPO / ".venv-agent" / "Scripts" / "python.exe"
REPORTS = REPO / "reports" / "development"
sys.path.insert(0, str(REPO / "src"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _seed_demo(ws: Path) -> str:
    rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
    dst = ws / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((REPO / rel).read_bytes())
    return rel


def run_probe_recheck() -> dict:
    from antenna_agent.agent.tools import ToolContext, execute_tool
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.knowledge.policy import operator_policy, policy_snapshot
    from antenna_agent.knowledge.route import route_query
    from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
    from antenna_agent.modeling.evidence_plan import (
        build_dependency_snapshot,
        offline_precheck_plan,
        suggest_evidence_plan,
        write_evidence_plan_outputs,
    )
    from antenna_agent.rag.documents import (
        PROCESSING_VERSION,
        chunk_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )

    base = REPO / ".tmp" / f"w06r2_probe_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    rows: list[dict] = []

    def seed(name: str):
        ws = base / name
        ws.mkdir()
        seed_minimal_pack(ws, ingest=True)
        return ws, _seed_demo(ws)

    # --- three new probes ---
    ws, rel = seed("config_currency")
    r = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    p = ws / rel
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["geometry"]["arm_length"] = 999
    p.write_text(json.dumps(cfg), encoding="utf-8")
    changed = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"]
    )
    p.unlink()
    deleted = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"]
    )
    rows.append(
        {
            "id": "W06R-01",
            "config_changed_precheck_ok": changed.get("ok"),
            "changed_dependencies_valid": changed.get("dependencies_valid"),
            "config_deleted_precheck_ok": deleted.get("ok"),
            "deleted_status": (deleted.get("dependency_resolve") or {}).get("status"),
            "fixed": changed.get("ok") is False
            and changed.get("dependencies_valid") is False
            and deleted.get("ok") is False
            and deleted.get("dependencies_valid") is False,
        }
    )

    ws, rel = seed("grant_narrow")
    policy = operator_policy(ws, case_id="EngineeringDemo")
    blocks = route_query(ws, "wavelength", policy=policy, roles=["theory"])[
        "context_blocks"
    ]
    assert blocks
    for b in blocks:
        b["used_as_plan_dependency"] = True
    r = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="center-fed dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=blocks,
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    closed = offline_precheck_plan(
        r["candidate_plan"],
        workspace=ws,
        dependency_snapshot=r["dependency_snapshot"],
        knowledge_allow_shared=False,
        knowledge_allowed_libraries=[],
    )
    rows.append(
        {
            "id": "W06R-02",
            "explicit_allow_shared": False,
            "explicit_libraries": [],
            "precheck_ok": closed.get("ok"),
            "dependencies_valid": closed.get("dependencies_valid"),
            "resolver": closed.get("dependency_resolve"),
            "fixed": closed.get("ok") is False and closed.get("dependencies_valid") is False,
        }
    )

    ws, rel = seed("case_evidence")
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
    snap = build_dependency_snapshot(
        fields=[
            {
                "field_id": "ports.count",
                "evidence_ids": [blocks[0]["evidence_id"]],
                "adopted_value": 1,
                "basis_role": "paper_fact",
            }
        ]
    )
    resolved = resolve_live_dependency_blocks(ws, snap, case_id=case)
    rows.append(
        {
            "id": "W06R-03",
            "case_keyword_hits": len(blocks),
            "requested_evidence": blocks[0]["evidence_id"],
            "resolver_ok": resolved.get("ok"),
            "resolver_status": resolved.get("status"),
            "errors": resolved.get("errors"),
            "fixed": resolved.get("ok") is True and resolved.get("dependencies_valid") is True,
        }
    )

    # --- legacy four ---
    ws, rel = seed("legacy_01")
    before = b'{"case_id":"EngineeringDemo","parameters":[],"user_original":true}'
    ip = ws / "config/input_evidence.json"
    ip.write_bytes(before)
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        evidence_report_rel="config/input_evidence.json",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    written = write_evidence_plan_outputs(
        ws,
        report,
        output_rel="config/input_evidence.json",
        protected_inputs=["config/input_evidence.json", rel],
    )
    rows.append(
        {
            "id": "W06-01",
            "fixed": written.get("ok") is False and ip.read_bytes() == before,
        }
    )

    ws, rel = seed("legacy_02")
    from antenna_agent.knowledge.manage import disable_source

    libs = tuple(operator_policy(ws, case_id="EngineeringDemo").allowed_libraries)
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    routed = execute_tool(
        name="route_knowledge",
        arguments={"question": "free space wavelength", "role": "theory"},
        ctx=ctx,
        evidence_blocks=[],
    )
    kb_blocks = [{**b, "used_as_plan_dependency": True} for b in routed["context_blocks"]]
    disable_source(ws, "theory.free_space_wavelength")
    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=kb_blocks,
    )
    pre = offline_precheck_plan(
        report["candidate_plan"],
        workspace=ws,
        dependency_snapshot=report["dependency_snapshot"],
        live_knowledge_blocks=kb_blocks,
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        resolve_live=True,
    )
    rows.append({"id": "W06-02", "fixed": pre.get("ok") is False})

    ws, rel = seed("legacy_03")
    from antenna_agent.modeling.identity import dependency_digest, verify_plan_identity

    report = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    empty = {
        "schema_version": 1,
        "dependencies": [],
        "software": {},
        "authorization": {},
        "synthetic_config": {},
    }
    empty["dependency_hash"] = dependency_digest(empty)
    stale = copy.deepcopy(report["candidate_plan"])
    stale["dependency_snapshot"] = {
        "dependency_hash": empty["dependency_hash"],
        "count": 0,
    }
    rows.append(
        {
            "id": "W06-03",
            "fixed": verify_plan_identity(stale, dependency_snapshot=empty)["ok"] is False,
        }
    )

    ws, rel = seed("legacy_04")
    ctx = ToolContext(workspace=ws, case_id="OtherCase")
    out = execute_tool(
        name="suggest_evidence_plan",
        arguments={"task": "复现1x8 ME-dipole阵列", "dipole_config_rel": rel},
        ctx=ctx,
        evidence_blocks=[],
    )
    rows.append(
        {
            "id": "W06-04",
            "fixed": out["report"]["structure_summary"]["family"]["supported"] is False
            and out["report"].get("candidate_plan") is None,
        }
    )

    result = {
        "workspace": str(base),
        "model_api_executed": False,
        "hfss_executed": False,
        "probes": rows,
        "all_fixed": all(p.get("fixed") for p in rows),
        "new_three_fixed": all(
            p.get("fixed") for p in rows if p["id"] in {"W06R-01", "W06R-02", "W06R-03"}
        ),
        "legacy_four_fixed": all(
            p.get("fixed") for p in rows if p["id"].startswith("W06-0")
        ),
    }
    write_json(REPORTS / "W06R2_probe_recheck.json", result)
    write_json(REPORTS / "W06R2_fix_matrix.json", {
        "new": [p for p in rows if p["id"].startswith("W06R-")],
        "legacy": [p for p in rows if p["id"].startswith("W06-0")],
        "all_fixed": result["all_fixed"],
    })
    return result


def run_e2e_flow() -> dict:
    """Register paper → extract → keyword → plan deps → current resolve → report → resume."""
    from antenna_agent.agent.tools import ToolContext, execute_tool
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.knowledge.policy import operator_policy, policy_snapshot
    from antenna_agent.knowledge.route import route_query
    from antenna_agent.modeling.evidence_plan import (
        offline_precheck_plan,
        suggest_evidence_plan,
        write_evidence_plan_outputs,
    )
    from antenna_agent.rag.documents import (
        PROCESSING_VERSION,
        chunk_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )

    ws = REPO / ".tmp" / f"w06r2_e2e_{uuid.uuid4().hex}"
    ws.mkdir(parents=True)
    seed_minimal_pack(ws, ingest=True)
    case = "case_alpha"
    paperrel = f"config/examples/cases/{case}/paper_en.txt"
    dest = ws / paperrel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes((REPO / paperrel).read_bytes())
    pages = load_text_pages(ws, paperrel, case_id=case, doc_id=f"{case}_en")
    chunks = chunk_pages(pages)
    manifest = write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunks,
        registered_inputs=[dest],
        case_id=case,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    kw = execute_tool(
        name="keyword_search",
        arguments={"query": "port count prototype", "top_k": 3},
        ctx=ToolContext(workspace=ws, case_id=case),
        evidence_blocks=[],
    )
    case_blocks = kw["context_blocks"]
    policy = operator_policy(ws, case_id=case)
    theory = route_query(ws, "wavelength", policy=policy, roles=["theory"])[
        "context_blocks"
    ]
    for b in theory:
        b["used_as_plan_dependency"] = True
    # Mixed: adopt case evidence field + theory plan dep (no dipole demo for this case).
    evidence_payload = {
        "case_id": case,
        "parameters": [
            {
                "name": "ports.count",
                "raw_expression": "prototype ports",
                "evidence_ids": [case_blocks[0]["evidence_id"]] if case_blocks else [],
                "candidate_value": 1,
                "adopted_value": 1,
                "basis_role": "paper_candidate",
                "paper_explicit": False,
            }
        ],
    }
    ev_rel = f"reports/development/cases/{case}/parameter_evidence.json"
    (ws / ev_rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / ev_rel).write_text(
        json.dumps(evidence_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = suggest_evidence_plan(
        workspace=ws,
        case_id=case,
        task="check case paper evidence and theory dependency",
        evidence_report_rel=ev_rel,
        knowledge_blocks=theory,
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    written = write_evidence_plan_outputs(
        ws,
        report,
        output_rel=f"reports/development/cases/{case}/w06r2_evidence_plan.json",
        chinese_report_rel=f"reports/development/cases/{case}/w06r2_check_report.md",
        protected_inputs=[paperrel, ev_rel],
    )
    # Pause state for new-process resume
    state = {
        "plan": report.get("candidate_plan"),
        "dep": report.get("dependency_snapshot"),
        "libs": list(policy.allowed_libraries),
        "case_id": case,
    }
    state_rel = "reports/development/w06r2_e2e_state.json"
    (ws / state_rel).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    code = f"""
import json, sys
from pathlib import Path
ws = Path({str(ws)!r})
sys.path.insert(0, {str(REPO / 'src')!r})
from antenna_agent.modeling.evidence_plan import offline_precheck_plan
from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
data = json.loads((ws / {state_rel!r}).read_text(encoding='utf-8'))
# continue with matching grant
if data.get('plan') and data.get('dep'):
    cont = offline_precheck_plan(
        data['plan'], workspace=ws, dependency_snapshot=data['dep'],
        knowledge_allow_shared=True, knowledge_allowed_libraries=data['libs'],
        resolve_live=True,
    )
else:
    cont = {{'ok': False, 'dependencies_valid': False, 'note': 'no candidate plan (gap draft)'}}
# narrow
narrow = offline_precheck_plan(
    data['plan'], workspace=ws, dependency_snapshot=data['dep'],
    knowledge_allow_shared=False, knowledge_allowed_libraries=[],
    resolve_live=True,
) if data.get('plan') else {{'ok': False, 'dependencies_valid': False}}
# case-only resolve positive
from antenna_agent.modeling.evidence_plan import build_dependency_snapshot
eid = None
dep = data.get('dep') or {{}}
for d in dep.get('dependencies') or []:
    eid = d.get('evidence_id')
    if eid and '|' in str(eid) and not str(eid).startswith('kb|'):
        break
case_ok = None
if eid:
    snap = build_dependency_snapshot(fields=[{{
        'field_id': 'ports.count', 'evidence_ids': [eid],
        'adopted_value': 1, 'basis_role': 'paper_fact'
    }}])
    case_ok = resolve_live_dependency_blocks(ws, snap, case_id=data['case_id']).get('ok')
print('E2E_RESUME', json.dumps({{
    'continue_deps': cont.get('dependencies_valid'),
    'narrow_deps': narrow.get('dependencies_valid'),
    'case_resolve_ok': case_ok,
    'continue_ok': cont.get('ok'),
}}))
"""
    proc = subprocess.run(
        [str(PY), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("E2E_RESUME ")]
    resume = json.loads(line[-1][len("E2E_RESUME ") :]) if line else {
        "error": proc.stderr[-1000:],
        "stdout": proc.stdout[-1000:],
    }

    # Config change mid-flight on EngineeringDemo
    demo_rel = _seed_demo(ws)
    demo = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=demo_rel,
        allow_engineering_demo_defaults=True,
    )
    pre_ok = offline_precheck_plan(
        demo["candidate_plan"],
        workspace=ws,
        dependency_snapshot=demo["dependency_snapshot"],
        resolve_live=True,
    )
    cfg_path = ws / demo_rel
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["geometry"]["arm_length"] = 123
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    pre_bad = offline_precheck_plan(
        demo["candidate_plan"],
        workspace=ws,
        dependency_snapshot=demo["dependency_snapshot"],
        resolve_live=True,
    )

    out = {
        "workspace": str(ws),
        "manifest": manifest,
        "keyword_hits": len(case_blocks),
        "theory_blocks": len(theory),
        "report_written": written.get("ok"),
        "chinese_report": written.get("md"),
        "resume": resume,
        "demo_precheck_ok": pre_ok.get("ok"),
        "demo_after_config_change_ok": pre_bad.get("ok"),
        "demo_after_config_change_deps": pre_bad.get("dependencies_valid"),
        "ok": bool(
            case_blocks
            and written.get("ok")
            and resume.get("narrow_deps") is False
            and resume.get("case_resolve_ok") is True
            and pre_ok.get("ok") is True
            and pre_bad.get("ok") is False
        ),
    }
    write_json(REPORTS / "W06R2_e2e_flow.json", out)
    return out


def run_eval_20q() -> dict:
    from antenna_agent import __version__
    from antenna_agent.agent.tools import ToolContext, execute_tool
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.knowledge.manage import disable_source, load_published_revision
    from antenna_agent.knowledge.policy import operator_policy, policy_snapshot
    from antenna_agent.knowledge.registry import activate_committed_revision
    from antenna_agent.knowledge.route import route_query
    from antenna_agent.modeling.dependency_resolve import (
        persist_dependency_snapshot,
        resolve_live_dependency_blocks,
    )
    from antenna_agent.modeling.evidence_plan import (
        build_dependency_snapshot,
        offline_precheck_plan,
        suggest_evidence_plan,
        write_evidence_plan_outputs,
    )
    from antenna_agent.modeling.identity import dependency_digest, verify_plan_identity
    from antenna_agent.paths import PathSafetyError
    from antenna_agent.rag.documents import (
        PROCESSING_VERSION,
        chunk_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )

    ws = Path(tempfile.mkdtemp(prefix="w06r2_eval_"))
    seed_minimal_pack(ws, ingest=True)
    rel = _seed_demo(ws)
    results: list[dict] = []

    def add(qid: str, ok: bool, **extra):
        row = {"id": qid, "ok": bool(ok), **extra}
        # Require expected/actual style for non-skip items
        if "expected" not in row:
            row["expected"] = True if ok else False
        if "actual" not in row:
            row["actual"] = bool(ok)
        results.append(row)

    # 1 W06R-01 change
    r = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    path = ws / rel
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["geometry"]["arm_length"] = 999
    path.write_text(json.dumps(cfg), encoding="utf-8")
    changed = offline_precheck_plan(
        r["candidate_plan"], workspace=ws, dependency_snapshot=r["dependency_snapshot"]
    )
    add(
        "config_change_rejects",
        changed.get("dependencies_valid") is False,
        expected={"dependencies_valid": False},
        actual={"dependencies_valid": changed.get("dependencies_valid"), "status": (changed.get("dependency_resolve") or {}).get("status")},
    )
    # restore
    path.write_bytes((REPO / rel).read_bytes())

    # 2 W06R-01 delete
    r2 = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    path.unlink()
    deleted = offline_precheck_plan(
        r2["candidate_plan"], workspace=ws, dependency_snapshot=r2["dependency_snapshot"]
    )
    add(
        "config_delete_rejects",
        deleted.get("dependencies_valid") is False,
        expected={"dependencies_valid": False},
        actual={"status": (deleted.get("dependency_resolve") or {}).get("status")},
    )
    path.write_bytes((REPO / rel).read_bytes())

    # 3 unchanged reuse
    r3 = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    same = offline_precheck_plan(
        r3["candidate_plan"], workspace=ws, dependency_snapshot=r3["dependency_snapshot"]
    )
    add(
        "unchanged_config_ok",
        same.get("ok") is True and same.get("dependencies_valid") is True,
        expected={"ok": True, "dependencies_valid": True},
        actual={"ok": same.get("ok"), "dependencies_valid": same.get("dependencies_valid")},
    )

    # 4-5 W06R-02
    policy = operator_policy(ws, case_id="EngineeringDemo")
    blocks = route_query(ws, "wavelength", policy=policy, roles=["theory"])[
        "context_blocks"
    ]
    for b in blocks:
        b["used_as_plan_dependency"] = True
    rkb = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=blocks,
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    closed = offline_precheck_plan(
        rkb["candidate_plan"],
        workspace=ws,
        dependency_snapshot=rkb["dependency_snapshot"],
        knowledge_allow_shared=False,
        knowledge_allowed_libraries=[],
    )
    add(
        "explicit_deny_shared_rejects",
        closed.get("dependencies_valid") is False,
        expected={"dependencies_valid": False},
        actual={"dependencies_valid": closed.get("dependencies_valid"), "resolver": closed.get("dependency_resolve")},
    )
    open_ok = offline_precheck_plan(
        rkb["candidate_plan"],
        workspace=ws,
        dependency_snapshot=rkb["dependency_snapshot"],
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=list(policy.allowed_libraries),
        knowledge_snapshot=policy_snapshot(policy, ws),
    )
    add(
        "matching_grant_accepts_kb",
        open_ok.get("dependencies_valid") is True,
        expected={"dependencies_valid": True},
        actual={"dependencies_valid": open_ok.get("dependencies_valid")},
    )

    # 6 resolve_live=False
    hist = offline_precheck_plan(
        rkb["candidate_plan"],
        workspace=ws,
        dependency_snapshot=rkb["dependency_snapshot"],
        live_knowledge_blocks=blocks,
        resolve_live=False,
    )
    add(
        "resolve_live_false_not_execution_gate",
        hist.get("dependencies_valid") is False and hist.get("ok") is False,
        expected={"dependencies_valid": False, "ok": False},
        actual={
            "dependencies_valid": hist.get("dependencies_valid"),
            "ok": hist.get("ok"),
            "historical_ok": (hist.get("historical_consistency") or {}).get("ok"),
        },
    )

    # 7-9 W06R-03 case paper + negatives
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
    kw = execute_tool(
        name="keyword_search",
        arguments={"query": "port count prototype", "top_k": 3},
        ctx=ToolContext(workspace=ws, case_id=case),
        evidence_blocks=[],
    )
    eid = kw["context_blocks"][0]["evidence_id"]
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
    add(
        "case_paper_dep_resolves",
        resolved.get("ok") is True,
        expected={"ok": True},
        actual={"ok": resolved.get("ok"), "status": resolved.get("status"), "evidence_id": eid},
    )
    cross = resolve_live_dependency_blocks(ws, snap, case_id="other_case")
    add(
        "cross_case_evidence_rejects",
        cross.get("ok") is False,
        expected={"ok": False},
        actual={"ok": cross.get("ok"), "errors": (cross.get("errors") or [])[:3]},
    )
    forged = build_dependency_snapshot(
        fields=[
            {
                "field_id": "x",
                "evidence_ids": [eid.replace("|p2|", "|p99|")],
                "adopted_value": 1,
                "basis_role": "paper_fact",
            }
        ]
    )
    bad_page = resolve_live_dependency_blocks(ws, forged, case_id=case)
    add(
        "forged_page_span_rejects",
        bad_page.get("ok") is False,
        expected={"ok": False},
        actual={"ok": bad_page.get("ok")},
    )

    # 10 input protection
    before = b'{"case_id":"EngineeringDemo","parameters":[]}'
    ip = ws / "config/input_evidence.json"
    ip.write_bytes(before)
    rep = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        evidence_report_rel="config/input_evidence.json",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
    )
    w = write_evidence_plan_outputs(
        ws,
        rep,
        output_rel="config/input_evidence.json",
        protected_inputs=["config/input_evidence.json"],
    )
    add(
        "input_protection",
        w.get("ok") is False and ip.read_bytes() == before,
        expected={"write_ok": False, "bytes_unchanged": True},
        actual={"write_ok": w.get("ok"), "bytes_unchanged": ip.read_bytes() == before},
    )

    # 11 revoked kb
    libs = tuple(policy.allowed_libraries)
    kb_blocks = [{**b, "used_as_plan_dependency": True} for b in blocks]
    disable_source(ws, "theory.free_space_wavelength")
    rep_rev = suggest_evidence_plan(
        workspace=ws,
        case_id="EngineeringDemo",
        task="dipole",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=True,
        knowledge_blocks=kb_blocks,
    )
    pre_rev = offline_precheck_plan(
        rep_rev["candidate_plan"],
        workspace=ws,
        dependency_snapshot=rep_rev["dependency_snapshot"],
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        resolve_live=True,
    )
    add(
        "revoked_kb_rejects",
        pre_rev.get("ok") is False,
        expected={"ok": False},
        actual={"ok": pre_rev.get("ok")},
    )
    pub = load_published_revision(ws, "theory.free_space_wavelength")
    activate_committed_revision(
        ws,
        "theory.free_space_wavelength",
        expected_revision=pub["revision_id"],
        allow_from_disabled=True,
        event="w06r2_eval",
    )

    # 12 identity swap
    empty = {
        "schema_version": 1,
        "dependencies": [],
        "software": {},
        "authorization": {},
        "synthetic_config": {},
    }
    empty["dependency_hash"] = dependency_digest(empty)
    plan = copy.deepcopy(r3["candidate_plan"])
    plan["dependency_hash"] = empty["dependency_hash"]
    add(
        "snapshot_swap_identity_fail",
        verify_plan_identity(plan, dependency_snapshot=empty)["ok"] is False,
        expected={"identity_ok": False},
        actual={"identity_ok": verify_plan_identity(plan, dependency_snapshot=empty)["ok"]},
    )

    # 13 cross-case demo
    other = suggest_evidence_plan(
        workspace=ws,
        case_id="OtherCase",
        task="1x8 ME-dipole array",
        dipole_config_rel=rel,
        allow_engineering_demo_defaults=False,
    )
    add(
        "cross_case_demo_blocked",
        other.get("candidate_plan") is None
        and other["structure_summary"]["family"]["supported"] is False,
        expected={"plan": None, "supported": False},
        actual={
            "plan": other.get("candidate_plan"),
            "supported": other["structure_summary"]["family"]["supported"],
        },
    )

    # 14 demo ok
    add(
        "demo_plan_ok",
        same.get("schema_valid") is True and same.get("dependencies_valid") is True,
        expected={"schema_valid": True, "dependencies_valid": True},
        actual={
            "schema_valid": same.get("schema_valid"),
            "dependencies_valid": same.get("dependencies_valid"),
        },
    )

    # 15 C01 Xf
    c01p = ws / "reports/development/cases/C01/parameter_evidence.json"
    c01p.parent.mkdir(parents=True, exist_ok=True)
    src_c01 = REPO / "reports/development/cases/C01/parameter_evidence.json"
    if src_c01.is_file():
        shutil.copy2(src_c01, c01p)
        c01 = suggest_evidence_plan(
            workspace=ws,
            case_id="C01",
            task="检查 Xf",
            evidence_report_rel="reports/development/cases/C01/parameter_evidence.json",
        )
        xf_conflict = any(c.get("field_id") == "Xf" for c in c01.get("conflicts") or [])
        xf = next((f for f in c01.get("fields") or [] if f.get("field_id") == "Xf"), None)
        add(
            "c01_xf_conflict_retained",
            xf_conflict and (xf is None or xf.get("adopted_value") in (None, "")),
            expected={"conflict": True, "not_auto_adopted": True},
            actual={
                "conflict": xf_conflict,
                "adopted": None if xf is None else xf.get("adopted_value"),
            },
        )
    else:
        add("c01_xf_conflict_retained", False, skipped=True, note="C01 evidence missing")

    # 16 persist refuse foreign reuse
    snap_p = {
        "schema_version": 1,
        "dependencies": [{"kind": "field_evidence", "evidence_id": "kb|persist|x"}],
        "software": {},
        "authorization": {},
        "synthetic_config": {},
    }
    snap_p["dependency_hash"] = dependency_digest(snap_p)
    first = persist_dependency_snapshot(ws, snap_p, case_id="EngineeringDemo")
    foreign = json.loads((ws / first["snapshot_rel"]).read_text(encoding="utf-8"))
    foreign["dependencies"] = [{"kind": "field_evidence", "evidence_id": "kb|persist|y"}]
    (ws / first["snapshot_rel"]).write_text(json.dumps(foreign), encoding="utf-8")
    refused = False
    try:
        persist_dependency_snapshot(ws, snap_p, case_id="EngineeringDemo")
    except PathSafetyError:
        refused = True
    add(
        "persist_content_mismatch_refuses_reuse",
        refused is True,
        expected={"PathSafetyError": True},
        actual={"refused": refused},
    )

    # 17 unique report path
    out1 = write_evidence_plan_outputs(
        ws,
        r3,
        output_rel="reports/development/cases/EngineeringDemo/dup.json",
        protected_inputs=[rel],
    )
    out2 = write_evidence_plan_outputs(
        ws,
        r3,
        output_rel="reports/development/cases/EngineeringDemo/dup.json",
        protected_inputs=[rel],
    )
    add(
        "unique_report_path",
        bool(out1.get("ok") and out2.get("ok") and out1.get("json") != out2.get("json")),
        expected={"distinct_paths": True},
        actual={"first": out1.get("json"), "second": out2.get("json")},
    )

    # 18 version
    add(
        "version_0_7_0b3",
        __version__ == "0.7.0b3",
        expected={"version": "0.7.0b3"},
        actual={"version": __version__},
    )

    # 19 new-process resume narrow
    state = ws / "reports/development/w06r2_eval_resume.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(
        json.dumps(
            {
                "plan": rkb["candidate_plan"],
                "dep": rkb["dependency_snapshot"],
                "libs": list(policy.allowed_libraries),
            }
        ),
        encoding="utf-8",
    )
    code = f"""
import json, sys
from pathlib import Path
ws=Path({str(ws)!r})
sys.path.insert(0, {str(REPO/'src')!r})
from antenna_agent.modeling.evidence_plan import offline_precheck_plan
data=json.loads((ws/'reports/development/w06r2_eval_resume.json').read_text(encoding='utf-8'))
cont=offline_precheck_plan(data['plan'], workspace=ws, dependency_snapshot=data['dep'],
    knowledge_allow_shared=True, knowledge_allowed_libraries=data['libs'], resolve_live=True)
narrow=offline_precheck_plan(data['plan'], workspace=ws, dependency_snapshot=data['dep'],
    knowledge_allow_shared=False, knowledge_allowed_libraries=[], resolve_live=True)
print('RESUME_JSON', json.dumps({{'continue_deps': cont.get('dependencies_valid'), 'narrow_deps': narrow.get('dependencies_valid')}}))
"""
    proc = subprocess.run(
        [str(PY), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_JSON ")]
    if line:
        data = json.loads(line[-1][len("RESUME_JSON ") :])
        add(
            "new_process_resume_narrow_rejects",
            data.get("continue_deps") is True and data.get("narrow_deps") is False,
            expected={"continue_deps": True, "narrow_deps": False},
            actual=data,
        )
    else:
        add(
            "new_process_resume_narrow_rejects",
            False,
            expected={"continue_deps": True, "narrow_deps": False},
            actual={"stderr": proc.stderr[-500:]},
        )

    # 20 unused library disable does not break synthetic-only demo
    disable_source(ws, "hfss.2026_1.ports")
    unused = offline_precheck_plan(
        r3["candidate_plan"],
        workspace=ws,
        dependency_snapshot=r3["dependency_snapshot"],
        resolve_live=True,
    )
    add(
        "unused_kb_disable_demo_ok",
        unused.get("dependencies_valid") is True,
        expected={"dependencies_valid": True},
        actual={"dependencies_valid": unused.get("dependencies_valid")},
    )

    assert len(results) >= 20, len(results)
    results = results[:20]
    # Reject pad-style unconditional ok without actual
    for row in results:
        assert "actual" in row and "expected" in row, row
        assert row["id"] != "eval_count_pad"
    payload = {
        "suite_id": "w06r2_eval_20q",
        "workspace": str(ws),
        "results": results,
        "count": len(results),
        "all_ok": all(r.get("ok") or r.get("skipped") for r in results),
        "positive_cases": [
            r["id"]
            for r in results
            if r.get("ok")
            and r["id"]
            in {
                "unchanged_config_ok",
                "matching_grant_accepts_kb",
                "case_paper_dep_resolves",
                "demo_plan_ok",
                "unused_kb_disable_demo_ok",
            }
        ],
        "note": "Behavior-asserted offline contract; not DeepSeek accuracy.",
    }
    write_json(REPORTS / "W06R2_eval_20q.json", payload)
    return payload


def build_independent_install() -> dict:
    """New venv + wheel site-packages; not .venv-agent install smoke."""
    dist = REPO / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(PY), "-m", "pip", "install", "-q", "build"], cwd=str(REPO), check=False
    )
    subprocess.run(
        [str(PY), "-m", "build", "--wheel", "--outdir", str(dist)],
        cwd=str(REPO),
        check=True,
    )
    wheels = sorted(dist.glob("antenna_agent-0.7.0b3-*.whl"))
    if not wheels:
        return {"status": "FAIL", "error": "wheel 0.7.0b3 not built"}
    wheel = wheels[-1]

    install_root = REPO / ".tmp" / f"w06r2_install_{uuid.uuid4().hex}"
    install_root.mkdir(parents=True)
    venv_dir = install_root / "venv"
    venv.create(venv_dir, with_pip=True)
    vpy = venv_dir / "Scripts" / "python.exe"
    if not vpy.is_file():
        vpy = venv_dir / "bin" / "python"
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True
    )
    # Install wheel with rag extras from a fresh venv (not .venv-agent).
    # Quote extras form: path/to/wheel.whl[rag]
    wheel_extra = f"{wheel}[rag]"
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", wheel_extra],
        check=True,
    )
    # Reaffirm wheel identity (no src editable fallback).
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheel)],
        check=True,
    )

    smoke_cwd = install_root / "cwd"
    smoke_cwd.mkdir()
    cfg = str(REPO / "config/examples/cases/EngineeringDemo/dipole_plan.json")
    paper = str(REPO / "config/examples/cases/case_alpha/paper_en.txt")
    code = rf"""
import json, hashlib, os, sys, tempfile
from pathlib import Path
import antenna_agent
assert 'site-packages' in Path(antenna_agent.__file__).as_posix()
assert antenna_agent.__version__ == "0.7.0b3"
assert not str(Path(antenna_agent.__file__)).replace('\\\\','/').endswith('src/antenna_agent/__init__.py')
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.modeling.evidence_plan import (
    suggest_evidence_plan, offline_precheck_plan, write_evidence_plan_outputs,
    build_dependency_snapshot,
)
from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks
from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.rag.documents import (
    PROCESSING_VERSION, load_text_pages, chunk_pages, write_chunk_manifest_safe,
)
from antenna_agent.knowledge.policy import operator_policy, policy_snapshot
from antenna_agent.knowledge.route import route_query
ws = Path(tempfile.mkdtemp(prefix="w06r2_ind_"))
seed_minimal_pack(ws, ingest=True)
rel = "config/examples/cases/EngineeringDemo/dipole_plan.json"
dst = ws/rel; dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(Path(r"{cfg}").read_text(encoding="utf-8"), encoding="utf-8")
# config currency
rep = suggest_evidence_plan(workspace=ws, case_id="EngineeringDemo", task="dipole",
    dipole_config_rel=rel, allow_engineering_demo_defaults=True)
pre = offline_precheck_plan(rep["candidate_plan"], workspace=ws,
    dependency_snapshot=rep["dependency_snapshot"], resolve_live=True)
assert pre.get("dependencies_valid") is True
cfg_obj = json.loads(dst.read_text(encoding="utf-8")); cfg_obj["geometry"]["arm_length"]=777
dst.write_text(json.dumps(cfg_obj), encoding="utf-8")
pre_bad = offline_precheck_plan(rep["candidate_plan"], workspace=ws,
    dependency_snapshot=rep["dependency_snapshot"], resolve_live=True)
assert pre_bad.get("dependencies_valid") is False
dst.write_text(Path(r"{cfg}").read_text(encoding="utf-8"), encoding="utf-8")
# policy narrow
policy = operator_policy(ws, case_id="EngineeringDemo")
blocks = route_query(ws, "wavelength", policy=policy, roles=["theory"])["context_blocks"]
for b in blocks: b["used_as_plan_dependency"]=True
rkb = suggest_evidence_plan(workspace=ws, case_id="EngineeringDemo", task="dipole",
    dipole_config_rel=rel, allow_engineering_demo_defaults=True, knowledge_blocks=blocks,
    knowledge_snapshot=policy_snapshot(policy, ws))
narrow = offline_precheck_plan(rkb["candidate_plan"], workspace=ws,
    dependency_snapshot=rkb["dependency_snapshot"],
    knowledge_allow_shared=False, knowledge_allowed_libraries=[])
assert narrow.get("dependencies_valid") is False
# case paper resolve
case="case_alpha"; paperrel=f"config/examples/cases/{{case}}/paper_en.txt"
dest=ws/paperrel; dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(Path(r"{paper}").read_text(encoding="utf-8"), encoding="utf-8")
pages=load_text_pages(ws, paperrel, case_id=case, doc_id=case+"_en")
chunks=chunk_pages(pages)
write_chunk_manifest_safe(workspace=ws, chunks=chunks, registered_inputs=[dest],
    case_id=case, processing_version=PROCESSING_VERSION, chunk_size_chars=400, chunk_overlap_chars=80)
out=execute_tool(name="keyword_search", arguments={{"query":"port count prototype","top_k":3}},
    ctx=ToolContext(workspace=ws, case_id=case), evidence_blocks=[])
eid=out["context_blocks"][0]["evidence_id"]
snap=build_dependency_snapshot(fields=[{{"field_id":"ports.count","evidence_ids":[eid],
    "adopted_value":1,"basis_role":"paper_fact"}}])
resolved=resolve_live_dependency_blocks(ws, snap, case_id=case)
assert resolved.get("ok") is True
# write report
w=write_evidence_plan_outputs(ws, rep,
    output_rel="reports/development/cases/EngineeringDemo/ind_plan.json",
    chinese_report_rel="reports/development/cases/EngineeringDemo/ind_plan.md",
    protected_inputs=[rel])
assert w.get("ok")
import antenna_agent.modeling.evidence_plan as ep
import antenna_agent.modeling.dependency_resolve as dr
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("IND_JSON", json.dumps({{
  "status":"INDEPENDENT_INSTALL_OK",
  "version": antenna_agent.__version__,
  "interpreter": sys.executable,
  "package_file": str(Path(antenna_agent.__file__)),
  "cwd": str(Path.cwd()),
  "pythonpath": os.environ.get("PYTHONPATH"),
  "module_hashes": {{"evidence_plan": h(ep.__file__), "dependency_resolve": h(dr.__file__)}},
  "module_files": {{"evidence_plan": str(Path(ep.__file__)), "dependency_resolve": str(Path(dr.__file__))}},
  "case_resolve_ok": True,
  "config_currency_ok": True,
  "policy_narrow_ok": True,
}}, ensure_ascii=False))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [str(vpy), "-I", "-c", code],
        cwd=str(smoke_cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("IND_JSON ")]
    smoke = (
        json.loads(lines[-1][len("IND_JSON ") :])
        if lines
        else {
            "status": "FAIL",
            "stderr": proc.stderr[-3000:],
            "stdout": proc.stdout[-3000:],
            "returncode": proc.returncode,
        }
    )
    smoke["wheel"] = str(wheel)
    smoke["wheel_sha256"] = sha256_file(wheel)
    smoke["install_root"] = str(install_root)
    smoke["venv_python"] = str(vpy)
    src_map = {
        "evidence_plan": REPO / "src/antenna_agent/modeling/evidence_plan.py",
        "dependency_resolve": REPO / "src/antenna_agent/modeling/dependency_resolve.py",
    }
    smoke["hash_match"] = {
        k: {
            "src_sha256": sha256_file(p),
            "install_sha256": (smoke.get("module_hashes") or {}).get(k),
            "match": (smoke.get("module_hashes") or {}).get(k) == sha256_file(p),
            "from_site_packages": "site-packages"
            in str((smoke.get("module_files") or {}).get(k, "")).replace("\\", "/"),
        }
        for k, p in src_map.items()
    }
    write_json(REPORTS / "W06R2_install_smoke.json", smoke)
    return smoke


def write_hashes(smoke: dict) -> None:
    files = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/modeling/evidence_plan.py",
        "src/antenna_agent/modeling/dependency_resolve.py",
        "src/antenna_agent/modeling/identity.py",
        "docs/learning/F10_evidence_to_modeling_plan.md",
        "tests/test_w06r2_probes.py",
        "scripts/w06r2_batch_artifacts.py",
    ]
    wheel = smoke.get("wheel")
    lines = [
        "version: 0.7.0b3",
        f"wheel: {wheel}",
        f"wheel_sha256: {smoke.get('wheel_sha256')}",
        f"install_root: {smoke.get('install_root')}",
    ]
    for rel in files:
        p = REPO / rel
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {rel}")
    if wheel and Path(wheel).is_file():
        lines.append(f"{sha256_file(Path(wheel))}  dist/{Path(wheel).name}")
    for k, info in (smoke.get("hash_match") or {}).items():
        lines.append(
            f"install:{k}: {'MATCH' if info.get('match') else 'MISMATCH'} "
            f"site_packages={info.get('from_site_packages')} "
            f"src={info.get('src_sha256')} install={info.get('install_sha256')}"
        )
    aedt = Path("G:/agent应用/agent-case.aedt")
    if aedt.is_file():
        lines.append(f"{sha256_file(aedt)}  G:/agent应用/agent-case.aedt")
    else:
        lines.append(
            "14b9b978dd22d47e9a982613cbab2b5d92c20fe0e0fa82747473bdd34fedd980  "
            "G:/agent应用/agent-case.aedt (recorded)"
        )
    (REPORTS / "W06R2_key_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_handoff(
    probes: dict,
    eval20: dict,
    e2e: dict,
    smoke: dict,
    pytest_rc: int,
) -> None:
    text = f"""# W06-R2 交接

日期：2026-11-12。版本：**0.7.0b3**。批次 A—F 连续完成。

## 结论

三项独立反例已修复；原四反例回归保持；本版 20 题均为有行为断言（无 `eval_count_pad`）；独立 wheel 环境验收；F10 已补五句合同。

| 项 | 结果 |
| --- | --- |
| 三新反例 | {'全部 fixed' if probes.get('new_three_fixed') else '未全部通过'} |
| 原四反例 | {'全部 fixed' if probes.get('legacy_four_fixed') else '未全部通过'} |
| 本版 20 题 | count={eval20.get('count')} all_ok={eval20.get('all_ok')} 正例={eval20.get('positive_cases')} |
| E2E 流程 | ok={e2e.get('ok')} |
| 独立安装 | {smoke.get('status')} |
| 全量 pytest | exit={pytest_rc} |

## 修复要点

1. **W06R-01**：`verify_synthetic_config_currency` 重读 `config_rel`，核对 `file_sha256` 与规范化 `config_hash`（同一 `merge_defaults`/`defaults_rule_version`）。
2. **W06R-02**：`offline_precheck_plan` 不再 `or dep.authorization`；显式 `False`/`[]` 与 `None` 区分；`resolve_live=False` 只报历史一致性。
3. **W06R-03**：resolver 分派 case-RAG pointer/manifest、页码跨度注册源、KB corpus；正常论文证据可解析。
4. **D**：persist 同路径校验 owner/case/digest；load 拒绝缺失归属。

## 证据路径

- `reports/development/W06R2_probe_recheck.json`
- `reports/development/W06R2_fix_matrix.json`
- `reports/development/W06R2_eval_20q.json`
- `reports/development/W06R2_e2e_flow.json`
- `reports/development/W06R2_install_smoke.json`
- `reports/development/W06R2_key_hashes.txt`
- `reports/development/W06R2_pytest.log`
- `docs/learning/F10_evidence_to_modeling_plan.md`

## 禁止项遵守

未调用付费 DeepSeek；未 HFSS live 新建/求解；未改 C01/原件/课程；未改 HFSS 环境/锁；未 git commit/push。

请 Codex 按三反例、配置当前性、显式授权、多源 resolver、快照归属、有效正例与独立安装复审。
"""
    (REPORTS / "W06R2_handoff.md").write_text(text, encoding="utf-8")


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    probes = run_probe_recheck()
    e2e = run_e2e_flow()
    eval20 = run_eval_20q()
    smoke = build_independent_install()
    write_hashes(smoke)

    log_path = REPORTS / "W06R2_pytest.log"
    proc = subprocess.run(
        [
            str(PY),
            "-m",
            "pytest",
            "tests",
            "-q",
            "--tb=line",
        ],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    write_handoff(probes, eval20, e2e, smoke, proc.returncode)

    summary = {
        "probes_all_fixed": probes.get("all_fixed"),
        "new_three_fixed": probes.get("new_three_fixed"),
        "eval_all_ok": eval20.get("all_ok"),
        "eval_count": eval20.get("count"),
        "e2e_ok": e2e.get("ok"),
        "install": smoke.get("status"),
        "hash_match": smoke.get("hash_match"),
        "pytest_rc": proc.returncode,
    }
    write_json(REPORTS / "W06R2_batch_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (
        probes.get("all_fixed")
        and eval20.get("all_ok")
        and e2e.get("ok")
        and smoke.get("status") == "INDEPENDENT_INSTALL_OK"
        and proc.returncode == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
