"""W05-R: cross-process auth revocation and Graph citation path."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import disable_source
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.rag.generate import verify_citations


def test_cross_process_disable_invalidates_retrieval(make_workspace):
    ws = make_workspace(name="w05r_xproc", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    libs = sorted(policy.allowed_libraries)
    # Child process disables a source, then parent must not retrieve it.
    code = f"""
from pathlib import Path
from antenna_agent.knowledge.manage import disable_source
from antenna_agent.security.approval import ApprovalGrant, set_approval_grant
set_approval_grant(ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json", only_when_mode_off=True))
disable_source(Path(r"{ws}"), "hfss.2026_1.ports")
print("disabled")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=tuple(libs),
        knowledge_snapshot={"allowed_libraries": libs},
    )
    out = execute_tool(
        name="route_knowledge",
        arguments={"question": "lumped port HFSS radiation boundary"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert out["ok"] is True
    assert all(h.get("source_id") != "hfss.2026_1.ports" for h in out.get("hits") or [])


def test_route_knowledge_feeds_finish_citations(make_workspace):
    ws = make_workspace(name="w05r_graph", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = tuple(sorted(operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries))
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    routed = execute_tool(
        name="route_knowledge",
        arguments={"question": "自由空间波长"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert routed["ok"] is True
    blocks = routed["context_blocks"]
    assert blocks
    eid = blocks[0]["evidence_id"]
    finished = execute_tool(
        name="finish_answer",
        arguments={
            "answer": "自由空间波长 λ0=c/f，仅作理论估计，不是论文显式尺寸。",
            "answer_status": "answered",
            "citations": [{"evidence_id": eid}],
        },
        ctx=ctx,
        evidence_blocks=blocks,
    )
    assert finished["ok"] is True
    assert finished.get("finished") is True
    # Forged page must be rejected by citation verification.
    bad = execute_tool(
        name="finish_answer",
        arguments={
            "answer": "bad",
            "citations": [{"evidence_id": eid, "page": 999}],
        },
        ctx=ctx,
        evidence_blocks=blocks,
    )
    assert bad.get("citation_ok") is False
    assert bad.get("answer_status") == "citation_rejected"


def test_snapshot_library_revoke_blocks_tool(make_workspace):
    ws = make_workspace(name="w05r_snap", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=("shared_theory",),
        knowledge_snapshot={"allowed_libraries": ["shared_theory", "shared_hfss_2026_1"]},
    )
    out = execute_tool(
        name="route_knowledge",
        arguments={"question": "wavelength"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert out["ok"] is False
    assert out["error_type"] == "stale_authorization"
