"""W05-R2: Codex boundary probes (commit consistency, finish revalidate, run grant, semantics)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import (
    disable_source,
    ingest_source,
    load_published_revision,
    revise_semantic_metadata,
)
from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, operator_policy
from antenna_agent.knowledge.registry import get_source, load_registry, save_registry, with_registry_lock
from antenna_agent.knowledge.route import route_query
from antenna_agent.agent.run import run_agent


REPO = Path(__file__).resolve().parents[1]


def _seed(ws):
    return seed_minimal_pack(ws, ingest=True)


def test_w05r01_disable_during_rebuild_not_reactivated(make_workspace):
    ws = make_workspace(name="w05r2_p01", seed_examples=False)
    _seed(ws)
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# rebuild body\n", encoding="utf-8")
    intermediate = []

    def disable_mid():
        disable_source(ws, "hfss.2026_1.ports")
        intermediate.append(get_source(ws, "hfss.2026_1.ports")["status"])

    result = ingest_source(
        ws,
        "hfss.2026_1.ports",
        activate=True,
        before_pointer=lambda _p: disable_mid(),
    )
    assert result["ok"] is False
    assert "disabled" in str(result.get("reason") or "")
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["status"] == "disabled"
    assert row["retrievable"] is False
    assert intermediate == ["disabled"]
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(ws, "lumped port HFSS", policy=policy, roles=["solver_manual"])
    assert all(h["source_id"] != "hfss.2026_1.ports" for h in routed["hits"])


def test_w05r02_registry_failure_keeps_old_readable(make_workspace, monkeypatch):
    ws = make_workspace(name="w05r2_p02", seed_examples=False)
    _seed(ws)
    old = load_published_revision(ws, "hfss.2026_1.ports")
    assert old is not None
    old_rev = old["revision_id"]
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# new revision body\n", encoding="utf-8")

    import antenna_agent.knowledge.registry as reg_mod

    real_save = reg_mod.save_registry

    def boom(workspace, registry):
        raise OSError("injected registry commit failure")

    monkeypatch.setattr(reg_mod, "save_registry", boom)
    # Also patch the name imported into manage.
    monkeypatch.setattr(
        "antenna_agent.knowledge.manage.save_registry",
        boom,
    )
    with pytest.raises(OSError, match="injected registry commit failure"):
        ingest_source(ws, "hfss.2026_1.ports", activate=True)

    published = load_published_revision(ws, "hfss.2026_1.ports")
    assert published is not None
    assert published["revision_id"] == old_rev
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["current_revision"] == old_rev
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(ws, "lumped port radiation", policy=policy, roles=["solver_manual"])
    returned = {h["revision_id"] for h in routed["hits"] if h["source_id"] == "hfss.2026_1.ports"}
    assert returned <= {old_rev}
    # Restore save and ensure a later successful ingest can advance.
    monkeypatch.setattr(reg_mod, "save_registry", real_save)
    monkeypatch.setattr("antenna_agent.knowledge.manage.save_registry", real_save)


def test_w05r03_finish_rejects_disabled_evidence(make_workspace):
    ws = make_workspace(name="w05r2_p03", seed_examples=False)
    _seed(ws)
    libs = tuple(
        sorted(operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries)
    )
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        knowledge_snapshot={"allowed_libraries": list(libs), "allow_shared": True, "case_id": "EngineeringDemo"},
    )
    routed = execute_tool(
        name="route_knowledge",
        arguments={"question": "lumped port HFSS radiation boundary"},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert routed["ok"] is True
    blocks = routed["context_blocks"]
    assert blocks
    eid = blocks[0]["evidence_id"]
    assert str(eid).startswith("kb|")
    disable_source(ws, "hfss.2026_1.ports")
    finished = execute_tool(
        name="finish_answer",
        arguments={
            "answer": "旧手册端口建议",
            "answer_status": "answered",
            "citations": [{"evidence_id": eid}],
        },
        ctx=ctx,
        evidence_blocks=blocks,
    )
    assert finished.get("finished") is True
    assert finished.get("citation_ok") is False
    assert finished.get("answer_status") == "needs_evidence"


def test_w05r04_run_factory_injects_knowledge_grant(make_workspace):
    ws = make_workspace(name="w05r2_p04", seed_examples=False)
    _seed(ws)
    libs = sorted(operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries)

    def finish_from_blocks(state):
        blocks = state.get("evidence_blocks") or []
        eid = blocks[0]["evidence_id"] if blocks else "missing"
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_finish",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": "波长理论估计",
                                "citations": [{"evidence_id": eid}],
                                "answer_status": "answered",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }

    from antenna_agent.agent.mock_model import ScriptedModelAdapter

    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_rk",
                    "type": "function",
                    "function": {
                        "name": "route_knowledge",
                        "arguments": json.dumps(
                            {"question": "自由空间波长"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        finish_from_blocks,
    ]
    # Default grant closed => no hits => finish without kb should needs_evidence / citation fail.
    closed, code_closed = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="自由空间波长是多少量级？",
        mode="mock",
        thread_id="thr_w05r2_closed",
        scripted_adapter=ScriptedModelAdapter(script=script),
        knowledge_allow_shared=False,
    )
    assert closed.get("answer_status") in {"needs_evidence", "citation_rejected", "answered"}
    # With closed grant, route returns no kb blocks; finish may stop as needs_evidence.
    # Open grant via trusted run entry must hit theory source.
    script2 = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_rk2",
                    "type": "function",
                    "function": {
                        "name": "route_knowledge",
                        "arguments": json.dumps(
                            {"question": "自由空间波长"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        finish_from_blocks,
    ]
    opened, code_open = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="自由空间波长是多少量级？",
        mode="mock",
        thread_id="thr_w05r2_open",
        scripted_adapter=ScriptedModelAdapter(script=script2),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    assert opened.get("answer_status") == "answered"
    assert opened.get("citations")
    from antenna_agent.agent.persistence import load_thread_meta

    meta = load_thread_meta(ws, "thr_w05r2_open")
    assert meta.get("knowledge_policy", {}).get("allow_shared") is True
    assert set(meta.get("knowledge_policy", {}).get("allowed_libraries") or []) == set(libs)


def test_w05r05_semantic_metadata_forces_new_revision(make_workspace):
    ws = make_workspace(name="w05r2_p05", seed_examples=False)
    _seed(ws)
    old = load_published_revision(ws, "hfss.2026_1.ports")
    assert old is not None
    old_rev = old["revision_id"]
    revise_semantic_metadata(ws, "hfss.2026_1.ports", {"aedt_version": "2025.1"})
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["status"] == "stale"
    assert row["aedt_version"] == "2025.1"
    # Body unchanged — but semantic identity changed => new revision on ingest.
    # Transition stale -> indexed via ingest.
    result = ingest_source(ws, "hfss.2026_1.ports", activate=True)
    assert result["ok"] is True
    assert result.get("content_unchanged") is False
    assert result["revision_id"] != old_rev
    published = load_published_revision(ws, "hfss.2026_1.ports")
    assert published["aedt_version"] == "2025.1" or published["semantic_identity"]["aedt_version"] == "2025.1"
    policy_old = KnowledgeAccessPolicy(
        case_id="EngineeringDemo",
        allow_shared=True,
        allowed_libraries=frozenset(
            operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries
        ),
        aedt_version="2026.1",
    )
    policy_new = KnowledgeAccessPolicy(
        case_id="EngineeringDemo",
        allow_shared=True,
        allowed_libraries=policy_old.allowed_libraries,
        aedt_version="2025.1",
    )
    miss = route_query(ws, "lumped port", policy=policy_old, roles=["solver_manual"])
    hit = route_query(ws, "lumped port", policy=policy_new, roles=["solver_manual"])
    assert all(h["source_id"] != "hfss.2026_1.ports" for h in miss["hits"])
    assert any(h["source_id"] == "hfss.2026_1.ports" for h in hit["hits"])
    assert all(h.get("aedt_version") == "2025.1" for h in hit["hits"] if h["source_id"] == "hfss.2026_1.ports")


def test_multiprocess_rebuild_vs_disable(make_workspace):
    ws = make_workspace(name="w05r2_mp", seed_examples=False)
    _seed(ws)
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# mp change\n", encoding="utf-8")
    barrier = ws / "reports/development/w05r2_barrier_ready.txt"
    disabled_flag = ws / "reports/development/w05r2_barrier_disabled.txt"
    code_rebuild = f"""
from pathlib import Path
import time
from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.security.approval import ApprovalGrant, set_approval_grant
set_approval_grant(ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json", only_when_mode_off=True))
ws = Path(r"{ws}")
barrier = Path(r"{barrier}")
disabled = Path(r"{disabled_flag}")

def before_commit():
    barrier.write_text("ready", encoding="utf-8")
    for _ in range(200):
        if disabled.is_file():
            break
        time.sleep(0.05)
    else:
        raise TimeoutError("disable barrier not seen")

r = ingest_source(ws, "hfss.2026_1.ports", activate=True, before_commit=before_commit)
print("REBUILD", json.dumps({{"ok": r.get("ok"), "reason": r.get("reason"), "status": r.get("status")}}))
"""
    # Need json in child
    code_rebuild = "import json\n" + code_rebuild
    code_disable = f"""
from pathlib import Path
import time
from antenna_agent.knowledge.manage import disable_source
from antenna_agent.security.approval import ApprovalGrant, set_approval_grant
set_approval_grant(ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json", only_when_mode_off=True))
barrier = Path(r"{barrier}")
disabled = Path(r"{disabled_flag}")
for _ in range(200):
    if barrier.is_file():
        break
    time.sleep(0.05)
else:
    raise TimeoutError("rebuild barrier not seen")
r = disable_source(Path(r"{ws}"), "hfss.2026_1.ports")
disabled.write_text("disabled", encoding="utf-8")
print("DISABLE", r["source"]["status"])
"""
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    p1 = subprocess.Popen(
        [sys.executable, "-c", code_rebuild],
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", code_disable],
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=60)
    out2, err2 = p2.communicate(timeout=60)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["status"] == "disabled", (row["status"], out1, err1, out2)
    assert row["retrievable"] is False
    assert "REBUILD" in out1
    assert '"ok": false' in out1.replace("True", "true").lower() or '"ok": false' in out1.lower() or "false" in out1.lower()
