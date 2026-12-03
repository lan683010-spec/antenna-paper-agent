"""W05-R3: activation CAS + cached finish revalidation on resume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import disable_source, ingest_source, load_published_revision
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.registry import activate_committed_revision, get_source
from antenna_agent.knowledge.route import route_query
from antenna_agent.knowledge.html_extract import extract_html_units, extract_declared_doc_version


REPO = Path(__file__).resolve().parents[1]


def _libs(ws):
    return sorted(operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries)


def test_w05r201_disable_before_activate_not_revived(make_workspace):
    ws = make_workspace(name="w05r3_p01", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# r3 rebuild\n", encoding="utf-8")
    events = []

    def before_activate():
        disable_source(ws, "hfss.2026_1.ports")
        events.append(get_source(ws, "hfss.2026_1.ports")["status"])

    result = ingest_source(
        ws,
        "hfss.2026_1.ports",
        activate=True,
        before_activate=before_activate,
    )
    assert result["ok"] is False
    assert "disabled" in str(result.get("reason") or "")
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["status"] == "disabled"
    assert row["retrievable"] is False
    assert events == ["disabled"]
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(ws, "lumped port", policy=policy, roles=["solver_manual"])
    assert all(h["source_id"] != "hfss.2026_1.ports" for h in routed["hits"])


def test_w05r201_content_unchanged_activate_cas(make_workspace):
    ws = make_workspace(name="w05r3_p01b", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    disable_source(ws, "theory.free_space_wavelength")
    pub = load_published_revision(ws, "theory.free_space_wavelength")
    assert pub is not None
    act = activate_committed_revision(
        ws,
        "theory.free_space_wavelength",
        expected_revision=pub["revision_id"],
        allow_from_disabled=False,
    )
    assert act["ok"] is False
    assert get_source(ws, "theory.free_space_wavelength")["status"] == "disabled"


def test_w05r201_multiprocess_barrier(make_workspace):
    ws = make_workspace(name="w05r3_mp", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# mp3\n", encoding="utf-8")
    ready = ws / "reports/development/w05r3_ready.txt"
    disabled = ws / "reports/development/w05r3_disabled.txt"
    code_rebuild = f"""
import json, time
from pathlib import Path
from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.security.approval import ApprovalGrant, set_approval_grant
set_approval_grant(ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json", only_when_mode_off=True))
ws = Path(r"{ws}")
ready = Path(r"{ready}")
disabled = Path(r"{disabled}")

def before_activate():
    ready.write_text("ready", encoding="utf-8")
    for _ in range(200):
        if disabled.is_file():
            break
        time.sleep(0.05)
    else:
        raise TimeoutError("disable not seen")

r = ingest_source(ws, "hfss.2026_1.ports", activate=True, before_activate=before_activate)
print("REBUILD", json.dumps({{"ok": r.get("ok"), "reason": r.get("reason"), "status": r.get("status")}}))
"""
    code_disable = f"""
import time
from pathlib import Path
from antenna_agent.knowledge.manage import disable_source
from antenna_agent.security.approval import ApprovalGrant, set_approval_grant
set_approval_grant(ApprovalGrant.for_test("mutate_registry", "reports/development/knowledge/registry.json", only_when_mode_off=True))
ready = Path(r"{ready}")
disabled = Path(r"{disabled}")
for _ in range(200):
    if ready.is_file():
        break
    time.sleep(0.05)
else:
    raise TimeoutError("ready not seen")
disable_source(Path(r"{ws}"), "hfss.2026_1.ports")
disabled.write_text("done", encoding="utf-8")
print("DISABLE ok")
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
    out1, err1 = p1.communicate(timeout=90)
    out2, err2 = p2.communicate(timeout=90)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    assert get_source(ws, "hfss.2026_1.ports")["status"] == "disabled", (out1, out2)


def test_w05r202_resume_cache_finish_rejects_disabled(make_workspace):
    """Real SQLite pause → disable → new-process resume with cached finish params."""
    ws = make_workspace(name="w05r3_p02", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = _libs(ws)
    tid = "thr_w05r3_cache"

    def finish_ports(state):
        blocks = state.get("evidence_blocks") or []
        # Prefer kb ports evidence if present.
        eid = None
        for b in blocks:
            if str(b.get("evidence_id") or "").startswith("kb|hfss.2026_1.ports"):
                eid = b["evidence_id"]
                break
        if eid is None and blocks:
            eid = blocks[0].get("evidence_id")
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "fin",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": "引用旧手册的端口结论",
                                "citations": [{"evidence_id": eid}],
                                "answer_status": "answered",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }

    case_dir = ws / "reports/development/chunks"
    case_dir.mkdir(parents=True, exist_ok=True)
    chunks_rel = "reports/development/chunks/demo_chunks.json"
    chunks_path = ws / chunks_rel
    chunks_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "EngineeringDemo",
                    "doc_id": "len_a",
                    "source_hash": "a" * 64,
                    "page": 1,
                    "section": None,
                    "figure_id": None,
                    "chunk_id": "c085",
                    "evidence_id": "EngineeringDemo|len_a|h" + "a" * 16 + "|p1|c0|w01r2-f02-v1|cs400|co80",
                    "text": "length_demo is 0.85 mm in note A",
                    "extraction_method": "plaintext",
                    "processing_version": "w01r2-f02-v1",
                    "chunk_size_chars": 400,
                    "chunk_overlap_chars": 80,
                    "gaps": [],
                },
                {
                    "case_id": "EngineeringDemo",
                    "doc_id": "len_b",
                    "source_hash": "b" * 64,
                    "page": 1,
                    "section": None,
                    "figure_id": None,
                    "chunk_id": "c090",
                    "evidence_id": "EngineeringDemo|len_b|h" + "b" * 16 + "|p1|c0|w01r2-f02-v1|cs400|co80",
                    "text": "length_demo is 0.90 mm in note B",
                    "extraction_method": "plaintext",
                    "processing_version": "w01r2-f02-v1",
                    "chunk_size_chars": 400,
                    "chunk_overlap_chars": 80,
                    "gaps": [],
                },
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "rk",
                    "type": "function",
                    "function": {
                        "name": "route_knowledge",
                        "arguments": json.dumps(
                            {"question": "lumped port radiation boundary HFSS"},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "kw",
                    "type": "function",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps(
                            {"query": "length_demo", "top_k": 5}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        finish_ports,
    ]
    first, code = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="端口与长度冲突如何处理？",
        mode="mock",
        thread_id=tid,
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(script=script),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=True,
    )
    assert first.get("status") == "interrupted", first
    disable_source(ws, "hfss.2026_1.ports")
    assert get_source(ws, "hfss.2026_1.ports")["status"] == "disabled"

    # New process resume with same finish script so action_results cache can hit.
    resume_script = [finish_ports]
    code_resume = f"""
import json, sys
from pathlib import Path
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent

def finish_ports(state):
    blocks = state.get("evidence_blocks") or []
    eid = None
    for b in blocks:
        if str(b.get("evidence_id") or "").startswith("kb|hfss.2026_1.ports"):
            eid = b["evidence_id"]
            break
    if eid is None and blocks:
        eid = blocks[0].get("evidence_id")
    return {{
        "role": "assistant",
        "content": None,
        "tool_calls": [{{
            "id": "fin",
            "type": "function",
            "function": {{
                "name": "finish_answer",
                "arguments": json.dumps({{
                    "answer": "引用旧手册的端口结论",
                    "citations": [{{"evidence_id": eid}}],
                    "answer_status": "answered",
                }}, ensure_ascii=False),
            }},
        }}],
    }}

rep, code = resume_agent(
    workspace=Path(r"{ws}"),
    thread_id={tid!r},
    case_id="EngineeringDemo",
    decision={{"chosen": "0.85 mm"}},
    chunks_json={chunks_rel!r},
    scripted_adapter=ScriptedModelAdapter(script=[finish_ports]),
    knowledge_allow_shared=True,
    knowledge_allowed_libraries={libs!r},
)
print("RESUME_JSON", json.dumps({{
    "code": code,
    "status": rep.get("status"),
    "answer_status": rep.get("answer_status"),
    "answer": rep.get("answer"),
    "citations": rep.get("citations"),
    "stop_reason": rep.get("stop_reason"),
}}, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code_resume],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_JSON ")][-1]
    resumed = json.loads(line[len("RESUME_JSON ") :])
    assert resumed["answer_status"] in {"needs_evidence", "citation_rejected"}
    assert resumed.get("answer") in (None, "")
    cites = resumed.get("citations") or []
    assert not any(
        str((c or {}).get("evidence_id") or "").startswith("kb|hfss.2026_1.ports") for c in cites
    )


def test_html_units_not_doctype_blob(make_workspace):
    ws = make_workspace(name="w05r3_html", seed_examples=False)
    seed_minimal_pack(ws, ingest=False)
    html_path = ws / "config/examples/knowledge/shared/official/ansys_hfss_getting_started.html"
    raw = html_path.read_text(encoding="utf-8", errors="replace")
    units = extract_html_units(raw, source_id="official.hfss.getting_started")
    assert units
    assert not any((u.get("text") or "").lstrip().startswith("<!DOCTYPE") for u in units)
    assert all(len(u.get("text") or "") < 5000 for u in units)
    assert all(u.get("anchor") for u in units)


def test_official_pyaedt_version_from_meta(make_workspace):
    ws = make_workspace(name="w05r3_ver", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    html = (
        ws / "config/examples/knowledge/shared/official/pyaedt_lumped_port.html"
    ).read_text(encoding="utf-8", errors="replace")
    ver = extract_declared_doc_version(html)
    assert ver == "1.9.0"
    row = get_source(ws, "official.pyaedt.lumped_port")
    assert row["pyaedt_version"] == "1.9.0"
    assert row["pyaedt_version"] != "local"
    pub = load_published_revision(ws, "official.pyaedt.lumped_port")
    assert pub is not None
    assert not (pub["chunks"][0].get("text") or "").lstrip().startswith("<!DOCTYPE")
