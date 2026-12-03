"""W05-R3: four resume classes — unchanged / disable / revision / revoke."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import run_agent
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import disable_source, ingest_source, revise_semantic_metadata
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.registry import get_source


REPO = Path(__file__).resolve().parents[1]


def _libs(ws):
    return sorted(operator_policy(ws, case_id="EngineeringDemo", allow_shared=True).allowed_libraries)


def _seed_conflict_chunks(ws: Path) -> str:
    rel = "reports/development/chunks/demo_chunks.json"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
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
                    "evidence_id": "EngineeringDemo|len_a|h"
                    + ("a" * 16)
                    + "|p1|c0|w01r2-f02-v1|cs400|co80",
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
                    "evidence_id": "EngineeringDemo|len_b|h"
                    + ("b" * 16)
                    + "|p1|c0|w01r2-f02-v1|cs400|co80",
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
    return rel


def _finish_kb(state):
    blocks = state.get("evidence_blocks") or []
    eid = None
    for b in blocks:
        if str(b.get("evidence_id") or "").startswith("kb|"):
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
                            "answer": "基于当前知识依据",
                            "citations": [{"evidence_id": eid}],
                            "answer_status": "answered",
                        },
                        ensure_ascii=False,
                    ),
                },
            }
        ],
    }


def _interrupt_run(ws, tid, libs, chunks_rel):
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
                            {"question": "自由空间波长"}, ensure_ascii=False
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
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "length_demo", "top_k": 5}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        _finish_kb,
    ]
    first, _ = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="冲突与波长？",
        mode="mock",
        thread_id=tid,
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(script=script),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=True,
    )
    assert first.get("status") == "interrupted", first
    return first


def _resume_new_process(ws, tid, libs, chunks_rel):
    code = f"""
import json
from pathlib import Path
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent

def finish(state):
    blocks = state.get("evidence_blocks") or []
    eid = None
    for b in blocks:
        if str(b.get("evidence_id") or "").startswith("kb|"):
            eid = b["evidence_id"]; break
    if eid is None and blocks:
        eid = blocks[0].get("evidence_id")
    return {{"role":"assistant","content":None,"tool_calls":[{{"id":"fin","type":"function","function":{{"name":"finish_answer","arguments":json.dumps({{"answer":"基于当前知识依据","citations":[{{"evidence_id":eid}}],"answer_status":"answered"}},ensure_ascii=False)}}}}]}}

rep, code = resume_agent(
    workspace=Path(r"{ws}"),
    thread_id={tid!r},
    case_id="EngineeringDemo",
    decision={{"chosen": "0.85 mm"}},
    chunks_json={chunks_rel!r},
    scripted_adapter=ScriptedModelAdapter(script=[finish]),
    knowledge_allow_shared=True,
    knowledge_allowed_libraries={libs!r},
)
print("RESUME_JSON", json.dumps({{"code":code,"status":rep.get("status"),"answer_status":rep.get("answer_status"),"answer":rep.get("answer"),"citations":rep.get("citations")}}, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_JSON ")][-1]
    return json.loads(line[len("RESUME_JSON ") :])


def test_resume_unchanged_can_finish(make_workspace):
    ws = make_workspace(name="w05r3_res_ok", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = _libs(ws)
    chunks = _seed_conflict_chunks(ws)
    _interrupt_run(ws, "thr_ok", libs, chunks)
    resumed = _resume_new_process(ws, "thr_ok", libs, chunks)
    assert resumed["answer_status"] == "answered"
    assert resumed.get("answer")
    assert resumed.get("citations")


def test_resume_after_disable_rejects(make_workspace):
    ws = make_workspace(name="w05r3_res_dis", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = _libs(ws)
    chunks = _seed_conflict_chunks(ws)
    _interrupt_run(ws, "thr_dis", libs, chunks)
    disable_source(ws, "theory.free_space_wavelength")
    resumed = _resume_new_process(ws, "thr_dis", libs, chunks)
    assert resumed["answer_status"] in {"needs_evidence", "citation_rejected"}
    assert resumed.get("answer") in (None, "")


def test_resume_after_revision_change_rejects(make_workspace):
    ws = make_workspace(name="w05r3_res_rev", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = _libs(ws)
    chunks = _seed_conflict_chunks(ws)
    _interrupt_run(ws, "thr_rev", libs, chunks)
    revise_semantic_metadata(ws, "theory.free_space_wavelength", {"version": "w05r3-bumped"})
    # version alone may not be in SEMANTIC_FIELDS - use aedt or knowledge_role adjacent
    # revise with encoding_identity / access that is semantic
    from antenna_agent.knowledge.manage import SEMANTIC_FIELDS

    # Force semantic digest change via aedt_version field (theory had None).
    revise_semantic_metadata(
        ws, "theory.free_space_wavelength", {"encoding_identity": "utf-8-r3"}
    )
    ingest_source(ws, "theory.free_space_wavelength", activate=True)
    resumed = _resume_new_process(ws, "thr_rev", libs, chunks)
    assert resumed["answer_status"] in {"needs_evidence", "citation_rejected"}


def test_resume_after_auth_revoke_rejects(make_workspace):
    ws = make_workspace(name="w05r3_res_auth", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    libs = _libs(ws)
    chunks = _seed_conflict_chunks(ws)
    _interrupt_run(ws, "thr_auth", libs, chunks)
    # Resume with empty grant (narrowing) — stored snapshot vs current grant.
    code = f"""
import json
from pathlib import Path
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent

def finish(state):
    blocks = state.get("evidence_blocks") or []
    eid = (blocks[0].get("evidence_id") if blocks else None)
    return {{"role":"assistant","content":None,"tool_calls":[{{"id":"fin","type":"function","function":{{"name":"finish_answer","arguments":json.dumps({{"answer":"x","citations":[{{"evidence_id":eid}}],"answer_status":"answered"}},ensure_ascii=False)}}}}]}}

rep, code = resume_agent(
    workspace=Path(r"{ws}"),
    thread_id="thr_auth",
    case_id="EngineeringDemo",
    decision={{"chosen": "0.85 mm"}},
    chunks_json={chunks!r},
    scripted_adapter=ScriptedModelAdapter(script=[finish]),
    knowledge_allow_shared=False,
    knowledge_allowed_libraries=[],
)
print("RESUME_JSON", json.dumps({{"code":code,"status":rep.get("status"),"answer_status":rep.get("answer_status"),"stop_reason":rep.get("stop_reason"),"errors":rep.get("errors")}}, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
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
    # Either widen-refuse at resume entry, or finish revalidate needs_evidence.
    assert resumed.get("stop_reason") == "knowledge_auth_widen_refused" or resumed.get(
        "answer_status"
    ) in {"needs_evidence", "citation_rejected"} or resumed.get("status") == "failed"
