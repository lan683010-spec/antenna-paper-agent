"""W06-A: mixed case+KB citation threshold (production Graph + resume)."""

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
from antenna_agent.knowledge.manage import disable_source, ingest_source
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.registry import get_source


REPO = Path(__file__).resolve().parents[1]


def _libs(ws):
    return sorted(operator_policy(ws, case_id="case_alpha", allow_shared=True).allowed_libraries)


def _seed_case_chunks(ws, case_id: str = "case_alpha") -> str:
    rel = f"reports/development/chunks/{case_id}_chunks.json"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    eid = f"{case_id}|paper_en|h" + "c" * 16 + "|p2|c0|w01r2-f02-v1|cs400|co80"
    path.write_text(
        json.dumps(
            [
                {
                    "case_id": case_id,
                    "doc_id": "paper_en",
                    "source_hash": "c" * 64,
                    "page": 2,
                    "section": None,
                    "figure_id": None,
                    "chunk_id": "c0",
                    "evidence_id": eid,
                    "text": (
                        f"{case_id} paper states length_demo is 0.85 mm "
                        "and uses a single feed port description."
                    ),
                    "extraction_method": "plaintext",
                    "processing_version": "w01r2-f02-v1",
                    "chunk_size_chars": 400,
                    "chunk_overlap_chars": 80,
                    "gaps": [],
                }
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return rel, eid


def _finish_with(eids: list[str], answer: str = "论文事实加理论说明"):
    def _fn(state):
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
                                "answer": answer,
                                "citations": [{"evidence_id": e} for e in eids],
                                "answer_status": "answered",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }

    return _fn


def _mixed_script(case_eid: str, prefer_theory: bool = True):
    def pick_finish(state):
        blocks = state.get("evidence_blocks") or []
        case_id = None
        theory_id = None
        for b in blocks:
            eid = str(b.get("evidence_id") or "")
            if eid.startswith("kb|theory.free_space_wavelength"):
                theory_id = eid
            elif not eid.startswith("kb|") and case_id is None:
                case_id = eid
        case_id = case_id or case_eid
        if prefer_theory:
            assert theory_id, f"expected theory kb block, got {[b.get('evidence_id') for b in blocks]}"
            eids = [case_id, theory_id]
        else:
            eids = [case_id]
        return _finish_with(eids)(state)

    return [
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
                            {"question": "free space wavelength theory estimate"},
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
                            {"query": "length_demo", "top_k": 3}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        pick_finish,
    ]


def test_w06a_valid_mixed_case_and_theory_accepted(make_workspace):
    """W05R3-03 regression: case paper + shared theory both cited → answered."""
    ws = make_workspace(name="w06a_mixed_ok", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, case_eid = _seed_case_chunks(ws)
    libs = _libs(ws)
    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="论文长度与真空波长如何一起说明？",
        mode="mock",
        thread_id="thr_w06a_mixed_ok",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(script=_mixed_script(case_eid)),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert code == 0, report
    assert report.get("answer_status") == "answered", report
    assert report.get("answer")
    cites = report.get("citations") or []
    eids = {c.get("evidence_id") for c in cites}
    assert any(not str(e).startswith("kb|") for e in eids), cites
    assert any(str(e).startswith("kb|theory.free_space_wavelength") for e in eids), cites


def test_w06a_case_only_and_kb_only(make_workspace):
    ws = make_workspace(name="w06a_paths", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, case_eid = _seed_case_chunks(ws)
    libs = _libs(ws)

    case_only, code1 = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="论文长度？",
        mode="mock",
        thread_id="thr_w06a_case",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"query": "length_demo", "top_k": 3}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                },
                _finish_with([case_eid]),
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert code1 == 0 and case_only.get("answer_status") == "answered"

    def finish_theory(state):
        blocks = state.get("evidence_blocks") or []
        eid = next(
            (
                b["evidence_id"]
                for b in blocks
                if str(b.get("evidence_id") or "").startswith("kb|theory.")
            ),
            None,
        )
        assert eid
        return _finish_with([eid], answer="理论估计")(state)

    kb_only, code2 = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="真空波长怎么估？",
        mode="mock",
        thread_id="thr_w06a_kb",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"question": "free space wavelength"},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
                finish_theory,
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert code2 == 0 and kb_only.get("answer_status") == "answered"


def test_w06a_mixed_kb_disabled_rejects(make_workspace):
    ws = make_workspace(name="w06a_kb_off", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, case_eid = _seed_case_chunks(ws)
    libs = _libs(ws)

    def finish_then_disabled(state):
        blocks = state.get("evidence_blocks") or []
        theory = next(
            b["evidence_id"]
            for b in blocks
            if str(b.get("evidence_id") or "").startswith("kb|theory.free_space_wavelength")
        )
        disable_source(ws, "theory.free_space_wavelength")
        return _finish_with([case_eid, theory])(state)

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="混合但理论已停用",
        mode="mock",
        thread_id="thr_w06a_kb_off",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"question": "wavelength"}, ensure_ascii=False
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
                                    {"query": "length_demo"}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                },
                finish_then_disabled,
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert report.get("answer_status") in {"needs_evidence", "citation_rejected"}
    assert report.get("answer") in (None, "")


def test_w06a_mixed_forged_case_rejects(make_workspace):
    ws = make_workspace(name="w06a_forge", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, _ = _seed_case_chunks(ws)
    libs = _libs(ws)
    forged = "case_alpha|paper_en|hffffffffffffffff|p2|c0|w01r2-f02-v1|cs400|co80"

    def finish_forge(state):
        blocks = state.get("evidence_blocks") or []
        theory = next(
            b["evidence_id"]
            for b in blocks
            if str(b.get("evidence_id") or "").startswith("kb|theory.")
        )
        return _finish_with([forged, theory])(state)

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="伪造 case 引用",
        mode="mock",
        thread_id="thr_w06a_forge",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"question": "wavelength"}, ensure_ascii=False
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
                                    {"query": "length_demo"}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                },
                finish_forge,
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert report.get("answer_status") == "citation_rejected"
    assert any("unknown evidence_id" in str(e) for e in (report.get("errors") or []))


def test_w06a_uncited_old_kb_disabled_still_ok(make_workspace):
    """Unused historical KB disable must not block citing other live evidence."""
    ws = make_workspace(name="w06a_uncited", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, case_eid = _seed_case_chunks(ws)
    libs = _libs(ws)

    def finish_case_after_disable(state):
        # Session may still hold ports kb from earlier route; disable it unused.
        disable_source(ws, "hfss.2026_1.ports")
        assert get_source(ws, "hfss.2026_1.ports")["status"] == "disabled"
        theory = next(
            (
                b["evidence_id"]
                for b in (state.get("evidence_blocks") or [])
                if str(b.get("evidence_id") or "").startswith(
                    "kb|theory.free_space_wavelength"
                )
            ),
            None,
        )
        eids = [case_eid] + ([theory] if theory else [])
        return _finish_with(eids)(state)

    report, code = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="未引用旧手册停用",
        mode="mock",
        thread_id="thr_w06a_uncited",
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "rk1",
                            "type": "function",
                            "function": {
                                "name": "route_knowledge",
                                "arguments": json.dumps(
                                    {"question": "lumped port HFSS"}, ensure_ascii=False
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
                            "id": "rk2",
                            "type": "function",
                            "function": {
                                "name": "route_knowledge",
                                "arguments": json.dumps(
                                    {"question": "free space wavelength"},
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
                                    {"query": "length_demo"}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                },
                finish_case_after_disable,
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=False,
    )
    assert code == 0, report
    assert report.get("answer_status") == "answered", report


def test_w06a_resume_valid_mixed_and_invalid_mixed(make_workspace):
    ws = make_workspace(name="w06a_resume", seed_examples=False)
    seed_minimal_pack(ws, ingest=True)
    chunks_rel, case_eid = _seed_case_chunks(ws)
    libs = _libs(ws)
    tid = "thr_w06a_resume"

    def interrupt_then_finish_placeholder(state):
        # Force conflict interrupt path then resume with mixed finish.
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "kw2",
                    "type": "function",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps(
                            {"query": "length_demo 0.85"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        }

    # Seed a second conflicting case chunk for interrupt.
    path = ws / chunks_rel
    data = json.loads(path.read_text(encoding="utf-8"))
    data.append(
        {
            **data[0],
            "doc_id": "paper_b",
            "source_hash": "d" * 64,
            "chunk_id": "c1",
            "evidence_id": "case_alpha|paper_b|h" + "d" * 16 + "|p1|c0|w01r2-f02-v1|cs400|co80",
            "text": "length_demo is 0.90 mm in note B",
        }
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    first, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="冲突后恢复混合引用",
        mode="mock",
        thread_id=tid,
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"question": "wavelength"}, ensure_ascii=False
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
                                    {"query": "length_demo", "top_k": 5},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=True,
    )
    assert first.get("status") == "interrupted", first

    # Valid mixed resume in new process.
    code_ok = f"""
import json, sys
from pathlib import Path
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent

def finish(state):
    blocks = state.get("evidence_blocks") or []
    case_id = None
    theory = None
    for b in blocks:
        eid = str(b.get("evidence_id") or "")
        if eid.startswith("kb|theory.free_space_wavelength"):
            theory = eid
        elif not eid.startswith("kb|") and case_id is None:
            case_id = eid
    eids = [x for x in [case_id, theory] if x]
    return {{
        "role": "assistant",
        "content": None,
        "tool_calls": [{{
            "id": "fin",
            "type": "function",
            "function": {{
                "name": "finish_answer",
                "arguments": json.dumps({{
                    "answer": "恢复后有效混合",
                    "citations": [{{"evidence_id": e}} for e in eids],
                    "answer_status": "answered",
                }}, ensure_ascii=False),
            }},
        }}],
    }}

rep, code = resume_agent(
    workspace=Path(r"{ws}"),
    thread_id={tid!r},
    case_id="case_alpha",
    decision={{"chosen": "0.85 mm"}},
    chunks_json={chunks_rel!r},
    scripted_adapter=ScriptedModelAdapter(script=[finish]),
    knowledge_allow_shared=True,
    knowledge_allowed_libraries={libs!r},
)
print("RESUME_OK", json.dumps({{
    "code": code,
    "answer_status": rep.get("answer_status"),
    "answer": rep.get("answer"),
    "n_cites": len(rep.get("citations") or []),
}}, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code_ok],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESUME_OK ")][-1]
    ok = json.loads(line[len("RESUME_OK ") :])
    assert ok["answer_status"] == "answered", ok
    assert ok["n_cites"] >= 2

    # Fresh interrupt + disable theory + invalid mixed resume.
    tid2 = "thr_w06a_resume_bad"
    first2, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="失效混合恢复",
        mode="mock",
        thread_id=tid2,
        chunks_json=chunks_rel,
        scripted_adapter=ScriptedModelAdapter(
            script=[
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
                                    {"question": "wavelength"}, ensure_ascii=False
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
                                    {"query": "length_demo", "top_k": 5},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
            ]
        ),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
        enable_interrupt_on_conflict=True,
    )
    assert first2.get("status") == "interrupted"
    disable_source(ws, "theory.free_space_wavelength")

    code_bad = f"""
import json
from pathlib import Path
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import resume_agent

def finish(state):
    blocks = state.get("evidence_blocks") or []
    case_id = None
    theory = None
    for b in blocks:
        eid = str(b.get("evidence_id") or "")
        if eid.startswith("kb|theory.free_space_wavelength"):
            theory = eid
        elif not eid.startswith("kb|") and case_id is None:
            case_id = eid
    eids = [x for x in [case_id, theory] if x]
    return {{
        "role": "assistant",
        "content": None,
        "tool_calls": [{{
            "id": "fin",
            "type": "function",
            "function": {{
                "name": "finish_answer",
                "arguments": json.dumps({{
                    "answer": "不应通过",
                    "citations": [{{"evidence_id": e}} for e in eids],
                    "answer_status": "answered",
                }}, ensure_ascii=False),
            }},
        }}],
    }}

rep, code = resume_agent(
    workspace=Path(r"{ws}"),
    thread_id={tid2!r},
    case_id="case_alpha",
    decision={{"chosen": "0.85 mm"}},
    chunks_json={chunks_rel!r},
    scripted_adapter=ScriptedModelAdapter(script=[finish]),
    knowledge_allow_shared=True,
    knowledge_allowed_libraries={libs!r},
)
print("RESUME_BAD", json.dumps({{
    "answer_status": rep.get("answer_status"),
    "answer": rep.get("answer"),
}}, ensure_ascii=False))
"""
    proc2 = subprocess.run(
        [sys.executable, "-c", code_bad],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc2.returncode == 0, proc2.stderr
    line2 = [ln for ln in proc2.stdout.splitlines() if ln.startswith("RESUME_BAD ")][-1]
    bad = json.loads(line2[len("RESUME_BAD ") :])
    assert bad["answer_status"] in {"needs_evidence", "citation_rejected"}
    assert bad.get("answer") in (None, "")
