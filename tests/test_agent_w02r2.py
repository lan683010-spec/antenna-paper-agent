"""W02-R2 regressions: durable ledger, exact attempts, decision idempotency, identity, CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.mock_model import ScriptedModelAdapter, conflict_interrupt_script
from antenna_agent.agent.persistence import decisions_equivalent, raw_decision_digest
from antenna_agent.agent.request_ledger import RequestLedgerSession, load_ledger
from antenna_agent.agent.run import resume_agent, run_agent
from antenna_agent.llm.client import DeepSeekClient
from antenna_agent.llm.config import load_deepseek_config
from antenna_agent.llm.errors import LLMRateLimitError
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"
PYTHON = str(REPO / ".venv-agent" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


def _seed_case(ws: Path, case_id: str) -> None:
    src = CASES / case_id / "paper_en.txt"
    rel = f"config/examples/cases/{case_id}/paper_en.txt"
    dest = ws / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    pages = load_text_pages(ws, rel, case_id=case_id, doc_id=f"{case_id}_en")
    chunks = chunk_pages(pages)
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunks,
        registered_inputs=[dest],
        case_id=case_id,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )


def test_r2_01_three_429_report_exact_attempts(make_workspace) -> None:
    ws = make_workspace(name="r2_01", seed_examples=False)
    _seed_case(ws, "case_alpha")
    transport = ScriptedTransport(
        responses=[
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
        ]
    )
    client = DeepSeekClient(
        load_deepseek_config(REPO / "config" / "examples" / "deepseek.example.json"),
        transport=transport,
        api_key="test-key-not-real",
    )
    with pytest.raises(LLMRateLimitError) as excinfo:
        client.chat_completions(
            messages=[{"role": "user", "content": "hi"}],
            remaining_http_attempts=3,
        )
    assert excinfo.value.http_attempts == 3
    assert len(transport.calls) == 3

    transport2 = ScriptedTransport(
        responses=[
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
        ]
    )
    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="r2-01",
        mode="live",
        thread_id="thr_r2_01",
        transport=transport2,
        api_key="test-key-not-real",
        max_model_requests=1,
        max_http_attempts=3,
        enable_interrupt_on_conflict=False,
    )
    assert len(transport2.calls) == 3
    assert report.get("http_attempts") == 3
    ledger = load_ledger(ws, "thr_r2_01")
    assert ledger is not None
    assert int(ledger.get("http_attempts") or 0) == 3


def test_r2_02_ledger_survives_os_exit(make_workspace) -> None:
    ws = make_workspace(name="r2_02", seed_examples=False)
    script = textwrap.dedent(
        f"""
        import os
        from pathlib import Path
        from antenna_agent.agent.request_ledger import RequestLedgerSession
        ws = Path({str(ws)!r})
        with RequestLedgerSession(ws, "thr_r2_02_crash") as sess:
            op = sess.begin_operation(kind="chat_completions", summary={{"probe": True}})
            sess.reserve_attempt(op, count=1)
            # Crash without __exit__ — durable writes must already be on disk.
            os._exit(73)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([PYTHON, "-c", script], cwd=str(REPO), env=env, capture_output=True)
    assert proc.returncode == 73
    ledger = load_ledger(ws, "thr_r2_02_crash")
    assert ledger is not None
    assert len(ledger.get("operations") or []) >= 1
    assert int(ledger.get("http_attempts") or 0) == 1
    op = ledger["operations"][0]
    assert op.get("state") == "attempted"
    assert int(op.get("reserved_attempts") or 0) == 1


def test_r2_03_raw_decision_idempotent(make_workspace) -> None:
    ws = make_workspace(name="r2_03", seed_examples=False)
    _seed_case(ws, "case_beta")
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        mode="mock",
        thread_id="thr_r2_03",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"
    raw = {"chosen": "0.85 mm"}
    r1, c1 = resume_agent(
        workspace=ws,
        thread_id="thr_r2_03",
        case_id="case_beta",
        decision=raw,
        scripted_adapter=ScriptedModelAdapter(
            script=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "f",
                            "type": "function",
                            "function": {
                                "name": "finish_needs_evidence",
                                "arguments": json.dumps({"reason": "done"}),
                            },
                        }
                    ],
                }
            ]
        ),
    )
    assert c1 == 0
    before_req = int(r1.get("model_requests") or 0)
    before_tools = int(r1.get("tool_calls") or 0)
    # Same original decision, different key order / no validated fields.
    r2, c2 = resume_agent(
        workspace=ws,
        thread_id="thr_r2_03",
        case_id="case_beta",
        decision={"chosen": "0.85 mm"},
        scripted_adapter=ScriptedModelAdapter(script=[]),
    )
    assert c2 == 0
    assert r2.get("resume_idempotent") is True
    assert int(r2.get("model_requests") or 0) == before_req
    assert int(r2.get("tool_calls") or 0) == before_tools
    assert decisions_equivalent(
        {"validated": True, "chosen": "0.85 mm", "conflict_id": "x"},
        {"chosen": "0.85 mm"},
    )
    assert raw_decision_digest({"b": 1, "a": 2}) == raw_decision_digest({"a": 2, "b": 1})


def test_r2_04_expected_identity_key_enforced(make_workspace) -> None:
    ws = make_workspace(name="r2_04", seed_examples=False)
    _seed_case(ws, "case_beta")
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        mode="mock",
        thread_id="thr_r2_04",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
        expected_identity_key="ORIGINAL",
        collection_name="coll_original",
    )
    assert first["status"] == "interrupted"
    with pytest.raises(PathSafetyError, match="expected_identity_key"):
        resume_agent(
            workspace=ws,
            thread_id="thr_r2_04",
            case_id="case_beta",
            decision={"chosen": "0.85 mm"},
            expected_identity_key="CHANGED",
            collection_name="coll_original",
            scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        )


def test_r2_05_cli_forwards_collection_field(make_workspace, monkeypatch) -> None:
    """Pointer contract uses ``collection``; CLI must forward that field."""
    from antenna_agent import cli as cli_mod

    ws = make_workspace(name="r2_05", seed_examples=False)
    captured: dict = {}

    def fake_pointer(*, workspace, case_id, persist_rel):
        return {
            "collection": "VALID_COLLECTION",
            "identity_key": "IDENT",
            "case_id": case_id,
            "persist_rel": persist_rel,
        }

    def fake_run_agent(**kwargs):
        captured.update(kwargs)
        return {"status": "ok", "collection_name": kwargs.get("collection_name")}, 0

    class FakeEmbedder:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(
        "antenna_agent.rag.index.load_case_index_pointer", fake_pointer
    )
    monkeypatch.setattr("antenna_agent.rag.embeddings.LocalE5Embedder", FakeEmbedder)
    monkeypatch.setattr("antenna_agent.agent.run.run_agent", fake_run_agent)

    args = cli_mod.build_parser().parse_args(
        [
            "agent-run",
            "--workspace",
            str(ws),
            "--case-id",
            "case_alpha",
            "--question",
            "q",
            "--allow-vector",
            "--persist-rel",
            "indexes/chroma",
            "--no-enable-conflict-interrupt",
        ]
    )
    report, code = cli_mod._cmd_agent_run(args, ws)
    assert code == 0
    assert captured.get("collection_name") == "VALID_COLLECTION"
    assert captured.get("expected_identity_key") == "IDENT"
    assert report["collection_name"] == "VALID_COLLECTION"


def test_wall_deadline_stops(make_workspace) -> None:
    ws = make_workspace(name="r2_wall", seed_examples=False)
    _seed_case(ws, "case_alpha")

    def forever(_state):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "x",
                    "type": "function",
                    "function": {
                        "name": "keyword_search",
                        "arguments": json.dumps({"query": "length_demo"}),
                    },
                }
            ],
        }

    report, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="deadline",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[forever, forever, forever]),
        enable_interrupt_on_conflict=False,
        max_wall_seconds=0.0001,
        max_model_requests=8,
        max_tool_calls=8,
    )
    assert report.get("stop_reason") == "max_wall_seconds"
    assert report.get("status") == "budget_exhausted"
    assert report.get("answer_status") == "budget_exhausted"
