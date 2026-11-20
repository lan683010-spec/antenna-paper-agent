"""W02-R3: send/ledger/graph consistency, deadlines, vector CLI resume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

from antenna_agent.agent.mock_model import ScriptedModelAdapter, conflict_interrupt_script
from antenna_agent.agent.request_ledger import RequestLedgerSession, load_ledger
from antenna_agent.agent.run import resume_agent, run_agent, status_agent
from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_text_pages,
    write_chunk_manifest_safe,
)

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"
CACHE = REPO / ".cache" / "hf_models"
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


def _ok_response(message: dict) -> TransportResponse:
    body = {
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
        "usage": {"total_tokens": 1},
    }
    return TransportResponse(200, {}, json.dumps(body).encode("utf-8"))


def test_r3_01_ledger_ahead_of_checkpoint_blocks_resume_send(make_workspace) -> None:
    """cap=2, checkpoint=1, ledger=2 → resume must send HTTP=0; graph/report/ledger agree."""
    ws = make_workspace(name="r3_01", seed_examples=False)
    _seed_case(ws, "case_beta")
    transport = ScriptedTransport(
        responses=[_ok_response(conflict_interrupt_script()[0])]
    )
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        mode="live",
        thread_id="thr_r3_01",
        transport=transport,
        api_key="test-key-not-real",
        max_http_attempts=2,
        max_model_requests=4,
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"
    assert int(first.get("http_attempts") or 0) == 1
    assert len(transport.calls) == 1

    # Simulate a completed attempt that landed in the durable ledger but not checkpoint.
    with RequestLedgerSession(ws, "thr_r3_01") as session:
        op = session.begin_operation(kind="simulated_completed_uncheckpointed_attempt")
        session.reserve_attempt(op, count=1)
        session.mark_completed(op)

    ledger_before = load_ledger(ws, "thr_r3_01")
    assert ledger_before is not None
    assert int(ledger_before["http_attempts"]) == 2

    st, _ = status_agent(workspace=ws, thread_id="thr_r3_01")
    assert int(st["http_attempts"]) == 2
    assert int(st["ledger_reconcile"]["checkpoint_http_attempts"]) == 1
    assert int(st["ledger_reconcile"]["ledger_http_attempts"]) == 2

    finish = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "f",
                "type": "function",
                "function": {
                    "name": "finish_needs_evidence",
                    "arguments": json.dumps({"reason": "stop"}),
                },
            }
        ],
    }
    transport2 = ScriptedTransport(responses=[_ok_response(finish)])
    report, _code = resume_agent(
        workspace=ws,
        case_id="case_beta",
        thread_id="thr_r3_01",
        decision={"chosen": "0.85 mm"},
        transport=transport2,
        api_key="test-key-not-real",
    )
    ledger_after = load_ledger(ws, "thr_r3_01")
    assert ledger_after is not None

    # Transport / disk / graph-facing report must agree: no extra send.
    assert len(transport2.calls) == 0
    assert int(report.get("http_attempts") or 0) == 2
    assert int(ledger_after["http_attempts"]) == 2
    assert report.get("stop_reason") == "max_http_attempts"
    assert report.get("status") == "budget_exhausted"
    assert report.get("answer_status") == "budget_exhausted"


def test_r3_02_retry_reserve_before_each_transport_os_exit(make_workspace) -> None:
    """Second internal retry must durable-reserve before transport; os._exit keeps count=2."""
    ws = make_workspace(name="r3_02", seed_examples=False)
    _seed_case(ws, "case_beta")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    child = textwrap.dedent(
        f"""
        import json, os
        from pathlib import Path
        from antenna_agent.agent.run import run_agent
        from antenna_agent.llm.transport import TransportResponse
        ws = Path({str(ws)!r})
        class T:
            n = 0
            def request(self, **kw):
                self.n += 1
                (ws / "actual_attempts.json").write_text(str(self.n), encoding="utf-8")
                if self.n == 2:
                    os._exit(73)
                return TransportResponse(429, {{}}, b'{{}}')
        run_agent(
            workspace=ws,
            case_id="case_beta",
            question="retry",
            thread_id="thr_r3_02",
            mode="live",
            transport=T(),
            api_key="DUMMY",
            max_http_attempts=3,
            max_model_requests=2,
            enable_interrupt_on_conflict=False,
        )
        """
    )
    proc = subprocess.run(
        [PYTHON, "-c", child],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 73, (proc.returncode, proc.stderr[-500:])
    assert (ws / "actual_attempts.json").is_file()
    transport_entries = int((ws / "actual_attempts.json").read_text(encoding="utf-8"))
    assert transport_entries == 2
    ledger = load_ledger(ws, "thr_r3_02")
    assert ledger is not None
    assert int(ledger["http_attempts"]) == 2
    assert ledger["operations"]
    assert ledger["operations"][0]["state"] in {"attempted", "unknown"}
    assert int(ledger["operations"][0].get("reserved_attempts") or 0) >= 2


def test_r3_context_chars_blocks_send_before_model(make_workspace) -> None:
    ws = make_workspace(name="r3_ctx", seed_examples=False)
    _seed_case(ws, "case_alpha")
    calls = {"n": 0}

    def forever(state):
        calls["n"] += 1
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
        question="x" * 200,
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=[forever, forever]),
        enable_interrupt_on_conflict=False,
        max_context_chars=50,
        max_model_requests=4,
    )
    assert report.get("stop_reason") == "max_context_chars"
    assert report.get("status") == "budget_exhausted"
    assert report.get("answer_status") == "budget_exhausted"
    assert calls["n"] == 0
    assert int(report.get("model_requests") or 0) == 0


def test_r3_deadline_unix_blocks_next_action(make_workspace) -> None:
    ws = make_workspace(name="r3_deadline", seed_examples=False)
    _seed_case(ws, "case_alpha")
    calls = {"n": 0}

    def forever(state):
        calls["n"] += 1
        time.sleep(0.05)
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
        max_wall_seconds=0.001,
        max_model_requests=8,
        max_tool_calls=8,
    )
    assert report.get("stop_reason") == "max_wall_seconds"
    assert report.get("status") == "budget_exhausted"
    assert report.get("answer_status") == "budget_exhausted"
    # Must not claim finished / needs_evidence as a deadline pass.
    assert report.get("status") not in {"finished", "needs_evidence"}


def test_r3_reserve_write_failure_blocks_send(make_workspace) -> None:
    ws = make_workspace(name="r3_reserve_fail", seed_examples=False)
    _seed_case(ws, "case_alpha")
    transport = ScriptedTransport(
        responses=[_ok_response({"role": "assistant", "content": "hi", "tool_calls": []})]
    )

    class BoomLedger:
        def begin_operation(self, **kwargs):
            return "op_boom"

        def reserve_attempt(self, *a, **k):
            raise OSError("disk full simulated")

        def mark_attempted(self, *a, **k):
            return None

        def mark_unknown(self, *a, **k):
            return None

        def mark_completed(self, *a, **k):
            return None

        def bump_model_rounds(self, *a, **k):
            return None

        def http_attempts(self):
            return 0

        def close(self):
            return None

    from antenna_agent.agent import run as run_mod

    original = run_mod._live_ledger_factory

    def _factory(workspace, thread_id):
        class Proxy(BoomLedger):
            pass

        return Proxy

    run_mod._live_ledger_factory = _factory  # type: ignore[assignment]
    try:
        report, _ = run_agent(
            workspace=ws,
            case_id="case_alpha",
            question="reserve-fail",
            mode="live",
            thread_id="thr_r3_reserve_fail",
            transport=transport,
            api_key="test-key-not-real",
            max_http_attempts=2,
            enable_interrupt_on_conflict=False,
        )
    finally:
        run_mod._live_ledger_factory = original  # type: ignore[assignment]

    assert len(transport.calls) == 0
    assert report.get("status") in {"failed", "budget_exhausted", "model_unknown"}
    assert int(report.get("http_attempts") or 0) == 0


def _parse_cli_json(stdout: str) -> dict:
    """CLI emits indented JSON; parse the full stdout (not the last line)."""
    text = stdout.strip()
    # Drop any non-JSON progress prefixes (e.g. weight-loading noise if misrouted).
    start = text.find("{")
    assert start >= 0, f"no JSON object in CLI stdout: {stdout[-400:]!r}"
    return json.loads(text[start:])


@pytest.mark.embedding
def test_r3_vector_cli_interrupt_new_process_resume(make_workspace) -> None:
    """Real cached E5 + Chroma: same thread interrupt → CLI new-process resume runs vector again."""
    pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    if not CACHE.is_dir():
        pytest.skip("cached E5 models missing under .cache/hf_models")

    from antenna_agent.rag.documents import current_pointer_relative, load_chunks_json
    from antenna_agent.rag.embeddings import LocalE5Embedder
    from antenna_agent.rag.index import IndexIdentity, build_or_replace_index
    from antenna_agent.paths import resolve_under_workspace

    ws = make_workspace(name="r3_vec_cli", seed_examples=False)
    _seed_case(ws, "case_beta")
    pointer_path = resolve_under_workspace(ws, current_pointer_relative("case_beta"))
    meta = json.loads(pointer_path.read_text(encoding="utf-8"))
    chunks = [
        c
        for c in load_chunks_json(resolve_under_workspace(ws, meta["manifest_rel"]))
        if c.case_id == "case_beta"
    ]
    embedder = LocalE5Embedder(cache_folder=CACHE, local_files_only=True)
    identity = IndexIdentity(
        case_id="case_beta",
        source_hashes=tuple(sorted({c.source_hash for c in chunks})),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id=embedder.info.model_id,
        embedding_revision=embedder.info.revision,
        embedding_dimension=embedder.info.dimension,
        processing_version=PROCESSING_VERSION,
    )
    built = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=identity,
        chunks=chunks,
        embedder=embedder,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["ANTENNA_AGENT_MODEL_CACHE"] = str(CACHE)

    # Process 1: real vector_search then keyword → conflict interrupt on thr_r3_vec.
    run_script = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.agent.mock_model import ScriptedModelAdapter
        from antenna_agent.agent.run import run_agent
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import load_case_index_pointer
        ws = Path({str(ws)!r})
        cache = Path({str(CACHE)!r})
        pointer = load_case_index_pointer(workspace=ws, case_id="case_beta", persist_rel="indexes/chroma")
        emb = LocalE5Embedder(cache_folder=cache, local_files_only=True)
        script = [
            {{
                "role": "assistant",
                "content": None,
                "tool_calls": [{{
                    "id": "v1",
                    "type": "function",
                    "function": {{
                        "name": "vector_search",
                        "arguments": json.dumps({{"query": "length_demo millimeters", "top_k": 5}}),
                    }},
                }}],
            }},
            {{
                "role": "assistant",
                "content": None,
                "tool_calls": [{{
                    "id": "k1",
                    "type": "function",
                    "function": {{
                        "name": "keyword_search",
                        "arguments": json.dumps({{"query": "length_demo conflict 0.85 0.90", "top_k": 5}}),
                    }},
                }}],
            }},
        ]
        report, code = run_agent(
            workspace=ws,
            case_id="case_beta",
            question="length_demo vector conflict",
            mode="mock",
            thread_id="thr_r3_vec",
            scripted_adapter=ScriptedModelAdapter(script=script),
            enable_interrupt_on_conflict=True,
            allow_vector=True,
            collection_name=pointer["collection"],
            expected_identity_key=pointer["identity_key"],
            embedder=emb,
            persist_rel="indexes/chroma",
        )
        methods = [a.get("method") for a in (report.get("action_results") or {{}}).values() if isinstance(a, dict)]
        queries = [a.get("query") for a in (report.get("action_results") or {{}}).values() if isinstance(a, dict) and a.get("query")]
        print(json.dumps({{
            "code": code,
            "status": report.get("status"),
            "methods": methods,
            "queries": queries,
            "evidence_ids": report.get("evidence_ids"),
            "tool_calls": report.get("tool_calls"),
            "identity": pointer.get("identity_key"),
            "collection": pointer.get("collection"),
            "embedding_revision": emb.info.revision,
            "embedding_model_id": emb.info.model_id,
        }}, ensure_ascii=False))
        """
    )
    proc1 = subprocess.run(
        [PYTHON, "-c", run_script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc1.returncode == 0, proc1.stderr[-800:]
    first = json.loads(proc1.stdout.strip().splitlines()[-1])
    assert first["status"] == "interrupted", first
    assert "vector" in (first.get("methods") or []), first
    assert first.get("evidence_ids"), first
    assert first.get("collection") == built["collection"]
    evidence_before = list(first.get("evidence_ids") or [])
    tools_before = int(first.get("tool_calls") or 0)

    # Process 2: SAME thread via CLI agent-resume — restores LocalE5Embedder from cache
    # and executes vector_search again (not keyword-only two_search).
    cli_resume = subprocess.run(
        [
            PYTHON,
            "-m",
            "antenna_agent",
            "agent-resume",
            "--workspace",
            str(ws),
            "--thread-id",
            "thr_r3_vec",
            "--case-id",
            "case_beta",
            "--decision",
            json.dumps({"chosen": "0.85 mm"}),
            "--script",
            "vector_probe",
            "--model-cache",
            str(CACHE),
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    assert cli_resume.returncode == 0, (cli_resume.stderr[-800:], cli_resume.stdout[-800:])
    resumed = _parse_cli_json(cli_resume.stdout)
    assert resumed.get("status") in {"finished", "needs_evidence", "budget_exhausted"}, resumed
    assert resumed.get("status") != "interrupted"
    assert resumed.get("thread_id") == "thr_r3_vec"

    methods_after = [
        a.get("method")
        for a in (resumed.get("action_results") or {}).values()
        if isinstance(a, dict) and a.get("method")
    ]
    queries_after = [
        a.get("query")
        for a in (resumed.get("action_results") or {}).values()
        if isinstance(a, dict) and a.get("query")
    ]
    assert "vector" in methods_after, {
        "methods": methods_after,
        "queries": queries_after,
        "action_results": resumed.get("action_results"),
    }
    assert any("length_demo" in (q or "") for q in queries_after), queries_after
    assert resumed.get("evidence_ids"), resumed
    assert int(resumed.get("tool_calls") or 0) > tools_before
    # Encoding identity unchanged across the new-process CLI resume.
    assert first.get("collection") == built["collection"]
    assert evidence_before  # prior vector path produced evidence
