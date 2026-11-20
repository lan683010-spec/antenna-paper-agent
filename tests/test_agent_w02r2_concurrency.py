"""Cross-process run/run and resume/resume contention with a sync barrier (W02-R3)."""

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
from antenna_agent.agent.run import run_agent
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
    write_chunk_manifest_safe(
        workspace=ws,
        chunks=chunk_pages(pages),
        registered_inputs=[dest],
        case_id=case_id,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )


def _wait_gate(path: Path, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.is_file():
            return
        time.sleep(0.01)
    raise TimeoutError(f"barrier gate not released: {path}")


def test_dual_process_duplicate_run_refuses(make_workspace) -> None:
    """Sequential idempotency: existing thread rejects a later duplicate run."""
    ws = make_workspace(name="r2_conc_run", seed_examples=False)
    _seed_case(ws, "case_alpha")
    first, _ = run_agent(
        workspace=ws,
        case_id="case_alpha",
        question="once",
        mode="mock",
        thread_id="thr_conc_run",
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
        enable_interrupt_on_conflict=False,
    )
    assert first.get("model_requests") == 1

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    script = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.agent.mock_model import ScriptedModelAdapter
        from antenna_agent.agent.run import run_agent
        ws = Path({str(ws)!r})
        report, code = run_agent(
            workspace=ws,
            case_id="case_alpha",
            question="once",
            mode="mock",
            thread_id="thr_conc_run",
            scripted_adapter=ScriptedModelAdapter(script=[]),
            enable_interrupt_on_conflict=False,
        )
        print(json.dumps({{"code": code, "stop": report.get("stop_reason"), "reqs": report.get("model_requests")}}))
        """
    )
    proc = subprocess.run([PYTHON, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["code"] == 2
    assert payload["stop"] == "duplicate_run_rejected"
    assert payload["reqs"] == 1


def test_barrier_concurrent_run_run_one_winner(make_workspace) -> None:
    """True concurrent run/run: sync barrier then both create the same thread_id."""
    ws = make_workspace(name="r3_conc_run_barrier", seed_examples=False)
    _seed_case(ws, "case_alpha")
    gate = ws / "start_gate"
    out_dir = ws / "child_out"
    out_dir.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    child = textwrap.dedent(
        f"""
        import json, sys, time, traceback
        from pathlib import Path
        from antenna_agent.agent.mock_model import ScriptedModelAdapter
        from antenna_agent.agent.run import run_agent
        from antenna_agent.paths import PathSafetyError
        ws = Path({str(ws)!r})
        gate = Path({str(gate)!r})
        out = Path({str(out_dir)!r}) / (sys.argv[1] + ".json")
        # Wait for parent barrier release.
        deadline = time.time() + 30
        while time.time() < deadline and not gate.is_file():
            time.sleep(0.005)
        if not gate.is_file():
            out.write_text(json.dumps({{"ok": False, "error": "gate_timeout"}}), encoding="utf-8")
            raise SystemExit(0)
        try:
            report, code = run_agent(
                workspace=ws,
                case_id="case_alpha",
                question="race",
                mode="mock",
                thread_id="thr_race_run",
                scripted_adapter=ScriptedModelAdapter(script=[
                    {{
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{{
                            "id": "f",
                            "type": "function",
                            "function": {{
                                "name": "finish_needs_evidence",
                                "arguments": "{{\\"reason\\":\\"done\\"}}",
                            }},
                        }}],
                    }}
                ]),
                enable_interrupt_on_conflict=False,
            )
            out.write_text(json.dumps({{
                "ok": True,
                "code": code,
                "stop": report.get("stop_reason"),
                "status": report.get("status"),
                "reqs": report.get("model_requests"),
            }}), encoding="utf-8")
        except PathSafetyError as exc:
            msg = str(exc)
            lockish = "lock" in msg.lower() or "busy" in msg.lower() or "held" in msg.lower()
            out.write_text(json.dumps({{
                "ok": False,
                "lock_rejected": lockish,
                "error": msg,
            }}), encoding="utf-8")
        except Exception as exc:
            out.write_text(json.dumps({{
                "ok": False,
                "lock_rejected": False,
                "error": type(exc).__name__ + ": " + str(exc),
                "traceback": traceback.format_exc()[-400:],
            }}), encoding="utf-8")
        """
    )
    p1 = subprocess.Popen(
        [PYTHON, "-c", child, "a"], cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    p2 = subprocess.Popen(
        [PYTHON, "-c", child, "b"], cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    time.sleep(0.2)  # both waiting on gate
    gate.write_text("go", encoding="utf-8")
    out1, err1 = p1.communicate(timeout=120)
    out2, err2 = p2.communicate(timeout=120)
    results = []
    for name, err, code in (("a", err1, p1.returncode), ("b", err2, p2.returncode)):
        path = out_dir / f"{name}.json"
        assert path.is_file(), (name, code, err[-400:] if err else "")
        results.append(json.loads(path.read_text(encoding="utf-8")))

    winners = [
        r
        for r in results
        if r.get("ok") and r.get("stop") != "duplicate_run_rejected" and r.get("status") != "failed"
    ]
    rejects = [
        r
        for r in results
        if (r.get("ok") and r.get("stop") == "duplicate_run_rejected") or r.get("lock_rejected")
    ]
    assert len(winners) == 1, results
    assert len(rejects) == 1, results
    assert winners[0].get("reqs") == 1


def test_barrier_concurrent_resume_resume(make_workspace) -> None:
    """True concurrent resume/resume after interrupt; only expected lock/idempotent outcomes."""
    ws = make_workspace(name="r3_conc_res_barrier", seed_examples=False)
    _seed_case(ws, "case_beta")
    first, _ = run_agent(
        workspace=ws,
        case_id="case_beta",
        question="conflict",
        mode="mock",
        thread_id="thr_conc_res",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    assert first["status"] == "interrupted"
    baseline_reqs = int(first.get("model_requests") or 0)

    gate = ws / "resume_gate"
    out_dir = ws / "resume_out"
    out_dir.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    child = textwrap.dedent(
        f"""
        import json, sys, time, traceback
        from pathlib import Path
        from antenna_agent.agent.mock_model import ScriptedModelAdapter, default_two_search_script
        from antenna_agent.agent.run import resume_agent
        from antenna_agent.paths import PathSafetyError
        ws = Path({str(ws)!r})
        gate = Path({str(gate)!r})
        out = Path({str(out_dir)!r}) / (sys.argv[1] + ".json")
        deadline = time.time() + 30
        while time.time() < deadline and not gate.is_file():
            time.sleep(0.005)
        if not gate.is_file():
            out.write_text(json.dumps({{"ok": False, "error": "gate_timeout"}}), encoding="utf-8")
            raise SystemExit(0)
        try:
            report, code = resume_agent(
                workspace=ws,
                thread_id="thr_conc_res",
                case_id="case_beta",
                decision={{"chosen": "0.85 mm"}},
                scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
            )
            out.write_text(json.dumps({{
                "ok": True,
                "code": code,
                "status": report.get("status"),
                "idem": bool(report.get("resume_idempotent")),
                "reqs": report.get("model_requests"),
                "tools": report.get("tool_calls"),
                "stop": report.get("stop_reason"),
            }}), encoding="utf-8")
        except PathSafetyError as exc:
            msg = str(exc)
            lockish = "lock" in msg.lower() or "busy" in msg.lower() or "held" in msg.lower()
            out.write_text(json.dumps({{
                "ok": False,
                "lock_rejected": lockish,
                "error": msg,
            }}), encoding="utf-8")
        except Exception as exc:
            out.write_text(json.dumps({{
                "ok": False,
                "lock_rejected": False,
                "error": type(exc).__name__ + ": " + str(exc),
                "traceback": traceback.format_exc()[-400:],
            }}), encoding="utf-8")
        """
    )
    p1 = subprocess.Popen(
        [PYTHON, "-c", child, "a"], cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    p2 = subprocess.Popen(
        [PYTHON, "-c", child, "b"], cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    time.sleep(0.2)
    gate.write_text("go", encoding="utf-8")
    p1.communicate(timeout=120)
    p2.communicate(timeout=120)
    results = []
    for name in ("a", "b"):
        path = out_dir / f"{name}.json"
        assert path.is_file(), name
        results.append(json.loads(path.read_text(encoding="utf-8")))

    # Arbitrary traceback without lock/idempotent signal is failure.
    for r in results:
        if not r.get("ok") and not r.get("lock_rejected"):
            pytest.fail(f"unexpected non-lock failure: {r}")

    advanced = [
        r
        for r in results
        if r.get("ok") and not r.get("idem") and r.get("status") not in {None, "interrupted"}
    ]
    idem_or_lock = [
        r for r in results if r.get("lock_rejected") or (r.get("ok") and r.get("idem"))
    ]
    # At most one non-idempotent advance; the peer must be lock or idempotent.
    assert len(advanced) <= 1, results
    assert len(advanced) + len(idem_or_lock) == 2 or (
        len([r for r in results if r.get("ok")]) == 2
        and any(r.get("idem") for r in results)
    ), results
    reqs = [int(r["reqs"]) for r in results if r.get("ok") and r.get("reqs") is not None]
    assert reqs
    assert max(reqs) >= baseline_reqs
    # No unbounded double advance: both ok results share the same final req count.
    if len(reqs) == 2:
        assert max(reqs) == min(reqs)
