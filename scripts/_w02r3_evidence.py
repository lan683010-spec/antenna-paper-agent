"""Generate W02-R3 hash / install / eval evidence artifacts (offline)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "development"
PYTHON = ROOT / ".venv-agent" / "Scripts" / "python.exe"
CACHE = ROOT / ".cache" / "hf_models"
WHL = ROOT / "dist" / "antenna_agent-0.3.0b4-py3-none-any.whl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_hashes() -> Path:
    files = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/agent/graph.py",
        "src/antenna_agent/agent/run.py",
        "src/antenna_agent/agent/state.py",
        "src/antenna_agent/agent/request_ledger.py",
        "src/antenna_agent/llm/client.py",
        "src/antenna_agent/cli.py",
        "src/antenna_agent/agent/mock_model.py",
        "tests/test_agent_w02r3.py",
        "tests/test_agent_w02r2.py",
        "tests/test_agent_w02r2_concurrency.py",
        "docs/learning/F04_agentic_rag.md",
        "docs/learning/F05_persistence_resume.md",
        "docs/learning/DeepSeek_client.md",
        "dist/antenna_agent-0.3.0b4-py3-none-any.whl",
        ".venv-agent/Lib/site-packages/antenna_agent/__init__.py",
        ".venv-agent/Lib/site-packages/antenna_agent/agent/run.py",
        ".venv-agent/Lib/site-packages/antenna_agent/agent/graph.py",
        ".venv-agent/Lib/site-packages/antenna_agent/llm/client.py",
        ".venv-agent/Lib/site-packages/antenna_agent/cli.py",
    ]
    lines: list[str] = []
    for rel in files:
        path = ROOT / rel
        if path.is_file():
            lines.append(f"{sha256_file(path)}  {rel}")
        else:
            lines.append(f"MISSING  {rel}")
    out = REPORTS / "W02R3_key_hashes.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_eval() -> Path:
    ws_parent = ROOT / ".tmp" / f"w02r3_eval_{uuid.uuid4().hex[:8]}"
    ws_parent.mkdir(parents=True, exist_ok=True)
    report = REPORTS / "W02R3_eval_report.json"
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["ANTENNA_AGENT_MODEL_CACHE"] = str(CACHE)
    # Prefer installed package for eval evidence.
    env.pop("PYTHONPATH", None)
    cmd = [
        str(PYTHON),
        "-I",
        str(ROOT / "scripts" / "w02_eval_agentic.py"),
        "--workspace",
        str(ws_parent),
        "--repo-cases",
        str(ROOT / "config" / "examples" / "cases"),
        "--report",
        str(report),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    meta = {
        "exit_code": proc.returncode,
        "stdout": proc.stdout[-1000:],
        "stderr_tail": proc.stderr[-1000:],
        "report": str(report),
        "workspace_parent": str(ws_parent),
    }
    (REPORTS / "W02R3_eval_run.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if proc.returncode != 0:
        raise SystemExit(f"eval failed: {meta}")
    return report


def run_install_smoke() -> Path:
    ws = ROOT / ".tmp" / f"w02r3_smoke_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["ANTENNA_AGENT_MODEL_CACHE"] = str(CACHE)
    env.pop("PYTHONPATH", None)
    cmd = [
        str(PYTHON),
        "-I",
        "-m",
        "antenna_agent",
        "demo-w02",
        "--workspace",
        str(ws),
    ]
    proc = subprocess.run(cmd, cwd=str(ws), env=env, capture_output=True, text=True)
    payload: dict = {"raw_stdout": proc.stdout, "stderr_tail": proc.stderr[-1500:]}
    try:
        start = proc.stdout.find("{")
        if start >= 0:
            payload["demo"] = json.loads(proc.stdout[start:])
    except json.JSONDecodeError:
        payload["demo_parse_error"] = True
    version_proc = subprocess.run(
        [
            str(PYTHON),
            "-I",
            "-c",
            "import antenna_agent,inspect; from pathlib import Path; "
            "p=Path(inspect.getfile(antenna_agent)); "
            "print(antenna_agent.__version__); print(p)",
        ],
        cwd=str(ws),
        env=env,
        capture_output=True,
        text=True,
    )
    ver_lines = [ln.strip() for ln in version_proc.stdout.splitlines() if ln.strip()]
    smoke = {
        "exit_code": proc.returncode,
        "package_version": ver_lines[0] if ver_lines else None,
        "package_file": ver_lines[1] if len(ver_lines) > 1 else None,
        "wheel": str(WHL),
        "wheel_sha256": sha256_file(WHL) if WHL.is_file() else None,
        "demo_status": (payload.get("demo") or {}).get("status"),
        "demo_package_version": (payload.get("demo") or {}).get("package_version"),
        "steps": [
            s.get("label")
            for s in ((payload.get("demo") or {}).get("steps") or [])
            if isinstance(s, dict)
        ],
        "stderr_tail": payload.get("stderr_tail"),
        "note": "Reused existing .venv-agent with -I cwd isolation; not a brand-new framework venv.",
        "real_network_executed": False,
        "hfss_executed": False,
    }
    out = REPORTS / "W02R3_install_smoke.json"
    out.write_text(json.dumps(smoke, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"install smoke failed: {smoke}")
    return out


def write_failure_matrix() -> Path:
    text = """# W02-R3 故障矩阵（发送边界 / 恢复 / 有界执行）

日期：2026-11-10。版本 0.3.0b4。合成资料 + ScriptedTransport + 缓存 E5；无付费 DeepSeek / HFSS。

| ID | 触发 | 期望 | 证据 |
| --- | --- | --- | --- |
| R3-01 | ledger=2 / checkpoint=1 / cap=2 后 resume | transport 发送 0；报告/账本/status 均为 2 且 budget_exhausted | `test_r3_01`；`W02R3_codex_probes.json` |
| R3-02 | 第 2 次 transport 入口 `os._exit(73)` | 磁盘 reserved/http_attempts=2 | `test_r3_02`；探针 |
| R3-ctx | messages 总长 > max_context_chars | 不调用 adapter；stop=max_context_chars | `test_r3_context_chars_blocks_send_before_model` |
| R3-deadline | max_wall_seconds 极小 | stop=max_wall_seconds；禁止 finished 算通过 | `test_r3_deadline_unix_blocks_next_action` |
| R3-reserve-fail | before_attempt/reserve 抛 OSError | transport calls=0 | `test_r3_reserve_write_failure_blocks_send` |
| R3-vector | 同 thread CLI resume + vector_probe | 新进程恢复 embedder 后再跑 vector_search | `test_r3_vector_cli_interrupt_new_process_resume` |
| R3-conc-run | 屏障双进程同 thread run | 恰 1 个 winner + 1 个 duplicate/lock | `test_barrier_concurrent_run_run_one_winner` |
| R3-conc-res | 屏障双进程 resume | 至多一次非幂等推进；对端 lock/idempotent | `test_barrier_concurrent_resume_resume` |

Chroma：本批 embedding 用例通过；保留 W02-R2「根因未确定」事实，未为追求稳定反复全套重跑。
"""
    out = REPORTS / "W02R3_failure_matrix.md"
    out.write_text(text, encoding="utf-8")
    return out


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    hashes = write_hashes()
    matrix = write_failure_matrix()
    smoke = run_install_smoke()
    eval_report = run_eval()
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hashes": str(hashes),
        "matrix": str(matrix),
        "install_smoke": str(smoke),
        "eval_report": str(eval_report),
        "wheel": str(WHL),
        "wheel_exists": WHL.is_file(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
