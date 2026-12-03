"""Controlled JSON subprocess bridge to an HFSS-capable interpreter.

Models cannot supply arbitrary commands or interpreter paths. The bridge python
must come from trusted config/CLI on the operator machine.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from tempfile import TemporaryFile
from pathlib import Path
from typing import Any

from antenna_agent.hfss.protocol import validate_worker_payload
from antenna_agent.paths import PathSafetyError

# Analyze/export are allowlisted but still require worker payload policy + budget.
# Bare op name "analyze" stays excluded (use submit_analyze).
ALLOWED_OPS = frozenset(
    {
        "ping",
        "read_readonly",
        "validate_solve_ready",
        "query_solve_status",
        "cancel_solve_owned",
        "submit_analyze",
        "export_sparams",
        "export_farfield",
        "build_project",
        "create_setup_and_sweep",
    }
)

# Declared for later batches. Not executable and not part of ALLOWED_OPS.
PLANNED_EXTENSION_OPS = frozenset(
    {
        "add_parametric_setup",
        "create_report",
    }
)

_HEAVY_OPERATIONS = {
    "build_project",
    "submit_analyze",
    "export_sparams",
    "export_farfield",
    "create_setup_and_sweep",
}

# PyAEDT gRPC connects to 127.0.0.1:<port>. If HTTPS_PROXY (e.g. Clash) is set
# without NO_PROXY, the C-core routes loopback traffic through the proxy and hangs.
_AEDT_PROXY_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "grpc_proxy",
    "GRPC_PROXY",
)
_AEDT_NO_PROXY = "127.0.0.1,localhost,::1"


def sanitize_aedt_subprocess_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Child-env for HFSS bridge workers: strip proxies so localhost gRPC is direct."""
    out = dict(os.environ if env is None else env)
    for key in _AEDT_PROXY_KEYS:
        out.pop(key, None)
    out["NO_PROXY"] = _AEDT_NO_PROXY
    out["no_proxy"] = _AEDT_NO_PROXY
    out["GRPC_ENABLE_HTTP_PROXY"] = "0"
    return out


def scrub_pyaedt_proxy_environ() -> None:
    """In-process scrub for the bridge worker (before any ansys/PyAEDT import)."""
    for key in _AEDT_PROXY_KEYS:
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = _AEDT_NO_PROXY
    os.environ["no_proxy"] = _AEDT_NO_PROXY
    os.environ["GRPC_ENABLE_HTTP_PROXY"] = "0"


def bridge_timeout_seconds(operation: str, *, max_wall_time_minutes=None, deadline_unix=None) -> float:
    timeout = 120.0
    try:
        wall = float(max_wall_time_minutes)
        wall_seconds = wall * 60.0 + 5.0
        if math.isfinite(wall_seconds) and wall > 0:
            timeout = wall_seconds if operation in _HEAVY_OPERATIONS else min(timeout, wall_seconds)
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        deadline = float(deadline_unix)
        if math.isfinite(deadline):
            remaining = deadline - time.time()
            timeout = min(timeout, remaining + 1.0) if remaining > 0 else 0.5
    except (TypeError, ValueError, OverflowError):
        pass
    return max(0.5, timeout)


def _parse_json_objects(stdout: str) -> list[dict[str, Any]]:
    """Parse every JSON object in worker stdout; the last one is the result."""
    found: list[dict[str, Any]] = []
    if not stdout:
        return found
    decoder = json.JSONDecoder()
    index = 0
    text = stdout
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        index = start + max(end - start, 1)
    return found


def _redact(text: str) -> str:
    # Avoid leaking home paths excessively in stderr summaries.
    return text.replace(str(Path.home()), "~")[:2000]


def _run_build_process(argv, *, request, cwd, env, timeout_seconds):
    """Bound the worker wait even when a native child keeps inherited streams open."""
    with TemporaryFile() as stdin, TemporaryFile() as stdout, TemporaryFile() as stderr:
        stdin.write(request.encode("utf-8"))
        stdin.seek(0)
        worker = subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, cwd=cwd, env=env)

        def read_snapshot(stream):
            length = stream.seek(0, os.SEEK_END)
            stream.seek(0)
            return stream.read(length).decode("utf-8", errors="replace")

        try:
            code = worker.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            try:
                # This is the Python worker launched above. AEDT ownership is unresolved.
                worker.kill()
                worker.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
            exc.worker_pid = worker.pid
            exc.output = read_snapshot(stdout)
            exc.stderr = read_snapshot(stderr)
            raise
        result = subprocess.CompletedProcess(argv, code, read_snapshot(stdout), read_snapshot(stderr))
        result.worker_pid = worker.pid
        return result


def _build_aedt_pid(objects, worker_pid):
    for item in reversed(objects):
        if item.get("_progress") == "build_started" and item.get("worker_pid") == worker_pid:
            pid = item.get("aedt_pid")
            return pid if type(pid) is int and pid > 0 else None
    return None


def run_bridge(
    *,
    bridge_python: str | Path,
    operation: str,
    payload: dict[str, Any],
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    if operation not in ALLOWED_OPS:
        raise PathSafetyError(f"bridge operation not allowed: {operation}")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("bridge timeout must be finite and positive")
    py = Path(bridge_python)
    if not py.is_file():
        raise FileNotFoundError(f"bridge python missing: {py}")
    # Never accept shell strings; argv list only.
    worker = Path(__file__).with_name("_bridge_worker.py")
    if not worker.is_file():
        raise FileNotFoundError(f"bridge worker missing: {worker}")
    request = {"operation": operation, "payload": payload}
    # Only the HFSS child is scrubbed; parent agent-run keeps HTTPS_PROXY for LLM APIs.
    env = sanitize_aedt_subprocess_env(os.environ)
    # Ensure the HFSS interpreter imports the same antenna_agent sources.
    src_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    base: dict[str, Any] = {
        "status": "failed",
        "exit_code": None,
        "result": None,
        "stderr_redacted": "",
        "hfss_solved": False,
        "solve_authorized": False,
        "bridge_python": str(py),
        "operation": operation,
        "aedt_release": {
            "status": "unknown",
            "note": (
                "worker exit alone does not prove AEDT ended; "
                "owned pid/session must be recorded by the worker when available"
            ),
        },
        "contract_ok": False,
        "business_ok": False,
        "missing_fields": [],
    }
    try:
        argv = [str(py), str(worker)]
        body = json.dumps(request, ensure_ascii=False)
        if operation == "build_project":
            proc = _run_build_process(
                argv, request=body, cwd=str(worker.parent), env=env, timeout_seconds=timeout_seconds,
            )
        else:
            proc = subprocess.run(
                argv, input=body, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout_seconds,
                cwd=str(worker.parent), env=env,
            )
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or b"") if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or "")
        stderr = (exc.stderr or b"") if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or "")
        if isinstance(stdout, (bytes, bytearray)):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, (bytes, bytearray)):
            stderr = stderr.decode("utf-8", errors="replace")
        partials = _parse_json_objects(str(stdout))
        worker_pid = getattr(exc, "worker_pid", None)
        aedt_pid = _build_aedt_pid(partials, worker_pid) if operation == "build_project" else None
        pid = aedt_pid or worker_pid
        if operation != "build_project":
            for obj in partials:
                if obj.get("pid") is not None:
                    pid = obj.get("pid")
        # Timeout is unknown ownership: do not retry and do not call release_desktop.
        base.update(
            {
                "status": "timeout",
                "state": "unknown",
                "exit_code": None,
                "stderr_redacted": _redact(str(stderr)),
                "stdout_redacted": _redact(str(stdout)),
                "error_type": "TimeoutExpired",
                "pid": pid,
                "worker_pid": worker_pid,
                "aedt_pid": aedt_pid,
                "retried": False,
                "aedt_release": {
                    "status": "unknown",
                    "reason": "bridge_timeout",
                    "pid": pid,
                    "note": (
                        "Do not global-kill, blind-retry, or call release_desktop. "
                        "Retain unknown ownership and require a later reconciliation entry."
                    ),
                },
            }
        )
        return base
    except Exception as exc:  # noqa: BLE001
        base.update(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "aedt_release": {"status": "unknown", "reason": "bridge_launch_error"},
            }
        )
        return base

    stdout = proc.stdout.strip()
    stderr = _redact(proc.stderr or "")
    parsed: dict[str, Any] | None = None
    parse_error = None
    objects = _parse_json_objects(stdout)
    responses = [obj for obj in objects if "_progress" not in obj]
    if operation == "build_project":
        worker_pid = getattr(proc, "worker_pid", None)
        aedt_pid = _build_aedt_pid(objects, worker_pid)
        base.update(worker_pid=worker_pid, aedt_pid=aedt_pid, pid=aedt_pid or worker_pid, retried=False)
        parsed = responses[-1] if responses else None
        if parsed is None:
            base.update(
                status="failed", state="unknown", exit_code=proc.returncode,
                parse_error="missing_build_response", stderr_redacted=stderr,
                error="build worker exited without a final report; reconciliation required",
                aedt_release={"status": "unknown", "pid": aedt_pid or worker_pid},
            )
            return base
    elif stdout:
        parsed = responses[-1] if responses else None
        if parsed is None:
            parse_error = "no_json_object"
    elif proc.returncode == 0:
        parse_error = "empty_stdout"

    if parse_error is not None:
        base.update(
            {
                "status": "failed",
                "exit_code": proc.returncode,
                "result": parsed,
                "stderr_redacted": stderr,
                "parse_error": parse_error,
                "crashed": proc.returncode not in (0, None) and parsed is None,
                "aedt_release": {
                    "status": "unknown",
                    "worker_exit_code": proc.returncode,
                    "note": "worker exit ≠ AEDT process exit proof",
                },
            }
        )
        return base

    verdict = validate_worker_payload(parsed, operation=operation, exit_code=proc.returncode)
    if operation == "build_project" and not verdict["contract_ok"]:
        base["state"] = "unknown"
    base.update(
        {
            "status": verdict["bridge_status"],
            "exit_code": proc.returncode,
            "result": parsed,
            "stderr_redacted": stderr,
            "parse_error": None,
            "missing_fields": verdict.get("missing_fields") or [],
            "contract_errors": verdict.get("errors") or [],
            "contract_ok": bool(verdict.get("contract_ok")),
            "business_ok": bool(verdict.get("business_ok")),
            "aedt_release": verdict.get("aedt_release")
            or {
                "status": "unknown",
                "worker_exit_code": proc.returncode,
            },
            "crashed": proc.returncode not in (0, None) and parsed is None,
            "hfss_solved": bool(
                operation in {"submit_analyze", "query_solve_status"}
                and verdict.get("business_ok") and parsed.get("hfss_solved") is True
            ),
            "solve_authorized": bool(
                operation == "submit_analyze" and verdict.get("business_ok")
                and payload.get("solve_authorized") is True
            ),
        }
    )
    return base


def ping_bridge(bridge_python: str | Path) -> dict[str, Any]:
    return run_bridge(bridge_python=bridge_python, operation="ping", payload={})
