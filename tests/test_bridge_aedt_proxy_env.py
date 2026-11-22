"""HFSS bridge child env must strip proxies so PyAEDT localhost gRPC is not hijacked."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from antenna_agent.hfss.bridge import (
    sanitize_aedt_subprocess_env,
    scrub_pyaedt_proxy_environ,
    run_bridge,
)


def test_sanitize_aedt_subprocess_env_strips_proxies_and_sets_no_proxy():
    dirty = {
        "HTTPS_PROXY": "http://127.0.0.1:7897",
        "HTTP_PROXY": "http://127.0.0.1:7897",
        "ALL_PROXY": "socks5://127.0.0.1:7897",
        "https_proxy": "http://127.0.0.1:7897",
        "http_proxy": "http://127.0.0.1:7897",
        "all_proxy": "socks5://127.0.0.1:7897",
        "GRPC_PROXY": "http://127.0.0.1:7897",
        "grpc_proxy": "http://127.0.0.1:7897",
        "PATH": "C:\\Windows",
        "KEEP_ME": "yes",
    }
    clean = sanitize_aedt_subprocess_env(dirty)
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "grpc_proxy",
        "GRPC_PROXY",
    ):
        assert key not in clean
    assert clean["NO_PROXY"] == "127.0.0.1,localhost,::1"
    assert clean["no_proxy"] == "127.0.0.1,localhost,::1"
    assert clean["GRPC_ENABLE_HTTP_PROXY"] == "0"
    assert clean["KEEP_ME"] == "yes"
    assert clean["PATH"] == "C:\\Windows"
    # Input dict must not be mutated.
    assert dirty["HTTPS_PROXY"] == "http://127.0.0.1:7897"


def test_scrub_pyaedt_proxy_environ_mutates_os_environ(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:7897")
    scrub_pyaedt_proxy_environ()
    assert "HTTPS_PROXY" not in os.environ
    assert "http_proxy" not in os.environ
    assert os.environ["NO_PROXY"] == "127.0.0.1,localhost,::1"
    assert os.environ["GRPC_ENABLE_HTTP_PROXY"] == "0"


def test_run_bridge_passes_scrubbed_env_to_subprocess(tmp_path, monkeypatch):
    captured: dict = {}

    class _Proc:
        returncode = 0
        stdout = '{"ok": true, "operation": "ping", "aedt_release": {"status": "n/a"}}'
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["env"] = dict(kwargs.get("env") or {})
        return _Proc()

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7897")
    monkeypatch.setattr("antenna_agent.hfss.bridge.subprocess.run", fake_run)
    monkeypatch.setattr(
        "antenna_agent.hfss.bridge.validate_worker_payload",
        lambda parsed, operation, exit_code: {
            "bridge_status": "ok",
            "contract_ok": True,
            "business_ok": True,
            "missing_fields": [],
            "errors": [],
            "aedt_release": {"status": "n/a"},
        },
    )
    py = tmp_path / "python.exe"
    py.write_text("", encoding="utf-8")
    # Path.is_file must be true for bridge_python and worker; worker already exists.
    run_bridge(bridge_python=py, operation="ping", payload={})
    env = captured["env"]
    assert "HTTPS_PROXY" not in env
    assert "ALL_PROXY" not in env
    assert env["GRPC_ENABLE_HTTP_PROXY"] == "0"
    assert env["NO_PROXY"] == "127.0.0.1,localhost,::1"
    # Parent process must keep its proxy for LLM APIs.
    assert os.environ.get("HTTPS_PROXY") == "http://127.0.0.1:7897"
