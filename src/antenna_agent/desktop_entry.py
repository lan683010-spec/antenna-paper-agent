"""Standalone windowless desktop EXE entry point for AntennaAgent Lite & Full."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

from antenna_agent import __version__
from antenna_agent.http_api import create_app


def _probe_existing_service(host: str, port: int) -> bool:
    """Return True if an existing antenna-agent instance is already serving on host:port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=0.6) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return isinstance(data, dict) and data.get("service") == "antenna-agent"
    except Exception:
        return False


def _find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _default_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def _detect_edition(base_dir: Path) -> str:
    models_dir = base_dir / "models" / "hf_models"
    if models_dir.is_dir():
        return "Full（完整版：内置本地向量/混合检索模型）"
    try:
        import importlib.util

        if (
            importlib.util.find_spec("chromadb") is not None
            and importlib.util.find_spec("sentence_transformers") is not None
        ):
            return "Full（完整版）"
    except Exception:
        pass
    return "Lite（极简便携版）"


def _configure_windowless_logging(log_file: Path) -> None:
    """Prevent uvicorn/print crashes when built with PyInstaller --noconsole."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        fh = open(log_file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = fh
        if sys.stderr is None:
            sys.stderr = fh
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="AntennaAgent Local Desktop Console Launcher"
    )
    parser.add_argument("--workspace", default=None, help="Workspace folder path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without auto-opening browser",
    )
    args = parser.parse_args(argv)

    # Single-instance convenience: if already running on requested port, just open browser tab.
    if _probe_existing_service(args.host, int(args.port)):
        if not args.no_browser:
            webbrowser.open(f"http://{args.host}:{int(args.port)}/")
        return 0

    base_dir = _default_base_dir()
    bundled_models = base_dir / "models" / "hf_models"
    if bundled_models.is_dir() and not os.environ.get("ANTENNA_AGENT_MODEL_CACHE"):
        os.environ["ANTENNA_AGENT_MODEL_CACHE"] = str(bundled_models)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if args.workspace:
        ws = Path(args.workspace).expanduser().resolve()
    else:
        ws = (base_dir / "AntennaAgent_Workspace").resolve()
    ws.mkdir(parents=True, exist_ok=True)

    _configure_windowless_logging(ws / "antenna_agent_ui.log")

    # Auto-activate previously installed opt-in plugins inside the workspace.
    from antenna_agent.ui.installer import activate_optional_rag_runtime

    activate_optional_rag_runtime(ws)
    ws_pyaedt = ws / ".venv" / "Scripts" / "python.exe"
    if ws_pyaedt.is_file() and not os.environ.get("ANTENNA_AGENT_HFSS_PYTHON"):
        os.environ["ANTENNA_AGENT_HFSS_PYTHON"] = str(ws_pyaedt)
    ws_e5 = ws / ".cache" / "hf_models"
    if ws_e5.is_dir() and not os.environ.get("ANTENNA_AGENT_MODEL_CACHE"):
        os.environ["ANTENNA_AGENT_MODEL_CACHE"] = str(ws_e5)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    port = _find_free_port(args.host, int(args.port))
    url = f"http://{args.host}:{port}/"
    edition = _detect_edition(base_dir)

    logging.info("Starting AntennaAgent %s v%s | workspace=%s | url=%s", edition, __version__, ws, url)

    import uvicorn

    app = create_app(ws)
    app.state.allow_shutdown = True
    if not args.no_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    uvicorn.run(
        app,
        host=args.host,
        port=port,
        log_config=None,
        use_colors=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
