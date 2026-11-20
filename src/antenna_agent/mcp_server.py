"""MCP tools over JSON-RPC 2.0 stdio (config validate + run status; no arbitrary code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


from antenna_agent import __version__

TOOL_NAMES = ("validate_config", "get_run_status", "pipeline_status_summary")
PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "antenna-agent", "version": __version__}


def list_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "validate_config",
            "description": "Validate a case configuration declaration (offline).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "config": {"type": "string"},
                },
                "required": ["workspace", "config"],
            },
        },
        {
            "name": "get_run_status",
            "description": "Read persisted solve RunRecord state (no resubmit).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "case_id": {"type": "string"},
                    "run_id": {"type": "string"},
                },
                "required": ["workspace", "case_id", "run_id"],
            },
        },
        {
            "name": "pipeline_status_summary",
            "description": "Load a pipeline summary JSON if present.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "case_id": {"type": "string"},
                    "run_id": {"type": "string"},
                },
                "required": ["workspace", "case_id", "run_id"],
            },
        },
    ]


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name not in TOOL_NAMES:
        return {"ok": False, "error": f"unsupported tool {name!r}"}
    ws = Path(str(arguments["workspace"]))
    if name == "validate_config":
        from antenna_agent.validate_config import run_validate_config

        report, code = run_validate_config(
            config=str(arguments["config"]), workspace=ws, output=None
        )
        return {"ok": code == 0, "exit_code": code, "report": report}
    if name == "get_run_status":
        from antenna_agent.solve.records import load_run_record

        rec = load_run_record(
            ws,
            case_id=str(arguments["case_id"]),
            run_id=str(arguments["run_id"]),
        )
        if rec is None:
            return {"ok": False, "error": "run record missing"}
        return {
            "ok": True,
            "state": rec.get("state"),
            "case_id": rec.get("case_id"),
            "run_id": rec.get("run_id"),
            "export_rel": rec.get("export_rel"),
            "data_hash": rec.get("data_hash"),
        }
    # pipeline_status_summary
    from antenna_agent.paths import resolve_under_workspace

    rel = (
        f"reports/development/pipeline/{arguments['case_id']}/"
        f"{arguments['run_id']}_summary.json"
    )
    path = resolve_under_workspace(ws, rel)
    if not path.is_file():
        return {"ok": False, "error": f"summary missing: {rel}"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "status": data.get("status"),
        "pipeline_ok": data.get("ok"),
        "artifacts": data.get("artifacts"),
        "hfss_solved": data.get("hfss_solved"),
    }


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def handle_jsonrpc(request: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC request. Notifications return None (no response)."""
    if not isinstance(request, dict):
        return _rpc_error(None, -32600, "Invalid Request")
    req_id = request.get("id", None)
    method = request.get("method")
    params = request.get("params") or {}
    is_notification = "id" not in request

    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        }
        return None if is_notification else _rpc_result(req_id, result)

    if method == "notifications/initialized":
        return None

    if method in {"tools/list", "list_tools"}:
        return None if is_notification else _rpc_result(req_id, {"tools": list_tools()})

    if method in {"tools/call", "call_tool"}:
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "Invalid params")
        name = str(params.get("name") or "")
        arguments = dict(params.get("arguments") or {})
        if name not in TOOL_NAMES:
            return _rpc_error(req_id, -32601, f"Method/tool not found: {name}")
        try:
            out = call_tool(name, arguments)
        except Exception as exc:  # noqa: BLE001
            return _rpc_error(req_id, -32000, f"{type(exc).__name__}: {exc}")
        # MCP tools/call content wrapping
        text = json.dumps(out, ensure_ascii=False)
        result = {
            "content": [{"type": "text", "text": text}],
            "isError": not bool(out.get("ok")),
            "structuredContent": out,
        }
        return None if is_notification else _rpc_result(req_id, result)

    if method == "ping":
        return None if is_notification else _rpc_result(req_id, {})

    # Legacy single-line shim (name/arguments without method)
    if request.get("name") and method is None:
        out = call_tool(str(request.get("name") or ""), dict(request.get("arguments") or {}))
        return {"ok": out.get("ok"), **out}

    if is_notification:
        return None
    return _rpc_error(req_id, -32601, f"Method not found: {method}")


def stdio_server() -> int:
    """JSON-RPC 2.0 MCP stdio loop (newline-delimited)."""
    import sys

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(
                json.dumps(_rpc_error(None, -32700, f"Parse error: {exc}"), ensure_ascii=False)
                + "\n"
            )
            sys.stdout.flush()
            continue
        # Batch support
        if isinstance(req, list):
            responses = []
            for item in req:
                resp = handle_jsonrpc(item if isinstance(item, dict) else {})
                if resp is not None:
                    responses.append(resp)
            if responses:
                sys.stdout.write(json.dumps(responses, ensure_ascii=False) + "\n")
                sys.stdout.flush()
            continue
        resp = handle_jsonrpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(stdio_server())
