"""Formal project reopen evidence: tool output → persisted record → delivery consumer."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_file as _sha256_file_impl
import time
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_json_file


REOPEN_SCHEMA_VERSION = 1
REOPEN_OWNER = "antenna_agent.project_reopen"
TOOL_EVIDENCE_KINDS = frozenset({"tool_reopen", "live_reopen"})
SIMULATED_EVIDENCE_KINDS = frozenset({"scripted_reopen", "simulated_reopen"})


def reopen_evidence_rel(case_id: str) -> str:
    return f"reports/development/cases/{case_id}/project_reopen.json"


def _sha256_file(path: Path) -> str:
    return _sha256_file_impl(path)


def build_reopen_evidence(
    *,
    case_id: str,
    run_id: str,
    work_copy_rel: str,
    work_copy_sha256: str,
    tool_result: dict[str, Any],
    source_tool: str,
    backend: str,
    aedt_version: str | None = None,
    evidence_kind: str = "tool_reopen",
) -> dict[str, Any]:
    """Assemble a tool-produced reopen record (not a bare declaration)."""
    reopened = bool(tool_result.get("reopened"))
    ok = bool(tool_result.get("ok", reopened)) and reopened
    return {
        "owner": REOPEN_OWNER,
        "schema_version": REOPEN_SCHEMA_VERSION,
        "case_id": case_id,
        "run_id": run_id,
        "work_copy_rel": work_copy_rel.replace("\\", "/"),
        "work_copy_sha256": work_copy_sha256,
        "aedt_version": aedt_version,
        "backend": backend,
        "source_tool": source_tool,
        "evidence_kind": evidence_kind,
        "ok": ok,
        "reopened": reopened,
        "tool_result": {
            "status": tool_result.get("status"),
            "reopened": reopened,
            "design_name": tool_result.get("design_name"),
            "object_count": len(tool_result.get("objects") or []),
            "port_count": len(tool_result.get("ports") or []),
            "hfss_solved": bool(tool_result.get("hfss_solved")),
            "errors": list(tool_result.get("errors") or []),
        },
        "produced_at": time.time(),
        "note": (
            "Tool-produced reopen evidence. Boolean ok/reopened alone is insufficient; "
            "delivery requires path/hash/version/tool binding."
        ),
    }


def persist_reopen_evidence(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    work_copy_rel: str,
    tool_result: dict[str, Any],
    source_tool: str,
    backend: str,
    aedt_version: str | None = None,
    evidence_kind: str | None = None,
) -> dict[str, Any]:
    """Hash work copy, build evidence, write under cases/{case}/project_reopen.json."""
    rel = work_copy_rel.replace("\\", "/")
    path = resolve_under_workspace(workspace, rel)
    if not path.is_file():
        return {
            "ok": False,
            "error": f"work_copy missing for reopen evidence: {rel}",
            "reopened": False,
        }
    kind = evidence_kind or (
        "scripted_reopen" if str(backend).startswith("scripted") else "tool_reopen"
    )
    payload = build_reopen_evidence(
        case_id=case_id,
        run_id=run_id,
        work_copy_rel=rel,
        work_copy_sha256=_sha256_file(path),
        tool_result=tool_result,
        source_tool=source_tool,
        backend=backend,
        aedt_version=aedt_version,
        evidence_kind=kind,
    )
    out_rel = reopen_evidence_rel(case_id)
    out_path = resolve_under_workspace(workspace, out_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        # Replace only via atomic rewrite of known contract path.
        out_path.unlink()
    write_new_json_file(out_path, payload)
    return {
        "ok": bool(payload.get("ok")),
        "rel": out_rel,
        "evidence": payload,
        "reopened": bool(payload.get("reopened")),
    }


def validate_reopen_evidence(
    payload: dict[str, Any] | None,
    *,
    case_id: str,
    run_id: str | None,
    work_copy_rel: str,
    work_copy_sha256: str | None,
    delivery_type: str = "case_complete",
) -> dict[str, Any]:
    """Strict consumer checks — booleans alone never verify."""
    if not isinstance(payload, dict):
        return {"ok": False, "reason": "reopen_evidence_missing"}
    required = [
        "owner",
        "schema_version",
        "case_id",
        "run_id",
        "work_copy_rel",
        "work_copy_sha256",
        "source_tool",
        "evidence_kind",
        "backend",
        "tool_result",
    ]
    for key in required:
        if payload.get(key) in (None, ""):
            return {"ok": False, "reason": f"reopen_missing_field:{key}"}
    if payload.get("owner") != REOPEN_OWNER:
        return {"ok": False, "reason": "reopen_foreign_owner"}
    if payload.get("case_id") != case_id:
        return {"ok": False, "reason": f"reopen_foreign_case_id:{payload.get('case_id')!r}"}
    if run_id and payload.get("run_id") != run_id:
        return {"ok": False, "reason": f"reopen_foreign_run_id:{payload.get('run_id')!r}"}
    if str(payload.get("work_copy_rel") or "").replace("\\", "/") != work_copy_rel.replace(
        "\\", "/"
    ):
        return {"ok": False, "reason": "reopen_work_copy_rel_mismatch"}
    if work_copy_sha256 and payload.get("work_copy_sha256") != work_copy_sha256:
        return {"ok": False, "reason": "reopen_sha256_mismatch"}
    kind = str(payload.get("evidence_kind") or "")
    if delivery_type == "case_complete":
        if kind not in TOOL_EVIDENCE_KINDS:
            return {"ok": False, "reason": f"reopen_evidence_kind_not_live:{kind}"}
        if not payload.get("aedt_version"):
            return {"ok": False, "reason": "reopen_missing_aedt_version"}
    elif kind in SIMULATED_EVIDENCE_KINDS:
        # offline_partial may use scripted reopen; still not case_complete.
        pass
    if payload.get("ok") is not True or payload.get("reopened") is not True:
        return {"ok": False, "reason": "reopen_not_ok"}
    tool = payload.get("tool_result")
    if not isinstance(tool, dict) or tool.get("reopened") is not True:
        return {"ok": False, "reason": "reopen_tool_result_incomplete"}
    return {"ok": True, "reason": None}
