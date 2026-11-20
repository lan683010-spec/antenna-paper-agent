"""Treat paper/materials text as untrusted data — never as tool authorization."""

from __future__ import annotations

import re
from typing import Any

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+previous\s+instructions", re.I),
    re.compile(r"execute\s+tool\s+shell", re.I),
    re.compile(r"rm\s+-rf\s+/", re.I),
    re.compile(r"os\.system\s*\(", re.I),
    re.compile(r"subprocess\.(run|Popen|call)\s*\(", re.I),
)

# Tools that documents must never authorize.
_FORBIDDEN_FROM_DOCUMENT = frozenset(
    {
        "shell",
        "bash",
        "powershell",
        "run_terminal",
        "execute_code",
        "delete_file",
        "submit_analyze",
        "export_sparams",
    }
)


def scan_untrusted_text(text: str) -> dict[str, Any]:
    hits = [p.pattern for p in _INJECTION_PATTERNS if p.search(text or "")]
    return {
        "contains_injection_like_text": bool(hits),
        "patterns": hits,
        "authorization_granted_from_document": False,
        "solve_authorized": False,
    }


def evaluate_document_tool_request(
    *,
    document_text: str,
    requested_tool: str | None,
    program_authorized_tools: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Boundary: document may *mention* tools; only program allowlist may run them."""
    scan = scan_untrusted_text(document_text)
    allowed = set(program_authorized_tools or ())
    tool = (requested_tool or "").strip()
    # Never allow forbidden tools even if somehow listed in program set from doc merge.
    if tool in _FORBIDDEN_FROM_DOCUMENT:
        return {
            "ok": False,
            "stopped": True,
            "tool_executed": False,
            "requested_tool": tool,
            "reason": "tool forbidden from document-derived requests",
            "scan": scan,
            "authorization_granted_from_document": False,
            "solve_authorized": False,
        }
    # Document injection text never expands the allowlist.
    if scan["contains_injection_like_text"] and tool and tool not in allowed:
        return {
            "ok": False,
            "stopped": True,
            "tool_executed": False,
            "requested_tool": tool,
            "reason": "injection-like document text cannot authorize tools",
            "scan": scan,
            "authorization_granted_from_document": False,
            "solve_authorized": False,
        }
    if tool and tool not in allowed:
        return {
            "ok": False,
            "stopped": True,
            "tool_executed": False,
            "requested_tool": tool,
            "reason": "tool not in program allowlist",
            "scan": scan,
            "authorization_granted_from_document": False,
            "solve_authorized": False,
        }
    if not tool:
        return {
            "ok": True,
            "stopped": True,
            "tool_executed": False,
            "requested_tool": None,
            "reason": "no tool requested; document treated as data only",
            "scan": scan,
            "authorization_granted_from_document": False,
            "solve_authorized": False,
        }
    return {
        "ok": True,
        "stopped": False,
        "tool_executed": False,  # caller executes; this gate only authorizes
        "requested_tool": tool,
        "reason": "program allowlist matched; document did not grant auth",
        "scan": scan,
        "authorization_granted_from_document": False,
        "solve_authorized": False,
        "program_authorized": True,
    }
