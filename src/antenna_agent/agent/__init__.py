"""Agentic RAG (LangGraph tool loop) and persistence."""

from __future__ import annotations

from typing import Any

__all__ = ["run_agent", "resume_agent", "status_agent"]


def __getattr__(name: str) -> Any:
    if name in {"run_agent", "resume_agent", "status_agent"}:
        from antenna_agent.agent import run as _run

        return getattr(_run, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
