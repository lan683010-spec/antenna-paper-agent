"""Minimal local Web Console UI helpers for antenna-agent."""

from __future__ import annotations

from pathlib import Path

from antenna_agent.ui.autodetect import (
    detect_and_probe_api_key,
    estimate_usage_cost,
    get_model_pricing_info,
    pick_folder_dialog,
    plan_agentic_budget,
)
from antenna_agent.ui.installer import (
    PLUGIN_SPECS,
    PluginInstallerManager,
    activate_optional_rag_runtime,
    has_builtin_vector_runtime,
)
from antenna_agent.ui.settings import UISettingsStore, probe_local_environment

STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_index_html() -> str:
    """Read the packaged single-page console HTML."""
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


__all__ = [
    "PLUGIN_SPECS",
    "PluginInstallerManager",
    "STATIC_DIR",
    "UISettingsStore",
    "activate_optional_rag_runtime",
    "detect_and_probe_api_key",
    "estimate_usage_cost",
    "get_model_pricing_info",
    "has_builtin_vector_runtime",
    "load_index_html",
    "pick_folder_dialog",
    "plan_agentic_budget",
    "probe_local_environment",
]
