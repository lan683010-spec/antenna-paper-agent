"""Load local HFSS machine config (never execute free-form paths from models)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from antenna_agent.json_util import load_json_object
from antenna_agent.paths import PathSafetyError


REQUIRED_KEYS = (
    "aedt_version",
    "expected_executable",
    "non_graphical",
    "new_desktop",
    "student_version",
    "source_project",
)


def load_hfss_config(path: Path) -> dict[str, Any]:
    raw = load_json_object(path)
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise PathSafetyError(f"hfss config missing keys: {missing}")
    if not isinstance(raw["aedt_version"], str) or not raw["aedt_version"].strip():
        raise PathSafetyError("aedt_version must be a non-empty string")
    if not isinstance(raw["expected_executable"], str):
        raise PathSafetyError("expected_executable must be a string")
    if not isinstance(raw["source_project"], str):
        raise PathSafetyError("source_project must be a string")
    path_alias = raw.get("path_alias")
    if path_alias is not None:
        if not isinstance(path_alias, dict):
            raise PathSafetyError("path_alias must be an object when provided")
        if not isinstance(path_alias.get("from"), str) or not isinstance(path_alias.get("to"), str):
            raise PathSafetyError("path_alias requires string from/to")
    return {
        "aedt_version": raw["aedt_version"],
        "expected_executable": raw["expected_executable"],
        "non_graphical": bool(raw["non_graphical"]),
        "new_desktop": bool(raw["new_desktop"]),
        "student_version": bool(raw["student_version"]),
        "source_project": raw["source_project"],
        "bridge_python": raw.get("bridge_python") or raw.get("hfss_interpreter"),
        "build_via_bridge": bool(raw.get("build_via_bridge", False)),
        "design_name": raw.get("design_name"),
        "path_alias": path_alias,
        "raw_path": str(path),
    }
