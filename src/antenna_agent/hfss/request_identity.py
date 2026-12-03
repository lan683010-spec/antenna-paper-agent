"""Content identities shared by the HFSS command and bridge worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.hashing import sha256_file, sha256_json
from antenna_agent.paths import PathSafetyError, resolve_under_workspace


def resolve_work_copy(workspace: Path, target_rel: str) -> Path:
    work = resolve_under_workspace(workspace, target_rel)
    if work.suffix.lower() != ".aedt" or not work.is_file():
        raise PathSafetyError(f"work_copy must be an existing .aedt file: {target_rel}")
    return work


def solve_content_hash(work: Path, design_name: str, setup_name: str) -> str:
    return sha256_json({
        "kind": "submit_live_solve", "work_copy_sha256": sha256_file(work),
        "design_name": design_name, "setup_name": setup_name,
    })


def setup_options(payload: dict[str, Any]) -> dict[str, Any]:
    options = {
        "setup_name": str(payload.get("setup_name") or "Setup1"),
        "sweep_name": str(payload.get("sweep_name") or "Sweep1"),
        "fmin_ghz": float(payload["fmin_ghz"]),
        "fmax_ghz": float(payload["fmax_ghz"]),
        "count": int(payload.get("count") or 101),
        "solution_freq_ghz": (
            float(payload["solution_freq_ghz"])
            if payload.get("solution_freq_ghz") is not None else None
        ),
        "max_passes": int(payload.get("max_passes") or 10),
        "max_delta_s": float(payload.get("max_delta_s") or 0.02),
        "sweep_type": str(payload.get("sweep_type") or "Interpolating"),
    }
    for key in ("save_fields", "save_rad_fields", "infinite_sphere"):
        if key in payload:
            options[key] = payload[key]
    return options


def setup_content_hash(work: Path, design_name: str, options: dict[str, Any]) -> str:
    return sha256_json({
        "work_copy_sha256": sha256_file(work),
        "design_name": design_name,
        "options": options,
    })
