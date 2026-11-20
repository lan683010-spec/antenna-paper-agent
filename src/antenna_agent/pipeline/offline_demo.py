"""One-command offline full demo: assets → index → pipeline → partial delivery."""

from __future__ import annotations

import json
import shutil
from importlib import resources
from pathlib import Path
from typing import Any


DEMO_CASE_ID = "EngineeringDemo"
DEMO_CONFIG_NAME = "pipeline.offline_full_demo.json"
DEMO_PAPER_NAME = "paper_en.txt"


def demo_package_root() -> Path:
    """Locate packaged demo assets (works from wheel and editable installs)."""
    try:
        base = resources.files("antenna_agent.data.demo")
        root = Path(str(base))
        if (root / DEMO_CONFIG_NAME).is_file() and (
            root / "EngineeringDemo" / DEMO_PAPER_NAME
        ).is_file():
            return root
    except Exception:  # noqa: BLE001
        pass
    # Editable / source fallback
    return Path(__file__).resolve().parents[1] / "data" / "demo"


def prepare_offline_demo_workspace(workspace: Path) -> dict[str, Any]:
    """Copy demo paper + config into the data workspace (idempotent)."""
    pkg = demo_package_root()
    paper_src = pkg / "EngineeringDemo" / DEMO_PAPER_NAME
    cfg_src = pkg / DEMO_CONFIG_NAME
    if not paper_src.is_file() or not cfg_src.is_file():
        return {
            "ok": False,
            "error": f"packaged demo assets missing under {pkg}",
            "paper_src": str(paper_src),
            "config_src": str(cfg_src),
        }

    paper_rel = f"cases/{DEMO_CASE_ID}/{DEMO_PAPER_NAME}"
    cfg_rel = f"config/examples/{DEMO_CONFIG_NAME}"
    paper_dest = workspace / paper_rel
    cfg_dest = workspace / cfg_rel
    paper_dest.parent.mkdir(parents=True, exist_ok=True)
    cfg_dest.parent.mkdir(parents=True, exist_ok=True)
    if not paper_dest.is_file():
        shutil.copy2(paper_src, paper_dest)
    shutil.copy2(cfg_src, cfg_dest)

    # Dipole plan for modeling (packaged first, repo examples as fallback).
    dipole_rel = f"config/examples/cases/{DEMO_CASE_ID}/dipole_plan.json"
    dipole_dest = workspace / dipole_rel
    pkg_dipole = pkg / "EngineeringDemo" / "dipole_plan.json"
    repo_dipole = (
        Path(__file__).resolve().parents[3]
        / "config"
        / "examples"
        / "cases"
        / DEMO_CASE_ID
        / "dipole_plan.json"
    )
    src = pkg_dipole if pkg_dipole.is_file() else repo_dipole
    if src.is_file():
        dipole_dest.parent.mkdir(parents=True, exist_ok=True)
        if not dipole_dest.is_file():
            shutil.copy2(src, dipole_dest)

    return {
        "ok": True,
        "paper_rel": paper_rel.replace("\\", "/"),
        "config_rel": cfg_rel.replace("\\", "/"),
        "dipole_rel": dipole_rel.replace("\\", "/") if dipole_dest.is_file() else None,
        "package_root": str(pkg),
    }


def index_demo_documents(workspace: Path, *, case_id: str = DEMO_CASE_ID) -> dict[str, Any]:
    """Chunk the staged demo paper and write the case chunk pointer."""
    from antenna_agent.rag.documents import (
        DEFAULT_CHUNK_OVERLAP_CHARS,
        DEFAULT_CHUNK_SIZE_CHARS,
        PROCESSING_VERSION,
        chunk_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )

    paper_rel = f"cases/{case_id}/{DEMO_PAPER_NAME}"
    path = workspace / paper_rel
    if not path.is_file():
        return {"ok": False, "error": f"demo paper missing: {paper_rel}"}
    pages = load_text_pages(workspace, paper_rel, case_id=case_id, doc_id=f"{case_id}_paper")
    chunks = chunk_pages(
        pages,
        chunk_size_chars=DEFAULT_CHUNK_SIZE_CHARS,
        chunk_overlap_chars=DEFAULT_CHUNK_OVERLAP_CHARS,
    )
    written = write_chunk_manifest_safe(
        workspace=workspace,
        chunks=chunks,
        registered_inputs=[path],
        case_id=case_id,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=DEFAULT_CHUNK_SIZE_CHARS,
        chunk_overlap_chars=DEFAULT_CHUNK_OVERLAP_CHARS,
    )
    return {
        "ok": True,
        "chunk_count": len(chunks),
        "chunks_rel": written.get("manifest_rel"),
        "pointer_rel": written.get("pointer_rel"),
    }


def run_offline_full_demo(
    workspace: Path,
    *,
    run_id: str | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare assets, index, run production pipeline, return full report."""
    from antenna_agent.pipeline.mainline import load_pipeline_config, run_production_pipeline

    prep = prepare_offline_demo_workspace(workspace)
    if not prep.get("ok"):
        return {"ok": False, "status": "failed", "prepare": prep, "hfss_solved": False}

    indexed = index_demo_documents(workspace, case_id=DEMO_CASE_ID)
    if not indexed.get("ok"):
        return {
            "ok": False,
            "status": "failed",
            "prepare": prep,
            "index": indexed,
            "hfss_solved": False,
            "errors": [indexed.get("error") or "index failed"],
        }

    cfg_path = workspace / str(prep["config_rel"])
    cfg = load_pipeline_config(cfg_path)
    if run_id:
        cfg["run_id"] = run_id
    if config_overrides:
        cfg.update(config_overrides)
    # Ensure paper path points at staged workspace file.
    cfg["paper_rel"] = prep["paper_rel"]
    if prep.get("dipole_rel"):
        cfg.setdefault("dipole_config", prep["dipole_rel"])

    result = run_production_pipeline(workspace, config=cfg)
    result["prepare"] = prep
    result["index"] = indexed
    result["demo_entry"] = "offline-demo"
    # Surface skipped stages honestly for operators.
    skipped = [
        s.get("stage")
        for s in (result.get("steps") or [])
        if s.get("skipped")
    ]
    result["skipped_stages"] = skipped
    required = {"paper_evidence", "retrieve", "agent", "modeling", "delivery"}
    ran = {
        s.get("stage")
        for s in (result.get("steps") or [])
        if not s.get("skipped") and s.get("ok") is not False
    }
    # delivery may be nested as stage name
    stage_names = {s.get("stage") for s in (result.get("steps") or [])}
    missing_required = sorted(required - stage_names)
    result["missing_required_stages"] = missing_required
    if missing_required and result.get("ok"):
        result["ok"] = False
        result["status"] = "failed"
        result.setdefault("errors", []).append(
            f"required demo stages missing: {missing_required}"
        )
    if skipped and result.get("ok"):
        # Quiet skip of a required stage is a demo failure.
        bad = [s for s in skipped if s in required]
        if bad:
            result["ok"] = False
            result["status"] = "failed"
            result.setdefault("errors", []).append(
                f"required demo stages skipped: {bad}"
            )
    return result
