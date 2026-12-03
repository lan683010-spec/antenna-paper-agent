"""W03-D: read-only HFSS adapter offline tests (no live AEDT required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from antenna_agent.hfss.copy_guard import prepare_work_copy, verify_paths_distinct
from antenna_agent.hfss.readonly import read_project_readonly
from antenna_agent.hfss.scripted import ScriptedHfssBackend
from antenna_agent.paths import PathSafetyError


def _pair(ws: Path) -> tuple[Path, Path]:
    source = ws / "orig.aedt"
    copy = ws / "hfss_work" / "copy.aedt"
    source.write_bytes(b"AEDT-OFFLINE-BYTES")
    from antenna_agent.hfss.copy_guard import copy_content_hash, sha256_file
    from antenna_agent.security.approval import issue_approval

    target = copy.relative_to(ws).as_posix()
    assert issue_approval("create_work_copy", workspace=ws, target=target,
                          content_hash=copy_content_hash(sha256_file(source), target), reason="fixture")["ok"]
    return source, copy


def test_prepare_work_copy_and_refuse_alias(make_workspace) -> None:
    ws = make_workspace(name="w03_hfss_copy", seed_examples=False)
    source, _ = _pair(ws)
    prepared = prepare_work_copy(
        source=source, workspace=ws, dest_rel="hfss_work/copy.aedt"
    )
    assert prepared["created"] is True
    assert prepared["source_sha256"] == prepared["work_copy_sha256"]
    with pytest.raises(PathSafetyError):
        verify_paths_distinct(source, source)


def test_scripted_readonly_success(make_workspace) -> None:
    ws = make_workspace(name="w03_hfss_ok", seed_examples=False)
    source, _ = _pair(ws)
    prepare_work_copy(source=source, workspace=ws, dest_rel="hfss_work/copy.aedt")
    copy = ws / "hfss_work" / "copy.aedt"
    report = read_project_readonly(
        backend=ScriptedHfssBackend(design_list=["HFSSDesign8"]),
        source=source,
        work_copy=copy,
        design_name="HFSSDesign8",
        non_graphical=True,
    )
    assert report["hfss_opened"] is True
    assert report["read_executed"] is True
    assert report["read_completed"] is True
    assert report["hfss_solved"] is False
    assert report["solve_authorized"] is False
    assert report["source_unchanged"] is True
    assert report["release"]["status"] == "succeeded"
    assert report["ok"] is True


def test_missing_design_refuses_empty_creation(make_workspace) -> None:
    ws = make_workspace(name="w03_hfss_miss", seed_examples=False)
    source, _ = _pair(ws)
    prepare_work_copy(source=source, workspace=ws, dest_rel="hfss_work/copy.aedt")
    backend = ScriptedHfssBackend(design_list=["OnlyDesignA"])
    report = read_project_readonly(
        backend=backend,
        source=source,
        work_copy=ws / "hfss_work" / "copy.aedt",
        design_name="MissingDesign",
    )
    assert report["ok"] is False
    assert "missing" in (report.get("error") or {}).get("message", "").lower()
    assert report["hfss_opened"] is True
    assert report["partial_open"] is True
    assert backend.released is True
    assert report["release"]["status"] == "succeeded"
    assert report["entities"]["status"] == "not_read"


def test_release_failure_separated(make_workspace) -> None:
    ws = make_workspace(name="w03_hfss_rel", seed_examples=False)
    source, _ = _pair(ws)
    prepare_work_copy(source=source, workspace=ws, dest_rel="hfss_work/copy.aedt")
    backend = ScriptedHfssBackend(fail_on_release="simulated release failure")
    report = read_project_readonly(
        backend=backend,
        source=source,
        work_copy=ws / "hfss_work" / "copy.aedt",
        design_name="HFSSDesign8",
    )
    assert report["read_completed"] is True
    assert report["release"]["status"] == "failed"
    assert report["ok"] is False


def test_foreign_session_not_closed(make_workspace) -> None:
    ws = make_workspace(name="w03_hfss_foreign", seed_examples=False)
    source, _ = _pair(ws)
    prepare_work_copy(source=source, workspace=ws, dest_rel="hfss_work/copy.aedt")
    backend = ScriptedHfssBackend(owned_session=False)
    report = read_project_readonly(
        backend=backend,
        source=source,
        work_copy=ws / "hfss_work" / "copy.aedt",
        design_name="HFSSDesign8",
    )
    assert report["ok"] is False
    assert backend.closed_foreign is False
