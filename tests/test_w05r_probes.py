"""W05-R: Codex probe regressions (auth, freshness, atomic publish, Chinese route)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.manage import ingest_source, load_published_revision
from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, operator_policy
from antenna_agent.knowledge.registry import (
    get_source,
    registry_path,
    save_registry,
    with_registry_lock,
    load_registry,
)
from antenna_agent.knowledge.route import route_query
from antenna_agent.paths import PathSafetyError


def _seed(ws):
    return seed_minimal_pack(ws, ingest=True)


def test_w05_01_allow_shared_false_empty(make_workspace):
    ws = make_workspace(name="w05r_p01", seed_examples=False)
    _seed(ws)
    policy = KnowledgeAccessPolicy(
        case_id="EngineeringDemo",
        allow_shared=False,
        allowed_libraries=frozenset(),
    )
    routed = route_query(ws, "free space wavelength", policy=policy)
    assert routed["hits"] == []
    assert routed["allowed_shared_libraries"] == []
    assert "theory.free_space_wavelength" not in [
        h["source_id"] for h in routed["hits"]
    ]


def test_w05_01_task_single_library(make_workspace):
    ws = make_workspace(name="w05r_p01b", seed_examples=False)
    _seed(ws)
    policy = KnowledgeAccessPolicy(
        case_id="EngineeringDemo",
        allow_shared=True,
        allowed_libraries=frozenset({"shared_theory"}),
    )
    routed = route_query(ws, "free space wavelength formula", policy=policy)
    assert routed["hits"]
    assert all(h["source_id"] == "theory.free_space_wavelength" for h in routed["hits"])
    # Manual ports must not appear.
    assert all(h["source_id"] != "hfss.2026_1.ports" for h in routed["hits"])


def test_w05_02_source_change_stops_old_body(make_workspace):
    ws = make_workspace(name="w05r_p02", seed_examples=False)
    _seed(ws)
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    old_marker = "UNIQUE_OLD_PORT_PHRASE_W05R"
    path.write_text(path.read_text(encoding="utf-8") + f"\n{old_marker}\n", encoding="utf-8")
    # Re-ingest so published revision contains marker, then change disk again.
    ingest_source(ws, "hfss.2026_1.ports", activate=True)
    path.write_text(
        path.read_text(encoding="utf-8").replace(old_marker, "NEW_BODY_WITHOUT_OLD_MARKER"),
        encoding="utf-8",
    )
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed = route_query(
        ws, "lumped port HFSS radiation UNIQUE_OLD_PORT_PHRASE_W05R", policy=policy
    )
    texts = " ".join((h.get("excerpt") or "") for h in routed["hits"])
    assert old_marker not in texts
    row = get_source(ws, "hfss.2026_1.ports")
    assert row["status"] == "stale" or routed["stop_reason"] or not any(
        h["source_id"] == "hfss.2026_1.ports" for h in routed["hits"]
    )


def test_w05_03a_registry_write_failure_preserves_old(make_workspace, monkeypatch):
    ws = make_workspace(name="w05r_p03a", seed_examples=False)
    _seed(ws)
    reg_file = registry_path(ws)
    assert reg_file.is_file()
    before = reg_file.read_text(encoding="utf-8")
    assert "theory.free_space_wavelength" in before

    def boom(*args, **kwargs):
        raise OSError("injected registry write failure")

    monkeypatch.setattr(
        "antenna_agent.knowledge.registry.replace_owned_pointer_file",
        boom,
    )
    with pytest.raises(OSError):
        with with_registry_lock(ws):
            reg = load_registry(ws)
            reg["sources"]["theory.free_space_wavelength"]["notes"] = "x"
            save_registry(ws, reg)
    assert reg_file.is_file()
    after = reg_file.read_text(encoding="utf-8")
    assert "theory.free_space_wavelength" in after
    assert get_source(ws, "theory.free_space_wavelength") is not None


def test_w05_03b_chunk_write_failure_keeps_old_revision(make_workspace, monkeypatch):
    ws = make_workspace(name="w05r_p03b", seed_examples=False)
    _seed(ws)
    published = load_published_revision(ws, "hfss.2026_1.ports")
    assert published is not None
    old_rev = published["revision_id"]
    old_path = ws / "reports/development/knowledge/revisions/hfss.2026_1.ports" / old_rev / "chunks.json"
    assert old_path.is_file()
    old_text = old_path.read_text(encoding="utf-8")

    # Change source so a new revision is required.
    path = ws / "config/examples/knowledge/shared/hfss_2026_1_ports.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n# inject change\n", encoding="utf-8")

    calls = {"n": 0}
    real_write = None
    from antenna_agent.knowledge import manage as manage_mod

    real_write = manage_mod.write_new_json_file

    def flaky_write(path, data):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected chunk write failure")
        return real_write(path, data)

    monkeypatch.setattr(manage_mod, "write_new_json_file", flaky_write)
    with pytest.raises(OSError):
        ingest_source(ws, "hfss.2026_1.ports", activate=True)
    assert old_path.is_file()
    assert old_path.read_text(encoding="utf-8") == old_text
    still = load_published_revision(ws, "hfss.2026_1.ports")
    assert still is not None
    assert still["revision_id"] == old_rev


def test_w05_04_chinese_query_hits_english_wavelength(make_workspace):
    ws = make_workspace(name="w05r_p04", seed_examples=False)
    _seed(ws)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    en = route_query(ws, "wavelength", policy=policy)
    zh = route_query(ws, "自由空间波长", policy=policy)
    assert en["hits"]
    assert zh["hits"]
    assert any(h["source_id"] == "theory.free_space_wavelength" for h in zh["hits"])


def test_model_cannot_forge_allow_shared(make_workspace):
    from antenna_agent.agent.tools import ToolContext, execute_tool

    ws = make_workspace(name="w05r_forge", seed_examples=False)
    _seed(ws)
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=False,
        knowledge_allowed_libraries=(),
    )
    out = execute_tool(
        name="route_knowledge",
        arguments={"question": "wavelength", "allow_shared": True},
        ctx=ctx,
        evidence_blocks=[],
    )
    assert out["ok"] is False
    assert out["error_type"] in {"permission", "invalid"} or "allow_shared" in str(
        out.get("error")
    )
