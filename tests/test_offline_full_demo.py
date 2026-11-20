"""One-command offline full demo entry (主体收尾)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_offline_demo_package_assets_present():
    from antenna_agent.pipeline.offline_demo import DEMO_CONFIG_NAME, DEMO_PAPER_NAME, demo_package_root

    root = demo_package_root()
    assert (root / DEMO_CONFIG_NAME).is_file(), root
    assert (root / "EngineeringDemo" / DEMO_PAPER_NAME).is_file()
    assert (root / "EngineeringDemo" / "dipole_plan.json").is_file()


def test_offline_full_demo_runs_required_stages(make_workspace):
    """资料→RAG→Agent→建模→求解→报告→offline_partial；关键步不静默 skipped。"""
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_text_splitters")

    from antenna_agent.pipeline.offline_demo import run_offline_full_demo

    ws = make_workspace(name="offline_full_demo", seed_examples=False, approval_mode="balanced")
    out = run_offline_full_demo(ws, run_id="offline_full_demo_test")
    assert out.get("ok") is True, out
    assert out.get("hfss_solved") is False
    assert out.get("missing_required_stages") in (None, [], [])
    assert not out.get("skipped_stages") or not any(
        s in {"paper_evidence", "retrieve", "agent", "modeling", "delivery"}
        for s in (out.get("skipped_stages") or [])
    )

    stages = {s.get("stage"): s for s in (out.get("steps") or [])}
    for name in ("paper_evidence", "retrieve", "agent", "modeling", "delivery"):
        assert name in stages, (name, list(stages))
        assert stages[name].get("skipped") is not True, stages[name]
        assert stages[name].get("ok") is True, stages[name]

    assert stages["paper_evidence"].get("built") or stages["paper_evidence"].get("rows", 0) >= 0
    assert int(stages["retrieve"].get("hits") or 0) >= 1
    assert (stages["agent"].get("proposal") or {}).get("ok") is True
    assert stages["delivery"].get("partial") is True
    assert stages["delivery"].get("delivery_complete") is False

    delivery = out.get("delivery") or {}
    assert delivery.get("ok") is True, delivery
    assert delivery.get("partial") is True
    assert delivery.get("delivery_complete") is False

    pack_rel = delivery.get("json")
    assert pack_rel
    pack = json.loads((ws / pack_rel).read_text(encoding="utf-8"))
    assert pack.get("partial") is True
    assert pack.get("delivery_complete") is False
    missing = pack.get("missing_critical") or []
    assert missing == [], missing

    # Real paths — not the historical hand-filled draft name.
    checklist_rels = [c.get("rel") for c in (pack.get("checklist") or [])]
    assert not any(
        str(r).endswith("W10_baseline_draft.md") for r in checklist_rels
    ), checklist_rels
    artifacts = out.get("artifacts") or {}
    for key in ("evidence_rel", "export_rel", "verified_report"):
        rel = artifacts.get(key)
        assert rel, (key, artifacts)
        assert (ws / rel).is_file(), rel

    report_text = (ws / artifacts["verified_report"]).read_text(encoding="utf-8")
    assert "EngineeringDemo" in report_text
    assert any("\u4e00" <= ch <= "\u9fff" for ch in report_text)


def test_offline_demo_cli_help():
    from antenna_agent.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["offline-demo", "--workspace", "."])
    assert args.command == "offline-demo"
