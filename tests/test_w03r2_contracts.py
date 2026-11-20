"""W03-R2: complete value tokens, evidence identity, bridge↔worker protocol."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from antenna_agent.hfss import _bridge_worker
from antenna_agent.hfss.bridge import run_bridge
from antenna_agent.hfss.protocol import pack_read_readonly_response, validate_worker_payload
from antenna_agent.hfss.scripted import ScriptedHfssBackend
from antenna_agent.papers.evidence import (
    attach_evidence_ids,
    build_parameter_evidence_table,
    parse_page_evidence_id,
)


def _pages(text: str, **extra):
    base = {
        "text": text,
        "page": 1,
        "case_id": "demo",
        "doc_id": "paper",
        "source_hash": "hash_current_full_token_abcdef",
        "extraction_method": "synthetic",
        "gaps": [],
    }
    base.update(extra)
    return [base]


@pytest.mark.parametrize(
    "text,expect_status,expect_value,expect_unit",
    [
        ("d1 = 1 cm", "paper_explicit", "1", "cm"),
        ("d1 = 1/2 mm", "paper_explicit", "0.5", "mm"),
        ("d1 = 1.2e mm", "mention_only", None, None),
        ("d1 = .5 mm", "paper_explicit", ".5", "mm"),
        ("d1 = -1.5e-2 mm", "paper_explicit", "-1.5e-2", "mm"),
        ("d1 = 1.2e3 mm", "paper_explicit", "1.2e3", "mm"),
        ("d1 = 1 foounit", "mention_only", None, None),
        ("d1 = 1+2 mm", "mention_only", None, None),
    ],
)
def test_r2_01_complete_value_tokens(text, expect_status, expect_value, expect_unit):
    row = build_parameter_evidence_table(_pages(text), case_id="demo", symbols=["d1"])[
        "rows"
    ][0]
    assert row["status"] == expect_status
    assert row["value"] == expect_value
    assert row["unit"] == expect_unit
    if expect_status != "paper_explicit":
        assert row["value"] is None


def test_r2_01_probe_trio_exact():
    """Codex independent R2-01 inputs must not become truncated explicits."""
    for text in ("d1 = 1 cm", "d1 = 1/2 mm", "d1 = 1.2e mm"):
        row = build_parameter_evidence_table(_pages(text), case_id="demo", symbols=["d1"])[
            "rows"
        ][0]
        if text.endswith("1.2e mm"):
            assert row["status"] != "paper_explicit"
            assert row["value"] is None
        elif "1/2" in text:
            assert row["value"] != "1"
            assert row["unit"] == "mm"
        else:
            assert row["unit"] == "cm"
            assert row["value"] == "1"


def test_r2_02_foreign_chunk_not_attached():
    foreign = SimpleNamespace(
        text="d1 is discussed without this numerical value",
        evidence_id="FOREIGN_DOC_VERSION_PAGE",
        case_id="demo",
        doc_id="another_doc",
        source_hash="different_hash",
        page=9,
    )
    row = build_parameter_evidence_table(
        _pages("d1 = 0.35 mm"),
        case_id="demo",
        symbols=["d1"],
        chunks=[foreign],
    )["rows"][0]
    assert "FOREIGN_DOC_VERSION_PAGE" not in row["evidence_ids"]
    assert row["evidence_ids"], "page-span id should still be present"
    for eid in row["evidence_ids"]:
        parsed = parse_page_evidence_id(eid)
        assert parsed is not None
        assert parsed["doc_id"] == "paper"
        assert parsed["source_hash"] == "hash_current_full_token_abcdef"
        assert parsed["page"] == "1"


def test_r2_02_matching_chunk_accepted():
    text = "d1 = 0.35 mm"
    pages = _pages(text)
    good = SimpleNamespace(
        text=text,
        evidence_id="GOOD_CHUNK",
        case_id="demo",
        doc_id="paper",
        source_hash="hash_current_full_token_abcdef",
        page=1,
    )
    row = build_parameter_evidence_table(
        pages, case_id="demo", symbols=["d1"], chunks=[good]
    )["rows"][0]
    assert "GOOD_CHUNK" in row["evidence_ids"]


def test_r2_02_wrong_page_rejected():
    text = "d1 = 0.35 mm"
    bad = SimpleNamespace(
        text=text,
        evidence_id="WRONG_PAGE",
        case_id="demo",
        doc_id="paper",
        source_hash="hash_current_full_token_abcdef",
        page=9,
    )
    row = build_parameter_evidence_table(
        _pages(text), case_id="demo", symbols=["d1"], chunks=[bad]
    )["rows"][0]
    assert "WRONG_PAGE" not in row["evidence_ids"]


def test_r2_03_actual_worker_stdout_accepted_by_bridge(tmp_path: Path):
    source = tmp_path / "source.aedt"
    copy = tmp_path / "copy.aedt"
    source.write_bytes(b"SYNTHETIC")
    copy.write_bytes(source.read_bytes())
    req = {
        "operation": "read_readonly",
        "payload": {
            "source": str(source),
            "work_copy": str(copy),
            "design_name": "HFSSDesign8",
            "aedt_version": "2026.1",
            "expected_executable": "fake",
        },
    }
    out = io.StringIO()
    with (
        patch(
            "antenna_agent.hfss._bridge_worker._make_backend",
            return_value=ScriptedHfssBackend(),
        ),
        patch("sys.stdin", io.StringIO(json.dumps(req))),
        patch("sys.stdout", out),
    ):
        code = _bridge_worker.main()
    serialized = out.getvalue()
    worker_data = json.loads(serialized)
    assert code == 0
    assert worker_data.get("ok") is True
    assert "hfss_solved" in worker_data
    assert "source_unchanged" in worker_data
    assert "release" in worker_data
    with patch(
        "antenna_agent.hfss.bridge.subprocess.run",
        return_value=subprocess.CompletedProcess(
            args=[], returncode=code, stdout=serialized, stderr=""
        ),
    ):
        result = run_bridge(
            bridge_python=sys.executable,
            operation="read_readonly",
            payload=req["payload"],
        )
    assert result["missing_fields"] == []
    assert result["contract_ok"] is True
    assert result["business_ok"] is True
    assert result["status"] == "ok"
    assert result["aedt_release"]["status"] == "succeeded"


def test_r2_03_cross_process_scripted_worker(tmp_path: Path):
    """Real different-process worker→bridge with scripted backend (no AEDT)."""
    source = tmp_path / "source.aedt"
    copy = tmp_path / "copy.aedt"
    source.write_bytes(b"SYNTHETIC-CROSS-PROCESS")
    copy.write_bytes(source.read_bytes())
    previous = os.environ.get("ANTENNA_AGENT_HFSS_BACKEND")
    os.environ["ANTENNA_AGENT_HFSS_BACKEND"] = "scripted"
    try:
        result = run_bridge(
            bridge_python=sys.executable,
            operation="read_readonly",
            payload={
                "source": str(source),
                "work_copy": str(copy),
                "design_name": "HFSSDesign8",
                "aedt_version": "2026.1",
                "expected_executable": "unused-when-scripted",
            },
            timeout_seconds=60.0,
        )
    finally:
        if previous is None:
            os.environ.pop("ANTENNA_AGENT_HFSS_BACKEND", None)
        else:
            os.environ["ANTENNA_AGENT_HFSS_BACKEND"] = previous
    assert result["missing_fields"] == []
    assert result["contract_ok"] is True
    assert result["status"] == "ok"
    assert result["business_ok"] is True
    assert result["result"]["ok"] is True
    assert result["result"]["hfss_solved"] is False
    assert result["result"]["source_unchanged"] is True


def test_protocol_rejects_legacy_nested_only_shape():
    legacy = {"ok": True, "report": {"ok": True, "source_unchanged": True, "hfss_solved": False}}
    verdict = validate_worker_payload(legacy, operation="read_readonly", exit_code=0)
    assert verdict["contract_ok"] is False
    assert "hfss_solved" in verdict["missing_fields"]
    assert verdict["bridge_status"] == "failed"


def test_protocol_pack_roundtrip():
    report = {
        "ok": True,
        "hfss_opened": True,
        "read_completed": True,
        "read_executed": True,
        "source_unchanged": True,
        "work_copy_unchanged": True,
        "source_sha256": "abc",
        "release": {"status": "succeeded"},
        "hfss_solved": False,
    }
    packed = pack_read_readonly_response(report)
    verdict = validate_worker_payload(packed, operation="read_readonly", exit_code=0)
    assert verdict["business_ok"] is True
