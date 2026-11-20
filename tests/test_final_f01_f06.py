"""FINAL review F01–F06: real worker/evidence/MCP/PDF/C03/HTTP behavior."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antenna_agent.delivery.pack import build_delivery_pack
from antenna_agent.delivery.pdf_report import markdown_to_cjk_pdf, write_markdown_pdf_pack
from antenna_agent.hfss import _bridge_worker
from antenna_agent.mcp_server import handle_jsonrpc, list_tools
from antenna_agent.metrics.pattern import (
    capability_farfield,
    radiation_pattern,
    realized_gain_dbi,
    scan_loss_db,
)
from antenna_agent.pipeline.mainline import _stage_paper_evidence, run_production_pipeline


REPO = Path(__file__).resolve().parents[1]


def test_f01_scripted_worker_analyze_query_export(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_BACKEND", "scripted")
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_JOB_DIR", str(tmp_path / "jobs"))
    payload = {
        "policy_allow_live_analyze": True,
        "solve_authorized": True,
        "execute_analyze": True,
        "max_solve_attempts": 2,
        "setup_name": "Setup1",
        "design_name": "DipoleDemo",
        "action_id": "f01a",
        "port_order": ["P1"],
        "frequencies_ghz": [8.0, 10.0],
    }
    body, code = _bridge_worker._handle_submit_analyze(payload)
    assert code == 0, body
    assert body["analyze_called"] is True
    assert body["ok"] is True
    assert body["external_job_id"]
    job = body["external_job_id"]

    q = _bridge_worker._handle_query_solve({"external_job_id": job})
    assert q["state"] == "succeeded"
    assert q["analyze_called"] is False

    exp, ecode = _bridge_worker._handle_export_sparams(
        {
            "policy_allow_live_export": True,
            "external_job_id": job,
            "port_order": ["P1"],
            "frequencies_ghz": [8.0, 10.0],
        }
    )
    assert ecode == 0, exp
    assert exp["ok"] is True
    assert exp.get("s_ri")


def test_f01_budget_refuse_without_fields(monkeypatch):
    monkeypatch.setenv("ANTENNA_AGENT_HFSS_BACKEND", "scripted")
    body, code = _bridge_worker._handle_submit_analyze(
        {
            "policy_allow_live_analyze": True,
            "solve_authorized": True,
            "setup_name": "Setup1",
            "execute_analyze": True,
        }
    )
    assert code != 0
    assert body["analyze_called"] is False
    assert "budget" in (body.get("error") or "").lower() or any(
        "budget" in e.lower() or "numeric" in e.lower() for e in (body.get("errors") or [])
    )


def test_f02_refuse_foreign_case_evidence_reuse(make_workspace):
    ws = make_workspace(name="f02_ev", seed_examples=False)
    # Unique rel so repo fallback cannot shadow the foreign fixture.
    rel = "reports/development/cases/C01/probe_foreign_evidence.json"
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"case_id": "DifferentCase", "rows": [], "source_hash": "abc"}),
        encoding="utf-8",
    )
    out = _stage_paper_evidence(
        ws, case_id="C01", cfg={"evidence_rel": rel}
    )
    assert out["ok"] is False, out
    assert out.get("reused") is False
    assert out.get("refused_foreign_or_stale") is True


def test_f03_pattern_from_export_and_scan_loss():
    farfield = {
        "case_id": "Demo",
        "source": "fixture",
        "samples": [
            {"theta_deg": 0, "phi_deg": 0, "gain_dbi": 5.0, "directivity_dbi": 5.5},
            {"theta_deg": 30, "phi_deg": 0, "gain_dbi": 3.0, "directivity_dbi": 3.2},
        ],
    }
    g = realized_gain_dbi(farfield, theta_deg=0, phi_deg=0, case_id="Demo")
    assert g["ok"] and g["value_db"] == 5.0
    pat = radiation_pattern(farfield, cut="E", case_id="Demo")
    assert pat["ok"] and pat["n_points"] >= 1
    sl = scan_loss_db(
        array_factor_spec={
            "n_elements": 8,
            "spacing_wavelength": 0.5,
            "scan_deg": 30,
            "theta_deg": 30,
            "element_cos_power": 1.2,
        },
        case_id="Demo",
    )
    assert sl["ok"] is True
    assert sl["metric"] == "array_factor_scan_loss"
    assert sl.get("comparable_to_scan_loss") is False
    assert sl["value_db"] is not None
    assert "from_farfield_export" in capability_farfield()["realized_gain_dbi"]


def test_f03_model_selection_affects_plan_variants(make_workspace):
    ws = make_workspace(name="f03_model", seed_examples=False)
    cfg = json.loads(
        (REPO / "config/examples/pipeline.engineering_demo.json").read_text(encoding="utf-8")
    )
    cfg["run_id"] = "f03_prop_a"
    cfg["model"] = "same-model-name"
    cfg["structured_proposal"] = {
        "case_id": "EngineeringDemo",
        "variants": [{"id": "v1", "note": "one"}],
        "notes": ["proposal A"],
    }
    out_a = run_production_pipeline(ws, config=cfg)
    assert out_a["ok"] is True, out_a
    plan_a = next(s for s in out_a["steps"] if s["stage"] == "experiment_plan")
    cfg_b = dict(cfg)
    cfg_b["run_id"] = "f03_prop_b"
    cfg_b["model"] = "same-model-name"
    cfg_b["structured_proposal"] = {
        "case_id": "EngineeringDemo",
        "variants": [
            {"id": "v1", "note": "one"},
            {"id": "v2", "note": "two"},
            {"id": "v3", "note": "three"},
        ],
        "notes": ["proposal B"],
    }
    out_b = run_production_pipeline(ws, config=cfg_b)
    plan_b = next(s for s in out_b["steps"] if s["stage"] == "experiment_plan")
    assert plan_a.get("proposal_applied") is True
    assert plan_b.get("proposal_applied") is True
    assert plan_a["variants"] == 1
    assert plan_b["variants"] == 3
    assert plan_a.get("proposal_hash") != plan_b.get("proposal_hash")


def test_f04_mcp_jsonrpc_initialize_list_call(make_workspace):
    ws = make_workspace(name="f04_mcp", seed_examples=True)
    init = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["id"] == 1
    assert init["result"]["protocolVersion"]
    assert init["result"]["serverInfo"]["name"] == "antenna-agent"

    listed = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed["id"] == 2
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "validate_config" in names

    src = REPO / "config/examples/config.port1.json"
    dest = ws / "config/examples/config.port1.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    called = handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "validate_config",
                "arguments": {
                    "workspace": str(ws),
                    "config": "config/examples/config.port1.json",
                },
            },
        }
    )
    assert called["id"] == 3
    assert "result" in called
    assert called["result"]["content"]


def test_f04_mcp_stdio_subprocess_initialize():
    worker = REPO / "src" / "antenna_agent" / "mcp_server.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(worker)],
        input=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "initialize", "params": {}})
        + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    line = proc.stdout.strip().splitlines()[0]
    resp = json.loads(line)
    assert resp.get("id") == 7
    assert "result" in resp
    assert "unsupported tool" not in json.dumps(resp)


def test_f05_cjk_pdf_no_question_replacement(make_workspace):
    pytest.importorskip("reportlab")
    ws = make_workspace(name="f05_pdf", seed_examples=False)
    lines = [f"第{i}行：天线参数与复现说明" for i in range(55)]
    md_rel = "reports/development/cases/Demo/zh_long.md"
    path = ws / md_rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# 中文报告\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    out = write_markdown_pdf_pack(ws, case_id="Demo", markdown_rel=md_rel, require_cjk=True)
    assert out["ok"] is True, out
    assert out["cjk_embedded"] is True
    assert out.get("truncated") is False
    data = (ws / out["pdf"]).read_bytes()
    assert data[:4] == b"%PDF"
    # Built PDF should not be the latin-1 '?' dump of Chinese
    rendered = markdown_to_cjk_pdf(path.read_text(encoding="utf-8"), title="Demo")
    assert rendered["ok"] is True
    assert rendered["cjk_embedded"] is True


def test_f05_delivery_pack_refuses_missing_critical(make_workspace):
    ws = make_workspace(name="f05_pack", seed_examples=False)
    pack = build_delivery_pack(ws, case_id="C01", run_id="none", require_critical=True)
    assert pack["ok"] is False
    assert pack["missing_critical"]

    # Empty {} placeholders must still refuse complete delivery.
    for rel in pack["missing_critical"]:
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    pack_empty = build_delivery_pack(
        ws, case_id="C01", run_id="none", require_critical=True, require_native_project=False
    )
    assert pack_empty["ok"] is False

    # Scripted + header-only AEDT must NOT complete; offline_partial stays incomplete.
    evidence = {
        "case_id": "C01",
        "owner": "antenna_agent.parameter_evidence",
        "source_hash": "a" * 64,
        "processing_version": "0.11.0b4",
        "rows": [{"symbol": "d1"}],
    }
    (ws / "reports/development/cases/C01/parameter_evidence.json").write_text(
        json.dumps(evidence), encoding="utf-8"
    )
    (ws / "reports/development/pipeline/C01/none_summary.json").write_text(
        json.dumps(
            {
                "ok": True,
                "case_id": "C01",
                "run_id": "none",
                "status": "succeeded",
            }
        ),
        encoding="utf-8",
    )
    (ws / "reports/development/solve_runs/C01/none_sparam.json").write_text(
        json.dumps(
            {
                "case_id": "C01",
                "run_id": "none",
                "format": "antenna_agent.sparam_v1",
                "frequency_unit": "GHz",
                "frequencies": [10.0],
                "port_order": ["P1"],
                "reference_impedance_ohm": 50.0,
                "s_ri": [[[[0.2, 0.0]]]],
                "n_ports": 1,
                "source_mode": "scripted",
            }
        ),
        encoding="utf-8",
    )
    zh = ws / "reports/development/cases/C01/W10_baseline_draft.md"
    zh.parent.mkdir(parents=True, exist_ok=True)
    zh.write_text(
        "# C01 基线草稿\n\n本报告用于交付完整性校验，包含必要中文内容与证据引用。\n",
        encoding="utf-8",
    )
    work = ws / "work" / "copy.aedt"
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_bytes(b"$begin 'AnsoftProject'\n" + b"x" * 80)
    pack_scripted = build_delivery_pack(
        ws,
        case_id="C01",
        run_id="none",
        require_critical=True,
        work_copy_rel="work/copy.aedt",
        make_relocatable=True,
    )
    assert pack_scripted["ok"] is False
    assert pack_scripted["pack"]["delivery_complete"] is False
    assert pack_scripted["pack"]["native_project"].get("looks_like_project") is True
    assert pack_scripted["pack"]["native_project"].get("reopen_verified") is False

    # Live identity + reopen evidence → complete; relocatable zip verifies hashes.
    (ws / "reports/development/solve_runs/C01/none_sparam.json").write_text(
        json.dumps(
            {
                "case_id": "C01",
                "run_id": "none",
                "format": "antenna_agent.sparam_v1",
                "frequency_unit": "GHz",
                "frequencies": [10.0],
                "port_order": ["P1"],
                "reference_impedance_ohm": 50.0,
                "s_ri": [[[[0.2, 0.0]]]],
                "n_ports": 1,
                "source_mode": "live",
            }
        ),
        encoding="utf-8",
    )
    digest = __import__("hashlib").sha256(work.read_bytes()).hexdigest()
    (ws / "reports/development/cases/C01/project_reopen.json").write_text(
        json.dumps(
            {
                "owner": "antenna_agent.project_reopen",
                "schema_version": 1,
                "ok": True,
                "reopened": True,
                "case_id": "C01",
                "run_id": "none",
                "work_copy_rel": "work/copy.aedt",
                "work_copy_sha256": digest,
                "aedt_version": "2024.2",
                "backend": "test_double",
                "source_tool": "test_fixture",
                "evidence_kind": "live_reopen",
                "tool_result": {
                    "status": "reopened",
                    "reopened": True,
                    "object_count": 1,
                    "port_count": 1,
                    "hfss_solved": False,
                    "errors": [],
                },
            }
        ),
        encoding="utf-8",
    )
    (ws / "reports/development/solve_runs/C01/none_sparam.json").write_text(
        json.dumps(
            {
                "case_id": "C01",
                "run_id": "none",
                "owner": "antenna_agent.sparam_export",
                "format": "antenna_agent.sparam_v1",
                "frequency_unit": "GHz",
                "frequencies": [10.0],
                "port_order": ["P1"],
                "reference_impedance_ohm": 50.0,
                "s_ri": [[[[0.2, 0.0]]]],
                "n_ports": 1,
                "source_mode": "live",
                "data_hash": "b" * 64,
                "external_job_id": "live-job:test:1",
                "spec_hash": "c" * 64,
            }
        ),
        encoding="utf-8",
    )
    pack2 = build_delivery_pack(
        ws,
        case_id="C01",
        run_id="none",
        require_critical=True,
        work_copy_rel="work/copy.aedt",
        make_relocatable=True,
    )
    assert pack2["ok"] is True, pack2
    assert pack2["pack"]["native_project"]["usable"] is True
    assert pack2["pack"]["native_project"]["reopen_verified"] is True
    assert pack2["relocatable"]["ok"] is True
    assert (ws / pack2["relocatable"]["zip"]).is_file()


def test_f06_http_uses_importorskip_and_posts():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from antenna_agent.http_api import create_app

    app = create_app()
    client = TestClient(app)
    assert client.get("/health").json()["ok"] is True
    bad = client.post("/v1/pipeline-run", json={})
    assert bad.status_code == 200
    body = bad.json()
    assert body.get("ok") is False
    assert body.get("status") == "blocked"
