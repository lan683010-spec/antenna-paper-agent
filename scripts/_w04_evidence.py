"""W04 evidence: reference gate, scripted build, optional live C01 map / live build."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "development"
SRC = ROOT / "src"
PYTHON = ROOT / ".venv-agent" / "Scripts" / "python.exe"
T00 = REPORTS / "T00_inventory.json"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_gate() -> dict:
    sys.path.insert(0, str(SRC))
    from antenna_agent.papers.evidence import build_parameter_evidence_table

    text = "d1 = 0.35 mm and d2 = 0.35 mm"
    pages = [
        {
            "text": text,
            "page": 1,
            "case_id": "demo",
            "doc_id": "paper",
            "source_hash": "current_full_hash",
            "extraction_method": "synthetic",
            "gaps": [],
        }
    ]
    wrong = SimpleNamespace(
        text="d2 = 0.35 mm",
        evidence_id="WRONG_SYMBOL_SAME_PAGE",
        case_id="demo",
        doc_id="paper",
        source_hash="current_full_hash",
        page=1,
    )
    good = SimpleNamespace(
        text="d1 = 0.35 mm",
        evidence_id="RIGHT_SYMBOL_SPAN",
        case_id="demo",
        doc_id="paper",
        source_hash="current_full_hash",
        page=1,
    )
    row = build_parameter_evidence_table(
        pages, case_id="demo", symbols=["d1"], chunks=[wrong, good]
    )["rows"][0]
    accepted = [eid for eid in row["evidence_ids"] if eid == "RIGHT_SYMBOL_SPAN"]
    rejected = "WRONG_SYMBOL_SAME_PAGE" not in row["evidence_ids"]
    page_spans = [r for r in row.get("evidence_refs") or [] if r.get("kind") == "page_span"]
    payload = {
        "case_id": "demo",
        "doc_id": "paper",
        "source_hash": "current_full_hash",
        "page": 1,
        "source_text": text,
        "row_symbol": "d1",
        "accepted_ids": accepted,
        "rejected_ids": ["WRONG_SYMBOL_SAME_PAGE"] if rejected else [],
        "page_span_refs": page_spans,
        "assertions": {
            "wrong_symbol_rejected": rejected,
            "right_symbol_accepted": bool(accepted),
            "geometry_equivalence_verified": False,
            "not_modeling_authorization": True,
        },
        "all_passed": rejected and bool(accepted),
    }
    (REPORTS / "W04_reference_gate.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def scripted_build() -> dict:
    sys.path.insert(0, str(SRC))
    from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
    from antenna_agent.modeling.dipole import build_center_fed_dipole_plan

    ws = ROOT / ".tmp" / f"w04_build_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    plan = build_center_fed_dipole_plan()
    result = execute_modeling_plan(
        plan,
        backend=ScriptedBuildBackend(),
        workspace=ws,
        output_rel="hfss_work/EngineeringDemo/dipole.aedt",
        dry_run=False,
        expected_config_hash=plan["config_hash"],
    )
    out = {
        "workspace": str(ws),
        "backend": "scripted",
        "ok": result.get("ok"),
        "geometry_created": result.get("geometry_created"),
        "saved": result.get("saved"),
        "reopened": result.get("reopened"),
        "hfss_solved": False,
        "object_map": result.get("object_map"),
        "port_map": result.get("port_map"),
        "release": result.get("release"),
        "plan_config_hash": plan.get("config_hash"),
        "note": "Scripted placeholder build; not live AEDT evidence",
    }
    (REPORTS / "W04_engineering_demo_scripted_build.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out


def try_live_c01_map() -> dict:
    """Attempt C01 readonly+geometry map via bridge; record if unavailable."""
    aedt = Path(r"G:/agent应用/agent-case.aedt")
    before = sha256_file(aedt)
    result: dict = {
        "live_hfss_executed": False,
        "source": str(aedt),
        "source_sha256_before": before,
        "source_sha256_after": None,
        "geometry_equivalence_verified": False,
        "hfss_solved": False,
    }
    cfg = ROOT / "config" / "hfss.json"
    if not cfg.is_file():
        # machine-local may live elsewhere
        for candidate in [
            ROOT / "config" / "hfss.local.json",
            Path(r"G:/agent应用/项目/config/hfss.json"),
        ]:
            if candidate.is_file():
                cfg = candidate
                break
    bridge_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not aedt.is_file() or not bridge_py.is_file():
        result["error"] = "source aedt or HFSS bridge python missing"
        result["status"] = "not_executed"
        (REPORTS / "W04_c01_geometry_mapping_run.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    ws = ROOT / ".tmp" / f"w04_c01map_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    # Prefer existing local hfss config if present under reports/env.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    # Use CLI hfss-readonly bridge if config available; else mark not executed.
    if not cfg.is_file():
        result["error"] = "hfss config missing; skip live mapping"
        result["status"] = "not_executed"
        result["source_sha256_after"] = sha256_file(aedt)
        (REPORTS / "W04_c01_geometry_mapping_run.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    cmd = [
        str(PYTHON),
        "-m",
        "antenna_agent",
        "hfss-readonly",
        "--workspace",
        str(ws),
        "--config",
        str(cfg),
        "--design",
        "HFSSDesign8",
        "--work-copy-rel",
        "hfss_work/c01_copy.aedt",
        "--prepare-copy-from-source",
        "--backend",
        "bridge",
        "--bridge-python",
        str(bridge_py),
        "--expected-source-sha256",
        before or "",
        "--headless",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    result["readonly_exit"] = proc.returncode
    try:
        start = proc.stdout.find("{")
        bridge = json.loads(proc.stdout[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        bridge = None
    result["bridge"] = bridge
    result["live_hfss_executed"] = True
    result["source_sha256_after"] = sha256_file(aedt)
    result["source_unchanged"] = result["source_sha256_after"] == before

    # If bridge produced a nested report, map it.
    report = None
    if isinstance(bridge, dict):
        report = (bridge.get("result") or {}).get("report") or bridge.get("report")
    if isinstance(report, dict):
        sys.path.insert(0, str(SRC))
        from antenna_agent.hfss.geometry_map import (
            build_geometry_mapping_report,
            render_geometry_mapping_markdown,
        )
        from antenna_agent.report_io import write_new_json_file, write_new_text_file

        evidence_path = REPORTS / "cases" / "C01" / "parameter_evidence.json"
        evidence = None
        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        mapping = build_geometry_mapping_report(
            case_id="C01",
            readonly_report=report,
            parameter_evidence=evidence,
            target_symbols=["d1", "d2", "Xf"],
        )
        out_json = REPORTS / "cases" / "C01" / "geometry_mapping.json"
        out_md = REPORTS / "cases" / "C01" / "geometry_mapping.md"
        for p in (out_json, out_md):
            if p.exists():
                p.unlink()
        write_new_json_file(out_json, mapping)
        write_new_text_file(out_md, render_geometry_mapping_markdown(mapping))
        result["mapping_written"] = [str(out_json), str(out_md)]
        result["port_count"] = mapping.get("port_count")
        result["geometry_equivalence_verified"] = False
        result["status"] = "ok" if bridge.get("status") == "ok" else "partial"
    else:
        result["status"] = "failed_or_unparsed"
        result["stdout_tail"] = (proc.stdout or "")[-1500:]
        result["stderr_tail"] = (proc.stderr or "")[-1500:]

    (REPORTS / "W04_c01_geometry_mapping_run.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def try_live_demo_build() -> dict:
    cfg = ROOT / "config" / "hfss.json"
    result = {
        "live_hfss_executed": False,
        "hfss_solved": False,
        "status": "not_executed",
    }
    if not cfg.is_file():
        result["error"] = "hfss config missing; skip live EngineeringDemo build"
        (REPORTS / "W04_engineering_demo_live_build.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    ws = ROOT / ".tmp" / f"w04_livebuild_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    demo_cfg = ROOT / "config" / "examples" / "cases" / "EngineeringDemo" / "dipole_plan.json"
    shutil.copy2(
        demo_cfg,
        ws / "dipole_plan.json",
    )
    # Live build needs pyaedt/psutil from the HFSS bridge interpreter (.venv),
    # not the orchestration .venv-agent.
    bridge_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not bridge_py.is_file():
        result["error"] = "HFSS bridge python missing; skip live EngineeringDemo build"
        (REPORTS / "W04_engineering_demo_live_build.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    cmd = [
        str(bridge_py),
        "-m",
        "antenna_agent",
        "modeling-build",
        "--workspace",
        str(ws),
        "--config",
        str(ws / "dipole_plan.json"),
        "--output-rel",
        "hfss_work/EngineeringDemo/dipole_live.aedt",
        "--backend",
        "live",
        "--hfss-config",
        str(cfg),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        (REPORTS / "W04_engineering_demo_live_build.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    result["live_hfss_executed"] = True
    result["exit_code"] = proc.returncode
    try:
        start = proc.stdout.find("{")
        payload = json.loads(proc.stdout[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        payload = None
    result["report"] = payload
    result["status"] = "ok" if proc.returncode == 0 and isinstance(payload, dict) and payload.get("ok") else "failed"
    result["stdout_tail"] = (proc.stdout or "")[-2000:]
    result["stderr_tail"] = (proc.stderr or "")[-2000:]
    (REPORTS / "W04_engineering_demo_live_build.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def capability_matrix() -> dict:
    matrix = {
        "C01": {
            "paper_evidence": True,
            "geometry_mapping_readonly": "attempted_if_hfss_available",
            "parameter_edit": False,
            "auto_build_me_array": False,
            "solve": False,
        },
        "EngineeringDemo": {
            "structure_family": "center_fed_straight_dipole",
            "plan_validate": True,
            "scripted_build_save_reopen": True,
            "live_build": "attempted_if_hfss_available",
            "is_paper_reproduction": False,
            "solve": False,
        },
        "C02": {
            "status": "not_selected",
            "note": "Real second paper not chosen in W04",
        },
        "note": "1-port dipole success ≠ 1x8 ME dipole auto-create",
    }
    (REPORTS / "W04_capability_matrix.json").write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return matrix


def main() -> int:
    gate = reference_gate()
    build = scripted_build()
    c01 = try_live_c01_map()
    live = try_live_demo_build()
    matrix = capability_matrix()
    summary = {
        "reference_gate_passed": gate.get("all_passed"),
        "scripted_build_ok": build.get("ok"),
        "c01_mapping_status": c01.get("status"),
        "live_demo_status": live.get("status"),
        "aedt_hash": sha256_file(Path(r"G:/agent应用/agent-case.aedt")),
        "capability_matrix": matrix,
    }
    (REPORTS / "W04_evidence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if gate.get("all_passed") and build.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
