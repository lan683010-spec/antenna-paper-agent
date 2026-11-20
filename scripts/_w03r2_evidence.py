"""W03-R2 evidence: independent probes, C01 regenerate, hashes, install check."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


def run_independent_probes() -> dict:
    sys.path.insert(0, str(SRC))
    from antenna_agent.papers.evidence import build_parameter_evidence_table
    from antenna_agent.hfss import _bridge_worker
    from antenna_agent.hfss.bridge import run_bridge
    from antenna_agent.hfss.scripted import ScriptedHfssBackend

    base = ROOT / ".tmp" / f"w03r2_probe_{uuid.uuid4().hex}"
    base.mkdir(parents=True, exist_ok=True)

    def pages(text: str):
        return [
            {
                "text": text,
                "page": 1,
                "case_id": "demo",
                "doc_id": "paper",
                "source_hash": "hash_current",
                "extraction_method": "synthetic",
                "gaps": [],
            }
        ]

    rows = []
    for text in ["d1 = 1 cm", "d1 = 1/2 mm", "d1 = 1.2e mm"]:
        row = build_parameter_evidence_table(pages(text), case_id="demo", symbols=["d1"])[
            "rows"
        ][0]
        rows.append(
            {
                "id": "R2-01",
                "input": text,
                "value": row["value"],
                "unit": row["unit"],
                "status": row["status"],
            }
        )

    foreign = SimpleNamespace(
        text="d1 is discussed without this numerical value",
        evidence_id="FOREIGN_DOC_VERSION_PAGE",
        case_id="demo",
        doc_id="another_doc",
        source_hash="different_hash",
        page=9,
    )
    row = build_parameter_evidence_table(
        pages("d1 = 0.35 mm"), case_id="demo", symbols=["d1"], chunks=[foreign]
    )["rows"][0]
    rows.append(
        {
            "id": "R2-02",
            "unrelated_chunk_attached": "FOREIGN_DOC_VERSION_PAGE" in row["evidence_ids"],
            "evidence_ids": row["evidence_ids"],
        }
    )

    source = base / "source.aedt"
    copy = base / "copy.aedt"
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
    rows.append(
        {
            "id": "R2-03",
            "actual_worker_code": code,
            "actual_worker_ok": worker_data.get("ok"),
            "bridge_status": result["status"],
            "missing_fields": result.get("missing_fields"),
            "business_ok": result.get("business_ok"),
            "contract_ok": result.get("contract_ok"),
            "aedt_release": result.get("aedt_release"),
        }
    )

    # Cross-process scripted chain
    previous = os.environ.get("ANTENNA_AGENT_HFSS_BACKEND")
    os.environ["ANTENNA_AGENT_HFSS_BACKEND"] = "scripted"
    try:
        cross = run_bridge(
            bridge_python=str(PYTHON if PYTHON.is_file() else sys.executable),
            operation="read_readonly",
            payload=req["payload"],
            timeout_seconds=60.0,
        )
    finally:
        if previous is None:
            os.environ.pop("ANTENNA_AGENT_HFSS_BACKEND", None)
        else:
            os.environ["ANTENNA_AGENT_HFSS_BACKEND"] = previous

    checks = {
        "R2-01a": rows[0]["unit"] == "cm" and rows[0]["value"] == "1",
        "R2-01b": rows[1]["value"] != "1" and rows[1]["unit"] == "mm",
        "R2-01c": rows[2]["status"] != "paper_explicit" and rows[2]["value"] is None,
        "R2-02": rows[3]["unrelated_chunk_attached"] is False,
        "R2-03": rows[4]["bridge_status"] == "ok" and rows[4]["business_ok"] is True,
        "R2-03-cross": cross.get("status") == "ok" and cross.get("business_ok") is True,
    }
    payload = {
        "workspace": str(base),
        "real_hfss_executed": False,
        "model_api_executed": False,
        "probes": rows,
        "cross_process_scripted": {
            "status": cross.get("status"),
            "business_ok": cross.get("business_ok"),
            "missing_fields": cross.get("missing_fields"),
        },
        "contract_checks": checks,
        "all_passed": all(checks.values()),
    }
    out_path = REPORTS / "W03R2_codex_probes.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def regenerate_c01() -> dict:
    sys.path.insert(0, str(SRC))
    from antenna_agent.papers.evidence import build_parameter_evidence_table
    from antenna_agent.papers.registry import import_registered_source
    from antenna_agent.papers.report import write_parameter_evidence_reports
    from antenna_agent.rag.documents import load_pdf_pages
    import antenna_agent

    inventory = json.loads(T00.read_text(encoding="utf-8"))
    paper = next(a for a in inventory["assets"] if a["asset_id"] == "paper_pdf")
    expected = paper["sha256"]
    src = Path(paper["path"])
    result: dict = {
        "expected_sha256": expected,
        "source_exists": src.is_file(),
        "source_sha256_now": sha256_file(src) if src.is_file() else None,
        "pdf_original_used": True,
        "screenshot_used": False,
        "correction_verified": False,
        "geometry_equivalence_verified": False,
        "engineering_values_backfilled": False,
        "processing_version": antenna_agent.__version__,
    }
    if not src.is_file() or result["source_sha256_now"] != expected:
        result["error"] = "C01 PDF missing or hash mismatch"
        return result

    ws = ROOT / ".tmp" / f"w03r2_c01_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    doubts_src = ROOT / "config" / "examples" / "cases" / "C01" / "known_doubts.json"
    doubts_dest = ws / "cases" / "C01" / "known_doubts.json"
    doubts_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(doubts_src, doubts_dest)

    dest_rel = "cases/C01/sources/paper.pdf"
    import_registered_source(
        ws,
        case_id="C01",
        doc_id="c01_me_dipole",
        external_path=src,
        dest_rel=dest_rel,
        expected_sha256=expected,
        media_type="application/pdf",
    )
    pages = load_pdf_pages(ws, dest_rel, case_id="C01", doc_id="c01_me_dipole")
    table = build_parameter_evidence_table(
        pages,
        case_id="C01",
        symbols=["d1", "d2", "Xf", "dp", "hs", "hf"],
        workspace=ws,
        include_known_doubts=True,
        processing_version=antenna_agent.__version__,
    )
    case_dir = REPORTS / "cases" / "C01"
    case_dir.mkdir(parents=True, exist_ok=True)
    # Archive current as pre-R2 if not already.
    for name in ("parameter_evidence.json", "parameter_evidence.md"):
        cur = case_dir / name
        if cur.is_file():
            arch = case_dir / f"parameter_evidence_pre_w03r2{cur.suffix}"
            if not arch.exists():
                shutil.copy2(cur, arch)
            cur.unlink()
    for name in ("parameter_evidence_w03r2.json", "parameter_evidence_w03r2.md"):
        p = case_dir / name
        if p.is_file():
            p.unlink()
    written_r2 = write_parameter_evidence_reports(
        ROOT,
        table,
        json_rel="reports/development/cases/C01/parameter_evidence_w03r2.json",
        md_rel="reports/development/cases/C01/parameter_evidence_w03r2.md",
    )
    written = write_parameter_evidence_reports(ROOT, table)
    sample = [
        {
            "symbol": r.get("symbol"),
            "status": r.get("status"),
            "value": r.get("value"),
            "unit": r.get("unit"),
            "evidence_ids_count": len(r.get("evidence_ids") or []),
        }
        for r in table["rows"]
    ]
    result.update(
        {
            "workspace": str(ws),
            "pages": len(pages),
            "written": written,
            "written_w03r2": written_r2,
            "sample_rows": sample,
            "hs_mention_only": next(
                (r["status"] == "mention_only" for r in sample if r["symbol"] == "hs"),
                False,
            ),
            "xf_conflict": next(
                (r["status"] == "conflict" for r in sample if r["symbol"] == "Xf"), False
            ),
        }
    )
    return result


def write_hashes(wheel_rel: str) -> Path:
    files = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/papers/evidence.py",
        "src/antenna_agent/hfss/protocol.py",
        "src/antenna_agent/hfss/bridge.py",
        "src/antenna_agent/hfss/_bridge_worker.py",
        "src/antenna_agent/papers/report.py",
        "docs/learning/F06_real_paper_evidence.md",
        "docs/learning/F07_hfss_readonly_adapter.md",
        "tests/test_w03r2_contracts.py",
        wheel_rel,
        ".venv-agent/Lib/site-packages/antenna_agent/__init__.py",
        ".venv-agent/Lib/site-packages/antenna_agent/papers/evidence.py",
        ".venv-agent/Lib/site-packages/antenna_agent/hfss/protocol.py",
    ]
    lines = []
    for rel in files:
        path = ROOT / rel
        lines.append(f"{sha256_file(path) or 'MISSING'}  {rel}")
    out = REPORTS / "W03R2_key_hashes.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    probes = run_independent_probes()
    c01 = regenerate_c01()
    payload = {
        "probes_all_passed": probes.get("all_passed"),
        "probe_checks": probes.get("contract_checks"),
        "c01": c01,
        "aedt_source_hash": sha256_file(Path(r"G:/agent应用/agent-case.aedt")),
    }
    (REPORTS / "W03R2_c01_paper_evidence_run.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if probes.get("all_passed") and not c01.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
