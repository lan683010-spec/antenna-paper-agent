"""Generate W03 local evidence: install identity, C01 PDF import/evidence, optional HFSS live."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "development"
PYTHON = ROOT / ".venv-agent" / "Scripts" / "python.exe"
T00 = REPORTS / "T00_inventory.json"
WHL = ROOT / "dist" / "antenna_agent-0.4.0b1-py3-none-any.whl"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_hashes() -> Path:
    files = [
        "src/antenna_agent/__init__.py",
        "src/antenna_agent/install_identity.py",
        "src/antenna_agent/papers/registry.py",
        "src/antenna_agent/papers/evidence.py",
        "src/antenna_agent/hfss/readonly.py",
        "src/antenna_agent/hfss/live_backend.py",
        "src/antenna_agent/hfss/scripted.py",
        "src/antenna_agent/cli.py",
        "src/antenna_agent/agent/tools.py",
        "docs/learning/F06_real_paper_evidence.md",
        "docs/learning/F07_hfss_readonly_adapter.md",
        "tests/test_w03_hfss_readonly.py",
        "tests/test_w03_papers.py",
        "dist/antenna_agent-0.4.0b1-py3-none-any.whl",
        ".venv-agent/Lib/site-packages/antenna_agent/__init__.py",
        ".venv-agent/Lib/site-packages/antenna_agent/install_identity.py",
    ]
    lines = []
    for rel in files:
        path = ROOT / rel
        lines.append(
            f"{sha256_file(path) or 'MISSING'}  {rel}"
            if path.exists() or True
            else f"MISSING  {rel}"
        )
        if not path.is_file():
            lines[-1] = f"MISSING  {rel}"
        else:
            lines[-1] = f"{sha256_file(path)}  {rel}"
    out = REPORTS / "W03_key_hashes.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_install_check() -> dict:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [str(PYTHON), "-I", "-m", "antenna_agent", "check-install", "--workspace", str(ROOT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    payload = {"exit_code": proc.returncode, "stderr_tail": proc.stderr[-500:]}
    try:
        start = proc.stdout.find("{")
        payload["report"] = json.loads(proc.stdout[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        payload["report"] = None
        payload["stdout_tail"] = proc.stdout[-500:]
    (REPORTS / "W03_install_identity.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_c01_paper() -> dict:
    inventory = json.loads(T00.read_text(encoding="utf-8"))
    paper = next(a for a in inventory["assets"] if a["asset_id"] == "paper_pdf")
    expected = paper["sha256"]
    src = Path(paper["path"])
    ws = ROOT / ".tmp" / f"w03_c01_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "workspace": str(ws),
        "expected_sha256": expected,
        "source_exists": src.is_file(),
        "source_sha256_now": sha256_file(src) if src.is_file() else None,
        "hash_matches_t00": False,
        "imported": False,
        "evidence": None,
        "pdf_original_used": True,
        "screenshot_used": False,
    }
    if not src.is_file():
        result["error"] = "C01 PDF missing at T00 path"
        (REPORTS / "W03_c01_paper_evidence_run.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    result["hash_matches_t00"] = result["source_sha256_now"] == expected
    if not result["hash_matches_t00"]:
        result["error"] = "C01 PDF hash changed since T00; refuse silent import"
        (REPORTS / "W03_c01_paper_evidence_run.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    # Prefer source tree for this local evidence generation before final wheel install.
    cmd_import = [
        str(PYTHON),
        "-m",
        "antenna_agent",
        "import-paper",
        "--workspace",
        str(ws),
        "--case-id",
        "C01",
        "--doc-id",
        "c01_me_dipole",
        "--external",
        str(src),
        "--dest",
        "cases/C01/sources/paper.pdf",
        "--expected-sha256",
        expected,
        "--license-note",
        "local research copy; not redistributed in public git",
    ]
    proc_i = subprocess.run(
        cmd_import,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    result["import_exit"] = proc_i.returncode
    result["imported"] = proc_i.returncode == 0
    if proc_i.returncode != 0:
        result["import_stderr"] = (proc_i.stderr or "")[-800:]
        result["import_stdout"] = (proc_i.stdout or "")[-800:]
        (REPORTS / "W03_c01_paper_evidence_run.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    cmd_ev = [
        str(PYTHON),
        "-m",
        "antenna_agent",
        "paper-evidence",
        "--workspace",
        str(ws),
        "--case-id",
        "C01",
        "--doc-id",
        "c01_me_dipole",
        "--source",
        "cases/C01/sources/paper.pdf",
        "--symbol",
        "d1",
        "--symbol",
        "d2",
        "--symbol",
        "Xf",
        "--symbol",
        "dp",
        "--symbol",
        "hs",
    ]
    proc_e = subprocess.run(
        cmd_ev,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    result["evidence_exit"] = proc_e.returncode
    try:
        out = proc_e.stdout or ""
        start = out.find("{")
        payload = json.loads(out[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        payload = None
    result["evidence"] = {
        "pages": (payload or {}).get("pages"),
        "written": (payload or {}).get("written"),
        "row_symbols": [
            r.get("symbol") for r in ((payload or {}).get("table") or {}).get("rows") or []
        ],
        "geometry_equivalence_verified": ((payload or {}).get("table") or {}).get(
            "geometry_equivalence_verified"
        ),
        "correction_verified": ((payload or {}).get("table") or {}).get("correction_verified"),
        "sample_rows": [
            {
                "symbol": r.get("symbol"),
                "status": r.get("status"),
                "value": r.get("value"),
                "unit": r.get("unit"),
                "source_page": r.get("source_page"),
            }
            for r in (((payload or {}).get("table") or {}).get("rows") or [])[:8]
        ],
    }
    # Copy reports into development for handoff (workspace-local copies stay in .tmp).
    if payload and payload.get("written"):
        for key in ("json_rel", "md_rel"):
            rel = payload["written"].get(key)
            if not rel:
                continue
            src_rep = ws / rel
            if src_rep.is_file():
                dest = REPORTS / "cases" / "C01" / src_rep.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_rep, dest)
                result.setdefault("copied_reports", []).append(str(dest))
    (REPORTS / "W03_c01_paper_evidence_run.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def run_hfss_attempt() -> dict:
    cfg = ROOT / "config" / "hfss.json"
    out: dict = {
        "attempted": False,
        "live_hfss": False,
        "replay_only": False,
        "reason": None,
    }
    if not cfg.is_file():
        out["reason"] = "config/hfss.json missing"
        (REPORTS / "W03_hfss_readonly_run.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return out
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    source = Path(conf["source_project"])
    bridge_py = conf.get("bridge_python") or str(ROOT.parent / ".venv" / "Scripts" / "python.exe")
    # Common layout: G:/agent应用/.venv or project sibling — also try G:/agent应用/项目/../.venv
    candidates = [
        Path(bridge_py),
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT.parent / ".venv" / "Scripts" / "python.exe",
        Path("G:/agent应用/.venv/Scripts/python.exe"),
    ]
    bridge = next((p for p in candidates if p.is_file()), None)
    inventory = json.loads(T00.read_text(encoding="utf-8"))
    expected = next(a["sha256"] for a in inventory["assets"] if a["asset_id"] == "source_project")
    source_now = sha256_file(source)
    out.update(
        {
            "source": str(source),
            "source_exists": source.is_file(),
            "source_sha256_before": source_now,
            "expected_sha256": expected,
            "hash_matches_t00": source_now == expected,
            "bridge_python": str(bridge) if bridge else None,
        }
    )
    if not source.is_file() or source_now != expected or bridge is None:
        out["reason"] = "missing source/hash mismatch/no HFSS python; live not executed"
        # Still record historical replay pointer.
        hist = Path(
            "G:/agent应用/学习计划/第一周/第05课_已有工程读取与核对/lesson05_read_result.json"
        )
        out["historical_replay"] = {
            "path": str(hist),
            "exists": hist.is_file(),
            "note": "replay only; not this-batch live evidence",
        }
        (REPORTS / "W03_hfss_readonly_run.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return out

    ws = ROOT / ".tmp" / f"w03_hfss_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    # Place a workspace-local hfss.json pointing at the same source for CLI resolve.
    local_cfg = {
        **conf,
        "bridge_python": str(bridge),
    }
    (ws / "config").mkdir(parents=True, exist_ok=True)
    (ws / "config" / "hfss.json").write_text(
        json.dumps(local_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    cmd = [
        str(PYTHON),
        "-m",
        "antenna_agent",
        "hfss-readonly",
        "--workspace",
        str(ws),
        "--config",
        "config/hfss.json",
        "--design",
        str(conf.get("design_name") or "HFSSDesign8"),
        "--work-copy-rel",
        "hfss_work/agent_case_copy.aedt",
        "--expected-source-sha256",
        expected,
        "--prepare-copy-from-source",
        "--backend",
        "bridge",
        "--bridge-python",
        str(bridge),
        "--headless",
    ]
    out["attempted"] = True
    out["command"] = cmd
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
    out["exit_code"] = proc.returncode
    out["stderr_redacted"] = (proc.stderr or "")[-1500:]
    try:
        out_text = proc.stdout or ""
        start = out_text.find("{")
        out["stdout_json"] = json.loads(out_text[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        out["stdout_json"] = None
        out["stdout_tail"] = (proc.stdout or "")[-1500:]
    out["live_hfss"] = True
    out["source_sha256_after"] = sha256_file(source)
    out["source_unchanged"] = out["source_sha256_after"] == out["source_sha256_before"]
    (REPORTS / "W03_hfss_readonly_run.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    hashes = write_hashes()
    install = run_install_check()
    paper = run_c01_paper()
    hfss = run_hfss_attempt()
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hashes": str(hashes),
        "install_ok": bool((install.get("report") or {}).get("ok")),
        "c01_imported": bool(paper.get("imported")),
        "hfss_live_attempted": bool(hfss.get("attempted")),
        "hfss_live": bool(hfss.get("live_hfss")),
        "wheel": str(WHL),
        "wheel_exists": WHL.is_file(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
