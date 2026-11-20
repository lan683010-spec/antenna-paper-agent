"""One-shot live HFSS readonly with explicit env for bridge."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "development"
AGENT_PY = ROOT / ".venv-agent" / "Scripts" / "python.exe"
HFSS_PY = ROOT / ".venv" / "Scripts" / "python.exe"
CFG = json.loads((ROOT / "config" / "hfss.json").read_text(encoding="utf-8"))
T00 = json.loads((REPORTS / "T00_inventory.json").read_text(encoding="utf-8"))
EXPECTED = next(a["sha256"] for a in T00["assets"] if a["asset_id"] == "source_project")


def main() -> int:
    ws = ROOT / ".tmp" / f"w03_hfss_live_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "config").mkdir(parents=True, exist_ok=True)
    local = dict(CFG)
    local["bridge_python"] = str(HFSS_PY)
    (ws / "config" / "hfss.json").write_text(
        json.dumps(local, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        str(AGENT_PY),
        "-m",
        "antenna_agent",
        "hfss-readonly",
        "--workspace",
        str(ws),
        "--config",
        str(ws / "config" / "hfss.json"),
        "--design",
        str(CFG.get("design_name") or "HFSSDesign8"),
        "--work-copy-rel",
        "hfss_work/agent_case_copy.aedt",
        "--expected-source-sha256",
        EXPECTED,
        "--prepare-copy-from-source",
        "--backend",
        "bridge",
        "--bridge-python",
        str(HFSS_PY),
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
    out = {
        "exit_code": proc.returncode,
        "command": cmd,
        "stderr_tail": (proc.stderr or "")[-2000:],
        "stdout": proc.stdout,
    }
    try:
        start = (proc.stdout or "").find("{")
        out["json"] = json.loads(proc.stdout[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        out["json"] = None
    # Preserve source hash after.
    source = Path(CFG["source_project"])
    import hashlib

    def sha(p: Path) -> str | None:
        if not p.is_file():
            return None
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    out["source_sha256_after"] = sha(source)
    out["source_unchanged"] = out["source_sha256_after"] == EXPECTED
    out["live_hfss"] = True
    out["workspace"] = str(ws)
    (REPORTS / "W03_hfss_readonly_run.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"exit_code": proc.returncode, "ok": (out.get("json") or {}).get("status"), "source_unchanged": out["source_unchanged"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
