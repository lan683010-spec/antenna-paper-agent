import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "development"
PYTHON = ROOT / ".venv-agent" / "Scripts" / "python.exe"
FILES = [
    "src/antenna_agent/__init__.py",
    "src/antenna_agent/install_identity.py",
    "src/antenna_agent/papers/registry.py",
    "src/antenna_agent/papers/evidence.py",
    "src/antenna_agent/hfss/readonly.py",
    "src/antenna_agent/hfss/bridge.py",
    "src/antenna_agent/hfss/live_backend.py",
    "src/antenna_agent/hfss/scripted.py",
    "src/antenna_agent/cli.py",
    "src/antenna_agent/agent/tools.py",
    "docs/learning/F06_real_paper_evidence.md",
    "docs/learning/F07_hfss_readonly_adapter.md",
    "dist/antenna_agent-0.4.0b1-py3-none-any.whl",
    ".venv-agent/Lib/site-packages/antenna_agent/__init__.py",
    ".venv-agent/Lib/site-packages/antenna_agent/install_identity.py",
    ".venv-agent/Lib/site-packages/antenna_agent/hfss/bridge.py",
]


def main() -> int:
    lines = []
    for rel in FILES:
        path = ROOT / rel
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {rel}")
        else:
            lines.append(f"MISSING  {rel}")
    (REPORTS / "W03_key_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [str(PYTHON), "-I", "-m", "antenna_agent", "check-install", "--workspace", str(ROOT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    payload = {"exit_code": proc.returncode}
    try:
        start = (proc.stdout or "").find("{")
        payload["report"] = json.loads(proc.stdout[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        payload["stdout"] = proc.stdout
    (REPORTS / "W03_install_identity.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"hashes": len(lines), "install_ok": bool((payload.get("report") or {}).get("ok"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
