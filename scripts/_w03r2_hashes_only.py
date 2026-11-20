from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/antenna_agent/__init__.py",
    "src/antenna_agent/papers/evidence.py",
    "src/antenna_agent/hfss/protocol.py",
    "src/antenna_agent/hfss/bridge.py",
    "src/antenna_agent/hfss/_bridge_worker.py",
    "src/antenna_agent/papers/report.py",
    "docs/learning/F06_real_paper_evidence.md",
    "docs/learning/F07_hfss_readonly_adapter.md",
    "tests/test_w03r2_contracts.py",
    "dist/antenna_agent-0.4.0b3-py3-none-any.whl",
    ".venv-agent/Lib/site-packages/antenna_agent/__init__.py",
    ".venv-agent/Lib/site-packages/antenna_agent/papers/evidence.py",
    ".venv-agent/Lib/site-packages/antenna_agent/hfss/protocol.py",
]


def main() -> None:
    lines = []
    for rel in FILES:
        path = ROOT / rel
        digest = sha256(path.read_bytes()).hexdigest() if path.is_file() else "MISSING"
        lines.append(f"{digest}  {rel}")
    out = ROOT / "reports" / "development" / "W03R2_key_hashes.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
