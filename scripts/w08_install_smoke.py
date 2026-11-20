"""Independent wheel install smoke for W08 (core wheel only; no heavy rag deps)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import uuid
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    wheel = sorted((REPO / "dist").glob("antenna_agent-0.8.0b1-*.whl"))[-1]
    root = REPO / ".tmp" / f"w08_install_{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    venv.create(root / "venv", with_pip=True)
    vpy = root / "venv" / "Scripts" / "python.exe"
    if not vpy.is_file():
        vpy = root / "venv" / "bin" / "python"
    subprocess.run([str(vpy), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
    # Core wheel only — rag extras pull large downloads and are not required for W08 solve path.
    subprocess.run([str(vpy), "-m", "pip", "install", "-q", str(wheel)], check=True)

    code = r"""
import json, hashlib, os, sys, tempfile
from pathlib import Path
import antenna_agent
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run, query_solve_run, export_solve_data
from antenna_agent.solve.run_bundle import demo_engineering_bundle
from antenna_agent.solve.inspect_view import inspect_run
from antenna_agent.metrics.touchstone import import_touchstone_ri
assert "site-packages" in Path(antenna_agent.__file__).as_posix()
assert antenna_agent.__version__ == "0.8.0b1"
ws = Path(tempfile.mkdtemp(prefix="w08_ind_"))
prep = prepare_solve_run(
    ws, case_id="EngineeringDemo", run_id="s1",
    design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0],
)
assert prep.get("ok"), prep
submit_solve_run(ws, case_id="EngineeringDemo", run_id="s1")
query_solve_run(ws, case_id="EngineeringDemo", run_id="s1")
exp = export_solve_data(ws, case_id="EngineeringDemo", run_id="s1")
assert exp.get("ok"), exp
b = demo_engineering_bundle(ws)
assert b["analyze_authorized"] is False
view = inspect_run(ws, case_id="EngineeringDemo", run_id="s1")
assert view.get("ok")
ts = import_touchstone_ri(
    "# GHZ S RI R 50\n1 0.11 0 0.21 0 0.12 0 0.22 0\n", port_order=["P1", "P2"]
)
assert ts["s_ri"][0][1][0][0] == 0.21
import antenna_agent.solve.executor as ex
import antenna_agent.metrics.touchstone as tsmod

def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

print("IND_JSON", json.dumps({
    "status": "INDEPENDENT_INSTALL_OK",
    "version": antenna_agent.__version__,
    "interpreter": sys.executable,
    "package_file": str(Path(antenna_agent.__file__)),
    "pythonpath": os.environ.get("PYTHONPATH"),
    "module_hashes": {"solve_executor": h(ex.__file__), "touchstone": h(tsmod.__file__)},
    "module_files": {"solve_executor": str(Path(ex.__file__)), "touchstone": str(Path(tsmod.__file__))},
}))
"""
    cwd = root / "cwd"
    cwd.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [str(vpy), "-I", "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("IND_JSON ")]
    smoke = (
        json.loads(lines[-1][len("IND_JSON ") :])
        if lines
        else {
            "status": "FAIL",
            "stderr": proc.stderr[-3000:],
            "stdout": proc.stdout[-3000:],
            "returncode": proc.returncode,
        }
    )
    smoke["wheel"] = str(wheel)
    smoke["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    smoke["install_root"] = str(root)
    smoke["note"] = "core wheel only; rag extras skipped to avoid large download/timeout"
    src_map = {
        "solve_executor": REPO / "src/antenna_agent/solve/executor.py",
        "touchstone": REPO / "src/antenna_agent/metrics/touchstone.py",
    }
    smoke["hash_match"] = {
        k: {
            "src_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "install_sha256": (smoke.get("module_hashes") or {}).get(k),
            "match": (smoke.get("module_hashes") or {}).get(k)
            == hashlib.sha256(p.read_bytes()).hexdigest(),
            "from_site_packages": "site-packages"
            in str((smoke.get("module_files") or {}).get(k, "")).replace("\\", "/"),
        }
        for k, p in src_map.items()
    }
    out = REPO / "reports/development/W08_install_smoke.json"
    out.write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(json.dumps({"status": smoke.get("status"), "hash_match": smoke.get("hash_match")}, indent=2))
    return 0 if smoke.get("status") == "INDEPENDENT_INSTALL_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
