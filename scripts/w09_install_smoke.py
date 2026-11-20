"""Independent wheel install smoke for W09 (core wheel)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # Ensure wheel exists
    subprocess.run(
        [str(REPO / ".venv-agent" / "Scripts" / "python.exe"), "-m", "build", "--wheel", "--outdir", str(REPO / "dist")],
        cwd=str(REPO),
        env=clean_env,
        check=False,
    )
    wheels = sorted((REPO / "dist").glob("antenna_agent-0.9.0b1-*.whl"))
    if not wheels:
        print("wheel missing")
        return 1
    wheel = wheels[-1]
    root = REPO / ".tmp" / f"w09_install_{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    venv.create(root / "venv", with_pip=True)
    vpy = root / "venv" / "Scripts" / "python.exe"
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", "--upgrade", "pip"],
        check=True,
        env=clean_env,
    )
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheel)],
        check=True,
        env=clean_env,
    )
    code = r"""
import json, hashlib, os, sys, tempfile
from pathlib import Path
import antenna_agent
from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run, export_solve_data
from antenna_agent.solve.run_bundle import demo_engineering_bundle
from antenna_agent.solve.preflight import validate_run_bundle
from antenna_agent.experiments.plan import demo_experiment_plan
from antenna_agent.solve.inspect_view import inspect_run
assert antenna_agent.__version__ == "0.9.0b1"
assert "site-packages" in Path(antenna_agent.__file__).as_posix()
ws = Path(tempfile.mkdtemp(prefix="w09_ind_"))
b = demo_engineering_bundle(ws)
assert validate_run_bundle(ws, b)["analyze_authorized"] is False
plan = demo_experiment_plan(ws, bundle_hash=b["bundle_hash"])
assert plan["authorize_solve"] is False
prep = prepare_solve_run(ws, case_id="EngineeringDemo", run_id="s1", design_name="D", setup_name="S", port_order=["P1"], frequencies_ghz=[10.0])
assert prep.get("ok")
submit_solve_run(ws, case_id="EngineeringDemo", run_id="s1")
export_solve_data(ws, case_id="EngineeringDemo", run_id="s1")
view = inspect_run(ws, case_id="EngineeringDemo", run_id="s1", write_chart=True)
assert view.get("ok") and view.get("chart", {}).get("ok")
import antenna_agent.solve.executor as ex
import antenna_agent.experiments.plan as planmod
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("IND_JSON", json.dumps({
  "status": "INDEPENDENT_INSTALL_OK",
  "version": antenna_agent.__version__,
  "interpreter": sys.executable,
  "package_file": str(Path(antenna_agent.__file__)),
  "pythonpath": os.environ.get("PYTHONPATH"),
  "module_hashes": {"solve_executor": h(ex.__file__), "experiment_plan": h(planmod.__file__)},
  "module_files": {"solve_executor": str(Path(ex.__file__)), "experiment_plan": str(Path(planmod.__file__))},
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
        json.loads(lines[-1][9:])
        if lines
        else {"status": "FAIL", "stderr": proc.stderr[-3000:], "stdout": proc.stdout[-3000:], "returncode": proc.returncode}
    )
    smoke["wheel"] = str(wheel)
    smoke["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    smoke["note"] = "core wheel only"
    src_map = {
        "solve_executor": REPO / "src/antenna_agent/solve/executor.py",
        "experiment_plan": REPO / "src/antenna_agent/experiments/plan.py",
    }
    smoke["hash_match"] = {
        k: {
            "src_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "install_sha256": (smoke.get("module_hashes") or {}).get(k),
            "match": (smoke.get("module_hashes") or {}).get(k) == hashlib.sha256(p.read_bytes()).hexdigest(),
            "from_site_packages": "site-packages" in str((smoke.get("module_files") or {}).get(k, "")).replace("\\", "/"),
        }
        for k, p in src_map.items()
    }
    out = REPO / "reports/development/W09_install_smoke.json"
    out.write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(json.dumps({"status": smoke.get("status"), "hash_match": smoke.get("hash_match")}, indent=2))
    return 0 if smoke.get("status") == "INDEPENDENT_INSTALL_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
