#!/usr/bin/env python3
"""Install-state smoke checks for antenna-agent (no PYTHONPATH / no src cwd).

Run only after installing the wheel into a clean venv. Exits 0 on success.
Writes a UTF-8 JSON summary to --report when requested.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any


def uuid_hex() -> str:
    return uuid.uuid4().hex


FORBIDDEN_PATH_MARKERS = (
    "cursor_b01_workspace",
    f"src{os.sep}antenna_agent",
    f"src/antenna_agent",
)


def _run(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
    )


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSAFEPATH",
        "ANTENNA_AGENT_WORKSPACE",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
    ):
        env.pop(key, None)
    return env


def _seed_workspace(src_examples: Path, dest: Path) -> None:
    examples = dest / "config" / "examples"
    fixtures = dest / "tests" / "fixtures"
    reports = dest / "reports" / "development"
    examples.mkdir(parents=True, exist_ok=True)
    fixtures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.example.json",
        "config.port1.json",
        "config.port2.json",
        "manifest.example.json",
    ):
        shutil.copy2(src_examples / name, examples / name)
    # Minimal inferred fixture for exit-code 3.
    (fixtures / "valid_inferred.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_id": "synthetic-inferred",
                "design_name": "SyntheticInferred",
                "port_count": 2,
                "mode": "mock",
                "geometry_verified": True,
                "parameters": [
                    {
                        "name": "length_demo",
                        "raw_expression": "1.0mm",
                        "value": 1.0,
                        "unit": "mm",
                        "source_status": "inferred",
                        "evidence_ids": ["synthetic-assumption-001"],
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (fixtures / "duplicate_keys.json").write_text(
        '{\n  "schema_version": 1,\n  "case_id": "a",\n  "case_id": "b",\n'
        '  "design_name": "D",\n  "port_count": 1,\n  "mode": "mock",\n'
        '  "geometry_verified": true,\n  "parameters": [\n'
        '    {"name": "length_demo", "raw_expression": "1.0mm", "value": 1.0,'
        ' "unit": "mm", "source_status": "paper_explicit",'
        ' "evidence_ids": ["e1"]}\n  ]\n}\n',
        encoding="utf-8",
    )


def _assert(cond: bool, message: str, errors: list[str]) -> None:
    if not cond:
        errors.append(message)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--examples-src",
        required=True,
        help="Path to repository config/examples (synthetic fixtures only)",
    )
    parser.add_argument(
        "--scratch",
        required=True,
        help="Writable scratch directory owned by this smoke run",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional JSON report path",
    )
    parser.add_argument(
        "--expect-version",
        default=None,
        help="Exact package version expected from metadata/__version__",
    )
    args = parser.parse_args(argv)

    examples_src = Path(args.examples_src).resolve()
    scratch_root = Path(args.scratch).resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    # Unique child directory; never recursively delete caller-owned siblings.
    scratch = scratch_root / f"smoke_{os.getpid()}_{uuid_hex()}"
    scratch.mkdir(parents=True, exist_ok=False)
    errors: list[str] = []
    evidence: dict[str, Any] = {"checks": [], "scratch": str(scratch)}

    env = _clean_env()
    py = sys.executable

    # --- metadata / import location ---
    import antenna_agent
    import importlib.metadata as md
    from pathlib import Path as P

    meta_version = md.version("antenna-agent")
    pkg_version = antenna_agent.__version__
    pkg_file = P(antenna_agent.__file__).resolve()
    evidence["metadata_version"] = meta_version
    evidence["package_version"] = pkg_version
    evidence["package_file"] = str(pkg_file)
    evidence["interpreter"] = py
    evidence["pythonpath"] = env.get("PYTHONPATH")

    _assert(meta_version == pkg_version, "metadata version mismatch", errors)
    expected = args.expect_version or pkg_version
    _assert(
        meta_version == expected,
        f"unexpected version {meta_version}, expected {expected}",
        errors,
    )
    _assert(
        "site-packages" in str(pkg_file).replace("/", os.sep).lower()
        or "dist-packages" in str(pkg_file).replace("/", os.sep).lower(),
        f"package not loaded from site-packages: {pkg_file}",
        errors,
    )
    for marker in FORBIDDEN_PATH_MARKERS:
        _assert(
            marker.lower() not in str(pkg_file).lower(),
            f"package path contains forbidden marker {marker}: {pkg_file}",
            errors,
        )

    # console script presence
    scripts_dir = P(py).resolve().parent
    console = scripts_dir / ("antenna-agent.exe" if os.name == "nt" else "antenna-agent")
    evidence["console_script"] = str(console)
    _assert(console.is_file(), f"missing console script: {console}", errors)

    # workspaces
    ascii_ws = scratch / "data_ascii"
    zh_ws = scratch / "data_中文 空格"
    other_cwd = scratch / "other_cwd"
    for ws in (ascii_ws, zh_ws):
        if ws.exists():
            shutil.rmtree(ws)
        _seed_workspace(examples_src, ws)
    other_cwd.mkdir(parents=True, exist_ok=True)

    def record(name: str, proc: subprocess.CompletedProcess[str], expect: int) -> dict[str, Any]:
        item = {
            "name": name,
            "returncode": proc.returncode,
            "expected": expect,
            "stdout_preview": (proc.stdout or "")[:500],
            "stderr_preview": (proc.stderr or "")[:300],
        }
        evidence["checks"].append(item)
        _assert(
            proc.returncode == expect,
            f"{name}: expected exit {expect}, got {proc.returncode}; stderr={proc.stderr!r}",
            errors,
        )
        if proc.stdout:
            try:
                json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                errors.append(f"{name}: stdout is not UTF-8 JSON: {exc}")
        return item

    # no workspace -> 2 (module)
    record(
        "module_no_workspace",
        _run([py, "-m", "antenna_agent", "inventory"], cwd=other_cwd, env=env),
        2,
    )
    # no workspace -> 2 (console)
    if console.is_file():
        record(
            "console_no_workspace",
            _run([str(console), "inventory"], cwd=other_cwd, env=env),
            2,
        )

    # explicit ASCII workspace inventory via module
    inv = _run(
        [py, "-m", "antenna_agent", "inventory", "--workspace", str(ascii_ws)],
        cwd=other_cwd,
        env=env,
    )
    record("module_inventory_ascii", inv, 0)
    if inv.returncode == 0:
        payload = json.loads(inv.stdout)
        _assert(
            payload.get("evidence_type") == "local_file_inventory",
            "inventory missing evidence_type",
            errors,
        )

    # Chinese workspace via console + env var
    env_ws = _clean_env()
    env_ws["ANTENNA_AGENT_WORKSPACE"] = str(zh_ws)
    zh_inv = _run([str(console), "inventory"], cwd=other_cwd, env=env_ws)
    record("console_inventory_zh_env", zh_inv, 0)
    if zh_inv.returncode == 0:
        payload = json.loads(zh_inv.stdout)
        _assert("中文" in payload.get("workspace", ""), "zh workspace missing in JSON", errors)

    # validate valid -> 0
    val = _run(
        [
            py,
            "-m",
            "antenna_agent",
            "validate-config",
            "--workspace",
            str(ascii_ws),
            "--config",
            "config/examples/config.example.json",
        ],
        cwd=other_cwd,
        env=env,
    )
    record("module_validate_valid", val, 0)

    # needs_evidence -> 3
    ne = _run(
        [
            py,
            "-m",
            "antenna_agent",
            "validate-config",
            "--workspace",
            str(ascii_ws),
            "--config",
            "tests/fixtures/valid_inferred.json",
        ],
        cwd=other_cwd,
        env=env,
    )
    record("module_validate_needs_evidence", ne, 3)

    # invalid duplicate keys -> 2
    bad = _run(
        [
            py,
            "-m",
            "antenna_agent",
            "validate-config",
            "--workspace",
            str(ascii_ws),
            "--config",
            "tests/fixtures/duplicate_keys.json",
        ],
        cwd=other_cwd,
        env=env,
    )
    record("module_validate_invalid", bad, 2)

    # output report exclusive + report_path
    out_rel = "reports/development/smoke_inventory.json"
    out_path = ascii_ws / out_rel
    if out_path.exists():
        out_path.unlink()
    out_run = _run(
        [
            py,
            "-m",
            "antenna_agent",
            "inventory",
            "--workspace",
            str(ascii_ws),
            "--output",
            out_rel,
        ],
        cwd=other_cwd,
        env=env,
    )
    record("module_inventory_output", out_run, 0)
    if out_run.returncode == 0:
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        stdout_payload = json.loads(out_run.stdout)
        _assert(
            saved.get("report_path") == stdout_payload.get("report_path"),
            "report_path mismatch between file and stdout",
            errors,
        )
        # overwrite refusal
        again = _run(
            [
                py,
                "-m",
                "antenna_agent",
                "inventory",
                "--workspace",
                str(ascii_ws),
                "--output",
                out_rel,
            ],
            cwd=other_cwd,
            env=env,
        )
        record("module_inventory_no_overwrite", again, 2)
        saved2 = json.loads(out_path.read_text(encoding="utf-8"))
        _assert(saved2 == saved, "existing output file content changed", errors)

    # missing listed input cannot become output
    listed_rel = "reports/development/listed_input.json"
    listed = ascii_ws / listed_rel
    if listed.exists():
        listed.unlink()
    manifest = {
        "schema_version": 1,
        "files": [listed_rel],
    }
    manifest_path = ascii_ws / "config" / "examples" / "manifest_listed.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    listed_run = _run(
        [
            py,
            "-m",
            "antenna_agent",
            "inventory",
            "--workspace",
            str(ascii_ws),
            "--manifest",
            "config/examples/manifest_listed.json",
            "--output",
            listed_rel,
        ],
        cwd=other_cwd,
        env=env,
    )
    record("module_listed_input_protected", listed_run, 2)
    _assert(not listed.exists(), "listed missing input was created", errors)

    evidence["errors"] = errors
    evidence["ok"] = not errors
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if errors:
        print("INSTALL_SMOKE_FAILED", file=sys.stderr)
        for item in errors:
            print(f"- {item}", file=sys.stderr)
        return 1
    print("INSTALL_SMOKE_OK")
    print(json.dumps({"package_file": str(pkg_file), "version": pkg_version}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
