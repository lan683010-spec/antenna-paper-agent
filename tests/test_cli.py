from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antenna_agent import WORKSPACE_ENV, __version__


def _run(
    args: list[str],
    *,
    cwd: Path,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)
    env.pop(WORKSPACE_ENV, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "antenna_agent", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
    )


def test_cli_inventory_from_other_cwd(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="cli_inv")
    other = tmp_path / "other_cwd"
    other.mkdir()
    result = _run(["inventory", "--workspace", str(ws)], cwd=other)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "local_file_inventory" in result.stdout


def test_cli_validate_from_other_cwd(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="cli_val")
    other = tmp_path / "cwd_b"
    other.mkdir()
    result = _run(
        [
            "validate-config",
            "--workspace",
            str(ws),
            "--config",
            "config/examples/config.port1.json",
        ],
        cwd=other,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert '"status": "valid"' in result.stdout
    assert '"evidence_verified": false' in result.stdout


def test_cli_env_workspace(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="env_ws")
    other = tmp_path / "cwd_env"
    other.mkdir()
    result = _run(
        ["inventory"],
        cwd=other,
        env_extra={WORKSPACE_ENV: str(ws)},
    )
    assert result.returncode == 0, result.stderr + result.stdout
    payload = json.loads(result.stdout)
    assert Path(payload["workspace"]) == ws.resolve()


def test_cli_missing_workspace_errors(tmp_path: Path) -> None:
    other = tmp_path / "no_ws"
    other.mkdir()
    result = _run(["inventory"], cwd=other)
    assert result.returncode == 2
    assert "workspace not configured" in result.stdout


def test_cli_needs_evidence_exit_code(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace()
    other = tmp_path / "cwd_ne"
    other.mkdir()
    result = _run(
        [
            "validate-config",
            "--workspace",
            str(ws),
            "--config",
            "tests/fixtures/valid_inferred.json",
        ],
        cwd=other,
    )
    assert result.returncode == 3


def test_cli_invalid_exit_code(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace()
    other = tmp_path / "cwd_inv"
    other.mkdir()
    result = _run(
        [
            "validate-config",
            "--workspace",
            str(ws),
            "--config",
            "tests/fixtures/duplicate_keys.json",
        ],
        cwd=other,
    )
    assert result.returncode == 2
    assert result.stdout.strip()
    assert "Traceback" not in result.stderr


def test_cli_utf8_with_non_ascii_workspace(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="工作区 应用 demo")
    assert "应用" in ws.name
    assert " " in ws.name
    other = tmp_path / "cwd_utf8"
    other.mkdir()
    result = _run(
        ["inventory", "--workspace", str(ws)],
        cwd=other,
    )
    assert result.returncode == 0, result.stderr
    assert "应用" in result.stdout
    payload = json.loads(result.stdout)
    assert "应用" in payload["workspace"]


def test_cli_utf8_ascii_workspace(make_workspace, tmp_path: Path) -> None:
    ws = make_workspace(name="ascii_workspace")
    other = tmp_path / "cwd_ascii"
    other.mkdir()
    result = _run(
        [
            "validate-config",
            "--workspace",
            str(ws),
            "--config",
            "config/examples/config.port1.json",
        ],
        cwd=other,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["case_id"] == "synthetic-case-port1"


def test_symlink_escape_skipped_if_unavailable(make_workspace) -> None:
    ws = make_workspace(name="link_ws")
    link = ws / "link_escape"
    outside = Path(os.environ.get("WINDIR", "/tmp"))
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS privileges prevent creating symlink: {exc}")

    try:
        from antenna_agent.paths import PathSafetyError, resolve_under_workspace

        with pytest.raises(PathSafetyError):
            resolve_under_workspace(ws, Path("link_escape") / "x.json")
    finally:
        try:
            link.unlink()
        except OSError:
            pass


def test_package_version_constant() -> None:
    assert __version__ == "0.11.0b9"
    assert sys.version_info >= (3, 11)
