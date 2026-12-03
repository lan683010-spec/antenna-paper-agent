from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_FIXTURES = REPO_ROOT / "config" / "examples"
TEST_FIXTURES = Path(__file__).resolve().parent / "fixtures"


def pytest_configure(config: pytest.Config) -> None:
    """On Windows, pytest/tempfile often create basetemp children as 0o700.

    Some environments then refuse writes (PermissionError / WinError 5). When the
    user points ``--basetemp`` under this repo's ``reports/development/``, relax
    mkdir mode only for that tree so new dirs inherit parent ACLs. Does not
    change system ACLs or unrelated temp roots.
    """
    raw = getattr(config.option, "basetemp", None)
    if not raw:
        return
    base = Path(raw).resolve()
    try:
        base.relative_to((REPO_ROOT / "reports" / "development").resolve())
    except ValueError:
        return
    base.mkdir(parents=True, exist_ok=True)
    prefix = str(base)
    orig_mkdir = os.mkdir

    def _mkdir(path, mode=0o777, *args, **kwargs):  # noqa: ANN001
        target = os.fspath(path)
        if target == prefix or target.startswith(prefix + os.sep):
            mode = 0o777
        return orig_mkdir(path, mode, *args, **kwargs)

    os.mkdir = _mkdir  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def isolate_ui_key_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep UI key persistence off the developer profile and out of other tests."""
    profile = tmp_path.with_name(f".{tmp_path.name}-ui-profile")
    monkeypatch.setenv("ANTENNA_AGENT_APPROVAL_TRUST_ROOT", str(profile / "trust"))
    monkeypatch.setenv("ANTENNA_AGENT_KEY_STORE", str(profile / "saved_llm_keys.json"))


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def make_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated data workspace owned by one test."""

    def _make(
        *,
        name: str = "ws",
        seed_examples: bool = True,
        approval_mode: str = "off",
    ) -> Path:
        root = tmp_path / name
        (root / "config" / "examples").mkdir(parents=True, exist_ok=True)
        (root / "reports" / "development").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
        if seed_examples:
            for src in PACKAGE_FIXTURES.glob("config*.json"):
                shutil.copy2(src, root / "config" / "examples" / src.name)
            manifest = PACKAGE_FIXTURES / "manifest.example.json"
            if manifest.is_file():
                shutil.copy2(manifest, root / "config" / "examples" / manifest.name)
            # Seed example case assets (including synthetic PDFs) so PDF extract
            # regressions fail loudly when fixtures are missing, instead of skip.
            cases_src = PACKAGE_FIXTURES / "cases"
            if cases_src.is_dir():
                shutil.copytree(cases_src, root / "config" / "examples" / "cases", dirs_exist_ok=True)
            for src in TEST_FIXTURES.glob("*.json"):
                shutil.copy2(src, root / "tests" / "fixtures" / src.name)
        from antenna_agent.security.approval import ensure_approval_trust, set_approval_mode

        # These offline fixtures seed a registry as part of test setup.
        # Live worker calls force tokens and cannot use this test grant.
        if approval_mode == "off":
            from antenna_agent.security import approval
            grant = approval.ApprovalGrant.for_test(
                "mutate_registry",
                "reports/development/knowledge/registry.json",
                only_when_mode_off=True,
            )
            monkeypatch.setattr(approval, "_GRANT", __import__("contextvars").ContextVar("test_registry_grant", default=grant))
        set_approval_mode(root, approval_mode)
        if approval_mode == "balanced":
            ensure_approval_trust(root)
        return root

    return _make


@pytest.fixture
def write_json():
    def _write(root: Path, relative: str, data: object) -> Path:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, (bytes, bytearray)):
            path.write_bytes(bytes(data))
        elif isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return path

    return _write
