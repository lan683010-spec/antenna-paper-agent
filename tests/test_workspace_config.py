from __future__ import annotations

import pytest

from antenna_agent import WORKSPACE_ENV
from antenna_agent.paths import (
    WorkspaceConfigError,
    resolve_configured_workspace,
)


def test_cli_workspace_wins_over_env(make_workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_cli = make_workspace(name="cli_priority")
    ws_env = make_workspace(name="env_priority")
    monkeypatch.setenv(WORKSPACE_ENV, str(ws_env))
    resolved = resolve_configured_workspace(ws_cli)
    assert resolved == ws_cli.resolve()


def test_env_workspace_used_when_cli_absent(
    make_workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws_env = make_workspace(name="env_only")
    monkeypatch.setenv(WORKSPACE_ENV, str(ws_env))
    resolved = resolve_configured_workspace(None)
    assert resolved == ws_env.resolve()


def test_missing_workspace_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    with pytest.raises(WorkspaceConfigError, match="workspace not configured"):
        resolve_configured_workspace(None)


def test_explicit_env_dict_without_process_env(make_workspace) -> None:
    ws = make_workspace(name="env_dict")
    resolved = resolve_configured_workspace(None, env={WORKSPACE_ENV: str(ws)})
    assert resolved == ws.resolve()
