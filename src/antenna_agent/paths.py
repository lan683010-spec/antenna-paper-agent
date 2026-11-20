"""Workspace path resolution and output safety checks."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from antenna_agent import WORKSPACE_ENV


class PathSafetyError(ValueError):
    """Raised when a requested path escapes the allowed workspace boundary."""


class WorkspaceConfigError(PathSafetyError):
    """Raised when no data workspace is configured for the installed package."""


def package_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_configured_workspace(
    cli_workspace: str | Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> Path:
    """Resolve the data workspace.

    Priority: explicit ``cli_workspace`` / ``--workspace``, then
    ``ANTENNA_AGENT_WORKSPACE``. There is no fallback to the package install
    location; callers must configure a workspace.
    """
    if cli_workspace is not None and str(cli_workspace).strip():
        return normalize_workspace(cli_workspace)

    environ = env if env is not None else os.environ
    from_env = environ.get(WORKSPACE_ENV)
    if from_env is not None and str(from_env).strip():
        return normalize_workspace(from_env)

    raise WorkspaceConfigError(
        "workspace not configured: pass --workspace PATH or set "
        f"{WORKSPACE_ENV} to a data directory (not the package install path)"
    )


def normalize_workspace(workspace: str | Path) -> Path:
    root = Path(workspace)
    resolved = root.resolve()
    if not resolved.is_dir():
        raise PathSafetyError(f"workspace is not a directory: {root}")
    return resolved


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def require_workspace_relative(raw: str | Path) -> str:
    """Reject absolute paths, drive letters, UNC, and ``..`` before workspace join."""
    text = str(raw).replace("\\", "/").strip()
    if not text:
        raise PathSafetyError("relative path required")
    if text.startswith("//") or text.startswith("\\\\"):
        raise PathSafetyError(f"UNC paths are not allowed as workspace-relative: {raw!r}")
    if len(text) >= 2 and text[1] == ":":
        raise PathSafetyError(f"absolute drive paths are not allowed: {raw!r}")
    if text.startswith("/"):
        raise PathSafetyError(f"absolute paths are not allowed: {raw!r}")
    parts = PurePosixPath(text).parts
    if ".." in parts:
        raise PathSafetyError(f"path traversal not allowed: {raw!r}")
    return text


def resolve_under_workspace(workspace: Path, raw: str | Path) -> Path:
    """Resolve ``raw`` against workspace; reject absolute/relative escapes."""
    rel = require_workspace_relative(raw)
    candidate = Path(rel)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace / candidate).resolve()
    if not is_relative_to(resolved, workspace):
        raise PathSafetyError(f"path escapes workspace: {raw!s} -> {resolved}")
    _reject_symlink_escape(workspace, resolved)
    return resolved


def reports_development_dir(workspace: Path) -> Path:
    return workspace / "reports" / "development"


def resolve_output_path(workspace: Path, raw: str | Path) -> Path:
    """Allow only a new file under WORKSPACE/reports/development."""
    allowed_root = reports_development_dir(workspace).resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace / candidate).resolve()

    if not is_relative_to(resolved, allowed_root):
        raise PathSafetyError(
            f"output must be under reports/development: {raw!s}"
        )

    if resolved.exists():
        raise PathSafetyError(f"refusing to overwrite existing file: {resolved}")

    _reject_symlink_escape(workspace, resolved)
    if resolved.parent.exists():
        _reject_symlink_escape(workspace, resolved.parent)
        if (
            not is_relative_to(resolved.parent, allowed_root)
            and resolved.parent != allowed_root
        ):
            raise PathSafetyError(
                f"output parent escapes reports/development: {raw!s}"
            )
    return resolved


def _reject_symlink_escape(workspace: Path, path: Path) -> None:
    """Reject symlink/junction components under workspace that escape it."""
    ws = workspace.resolve()
    try:
        relative = path.resolve().relative_to(ws)
    except ValueError:
        try:
            relative = path.relative_to(ws)
        except ValueError as exc:
            raise PathSafetyError(
                f"path resolves outside workspace: {path}"
            ) from exc

    current = ws
    for part in relative.parts:
        current = current / part
        if not (current.exists() or current.is_symlink()):
            continue
        if current.is_symlink():
            target = current.resolve()
            if not is_relative_to(target, ws):
                raise PathSafetyError(
                    f"link escapes workspace: {current} -> {target}"
                )
        else:
            resolved = current.resolve()
            if not is_relative_to(resolved, ws) and resolved != ws:
                raise PathSafetyError(
                    f"path resolves outside workspace: {current}"
                )


def refuse_input_as_output(output: Path, *inputs: Path) -> None:
    """Refuse writing output onto any registered input path.

    Missing inputs still participate via resolved path identity.
    """
    out_resolved = output.resolve()
    for item in inputs:
        try:
            item_resolved = item.resolve()
        except OSError as exc:
            raise PathSafetyError(f"unable to inspect input path: {item}") from exc
        if out_resolved == item_resolved:
            raise PathSafetyError(
                f"refusing to overwrite registered input path as output: {item}"
            )
        try:
            if item.exists() and output.exists() and output.samefile(item):
                raise PathSafetyError(
                    f"refusing to overwrite registered input path as output: {item}"
                )
        except OSError:
            continue
