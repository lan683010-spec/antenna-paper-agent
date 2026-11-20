"""Solver filesystem path helpers for HFSS / ADS.

Operator / local-compatibility notes (not a universal vendor claim):
- This machine and common AEDT installs are unreliable with non-ASCII project paths.
- Design names may contain non-ASCII (including Chinese).
- When the workspace itself lives under a non-ASCII directory, Open/Save must use an
  ASCII junction/symlink spelling that resolves to the same directory identity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError


def path_has_non_ascii(path: str | Path) -> bool:
    return any(ord(ch) > 127 for ch in str(path))


def require_ascii_solver_path(path: str | Path, *, role: str = "project") -> str:
    """Refuse non-ASCII paths for HFSS/ADS project files (not design names)."""
    text = str(path)
    if path_has_non_ascii(text):
        raise PathSafetyError(
            f"HFSS/ADS {role} path must be ASCII-only (design names may be non-ASCII): {text}"
        )
    return text


def design_name_allowed(name: str) -> bool:
    """Design names may include Chinese or other non-ASCII characters."""
    return bool(str(name).strip())


def validate_path_alias(path_alias: dict[str, Any]) -> dict[str, str]:
    """Require alias.to to be ASCII and resolve to the same directory as alias.from."""
    if not isinstance(path_alias, dict):
        raise PathSafetyError("path_alias must be an object")
    from_raw = path_alias.get("from")
    to_raw = path_alias.get("to")
    if not isinstance(from_raw, str) or not isinstance(to_raw, str):
        raise PathSafetyError("path_alias requires string from/to")
    from_root = Path(from_raw)
    to_root = Path(to_raw)
    if path_has_non_ascii(to_root):
        raise PathSafetyError(
            f"path_alias.to must be ASCII-only for HFSS/ADS: {to_root}"
        )
    if not from_root.exists():
        raise PathSafetyError(f"path_alias.from missing: {from_root}")
    if not to_root.exists():
        raise PathSafetyError(f"path_alias.to missing: {to_root}")
    if not from_root.is_dir() or not to_root.is_dir():
        raise PathSafetyError("path_alias from/to must be directories")
    if from_root.resolve() != to_root.resolve():
        raise PathSafetyError(
            "path_alias.to must resolve to the same directory as path_alias.from "
            "(ASCII junction/symlink required); independent directories are refused"
        )
    return {
        "from": str(from_root),
        "to": str(to_root),
        "resolved": str(from_root.resolve()),
    }


def aedt_api_path(path: Path, path_alias: dict[str, Any] | None) -> str:
    """Map a workspace path to an ASCII spelling for AEDT COM/gRPC.

    ``Path.resolve()`` expands junctions to the real (possibly non-ASCII) target.
    Prefer ``absolute()`` on the validated alias root so Open/Save see ASCII.
    """
    if not path_alias:
        return require_ascii_solver_path(path, role="project")

    validated = validate_path_alias(path_alias)
    from_root = Path(validated["from"]).resolve()
    to_root = Path(validated["to"])
    try:
        rel = path.resolve().relative_to(from_root)
    except ValueError as exc:
        raise PathSafetyError(
            f"path is outside path_alias.from: {path} not under {from_root}"
        ) from exc
    # Keep ASCII spelling; do not resolve the alias root away.
    candidate = str((to_root / rel).absolute())
    return require_ascii_solver_path(candidate, role="project")
