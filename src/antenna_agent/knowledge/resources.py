"""Bundled knowledge sample resources (importlib.resources; no source-tree walk)."""

from __future__ import annotations

import importlib.resources as resources
from pathlib import Path

from antenna_agent.paths import resolve_under_workspace


def bundled_data_root() -> Path | None:
    try:
        root = resources.files("antenna_agent.knowledge").joinpath("data")
    except (ModuleNotFoundError, AttributeError, TypeError):
        return None
    # Traversable may be a path-like in modern Python.
    try:
        path = Path(str(root))
        if path.is_dir():
            return path
    except OSError:
        return None
    return None


def read_bundled_bytes(relative: str) -> bytes | None:
    """Read a file under antenna_agent.knowledge.data without workspace auth."""
    try:
        base = resources.files("antenna_agent.knowledge").joinpath("data")
        target = base.joinpath(*relative.replace("\\", "/").split("/"))
        return target.read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, AttributeError, TypeError, OSError):
        return None


def materialize_bundled_tree(dest_root: Path) -> list[str]:
    """Copy bundled samples into a workspace knowledge config directory."""
    copied: list[str] = []
    root = bundled_data_root()
    if root is None or not root.is_dir():
        # Fallback via read_bundled for known files.
        known = [
            "shared_libraries.json",
            "shared/theory_free_space_wavelength.json",
            "shared/hfss_2026_1_ports.md",
            "shared/pyaedt_modeler_api.md",
            "shared/dipole_example_meta.json",
            "shared/textbook_pending.json",
            "pack_manifest.template.json",
            "shared/theory_microstrip_patch.json",
            "shared/hfss_2026_1_setup_boundaries.md",
            "shared/pyaedt_whitelist_modeling_ops.md",
            "shared/ieee_antenna_terms_reference.md",
            "shared/experience_card_template.json",
        ]
        for rel in known:
            payload = read_bundled_bytes(rel)
            if payload is None:
                continue
            out = resolve_under_workspace(dest_root, rel)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                out.write_bytes(payload)
                copied.append(rel)
        return copied

    for src in root.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(root).as_posix()
        out = resolve_under_workspace(dest_root, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_bytes(src.read_bytes())
            copied.append(rel)
    return copied
