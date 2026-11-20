"""Unique package install identity checks (no HFSS / network)."""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import sys
from pathlib import Path
from typing import Any

from antenna_agent import __version__


PACKAGE_NAME = "antenna-agent"
MODULE_NAME = "antenna_agent"


def _site_packages_candidates() -> list[Path]:
    roots: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        path = Path(entry)
        name = path.name.lower()
        if name == "site-packages" or name == "dist-packages":
            roots.append(path)
    return roots


def list_dist_info_dirs() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for root in _site_packages_candidates():
        for path in sorted(root.glob(f"{MODULE_NAME}-*.dist-info")):
            found.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "version_token": path.name[len(MODULE_NAME) + 1 : -len(".dist-info")],
                }
            )
    return found


def check_install_identity(*, expect_version: str | None = None) -> dict[str, Any]:
    """Verify source version, import path, and unique installed metadata agree."""
    expected = expect_version or __version__
    errors: list[str] = []
    warnings: list[str] = []

    spec = importlib.util.find_spec(MODULE_NAME)
    import_file = None
    if spec is None or spec.origin is None:
        errors.append(f"module {MODULE_NAME!r} not importable")
    else:
        import_file = str(Path(spec.origin).resolve())

    dist_infos = list_dist_info_dirs()
    versions = sorted({row["version_token"] for row in dist_infos})
    if len(versions) > 1:
        errors.append(
            "multiple antenna_agent-*.dist-info directories present: "
            + ", ".join(versions)
        )
    elif len(versions) == 0:
        warnings.append("no antenna_agent-*.dist-info found under site-packages")
    elif versions[0] != expected:
        errors.append(
            f"dist-info version {versions[0]!r} != package __version__ {expected!r}"
        )

    meta_version = None
    try:
        meta_version = metadata.version(PACKAGE_NAME)
    except metadata.PackageNotFoundError:
        errors.append(f"importlib.metadata cannot find distribution {PACKAGE_NAME!r}")
    else:
        if meta_version != expected:
            errors.append(
                f"importlib.metadata.version={meta_version!r} != __version__={expected!r}"
            )

    # Editable/.pth pollution diagnosis (do not auto-delete unknown files).
    pth_hits: list[str] = []
    for root in _site_packages_candidates():
        for pattern in ("*antenna*.pth", "__editable__.antenna_agent*.pth"):
            for path in root.glob(pattern):
                pth_hits.append(str(path))
    if pth_hits:
        warnings.append("editable/pth markers present: " + "; ".join(pth_hits))

    ok = not errors and meta_version == expected and __version__ == expected
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "package_name": PACKAGE_NAME,
        "module_version": __version__,
        "expected_version": expected,
        "metadata_version": meta_version,
        "import_file": import_file,
        "dist_info": dist_infos,
        "dist_info_versions": versions,
        "python_executable": sys.executable,
        "sys_path_head": list(sys.path[:8]),
        "errors": errors,
        "warnings": warnings,
        "evidence_verified": False,
        "hfss_executed": False,
        "solve_authorized": False,
        "model_api_executed": False,
        "note": (
            "Unique dist-info + matching metadata/import version required. "
            "File hashes alone do not prove install identity."
        ),
    }
