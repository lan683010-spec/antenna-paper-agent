"""Local file inventory (declared paths only; no recursive scan)."""

from __future__ import annotations

from pathlib import Path

from antenna_agent.hashing import sha256_file as _sha256_file
from typing import Any

from antenna_agent.json_util import JsonLoadError, load_json_object
from antenna_agent.paths import (
    PathSafetyError,
    WorkspaceConfigError,
    normalize_workspace,
    refuse_input_as_output,
    resolve_configured_workspace,
    resolve_output_path,
    resolve_under_workspace,
)
from antenna_agent.report_io import write_new_report_file

DEFAULT_RELATIVE_FILE = "config/examples/config.example.json"
EVIDENCE_TYPE = "local_file_inventory"

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_MISSING = 3


def sha256_file(path: Path) -> str:
    return _sha256_file(path)


def parse_manifest(data: dict[str, Any]) -> list[str]:
    version = data.get("schema_version")
    if type(version) is not int or isinstance(version, bool) or version != 1:
        raise ValueError("manifest schema_version must be integer 1")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest files must be a non-empty list")
    result: list[str] = []
    for item in files:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("manifest files entries must be non-empty strings")
        result.append(item)
    return result


def listed_files_for_inventory(
    workspace: Path,
    manifest_path: Path | None,
) -> tuple[list[str], list[str]]:
    """Return (relative paths to inspect, errors)."""
    errors: list[str] = []
    if manifest_path is None:
        return [DEFAULT_RELATIVE_FILE], errors
    try:
        data = load_json_object(manifest_path)
        return parse_manifest(data), errors
    except (JsonLoadError, ValueError) as exc:
        errors.append(str(exc))
        return [], errors


def build_inventory_report(
    workspace: Path,
    relative_files: list[str],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    path_errors: list[str] = []

    for rel in relative_files:
        try:
            absolute = resolve_under_workspace(workspace, rel)
        except PathSafetyError as exc:
            path_errors.append(str(exc))
            continue

        try:
            rel_key = absolute.relative_to(workspace).as_posix()
        except ValueError:
            rel_key = rel.replace("\\", "/")

        if not absolute.is_file():
            missing.append(rel_key)
            entries.append(
                {
                    "path": rel_key,
                    "exists": False,
                    "sha256": None,
                }
            )
            continue

        entries.append(
            {
                "path": rel_key,
                "exists": True,
                "sha256": sha256_file(absolute),
            }
        )

    complete = not missing and not path_errors
    return {
        "evidence_type": EVIDENCE_TYPE,
        "workspace": str(workspace),
        "files": entries,
        "missing": missing,
        "errors": path_errors,
        "complete": complete,
        "evidence_verified": False,
        "hfss_executed": False,
        "solve_authorized": False,
    }


def run_inventory(
    workspace: str | Path | None = None,
    manifest: str | Path | None = None,
    output: str | Path | None = None,
    *,
    use_env: bool = True,
) -> tuple[dict[str, Any], int]:
    try:
        if workspace is not None:
            ws = normalize_workspace(workspace)
        elif use_env:
            ws = resolve_configured_workspace(None)
        else:
            raise WorkspaceConfigError(
                "workspace not configured: pass workspace=... explicitly"
            )
    except (PathSafetyError, WorkspaceConfigError) as exc:
        report = {
            "evidence_type": EVIDENCE_TYPE,
            "workspace": None,
            "files": [],
            "missing": [],
            "errors": [str(exc)],
            "complete": False,
            "evidence_verified": False,
            "hfss_executed": False,
            "solve_authorized": False,
        }
        return report, EXIT_INVALID

    manifest_path: Path | None = None
    request_errors: list[str] = []

    if manifest is not None:
        try:
            manifest_path = resolve_under_workspace(ws, manifest)
        except PathSafetyError as exc:
            request_errors.append(str(exc))

    if request_errors:
        report = {
            "evidence_type": EVIDENCE_TYPE,
            "workspace": str(ws),
            "files": [],
            "missing": [],
            "errors": request_errors,
            "complete": False,
            "evidence_verified": False,
            "hfss_executed": False,
            "solve_authorized": False,
        }
        return report, EXIT_INVALID

    relative_files, parse_errors = listed_files_for_inventory(ws, manifest_path)
    if parse_errors:
        report = {
            "evidence_type": EVIDENCE_TYPE,
            "workspace": str(ws),
            "files": [],
            "missing": [],
            "errors": parse_errors,
            "complete": False,
            "evidence_verified": False,
            "hfss_executed": False,
            "solve_authorized": False,
        }
        return report, EXIT_INVALID

    report = build_inventory_report(ws, relative_files)

    if output is not None:
        try:
            out_path = resolve_output_path(ws, output)
            registered_inputs = _registered_input_paths(
                ws, relative_files, manifest_path
            )
            refuse_input_as_output(out_path, *registered_inputs)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report_to_save = {**report, "report_path": str(out_path.resolve())}
            write_new_report_file(out_path, report_to_save)
            report = report_to_save
        except PathSafetyError as exc:
            report = {
                **report,
                "errors": [*report.get("errors", []), str(exc)],
                "complete": False,
            }
            return report, EXIT_INVALID

    if report["errors"]:
        return report, EXIT_INVALID
    if report["missing"]:
        return report, EXIT_MISSING
    return report, EXIT_OK


def _registered_input_paths(
    workspace: Path,
    relative_files: list[str],
    manifest_path: Path | None,
) -> list[Path]:
    """All registered inputs, including listed files that do not exist yet."""
    inputs: list[Path] = []
    if manifest_path is not None:
        inputs.append(manifest_path)
    for rel in relative_files:
        try:
            inputs.append(resolve_under_workspace(workspace, rel))
        except PathSafetyError:
            continue
    return inputs
