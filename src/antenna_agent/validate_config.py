"""Declaration-only case configuration validation."""

from __future__ import annotations

import math
from pathlib import Path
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

ALLOWED_UNITS = frozenset({"m", "mm", "um"})
ALLOWED_MODES = frozenset({"live", "replay", "mock"})
ALLOWED_SOURCE_STATUS = frozenset(
    {"paper_explicit", "inferred", "conflict", "missing", "verified"}
)
UNRESOLVED_SOURCE_STATUS = frozenset({"inferred", "conflict", "missing"})

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_NEEDS_EVIDENCE = 3


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    if type(value) is bool:
        return False
    if type(value) is int:
        return True
    if type(value) is float:
        return math.isfinite(value)
    return False


def validate_config_data(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a loaded config object. Pure function; no I/O."""
    errors: list[str] = []
    missing_evidence: list[str] = []

    case_id: str | None = None
    mode: str | None = None
    port_count: int | None = None
    design_name: str | None = None
    geometry_verified: bool | None = None

    version = data.get("schema_version", _MISSING)
    if version is _MISSING:
        errors.append("schema_version is required")
    elif type(version) is not int or version != 1:
        errors.append("schema_version must be integer 1")

    raw_case = data.get("case_id", _MISSING)
    if raw_case is _MISSING:
        errors.append("case_id is required")
    elif not isinstance(raw_case, str) or not raw_case.strip():
        errors.append("case_id must be a non-empty string")
    else:
        case_id = raw_case

    raw_design = data.get("design_name", _MISSING)
    if raw_design is _MISSING:
        errors.append("design_name is required")
    elif not isinstance(raw_design, str) or not raw_design.strip():
        errors.append("design_name must be a non-empty string")
    else:
        design_name = raw_design

    raw_ports = data.get("port_count", _MISSING)
    if raw_ports is _MISSING:
        errors.append("port_count is required")
    elif not _is_strict_int(raw_ports) or raw_ports < 1:
        errors.append("port_count must be a positive integer (bool not allowed)")
    else:
        port_count = raw_ports

    raw_mode = data.get("mode", _MISSING)
    if raw_mode is _MISSING:
        errors.append("mode is required")
    elif not isinstance(raw_mode, str) or raw_mode not in ALLOWED_MODES:
        errors.append("mode must be one of: live, replay, mock")
    else:
        mode = raw_mode

    raw_geom = data.get("geometry_verified", _MISSING)
    if raw_geom is _MISSING:
        errors.append("geometry_verified is required")
    elif type(raw_geom) is not bool:
        errors.append("geometry_verified must be a boolean")
    else:
        geometry_verified = raw_geom
        if raw_geom is False:
            missing_evidence.append(
                "geometry_verified=false requires geometry evidence"
            )

    # Authorization flags in config must never authorize solving.
    if data.get("approved") is True or data.get("solve_authorized") is True:
        # Record awareness but keep solve_authorized false in report.
        pass

    params = data.get("parameters", _MISSING)
    if params is _MISSING:
        errors.append("parameters is required")
    elif not isinstance(params, list) or len(params) == 0:
        errors.append("parameters must be a non-empty list")
    else:
        _validate_parameters(params, errors, missing_evidence)

    if errors:
        status = "invalid"
    elif missing_evidence:
        status = "needs_evidence"
    else:
        status = "valid"

    return {
        "status": status,
        "case_id": case_id,
        "design_name": design_name,
        "port_count": port_count,
        "mode": mode,
        "geometry_verified": geometry_verified,
        "errors": errors,
        "missing_evidence": missing_evidence,
        "evidence_verified": False,
        "validation_scope": "declarations_only",
        "solve_authorized": False,
        "hfss_executed": False,
        "structural_valid": len(errors) == 0,
        "evidence_ready": len(errors) == 0 and len(missing_evidence) == 0,
    }


_MISSING = object()


def _validate_parameters(
    params: list[Any],
    errors: list[str],
    missing_evidence: list[str],
) -> None:
    seen_names: set[str] = set()
    for index, item in enumerate(params):
        prefix = f"parameters[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object")
            continue

        name = item.get("name", _MISSING)
        if name is _MISSING or not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}.name must be a non-empty string")
            name_key = None
        else:
            name_key = name
            if name in seen_names:
                errors.append(f"duplicate parameter name: {name!r}")
            seen_names.add(name)

        raw_expression = item.get("raw_expression", _MISSING)
        if raw_expression is _MISSING or not isinstance(raw_expression, str):
            errors.append(f"{prefix}.raw_expression must be a string")

        if "value" not in item:
            errors.append(f"{prefix}.value is required (use null if unknown)")
            value = _MISSING
        else:
            value = item.get("value")
            if value is None:
                label = name_key or prefix
                missing_evidence.append(
                    f"parameter {label!r} has null value and needs evidence"
                )
            elif not _is_finite_number(value):
                errors.append(
                    f"{prefix}.value must be a finite number or null "
                    "(bool/NaN/Infinity not allowed)"
                )

        unit = item.get("unit", _MISSING)
        if unit is _MISSING or not isinstance(unit, str):
            errors.append(f"{prefix}.unit must be a string")
        elif unit not in ALLOWED_UNITS:
            errors.append(
                f"{prefix}.unit {unit!r} is not allowed; use one of m, mm, um"
            )

        source_status = item.get("source_status", _MISSING)
        if source_status is _MISSING or not isinstance(source_status, str):
            errors.append(f"{prefix}.source_status must be a string")
        elif source_status not in ALLOWED_SOURCE_STATUS:
            errors.append(f"{prefix}.source_status {source_status!r} is invalid")
        elif source_status in UNRESOLVED_SOURCE_STATUS:
            label = name_key or prefix
            if source_status == "inferred":
                missing_evidence.append(
                    f"parameter {label!r} is inferred and requires assumption review"
                )
            else:
                missing_evidence.append(
                    f"parameter {label!r} source_status={source_status} needs evidence"
                )

        evidence_ids = item.get("evidence_ids", _MISSING)
        if evidence_ids is _MISSING:
            errors.append(f"{prefix}.evidence_ids is required")
        elif not isinstance(evidence_ids, list):
            errors.append(f"{prefix}.evidence_ids must be a list")
        else:
            bad_entry = False
            for eid_index, eid in enumerate(evidence_ids):
                if not isinstance(eid, str) or not eid.strip():
                    errors.append(
                        f"{prefix}.evidence_ids[{eid_index}] must be a non-empty string"
                    )
                    bad_entry = True
            if not bad_entry and len(evidence_ids) == 0:
                label = name_key or prefix
                missing_evidence.append(
                    f"parameter {label!r} has empty evidence_ids"
                )


def run_validate_config(
    config: str | Path,
    workspace: str | Path | None = None,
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
        report = _error_report([str(exc)])
        return report, EXIT_INVALID

    try:
        config_path = resolve_under_workspace(ws, config)
    except PathSafetyError as exc:
        report = _error_report([str(exc)], workspace=str(ws))
        return report, EXIT_INVALID

    try:
        data = load_json_object(config_path)
    except JsonLoadError as exc:
        report = _error_report([str(exc)], workspace=str(ws))
        return report, EXIT_INVALID

    report = validate_config_data(data)
    report["workspace"] = str(ws)
    report["config_path"] = str(config_path)

    if output is not None:
        try:
            out_path = resolve_output_path(ws, output)
            refuse_input_as_output(out_path, config_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report_to_save = {**report, "report_path": str(out_path.resolve())}
            write_new_report_file(out_path, report_to_save)
            report = report_to_save
        except PathSafetyError as exc:
            report = {
                **report,
                "status": "invalid",
                "errors": [*report["errors"], str(exc)],
                "structural_valid": False,
                "evidence_ready": False,
            }
            return report, EXIT_INVALID

    if report["status"] == "invalid":
        return report, EXIT_INVALID
    if report["status"] == "needs_evidence":
        return report, EXIT_NEEDS_EVIDENCE
    return report, EXIT_OK


def _error_report(
    errors: list[str],
    workspace: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "invalid",
        "case_id": None,
        "design_name": None,
        "port_count": None,
        "mode": None,
        "geometry_verified": None,
        "errors": errors,
        "missing_evidence": [],
        "evidence_verified": False,
        "validation_scope": "declarations_only",
        "solve_authorized": False,
        "hfss_executed": False,
        "structural_valid": False,
        "evidence_ready": False,
        "workspace": workspace,
    }
