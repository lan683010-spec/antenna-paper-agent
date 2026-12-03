"""Shared bridge↔worker response contract (versioned; one serialize/parse path)."""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = 1

# Top-level keys required for a well-formed read_readonly worker payload.
READ_REQUIRED_KEYS = (
    "protocol_version",
    "ok",
    "hfss_solved",
    "source_unchanged",
    "release",
    "report",
)


def pack_read_readonly_response(report: dict[str, Any]) -> dict[str, Any]:
    """Serialize a readonly adapter report into the shared worker JSON shape."""
    release = report.get("release")
    if not isinstance(release, dict):
        release = {
            "status": "unknown",
            "note": "release record missing from report",
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "operation": "read_readonly",
        "ok": report.get("ok") is True,
        "hfss_solved": False,
        "solve_authorized": False,
        "hfss_opened": bool(report.get("hfss_opened")),
        "read_completed": bool(report.get("read_completed")),
        "read_executed": bool(report.get("read_executed")),
        "source_unchanged": report.get("source_unchanged"),
        "work_copy_unchanged": report.get("work_copy_unchanged"),
        "source_sha256": report.get("source_sha256"),
        "source_sha256_after": report.get("source_sha256_after"),
        "release": release,
        "report": report,
        "error": report.get("error"),
    }


def pack_error_response(
    *,
    error: str,
    exit_hint: int = 2,
    **extra: Any,
) -> dict[str, Any]:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "ok": False,
        "hfss_solved": False,
        "solve_authorized": False,
        "hfss_opened": False,
        "source_unchanged": None,
        "release": {"status": "not_attempted", "reason": "precheck_or_error"},
        "report": None,
        "error": error,
    }
    payload.update(extra)
    payload["_exit_hint"] = exit_hint
    return payload


def validate_worker_payload(
    parsed: Any,
    *,
    operation: str,
    exit_code: int | None,
) -> dict[str, Any]:
    """Validate a parsed worker JSON object against the shared contract.

    Returns a structured verdict. Bridge `status=ok` requires business success,
    not merely exit_code 0 or key presence.
    """
    errors: list[str] = []
    missing: list[str] = []
    if not isinstance(parsed, dict):
        return {
            "contract_ok": False,
            "business_ok": False,
            "bridge_status": "failed",
            "errors": ["worker payload is not an object"],
            "missing_fields": list(READ_REQUIRED_KEYS) if operation == "read_readonly" else ["ok"],
            "aedt_release": {
                "status": "unknown",
                "worker_exit_code": exit_code,
                "note": "worker exit ≠ AEDT process exit proof",
            },
        }

    required = READ_REQUIRED_KEYS if operation == "read_readonly" else ("protocol_version", "ok")
    missing = [key for key in required if key not in parsed]
    if "ok" in parsed and not isinstance(parsed["ok"], bool):
        errors.append("ok must be bool")
    if "protocol_version" in parsed and (
        type(parsed["protocol_version"]) is not int or parsed["protocol_version"] != PROTOCOL_VERSION
    ):
        errors.append("unsupported protocol_version")
    if "operation" in parsed and parsed["operation"] != operation:
        errors.append("worker response operation mismatch")
    if missing or errors:
        return {
            "contract_ok": False, "business_ok": False, "bridge_status": "failed",
            "errors": errors, "missing_fields": missing,
            "aedt_release": {"status": "unknown", "worker_exit_code": exit_code},
        }

    if operation == "ping":
        business_ok = parsed["ok"] and exit_code == 0
        return {
            "contract_ok": not missing,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok and exit_code == 0 else "failed",
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": {"status": "not_applicable", "worker_exit_code": exit_code},
        }

    if operation in {"validate_solve_ready", "query_solve_status", "cancel_solve_owned"}:
        if parsed.get("hfss_solved") is True and operation != "query_solve_status":
            errors.append(f"{operation} must not claim hfss_solved=true")
        if parsed.get("analyze_called") is True:
            errors.append(f"{operation} must not claim analyze_called=true")
        business_ok = parsed["ok"] is True and not missing and not errors and exit_code == 0
        return {
            "contract_ok": not missing and not errors,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok else "failed",
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": parsed.get("release")
            if isinstance(parsed.get("release"), dict)
            else {"status": "not_applicable", "worker_exit_code": exit_code},
        }

    if operation in {"submit_analyze", "export_sparams"}:
        business_ok = (
            parsed["ok"] is True
            and not missing
            and exit_code == 0
            and (
                operation != "submit_analyze"
                or parsed.get("analyze_called") is True
                or parsed.get("ok") is False
            )
        )
        # Failed gated submit is still a valid contract response.
        if parsed.get("ok") is False and not missing:
            business_ok = False
            contract_ok = True
            return {
                "contract_ok": contract_ok,
                "business_ok": False,
                "bridge_status": "failed",
                "errors": errors,
                "missing_fields": missing,
                "aedt_release": parsed.get("release")
                if isinstance(parsed.get("release"), dict)
                else {"status": "not_applicable", "worker_exit_code": exit_code},
            }
        return {
            "contract_ok": not missing and not errors,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok else "failed",
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": parsed.get("release")
            if isinstance(parsed.get("release"), dict)
            else {"status": "not_applicable", "worker_exit_code": exit_code},
        }

    if operation == "build_project":
        for key in (
            "protocol_version", "operation", "status", "ok", "hfss_solved", "pid", "worker_pid",
            "owned_by_this_build", "operations", "created_objects", "saved", "closed",
            "errors", "release", "build_report",
        ):
            if key not in parsed:
                missing.append(key)
        status = parsed.get("status")
        if status not in ("ok", "failed", "refused"):
            errors.append("invalid build status")
        if parsed.get("protocol_version") != PROTOCOL_VERSION or parsed.get("operation") != operation:
            errors.append("invalid build protocol version or operation")
        for key in ("ok", "owned_by_this_build", "saved", "closed"):
            if key in parsed and not isinstance(parsed[key], bool):
                errors.append(f"{key} must be bool")
        for key in ("pid", "worker_pid"):
            if type(parsed.get(key)) is not int or parsed[key] <= 0:
                errors.append(f"{key} must identify a process")
        for key in ("operations", "created_objects"):
            items = parsed.get(key)
            if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
                errors.append(f"{key} must be a list of objects")
        if not isinstance(parsed.get("errors"), list) or parsed.get("hfss_solved") is not False:
            errors.append("invalid build errors or solve marker")
        release = parsed.get("release")
        if not isinstance(release, dict):
            errors.append("release must be an object")
            release = {"status": "unknown"}
        report = parsed.get("build_report")
        if not isinstance(report, dict):
            errors.append("build_report must be an object")
            report = {}
        if status == "ok":
            comparison = report.get("reopen_comparison")
            if not (
                parsed.get("ok") is True and parsed.get("saved") is True and parsed.get("closed") is True
                and report.get("ok") is True and report.get("reopened") is True
                and isinstance(report.get("reopen"), dict)
                and isinstance(comparison, dict) and comparison.get("ok") is True
                and release.get("status") == "succeeded" and exit_code == 0
            ):
                errors.append("build success requires successful save, release, verified reopen and exit")
        elif parsed.get("ok") is not False:
            errors.append("failed or refused build must have ok=false")
        contract_ok = not missing and not errors
        business_ok = contract_ok and status == "ok"
        return {
            "contract_ok": contract_ok,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok else ("refused" if contract_ok and status == "refused" else "failed"),
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": release,
        }

    if operation == "export_farfield":
        if parsed.get("hfss_solved") is True:
            errors.append("export_farfield must not claim hfss_solved=true")
        contract_ok = not missing and not errors
        business_ok = contract_ok and parsed.get("ok") is True and exit_code == 0
        return {
            "contract_ok": contract_ok,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok else "failed",
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": parsed.get("release")
            if isinstance(parsed.get("release"), dict)
            else {"status": "not_applicable", "worker_exit_code": exit_code},
        }

    if operation == "create_setup_and_sweep":
        if parsed.get("hfss_solved") is True:
            errors.append("create_setup_and_sweep must not claim hfss_solved=true")
        business_ok = parsed["ok"] is True and not missing and not errors and exit_code == 0
        if parsed.get("ok") is False and not missing:
            return {
                "contract_ok": True,
                "business_ok": False,
                "bridge_status": "failed",
                "errors": errors,
                "missing_fields": missing,
                "aedt_release": parsed.get("release")
                if isinstance(parsed.get("release"), dict)
                else {"status": "not_applicable", "worker_exit_code": exit_code},
            }
        return {
            "contract_ok": not missing and not errors,
            "business_ok": business_ok,
            "bridge_status": "ok" if business_ok else "failed",
            "errors": errors,
            "missing_fields": missing,
            "aedt_release": parsed.get("release")
            if isinstance(parsed.get("release"), dict)
            else {"status": "not_applicable", "worker_exit_code": exit_code},
        }

    if operation != "read_readonly":
        return {
            "contract_ok": False,
            "business_ok": False,
            "bridge_status": "failed",
            "errors": [f"unsupported operation for contract: {operation}"],
            "missing_fields": [],
            "aedt_release": {"status": "unknown", "worker_exit_code": exit_code},
        }

    version = parsed["protocol_version"]
    if "hfss_solved" in parsed and parsed.get("hfss_solved") is not False:
        errors.append("hfss_solved must be false for readonly bridge")
    if "source_unchanged" in parsed and parsed.get("source_unchanged") is not None:
        if not isinstance(parsed.get("source_unchanged"), bool):
            errors.append("source_unchanged must be bool or null")

    release = parsed.get("release")
    if "release" in parsed and not isinstance(release, dict):
        errors.append("release must be object")
        release = {"status": "unknown", "errors": ["release not an object"]}

    report = parsed.get("report")
    if "report" in parsed and report is not None and not isinstance(report, dict):
        errors.append("report must be object or null")

    # Prefer nested report.release when top-level is sparse, but top-level is required.
    aedt_release: dict[str, Any]
    if isinstance(release, dict):
        aedt_release = dict(release)
    elif isinstance(report, dict) and isinstance(report.get("release"), dict):
        aedt_release = dict(report["release"])
        errors.append("release only present inside report; top-level release required")
    else:
        aedt_release = {
            "status": "unknown",
            "note": "worker exit ≠ AEDT process exit proof",
        }
    aedt_release.setdefault("worker_exit_code", exit_code)

    contract_ok = not missing and not errors

    business_ok = False
    if contract_ok:
        business_ok = (
            parsed.get("ok") is True
            and parsed.get("hfss_solved") is False
            and parsed.get("source_unchanged") is True
            and isinstance(release, dict)
            and release.get("status") == "succeeded"
            and exit_code == 0
        )

    if contract_ok and parsed.get("ok") is True and not business_ok:
        # Partial/failed release or hash drift: keep parsed result, do not claim bridge ok.
        if release and release.get("status") != "succeeded":
            errors.append("business ok rejected: release not succeeded")
        if parsed.get("source_unchanged") is not True:
            errors.append("business ok rejected: source_unchanged is not true")
        if exit_code != 0:
            errors.append("business ok rejected: non-zero worker exit")

    if business_ok:
        bridge_status = "ok"
    elif contract_ok and parsed.get("ok") is False:
        bridge_status = "failed"
    elif contract_ok:
        bridge_status = "failed"
    else:
        bridge_status = "failed"

    return {
        "contract_ok": contract_ok,
        "business_ok": business_ok,
        "bridge_status": bridge_status,
        "errors": errors,
        "missing_fields": missing,
        "aedt_release": aedt_release,
        "protocol_version": version,
    }
