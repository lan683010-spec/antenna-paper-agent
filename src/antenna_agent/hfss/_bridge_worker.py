"""HFSS bridge worker: reads one JSON request from stdin, writes one JSON response.

Whitelist operations only. Does not execute model-supplied code.
Uses the shared protocol module so bridge validation matches worker serialization.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Before any ansys/PyAEDT import: Clash HTTPS_PROXY must not capture localhost gRPC.
from antenna_agent.hfss.bridge import ALLOWED_OPS, PLANNED_EXTENSION_OPS, scrub_pyaedt_proxy_environ

scrub_pyaedt_proxy_environ()

from antenna_agent.hfss.protocol import pack_error_response, pack_read_readonly_response

def _respond(payload: dict[str, Any], code: int | None = None) -> int:
    exit_code = code if code is not None else int(payload.pop("_exit_hint", 0) or 0)
    payload.pop("_exit_hint", None)
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()
    return exit_code


def _make_backend(payload: dict[str, Any]):
    """Select backend. Default live; scripted/sdk_stub for offline protocol tests."""
    mode = _resolve_backend_mode(payload)
    if mode == "scripted":
        from antenna_agent.hfss.scripted import ScriptedHfssBackend

        # Inventory is fixed (or env-listed) — never echo request design_name as proof it exists.
        env_designs = os.environ.get("ANTENNA_AGENT_HFSS_SCRIPTED_DESIGNS")
        if env_designs:
            design_list = [d.strip() for d in env_designs.split(",") if d.strip()]
        else:
            design_list = ["HFSSDesign8", "DipoleDemo"]
        work = payload.get("work_copy")
        if work and not env_designs:
            path = Path(str(work))
            sidecar = path.with_suffix(path.suffix + ".build.json")
            try:
                build = json.loads(sidecar.read_text(encoding="utf-8"))
                if (build.get("owner") == "antenna_agent.scripted_build"
                    and Path(build["project"]) == path and isinstance(build.get("design_name"), str)):
                    design_list = [build["design_name"]]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        requested = str(payload.get("design_name") or design_list[0])
        return ScriptedHfssBackend(design_list=design_list, design_name=requested)
    if mode in {"sdk_stub", "stub", "fake_sdk"}:
        from antenna_agent.hfss.sdk_stub import SdkStubBackend

        requested = str(payload.get("design_name") or "DipoleDemo")
        setups = [str(payload.get("setup_name") or "Setup1")]
        return SdkStubBackend(
            design_name=requested,
            setups_named=setups,
            aedt_version=str(payload.get("aedt_version") or "2024.2"),
        )
    if mode != "live":
        raise ValueError(f"unsupported backend_mode: {mode}")
    from antenna_agent.hfss.live_backend import LivePyaedtBackend

    path_alias = payload.get("path_alias")
    if path_alias is not None and not isinstance(path_alias, dict):
        path_alias = None
    return LivePyaedtBackend(
        workspace=Path(payload["workspace"]) if payload.get("workspace") else None,
        aedt_version=str(payload["aedt_version"]),
        expected_executable=str(payload["expected_executable"]),
        student_version=bool(payload.get("student_version", False)),
        new_desktop=bool(payload.get("new_desktop", True)),
        path_alias=path_alias,
    )


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
    except json.JSONDecodeError as exc:
        return _respond(pack_error_response(error=f"invalid_json: {exc}", exit_hint=2))
    if not isinstance(request, dict):
        return _respond(pack_error_response(error="request must be object", exit_hint=2))
    op = request.get("operation")
    payload = request.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    if not isinstance(op, str) or op not in ALLOWED_OPS:
        planned = isinstance(op, str) and op in PLANNED_EXTENSION_OPS
        reason = "planned_extension_not_implemented" if planned else "unsupported operation"
        return _respond(pack_error_response(error=f"{reason}: {op}", exit_hint=2))
    handler = OP_HANDLERS.get(op)
    if handler is not None:
        return handler(payload)
    if op == "ping":
        return _respond(
            {
                "protocol_version": 1,
                "ok": True,
                "operation": "ping",
                "python": sys.executable,
                "version": sys.version.split()[0],
                "pyaedt_importable": _pyaedt_available(),
                "hfss_solved": False,
            }
        )
    if op == "read_readonly":
        try:
            from antenna_agent.hfss.readonly import read_project_readonly
        except Exception as exc:  # noqa: BLE001
            return _respond(
                pack_error_response(
                    error=f"readonly_unavailable: {type(exc).__name__}: {exc}",
                    exit_hint=3,
                )
            )
        try:
            source = Path(str(payload["source"]))
            work_copy = Path(str(payload["work_copy"]))
        except Exception as exc:  # noqa: BLE001
            return _respond(
                pack_error_response(error=f"invalid_paths: {exc}", exit_hint=2)
            )
        if not source.is_file():
            return _respond(
                pack_error_response(
                    error=f"bridge precheck source missing: {source}",
                    exit_hint=2,
                    source_exists=source.exists(),
                    work_copy_exists=work_copy.is_file(),
                )
            )
        if not work_copy.is_file():
            return _respond(
                pack_error_response(
                    error=f"bridge precheck work_copy missing: {work_copy}",
                    exit_hint=2,
                )
            )
        design_name = str(payload["design_name"])
        non_graphical = bool(payload.get("non_graphical", True))
        expected = payload.get("expected_source_sha256")
        try:
            backend = _make_backend(payload if isinstance(payload, dict) else {})
        except Exception as exc:  # noqa: BLE001
            return _respond(
                pack_error_response(
                    error=f"backend_init_failed: {type(exc).__name__}: {exc}",
                    exit_hint=3,
                )
            )
        report = read_project_readonly(
            backend=backend,
            source=source,
            work_copy=work_copy,
            design_name=design_name,
            non_graphical=non_graphical,
            expected_source_sha256=expected,
        )
        packed = pack_read_readonly_response(report)
        return _respond(packed, 0 if packed.get("ok") else 1)
    if op == "validate_solve_ready":
        # Open work copy via backend inventory — never Analyze, never create design/setup.
        required = ("design_name", "setup_name")
        if _resolve_backend_mode(payload) == "live":
            required += ("aedt_version",)
        missing = [key for key in required if not payload.get(key)]
        work = payload.get("work_copy") if isinstance(payload, dict) else None
        work_path = Path(str(work)) if work else None
        if not work_path or not work_path.is_file():
            return _respond(
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": op,
                    "hfss_solved": False,
                    "analyze_called": False,
                    "model_verified": False,
                    "setup_verified": False,
                    "paths_ok": False,
                    "error": f"work_copy missing: {work}",
                    "release": {"status": "not_attempted"},
                },
                1,
            )
        if missing:
            return _respond(
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": op,
                    "hfss_solved": False,
                    "analyze_called": False,
                    "model_verified": False,
                    "setup_verified": False,
                    "paths_ok": True,
                    "error": f"missing fields: {missing}",
                    "release": {"status": "not_attempted"},
                },
                1,
            )
        # Refuse obvious non-project placeholders (plain text fakes).
        try:
            with work_path.open("rb") as fh:
                head = fh.read(256)
        except OSError as exc:
            return _respond(
                pack_error_response(error=f"work_copy unreadable: {exc}", exit_hint=2)
            )
        textish = head.decode("utf-8", errors="ignore")
        looks_aedt = (
            b"$begin" in head
            or b"Ansoft" in head
            or b"AEDT" in head
            or work_path.suffix.lower() in {".aedt", ".aedtz"}
            and len(head) > 64
            and not textish.strip().startswith("FAKE")
        )
        if textish.strip().startswith("FAKE") or (
            work_path.stat().st_size < 32 and b"$begin" not in head
        ):
            return _respond(
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": op,
                    "hfss_solved": False,
                    "analyze_called": False,
                    "model_verified": False,
                    "setup_verified": False,
                    "paths_ok": True,
                    "error": "work_copy does not look like an AEDT project; refuse schema-echo readiness",
                    "release": {"status": "not_attempted"},
                },
                1,
            )
        design_name = str(payload["design_name"])
        setup_name = str(payload["setup_name"])
        try:
            backend = _make_backend(payload if isinstance(payload, dict) else {})
        except Exception as exc:  # noqa: BLE001
            return _respond(
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": op,
                    "hfss_solved": False,
                    "analyze_called": False,
                    "model_verified": False,
                    "setup_verified": False,
                    "paths_ok": True,
                    "error": f"backend_init_failed: {type(exc).__name__}: {exc}",
                    "release": {"status": "not_attempted"},
                },
                3,
            )
        model_verified = False
        setup_verified = False
        read_errors: list[str] = []
        release: dict[str, Any] = {"status": "not_attempted"}
        try:
            backend.open_project(
                work_copy=str(work_path),
                design_name=design_name,
                non_graphical=bool(payload.get("non_graphical", True)),
            )
            model_verified = True
            # Inventory setups from backend when available.
            read_setups = getattr(backend, "read_setups", None)
            setups = read_setups() if callable(read_setups) else getattr(backend, "setups", None)
            if isinstance(setups, dict):
                names = [
                    str(it.get("name"))
                    for it in (setups.get("items") or [])
                    if isinstance(it, dict)
                ]
                setup_verified = setup_name in names
                if not setup_verified:
                    read_errors.append(
                        f"setup {setup_name!r} not found; available={names}"
                    )
            else:
                read_errors.append("setup inventory unavailable; setup_verified=false")
        except Exception as exc:  # noqa: BLE001
            model_verified = False
            setup_verified = False
            read_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            release = _close_owned(backend)
        if release.get("status") not in {"succeeded", "not_applicable"}:
            read_errors.append("owned session release failed")
        ok = model_verified and setup_verified and not read_errors
        return _respond(
            {
                "protocol_version": 1,
                "ok": ok,
                "operation": op,
                "hfss_solved": False,
                "analyze_called": False,
                "paths_ok": True,
                "model_verified": model_verified,
                "setup_verified": setup_verified,
                "design_name": design_name,
                "setup_name": setup_name,
                "looks_aedt": bool(looks_aedt),
                "errors": read_errors,
                "error": "; ".join(read_errors) if read_errors else None,
                "note": (
                    "validate_solve_ready: opened work copy for inventory; "
                    "Analyze not executed; schema_ok≠ready"
                ),
                "release": release,
            },
            0 if ok else 1,
        )
    return _respond(
        pack_error_response(error=f"unsupported_operation: {op}", exit_hint=2)
    )


def _pyaedt_available() -> bool:
    try:
        import ansys.aedt.core  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _backend_mode(payload: dict[str, Any] | None = None) -> str:
    return str((payload or {}).get("backend_mode") or os.environ.get("ANTENNA_AGENT_HFSS_BACKEND") or "live").strip().lower()


def _resolve_backend_mode(payload: dict[str, Any] | None = None) -> str:
    try:
        return _backend_mode(payload)
    except TypeError:
        return _backend_mode()


def _budget_ok(payload: dict[str, Any]) -> tuple[bool, str | None]:
    """Require finite attempt/time budget; cores alone never authorize Analyze."""
    import math
    import time as _time

    remaining = payload.get("run_budget_remaining")
    max_attempts = payload.get("max_solve_attempts")
    max_wall = payload.get("max_wall_time_minutes")
    max_cores = payload.get("max_cores")
    cumulative = payload.get("cumulative_analyze_count")
    deadline_unix = payload.get("deadline_unix")

    # Attempt budget (counts) — required. max_cores is a resource cap, not a budget.
    has_attempt_budget = False
    if remaining is not None:
        try:
            rem = float(remaining)
        except (TypeError, ValueError):
            return False, "run_budget_remaining invalid"
        if not math.isfinite(rem):
            return False, "run_budget_remaining non-finite"
        has_attempt_budget = True
        if rem <= 0:
            return False, "run_budget_remaining exhausted"
    if max_attempts is not None:
        if isinstance(max_attempts, bool):
            return False, "max_solve_attempts invalid"
        try:
            ma = int(max_attempts)
        except (TypeError, ValueError):
            return False, "max_solve_attempts invalid"
        has_attempt_budget = True
        if ma <= 0:
            return False, "max_solve_attempts exhausted"
        if cumulative is not None:
            if isinstance(cumulative, bool):
                return False, "cumulative_analyze_count invalid"
            try:
                cum = int(cumulative)
            except (TypeError, ValueError):
                return False, "cumulative_analyze_count invalid"
            if cum >= ma:
                return False, "cumulative_analyze_count exhausted max_solve_attempts"

    if max_wall is not None:
        try:
            wall = float(max_wall)
        except (TypeError, ValueError):
            return False, "max_wall_time_minutes invalid"
        if not math.isfinite(wall):
            return False, "max_wall_time_minutes non-finite"
        if wall <= 0:
            return False, "max_wall_time_minutes exhausted"

    if max_cores is not None:
        try:
            cores = int(max_cores)
        except (TypeError, ValueError):
            return False, "max_cores invalid"
        if isinstance(max_cores, bool):
            return False, "max_cores invalid"
        if cores <= 0:
            return False, "max_cores invalid"
        # Intentionally does NOT satisfy attempt-budget requirement.

    if deadline_unix is not None:
        try:
            dl = float(deadline_unix)
        except (TypeError, ValueError):
            return False, "deadline_unix invalid"
        if not math.isfinite(dl):
            return False, "deadline_unix non-finite"
        if _time.time() > dl:
            return False, "deadline_unix passed"

    if not has_attempt_budget:
        return (
            False,
            "numeric attempt budget required (max_solve_attempts or run_budget_remaining); "
            "max_cores alone insufficient",
        )
    if payload.get("execute_analyze") is False:
        return False, "execute_analyze explicitly false"
    return True, None


def _action_ledger_id(action_id: str) -> str:
    return f"action-ledger:{action_id}"


def _ledger_analyze_count(*, work_copy: str | None, setup_name: str) -> int:
    """Count unique analyze *attempts* (not duplicated job index rows)."""
    from antenna_agent.hfss.job_store import _store_dir

    count = 0
    root = _store_dir()
    if not root.is_dir():
        return 0
    for path in root.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        # Only attempt records count toward budget — never job mirror rows.
        if data.get("record_kind") != "analyze_attempt":
            continue
        if not (data.get("analyze_reserved") or data.get("analyze_called")):
            continue
        if setup_name and data.get("setup_name") not in (None, setup_name):
            continue
        if work_copy and data.get("work_copy") not in (None, str(work_copy)):
            continue
        count += 1
    return count


def _filter_analyze_kwargs(backend: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Bind only parameters the backend accepts — never dual-call after side effects."""
    import inspect

    fn = getattr(backend, "analyze_setup", None)
    if fn is None:
        return {"setup_name": kwargs.get("setup_name"), "action_id": kwargs.get("action_id")}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {"setup_name": kwargs.get("setup_name"), "action_id": kwargs.get("action_id")}
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _close_owned(backend: Any) -> dict[str, Any]:
    close = getattr(backend, "close_owned", None) or getattr(backend, "release", None)
    if not callable(close):
        return {"status": "not_applicable"}
    try:
        return dict(close() or {})
    except Exception as exc:  # noqa: BLE001
        return {"status": "unknown", "error": str(exc)}


def _mutation_approval(op: str, payload: dict[str, Any], *, options: dict[str, Any] | None = None) -> dict[str, Any]:
    from antenna_agent.hfss.copy_guard import verify_owned_work_copy
    from antenna_agent.paths import normalize_workspace

    if _resolve_backend_mode(payload) == "live" or payload.get("enforce_approval") is True:
        return _check_work_copy_approval(op, payload, options=options)
    if payload.get("workspace"):
        try:
            root = normalize_workspace(payload["workspace"])
            work = Path(payload.get("work_copy") or payload["work_copy_rel"])
            verify_owned_work_copy(root, work, source_project=payload.get("source_project"))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return {"ok": False, "error_type": "approval_request_invalid", "error": str(exc)}
    return {"ok": True}


def _check_work_copy_approval(
    op: str, payload: dict[str, Any], *, options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from antenna_agent.hfss.request_identity import (
        resolve_work_copy, setup_content_hash, solve_content_hash,
    )
    from antenna_agent.paths import normalize_workspace
    from antenna_agent.security.approval import require_approval

    try:
        workspace = normalize_workspace(payload["workspace"])
        target = payload["target_rel"]
        work = resolve_work_copy(workspace, target)
        declared = payload.get("work_copy") or payload.get("work_copy_rel")
        if not declared or Path(declared).resolve() != work:
            raise ValueError("work_copy differs from the approval target")
        from antenna_agent.hfss.copy_guard import verify_owned_work_copy

        verify_owned_work_copy(workspace, work, source_project=payload.get("source_project"))
        design = payload["design_name"]
        if not isinstance(design, str) or not design.strip():
            raise ValueError("design_name required")
        setup = payload.get("setup_name")
        if options is None and (not isinstance(setup, str) or not setup.strip()):
            raise ValueError("setup_name required")
        digest = (
            setup_content_hash(work, design, options) if options is not None
            else solve_content_hash(work, design, setup)
        )
        if payload.get("content_hash") != digest:
            return {
                "ok": False, "error_type": "approval_hash_mismatch",
                "error": "request content_hash differs from the current work copy and request",
                "content_hash": digest,
            }
        return require_approval(op, workspace=workspace, target=target, content_hash=digest, force_token=True)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return {"ok": False, "error_type": "approval_request_invalid", "error": str(exc)}


def _approval_refusal(
    op: str, approval: dict[str, Any], *, approval_op: str | None = None,
) -> tuple[dict[str, Any], int]:
    return (
        pack_error_response(
            error=approval.get("error") or approval["error_type"],
            operation=op, status="refused", error_type=approval["error_type"],
            approval=approval, analyze_called=False,
            hint=f"Issue an approval with approve --op {approval_op or op}, the workspace-relative target and current content hash.",
        ),
        2,
    )


def _handle_submit_analyze(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    import time as _time

    from antenna_agent.hfss.job_store import load_job, save_job, try_create_job

    if not payload.get("policy_allow_live_analyze") or not payload.get("solve_authorized"):
        return (
            pack_error_response(
                error=(
                    "Analyze gated: require policy_allow_live_analyze and "
                    "solve_authorized in worker payload"
                ),
                exit_hint=2,
            ),
            2,
        )

    approval = _mutation_approval("submit_live_solve", payload)
    if not approval.get("ok"):
        return _approval_refusal("submit_analyze", approval, approval_op="submit_live_solve")

    action_id = str(payload.get("action_id") or "analyze")
    ledger_key = _action_ledger_id(action_id)
    work = payload.get("work_copy") or payload.get("work_copy_rel")
    if work:
        work = Path(work)
        if not work.is_absolute() and payload.get("workspace"):
            work = Path(payload["workspace"]) / work
        work = str(work.resolve())
    setup_name = str(payload.get("setup_name") or "")
    from antenna_agent.hfss.request_identity import solve_content_hash

    digest = payload.get("content_hash") or payload.get("work_copy_sha256")
    if not digest and work and Path(work).is_file():
        digest = solve_content_hash(Path(work), str(payload.get("design_name") or ""), setup_name)
    identity = {
        "work_copy": work, "design_name": payload.get("design_name"), "setup_name": setup_name,
        "backend_mode": _resolve_backend_mode(payload), "request_digest": payload.get("request_digest"),
        "content_hash": digest,
    }

    def identity_refusal():
        return pack_error_response(operation="submit_analyze", error="action_id request identity mismatch",
                                   state="failed", analyze_called=False), 2

    # Trusted idempotency: completed or in-flight reservation for same action.
    prior = load_job(ledger_key)
    if prior is not None and prior.get("request_identity") != identity:
        return identity_refusal()
    if prior and (
        prior.get("analyze_called")
        or prior.get("state") in {"running", "unknown", "reserved"}
    ):
        real_job = prior.get("external_job_id")
        # Never echo the store key as the SDK job id.
        if real_job in (None, "", ledger_key):
            real_job = prior.get("sdk_external_job_id")
        return (
            {
                "protocol_version": 1,
                "ok": bool(prior.get("ok", True)),
                "operation": "submit_analyze",
                "hfss_solved": bool(prior.get("hfss_solved")),
                "analyze_called": bool(prior.get("analyze_called")),
                "state": prior.get("state") or "running",
                "external_job_id": real_job,
                "error": prior.get("error"),
                "errors": list(prior.get("errors") or []),
                "release": prior.get("release") or {"status": "not_attempted"},
                "backend_mode": prior.get("backend_mode"),
                "idempotent_replay": True,
                "note": "worker action ledger replay; Analyze not re-invoked",
                "analyze_kwargs": prior.get("analyze_kwargs"),
                "store_key": ledger_key,
            },
            0 if prior.get("ok", True) else 1,
        )

    ledger_count = _ledger_analyze_count(
        work_copy=str(work) if work else None, setup_name=setup_name
    )
    enriched = dict(payload)
    enriched["cumulative_analyze_count"] = ledger_count

    wall = enriched.get("max_wall_time_minutes")
    if enriched.get("deadline_unix") is None and wall is not None:
        try:
            wall_f = float(wall)
            if math.isfinite(wall_f) and wall_f > 0:
                enriched["deadline_unix"] = _time.time() + wall_f * 60.0
        except (TypeError, ValueError):
            pass

    ok_budget, budget_err = _budget_ok(enriched)
    if not ok_budget:
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "submit_analyze",
                "hfss_solved": False,
                "analyze_called": False,
                "state": "failed",
                "error": budget_err,
                "errors": [budget_err or "budget refused"],
                "cumulative_analyze_count": ledger_count,
            },
            1,
        )

    mode = _resolve_backend_mode(payload)
    if mode not in {"scripted", "sdk_stub", "stub", "fake_sdk"} and not _pyaedt_available():
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "submit_analyze",
                "hfss_solved": False,
                "analyze_called": False,
                "state": "failed",
                "error": "PyAEDT not available in bridge interpreter",
                "errors": ["PyAEDT not available in bridge interpreter"],
            },
            1,
        )

    if not setup_name:
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "submit_analyze",
                "hfss_solved": False,
                "analyze_called": False,
                "state": "failed",
                "error": "setup_name required",
                "errors": ["setup_name required"],
            },
            1,
        )

    # Atomic pre-send reservation — counts toward budget even if process crashes mid-call.
    reserved = try_create_job(
        ledger_key,
        {
            "request_identity": identity,
            "design_name": identity["design_name"],
            "record_kind": "analyze_attempt",
            "analyze_reserved": True,
            "analyze_called": False,
            "ok": False,
            "state": "reserved",
            "hfss_solved": False,
            "action_id": action_id,
            "setup_name": setup_name,
            "work_copy": str(work) if work else None,
            "backend_mode": mode,
            "external_job_id": None,
            "sdk_external_job_id": None,
        },
    )
    if not reserved:
        # Race: another worker reserved/completed — replay path.
        prior2 = load_job(ledger_key) or {}
        if prior2.get("request_identity") != identity:
            return identity_refusal()
        real_job = prior2.get("sdk_external_job_id") or prior2.get("external_job_id")
        if real_job == ledger_key:
            real_job = prior2.get("sdk_external_job_id")
        return (
            {
                "protocol_version": 1,
                "ok": bool(prior2.get("ok", True)),
                "operation": "submit_analyze",
                "hfss_solved": bool(prior2.get("hfss_solved")),
                "analyze_called": bool(prior2.get("analyze_called")),
                "state": prior2.get("state") or "reserved",
                "external_job_id": real_job,
                "idempotent_replay": True,
                "note": "action reservation already present; Analyze not re-invoked",
                "errors": list(prior2.get("errors") or []),
                "store_key": ledger_key,
            },
            0 if prior2.get("ok", True) else 1,
        )

    try:
        backend = _make_backend(payload)
    except Exception as exc:  # noqa: BLE001
        save_job(
            ledger_key,
            {
                "record_kind": "analyze_attempt",
                "analyze_reserved": True,
                "analyze_called": False,
                "ok": False,
                "state": "failed",
                "hfss_solved": False,
                "action_id": action_id,
                "setup_name": setup_name,
                "work_copy": str(work) if work else None,
                "error": f"backend_init_failed: {type(exc).__name__}: {exc}",
                "errors": [f"backend_init_failed: {type(exc).__name__}: {exc}"],
            },
        )
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "submit_analyze",
                "hfss_solved": False,
                "analyze_called": False,
                "state": "failed",
                "error": f"backend_init_failed: {type(exc).__name__}: {exc}",
                "errors": [f"backend_init_failed: {type(exc).__name__}: {exc}"],
            },
            3,
        )

    release: dict[str, Any] = {"status": "not_attempted"}
    analyze_out: dict[str, Any]
    export_out: dict[str, Any] | None = None
    max_cores = enriched.get("max_cores")
    try:
        max_cores_i = int(max_cores) if max_cores is not None else None
    except (TypeError, ValueError):
        max_cores_i = None
    try:
        if work and hasattr(backend, "open_project"):
            work_path = Path(str(work))
            if work_path.is_file():
                backend.open_project(
                    work_copy=str(work_path),
                    design_name=str(payload.get("design_name") or backend.design_name),
                    non_graphical=bool(payload.get("non_graphical", True)),
                )
        raw_kwargs = {
            "setup_name": setup_name,
            "action_id": action_id,
            "max_cores": max_cores_i,
            "deadline_unix": enriched.get("deadline_unix"),
            "max_wall_time_minutes": enriched.get("max_wall_time_minutes"),
        }
        call_kwargs = _filter_analyze_kwargs(backend, raw_kwargs)
        analyze_out = backend.analyze_setup(**call_kwargs)
        # Persist solved project so subsequent hfss-export sessions can read results,
        # and refresh ownership record if AEDT's atomic save replaced the NTFS inode.
        save = getattr(getattr(backend, "_hfss", None), "save_project", None)
        if analyze_out.get("ok") and callable(save):
            try:
                if hasattr(backend, "verify_mutation_target"):
                    backend.verify_mutation_target()
                if save() is not False:
                    analyze_out["saved"] = True
                    if payload.get("workspace") and work:
                        from antenna_agent.hfss.copy_guard import record_owned_work_copy
                        from antenna_agent.paths import normalize_workspace

                        src_proj = Path(str(payload["source_project"])) if payload.get("source_project") else None
                        record_owned_work_copy(normalize_workspace(payload["workspace"]), Path(str(work)), source_project=src_proj)
            except Exception as exc:  # noqa: BLE001
                analyze_out.setdefault("warnings", []).append(f"post_analyze_save: {type(exc).__name__}: {exc}")
        # Same-session export avoids brittle reopen (OpenProject/ExportNetworkData hangs
        # on AEDT 2026.1 with non-ASCII work_copy paths).
        if (
            payload.get("export_after_analyze")
            and analyze_out.get("ok")
            and hasattr(backend, "export_sparams")
        ):
            try:
                export_out = backend.export_sparams(
                    port_order=list(payload.get("port_order") or []) or None,
                    frequencies_ghz=list(payload.get("frequencies_ghz") or []) or None,
                    reference_impedance_ohm=float(
                        payload.get("reference_impedance_ohm") or 50.0
                    ),
                    setup_name=setup_name,
                    sweep_name=str(payload.get("sweep_name") or "Sweep1"),
                )
            except Exception as exc:  # noqa: BLE001
                export_out = {
                    "ok": False,
                    "errors": [f"export_after_analyze {type(exc).__name__}: {exc}"],
                    "source_mode": "live",
                }
    except Exception as exc:  # noqa: BLE001
        analyze_out = {
            "ok": False,
            "analyze_called": False,
            "state": "failed",
            "hfss_solved": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    finally:
        if hasattr(backend, "close_owned"):
            try:
                release = dict(backend.close_owned() or {})
            except Exception as exc:  # noqa: BLE001
                release = {"status": "unknown", "error": str(exc)}
    job_id = analyze_out.get("external_job_id")
    # Reservation already counted; new_count reflects attempts including this one.
    new_count = _ledger_analyze_count(
        work_copy=str(work) if work else None, setup_name=setup_name
    )
    attempt_row = {
        "record_kind": "analyze_attempt",
        "analyze_reserved": True,
        "ok": bool(analyze_out.get("ok")),
        "state": analyze_out.get("state") or "failed",
        "hfss_solved": bool(analyze_out.get("hfss_solved")),
        "analyze_called": bool(analyze_out.get("analyze_called")),
        "external_job_id": job_id,
        "sdk_external_job_id": job_id,
        "error": None
        if analyze_out.get("ok")
        else (analyze_out.get("errors") or ["analyze failed"])[0],
        "errors": list(analyze_out.get("errors") or []),
        "release": release,
        "backend_mode": mode,
        "setup_name": setup_name,
        "work_copy": str(work) if work else None,
        "action_id": action_id,
        "analyze_kwargs": analyze_out.get("analyze_kwargs"),
        "cumulative_analyze_count": new_count,
        "sdk_analyze_accepted": bool(analyze_out.get("ok")),
    }
    save_job(ledger_key, attempt_row)

    if analyze_out.get("ok") and job_id:
        # Job index row: separate from attempt counting.
        save_job(
            str(job_id),
            {
                "request_identity": identity,
                "record_kind": "solve_job",
                "state": analyze_out.get("state") or "running",
                "setup_name": setup_name,
                "design_name": payload.get("design_name"),
                "backend_mode": mode,
                "owned": True,
                "analyze_called": True,
                "port_order": list(payload.get("port_order") or []),
                "frequencies_ghz": list(payload.get("frequencies_ghz") or []),
                "work_copy": str(work) if work else None,
                "aedt_version": payload.get("aedt_version"),
                "sweep_name": payload.get("sweep_name") or "Sweep1",
                "reference_impedance_ohm": payload.get("reference_impedance_ohm"),
                "cumulative_analyze_count": new_count,
                "max_solve_attempts": payload.get("max_solve_attempts"),
                "run_budget_remaining": payload.get("run_budget_remaining"),
                "max_cores": max_cores_i,
                "deadline_unix": enriched.get("deadline_unix"),
                "max_wall_time_minutes": enriched.get("max_wall_time_minutes"),
                "action_id": action_id,
                "action_store_key": ledger_key,
                "external_job_id": job_id,
                "sdk_analyze_accepted": True,
                "sdk_setup_solved_pending": True,
                "analyze_kwargs": analyze_out.get("analyze_kwargs"),
            },
        )

    body = {
        "protocol_version": 1,
        "ok": bool(analyze_out.get("ok")),
        "operation": "submit_analyze",
        "hfss_solved": bool(analyze_out.get("hfss_solved")),
        "analyze_called": bool(analyze_out.get("analyze_called")),
        "state": analyze_out.get("state") or "failed",
        "external_job_id": job_id,
        "error": None if analyze_out.get("ok") else (
            (analyze_out.get("errors") or ["analyze failed"])[0]
        ),
        "errors": list(analyze_out.get("errors") or []),
        "release": release,
        "backend_mode": mode,
        "note": analyze_out.get("note"),
        "analyze_kwargs": analyze_out.get("analyze_kwargs"),
        "cumulative_analyze_count": new_count,
        "budget": analyze_out.get("budget"),
        "store_key": ledger_key,
    }
    if export_out is not None:
        body["export"] = export_out
        # Promote common S11 series onto the analyze body for batch metrics.
        for key in (
            "frequencies_ghz",
            "s11_db",
            "frequencies",
            "s_ri",
            "format",
            "export_method",
            "touchstone_path",
            "note",
        ):
            if key in export_out and key not in body:
                body[key] = export_out.get(key)
    return body, 0 if body["ok"] else 1

def _handle_query_solve(payload: dict[str, Any]) -> dict[str, Any]:
    from antenna_agent.hfss.job_store import load_job, save_job

    job = payload.get("external_job_id")
    rec = load_job(str(job) if job else None)
    if rec is None:
        return {
            "protocol_version": 1,
            "ok": True,
            "operation": "query_solve_status",
            "hfss_solved": False,
            "analyze_called": False,
            "state": "unknown",
            "external_job_id": job,
            "note": "unowned or unknown job; do not blind-resubmit",
            "release": {"status": "not_applicable"},
        }

    work = rec.get("work_copy")
    for key in ("work_copy", "work_copy_rel"):
        if not payload.get(key):
            continue
        requested = Path(payload[key])
        if not requested.is_absolute() and payload.get("workspace"):
            requested = Path(payload["workspace"]) / requested
        if not work or requested.resolve() != Path(work).resolve():
            return pack_error_response(operation="query_solve_status", state="unknown", analyze_called=False,
                                       error="work_copy conflicts with job ledger")
    mode = str(rec.get("backend_mode") or _resolve_backend_mode(payload))
    release: dict[str, Any] = {"status": "not_applicable"}
    if mode == "scripted":
        from antenna_agent.hfss.scripted import ScriptedHfssBackend

        be = ScriptedHfssBackend(design_name=str(rec.get("design_name") or "DipoleDemo"))
        q = be.query_analyze(external_job_id=str(job))
    else:
        # Fresh worker process: reopen owned work copy and query SDK — never invent succeeded.
        work_path = Path(str(work)) if work else None
        if work_path is None or not work_path.is_file():
            q = {
                "ok": True,
                "state": "unknown",
                "hfss_solved": False,
                "analyze_called": False,
                "external_job_id": job,
                "errors": ["work_copy missing for live query reopen"],
                "note": "cannot confirm completion without owned work copy",
            }
        else:
            be = None
            try:
                be = _make_backend(
                    {
                        **payload,
                        "backend_mode": mode,
                        "work_copy": work,
                        "design_name": rec.get("design_name") or payload.get("design_name"),
                        "setup_name": rec.get("setup_name") or payload.get("setup_name"),
                        "aedt_version": rec.get("aedt_version")
                        or payload.get("aedt_version")
                        or "2024.2",
                        "expected_executable": payload.get("expected_executable") or "",
                    }
                )
                be.open_project(
                    work_copy=str(work_path),
                    design_name=str(rec.get("design_name") or payload.get("design_name") or ""),
                    non_graphical=True,
                )
                # sdk_stub has no on-disk solve bit; restore from owned job ledger.
                if rec.get("sdk_analyze_accepted") and hasattr(be, "restore_solved_setups"):
                    be.restore_solved_setups([str(rec.get("setup_name") or "")])
                q = be.query_analyze(
                    external_job_id=str(job),
                    setup_name=str(rec.get("setup_name") or "") or None,
                )
            except Exception as exc:  # noqa: BLE001
                q = {
                    "ok": True,
                    "state": "unknown",
                    "hfss_solved": False,
                    "analyze_called": False,
                    "external_job_id": job,
                    "errors": [f"query reopen {type(exc).__name__}: {exc}"],
                    "note": "reopen/query failed; do not blind-resubmit",
                }

            finally:
                if be is not None:
                    release = _close_owned(be)

    if q.get("state") in {"succeeded", "failed", "cancelled"}:
        rec["state"] = q["state"]
        save_job(str(job), {"state": rec["state"]})

    return {
        "protocol_version": 1,
        "ok": True,
        "operation": "query_solve_status",
        "hfss_solved": bool(q.get("hfss_solved")),
        "analyze_called": False,
        "state": q.get("state") or "unknown",
        "external_job_id": job,
        "convergence": q.get("convergence"),
        "errors": list(q.get("errors") or []),
        "note": q.get("note"),
        "release": release,
        "backend_mode": mode,
    }


def _handle_cancel_solve(payload: dict[str, Any]) -> dict[str, Any]:
    from antenna_agent.hfss.job_store import load_job, save_job

    job = payload.get("external_job_id")
    rec = load_job(str(job) if job else None)
    if rec is None:
        return {
            "protocol_version": 1,
            "ok": True,
            "operation": "cancel_solve_owned",
            "hfss_solved": False,
            "analyze_called": False,
            "cancel_requested": True,
            "actually_cancelled": False,
            "external_job_id": job,
            "note": "unowned job; cancel not confirmed",
            "release": {"status": "not_applicable"},
        }
    mode = str(rec.get("backend_mode") or _resolve_backend_mode(payload))
    actually = False
    if mode == "scripted":
        from antenna_agent.hfss.scripted import ScriptedHfssBackend

        out = ScriptedHfssBackend().cancel_analyze(external_job_id=str(job))
        actually = bool(out.get("actually_cancelled"))
    else:
        # Live cancel requires an owned session; ledger alone is insufficient proof.
        actually = False
    if actually:
        rec["state"] = "cancelled"
        save_job(str(job), {"state": rec["state"]})
    return {
        "protocol_version": 1,
        "ok": True,
        "operation": "cancel_solve_owned",
        "hfss_solved": False,
        "analyze_called": False,
        "cancel_requested": True,
        "actually_cancelled": actually,
        "external_job_id": job,
        "release": {"status": "not_applicable"},
    }


def _handle_export_sparams(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    from antenna_agent.hfss.job_store import load_job

    if not payload.get("policy_allow_live_export"):
        return (
            pack_error_response(
                error="export_sparams gated: policy_allow_live_export required",
                exit_hint=2,
            ),
            2,
        )
    job = payload.get("external_job_id")
    rec = load_job(str(job) if job else None)
    # Allow export when owned job succeeded, or scripted backend with explicit allow.
    mode = _resolve_backend_mode(payload)
    if rec is None and mode != "scripted":
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "export_sparams",
                "hfss_solved": False,
                "analyze_called": False,
                "error": "live export requires a succeeded owned solve; none confirmed",
                "errors": ["live export requires a succeeded owned solve; none confirmed"],
                "source_mode": "live",
            },
            1,
        )
    if rec is not None and str(rec.get("state")) not in {"succeeded", "running"}:
        # running: scripted query promotes; require succeeded for honesty on live.
        if mode != "scripted" or str(rec.get("state")) != "running":
            return (
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": "export_sparams",
                    "hfss_solved": False,
                    "analyze_called": False,
                    "error": f"owned job state={rec.get('state')!r}; refuse export",
                    "errors": [f"owned job state={rec.get('state')!r}; refuse export"],
                    "source_mode": mode,
                },
                1,
            )

    # Promote scripted running→succeeded before export.
    if rec is not None and mode == "scripted" and rec.get("state") == "running":
        from antenna_agent.hfss.job_store import save_job

        rec["state"] = "succeeded"
        save_job(str(job), {"state": rec["state"]})

    # Live/sdk_stub require succeeded (not merely running) before export.
    if mode != "scripted" and rec is not None and str(rec.get("state")) != "succeeded":
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "export_sparams",
                "error": f"owned job state={rec.get('state')!r}; refuse export until succeeded",
                "errors": [
                    f"owned job state={rec.get('state')!r}; refuse export until succeeded"
                ],
                "source_mode": mode,
            },
            1,
        )

    try:
        backend = _make_backend(
            {
                **payload,
                "design_name": (rec or {}).get("design_name") or payload.get("design_name"),
                "setup_name": (rec or {}).get("setup_name") or payload.get("setup_name"),
                "aedt_version": (rec or {}).get("aedt_version")
                or payload.get("aedt_version")
                or "2024.2",
                "expected_executable": payload.get("expected_executable") or "",
            }
        )
    except Exception as exc:  # noqa: BLE001
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "export_sparams",
                "error": f"backend_init_failed: {type(exc).__name__}: {exc}",
                "errors": [f"backend_init_failed: {type(exc).__name__}: {exc}"],
                "source_mode": mode,
            },
            3,
        )

    ports = list(payload.get("port_order") or (rec or {}).get("port_order") or [])
    freqs = list(
        payload.get("frequencies_ghz") or (rec or {}).get("frequencies_ghz") or []
    )
    z0 = float(
        payload.get("reference_impedance_ohm")
        or (rec or {}).get("reference_impedance_ohm")
        or 50.0
    )
    work = payload.get("work_copy") or (rec or {}).get("work_copy")
    release: dict[str, Any] = {"status": "not_attempted"}
    # Fresh process must reopen the owned work copy before export.
    if mode != "scripted":
        work_path = Path(str(work)) if work else None
        if work_path is None or not work_path.is_file():
            return (
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": "export_sparams",
                    "error": "work_copy missing for export reopen",
                    "errors": ["work_copy missing for export reopen"],
                    "source_mode": mode,
                },
                1,
            )
        try:
            backend.open_project(
                work_copy=str(work_path),
                design_name=str(
                    (rec or {}).get("design_name") or payload.get("design_name") or ""
                ),
                non_graphical=True,
            )
            if (rec or {}).get("sdk_analyze_accepted") and hasattr(
                backend, "restore_solved_setups"
            ):
                backend.restore_solved_setups([str((rec or {}).get("setup_name") or "")])
        except Exception as exc:  # noqa: BLE001
            return (
                {
                    "protocol_version": 1,
                    "ok": False,
                    "operation": "export_sparams",
                    "error": f"export reopen failed: {type(exc).__name__}: {exc}",
                    "errors": [f"export reopen failed: {type(exc).__name__}: {exc}"],
                    "source_mode": mode,
                },
                1,
            )

    try:
        exported = backend.export_sparams(
            port_order=ports or None,
            frequencies_ghz=freqs or None,
            reference_impedance_ohm=z0,
            setup_name=str(payload.get("setup_name") or (rec or {}).get("setup_name") or ""),
            sweep_name=str(
                payload.get("sweep_name") or (rec or {}).get("sweep_name") or "Sweep1"
            ),
        )
    except TypeError:
        try:
            exported = backend.export_sparams(
                port_order=ports or None,
                frequencies_ghz=freqs or None,
                reference_impedance_ohm=z0,
                setup_name=str(
                    payload.get("setup_name") or (rec or {}).get("setup_name") or ""
                ),
                sweep_name=str(
                    payload.get("sweep_name") or (rec or {}).get("sweep_name") or "Sweep1"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            exported = {
                "ok": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "source_mode": mode,
            }
    except Exception as exc:  # noqa: BLE001
        exported = {
            "ok": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "source_mode": mode,
        }
    finally:
        if mode != "scripted" and hasattr(backend, "close_owned"):
            try:
                release = dict(backend.close_owned() or {})
            except Exception as exc:  # noqa: BLE001
                release = {"status": "unknown", "error": str(exc)}

    body = {
        "protocol_version": 1,
        "ok": bool(exported.get("ok")),
        "operation": "export_sparams",
        "hfss_solved": bool((rec or {}).get("state") == "succeeded"),
        "analyze_called": False,
        "external_job_id": job,
        "source_mode": exported.get("source_mode") or mode,
        "error": None if exported.get("ok") else (exported.get("errors") or ["export failed"])[0],
        "errors": list(exported.get("errors") or []),
        "release": release,
        "reopened_work_copy": bool(mode != "scripted" and work),
    }
    for key in (
        "format",
        "frequency_unit",
        "phase_available",
        "sweep_completed",
        "single_point_fallback",
        "unique_frequency_count",
        "frequencies",
        "frequencies_ghz",
        "s11_db",
        "port_order",
        "reference_impedance_ohm",
        "s_ri",
        "n_ports",
        "touchstone_path",
        "note",
        "solve_completed",
        "numerically_converged",
        "export_method",
        "setup_name",
        "sweep_name",
        "setup_sweep_name",
        "attempt_errors",
    ):
        if key in exported:
            body[key] = exported[key]
    return body, 0 if body["ok"] else 1


def _handle_export_farfield(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    op = "export_farfield"
    if not payload.get("policy_allow_live_export"):
        return pack_error_response(error=f"{op} gated: policy_allow_live_export required", operation=op), 2

    work = Path(str(payload.get("work_copy") or ""))
    design_name = str(payload.get("design_name") or "")
    setup_name = str(payload.get("setup_name") or "")
    if not work.is_file() or not design_name.strip() or not setup_name.strip():
        return pack_error_response(error="existing work_copy, design_name and setup_name required", operation=op), 2
    try:
        raw_frequency = payload.get("frequency_ghz")
        frequency = float(raw_frequency) if raw_frequency is not None else None
        planes = tuple(float(phi) for phi in payload.get("principal_phi_deg", (0.0, 90.0)))
        if (frequency is not None and (not math.isfinite(frequency) or frequency <= 0)
            or not all(math.isfinite(phi) for phi in planes)):
            raise ValueError("frequency must be positive and all coordinates finite")
    except (TypeError, ValueError) as exc:
        return pack_error_response(error=str(exc), operation=op), 2

    backend = None
    release = {"status": "not_attempted"}
    try:
        backend = _make_backend(payload)
        opened = backend.open_project(work_copy=str(work), design_name=design_name, non_graphical=True)
        if opened.get("actual_design_name") != design_name:
            raise ValueError("opened design does not match requested design")
        read_setups = getattr(backend, "read_setups", None)
        inventory = read_setups() if callable(read_setups) else backend.setups
        names = [item.get("name") for item in inventory.get("items") or []]
        if setup_name not in names:
            raise ValueError(f"setup {setup_name!r} not found; available={names}")
        exported = backend.export_farfield(
            setup_name=setup_name, sweep_name=str(payload.get("sweep_name") or "Sweep1"),
            sphere_name=str(payload.get("sphere_name") or "InfiniteSphere1"),
            frequency_ghz=frequency, principal_phi_deg=planes,
        )
    except Exception as exc:  # noqa: BLE001
        exported = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    finally:
        if backend is not None:
            release = _close_owned(backend)

    errors = list(exported.get("errors") or [])
    if exported.get("ok") and release.get("status") != "succeeded":
        errors.append("owned session release failed")
    ok = exported.get("ok") is True and not errors
    return {
        **exported,
        "protocol_version": 1, "operation": op, "ok": ok, "hfss_solved": False,
        "analyze_called": False, "source_mode": exported.get("source_mode") or _resolve_backend_mode(payload),
        "release": release, "errors": errors, "error": None if ok else next(iter(errors), "export failed"),
    }, 0 if ok else 1


def _check_build_approval(workspace: Path, target: str, digest: str) -> dict[str, Any]:
    from antenna_agent.security.approval import require_approval

    try:
        return require_approval(
            "build_live_project", workspace=workspace, target=target, content_hash=digest, force_token=True,
        )
    except (ValueError, OSError) as exc:
        return {"ok": False, "error_type": "approval_request_invalid", "error": str(exc)}


def _handle_build_project(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Execute the same validated build and reopen workflow in the worker."""
    from antenna_agent.hfss.solver_paths import design_name_allowed
    from antenna_agent.modeling.builder import (
        ScriptedBuildBackend, execute_modeling_plan, resolve_build_target,
    )
    from antenna_agent.paths import PathSafetyError, normalize_workspace

    worker_pid = os.getpid()
    aedt_pid: int | None = None

    def progress(pid: int | None = None) -> None:
        nonlocal aedt_pid
        aedt_pid = pid
        print(json.dumps({
            "_progress": "build_started", "pid": pid or worker_pid,
            "worker_pid": worker_pid, "aedt_pid": aedt_pid,
        }), flush=True)

    def response(error=None, *, status="failed", report=None):
        report = report or {}
        release = report.get("release_after_save") or report.get("release") or {"status": "not_attempted"}
        reopen = report.get("reopen") or {}
        if reopen.get("release", {}).get("status") not in {None, "succeeded"}:
            release = reopen["release"]
        project = report.get("project") or {}
        build_error = report.get("error") or {}
        details = build_error.get("result") or {}
        if error is None and status != "ok":
            error = details.get("error") or build_error.get("message") or build_error.get("type") or "build failed"
        failed_op = report.get("failed_op")
        failed_index = report.get("failed_op_index")
        result = {
            "protocol_version": 1,
            "ok": status == "ok",
            "status": status,
            "operation": "build_project",
            "hfss_solved": False,
            "pid": aedt_pid or worker_pid,
            "worker_pid": worker_pid,
            "aedt_pid": aedt_pid,
            "owned_by_this_build": bool(project.get("owned_by_this_build")) or (
                release.get("closed_owned_session") is True
            ),
            "project_path": project.get("project_path"),
            "design_name": project.get("design_name"),
            "operations": report.get("operations") or [],
            "created_objects": report.get("created_objects") or [],
            "ports": report.get("port_map") or [],
            "boundaries": reopen.get("boundaries") or [],
            "saved": report.get("saved") is True,
            "closed": release.get("status") == "succeeded",
            "errors": [error] if error else [],
            "error": error,
            "release": release,
            "build_report": report,
        }
        if failed_op is not None:
            result["failed_op"] = failed_op
            result["failed_op_index"] = failed_index
        return result, 0 if status == "ok" else 1

    progress()
    workspace = payload.get("workspace")
    project_rel = payload.get("project_rel")
    plan = payload.get("plan")
    design_name = payload.get("design_name")
    for name, value in (("workspace", workspace), ("project_rel", project_rel)):
        if not isinstance(value, str) or not value.strip():
            return response(f"missing field: {name}")
    if not isinstance(plan, dict):
        return response("missing field: plan")
    if not isinstance(design_name, str) or not design_name_allowed(design_name):
        return response("invalid or missing field: design_name")
    if design_name != (plan.get("design_name") or "Design1"):
        return response("design_name differs from the ModelingPlan")

    try:
        root = normalize_workspace(workspace)
        resolve_build_target(root, project_rel)
    except (OSError, PathSafetyError) as exc:
        message = str(exc)
        if message.startswith("refusing to overwrite"):
            return response(message, status="refused")
        return response(f"{type(exc).__name__}: {message}")

    mode = _resolve_backend_mode(payload)
    preflight = None
    if mode == "live" or payload.get("skip_preflight") is not True:
        from antenna_agent.modeling.preflight import preflight_check_modeling_plan

        try:
            preflight = preflight_check_modeling_plan(plan)
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
            preflight = {"ok": False, "errors": [f"invalid modeling plan: {exc}"]}
        if not preflight["ok"]:
            errors = preflight["errors"]
            report = {
                "ok": False,
                "preflight": preflight,
                "release": {"status": "not_attempted", "reason": "preflight_failed"},
                "error": {"type": "preflight_failed", "message": "; ".join(errors)},
            }
            result, code = response(status="refused", report=report)
            result.update(errors=errors, error_type="preflight_failed")
            return result, code

    if mode == "live":
        missing = [name for name in ("aedt_version", "expected_executable") if not payload.get(name)]
        if missing:
            return response("missing field: " + ", ".join(missing))
    if mode == "live" or payload.get("enforce_approval") is True:
        from antenna_agent.modeling.identity import verify_plan_identity

        identity = verify_plan_identity(plan)
        if not identity["ok"]:
            return response(status="refused", report={
                "ok": False, "preflight": preflight,
                "error": {"type": "plan_identity_mismatch", "message": "; ".join(identity["errors"])},
            })
        if payload.get("content_hash", plan["plan_hash"]) != plan["plan_hash"]:
            approval = {"ok": False, "error_type": "approval_hash_mismatch",
                        "error": "request content_hash differs from the ModelingPlan"}
        else:
            approval = _check_build_approval(root, project_rel, plan["plan_hash"])
        if not approval.get("ok"):
            result, code = response(status="refused", report={
                "ok": False, "preflight": preflight,
                "error": {"type": approval["error_type"], "message": approval.get("error") or approval["error_type"]},
            })
            result.update(
                error_type=approval["error_type"], approval=approval,
                hint="Issue a build_live_project approval for the output path and current plan_hash.",
            )
            return result, code
    if mode == "live":
        from antenna_agent.hfss.live_build import LiveBuildBackend

        backend = LiveBuildBackend(
            aedt_version=str(payload["aedt_version"]),
            expected_executable=str(payload["expected_executable"]),
            student_version=bool(payload.get("student_version", False)),
            non_graphical=bool(payload.get("non_graphical", True)),
            path_alias=payload.get("path_alias") if isinstance(payload.get("path_alias"), dict) else None,
            on_session_started=progress,
            workspace=root,
        )
    elif mode in {"scripted", "sdk_stub", "stub", "fake_sdk"}:
        backend = ScriptedBuildBackend()
    else:
        return response(f"unsupported backend_mode: {mode}")

    try:
        if os.environ.get("ANTENNA_AGENT_BRIDGE_ALLOW_TEST_SLEEP") == "1" and payload.get("_test_sleep_seconds"):
            time.sleep(float(payload["_test_sleep_seconds"]))
        if payload.get("deadline_unix") is not None:
            deadline = float(payload["deadline_unix"])
            if not math.isfinite(deadline) or deadline <= time.time():
                return response("deadline_unix invalid or expired before build")
        report = execute_modeling_plan(
            plan, backend=backend, workspace=root, output_rel=project_rel,
            persist_reopen=False,
        )
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        return response(f"{type(exc).__name__}: {exc}")
    report["preflight"] = preflight
    error = report.get("error") or {}
    if error.get("type") == "PathSafetyError" and str(error.get("message")).startswith("refusing to overwrite"):
        return response(str(error["message"]), status="refused", report=report)
    return response(status="ok" if report.get("ok") else "failed", report=report)


def _handle_create_setup_and_sweep(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Open owned work copy, create setup+sweep, save, release."""
    work = payload.get("work_copy") or payload.get("work_copy_rel")
    setup_name = str(payload.get("setup_name") or "Setup1")
    design_name = str(payload.get("design_name") or "")
    if not work or not design_name:
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "create_setup_and_sweep",
                "hfss_solved": False,
                "error": "work_copy and design_name required",
                "errors": ["work_copy and design_name required"],
                "release": {"status": "not_attempted"},
            },
            2,
        )
    from antenna_agent.hfss.request_identity import setup_options

    try:
        options = setup_options(payload)
    except (KeyError, TypeError, ValueError):
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "create_setup_and_sweep",
                "hfss_solved": False,
                "error": "fmin_ghz and fmax_ghz required as floats",
                "errors": ["fmin_ghz and fmax_ghz required as floats"],
                "release": {"status": "not_attempted"},
            },
            2,
        )
    approval = _mutation_approval("create_setup_and_sweep", payload, options=options)
    if not approval.get("ok"):
        return _approval_refusal("create_setup_and_sweep", approval)

    release: dict[str, Any] = {"status": "not_attempted"}
    try:
        backend = _make_backend(payload)
    except Exception as exc:  # noqa: BLE001
        return (
            {
                "protocol_version": 1,
                "ok": False,
                "operation": "create_setup_and_sweep",
                "hfss_solved": False,
                "error": f"backend_init_failed: {type(exc).__name__}: {exc}",
                "errors": [f"backend_init_failed: {type(exc).__name__}: {exc}"],
                "release": release,
            },
            3,
        )
    out: dict[str, Any]
    try:
        if hasattr(backend, "open_project"):
            backend.open_project(
                work_copy=str(work),
                design_name=design_name,
                non_graphical=bool(payload.get("non_graphical", True)),
            )
        if not hasattr(backend, "create_setup_and_sweep"):
            # Scripted/sdk stub: accept as no-op success for offline contract tests.
            out = {
                "ok": True,
                "hfss_solved": False,
                "setup_name": setup_name,
                "sweep_name": str(payload.get("sweep_name") or "Sweep1"),
                "note": "backend lacks create_setup_and_sweep; recorded as scripted ok",
            }
        else:
            out = backend.create_setup_and_sweep(**options)
        # Persist project after setup creation.
        save = getattr(getattr(backend, "_hfss", None), "save_project", None)
        if out.get("ok") and callable(save):
            try:
                if hasattr(backend, "verify_mutation_target"):
                    backend.verify_mutation_target()
                if save() is False:
                    raise RuntimeError("save_project returned False")
                out["saved"] = True
                if payload.get("workspace") and work:
                    from antenna_agent.hfss.copy_guard import record_owned_work_copy
                    from antenna_agent.paths import normalize_workspace

                    src_proj = Path(str(payload["source_project"])) if payload.get("source_project") else None
                    record_owned_work_copy(
                        normalize_workspace(payload["workspace"]),
                        Path(str(work)),
                        source_project=src_proj,
                    )
            except Exception as exc:  # noqa: BLE001
                out["ok"] = False
                out["saved"] = False
                out["save_error"] = f"{type(exc).__name__}: {exc}"
                out.setdefault("errors", []).append(out["save_error"])
    except Exception as exc:  # noqa: BLE001
        out = {
            "ok": False,
            "hfss_solved": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    finally:
        if hasattr(backend, "close_owned"):
            try:
                release = dict(backend.close_owned() or {})
            except Exception as exc:  # noqa: BLE001
                release = {"status": "unknown", "error": str(exc)}
    return (
        {
            "protocol_version": 1,
            "ok": bool(out.get("ok")),
            "operation": "create_setup_and_sweep",
            "hfss_solved": False,
            "setup_name": out.get("setup_name") or setup_name,
            "sweep_name": out.get("sweep_name"),
            "errors": list(out.get("errors") or ([] if out.get("ok") else ["setup failed"])),
            "error": None if out.get("ok") else (out.get("errors") or ["setup failed"])[0],
            "release": release,
            "detail": out,
        },
        0 if out.get("ok") else 1,
    )


def _respond_tuple(outcome: tuple[dict[str, Any], int]) -> int:
    body, code = outcome
    return _respond(body, code)


OP_HANDLERS = {
    "query_solve_status": lambda payload: _respond(_handle_query_solve(payload or {})),
    "cancel_solve_owned": lambda payload: _respond(_handle_cancel_solve(payload or {})),
    "submit_analyze": lambda payload: _respond_tuple(_handle_submit_analyze(payload or {})),
    "export_sparams": lambda payload: _respond_tuple(_handle_export_sparams(payload or {})),
    "export_farfield": lambda payload: _respond_tuple(_handle_export_farfield(payload or {})),
    "build_project": lambda payload: _respond_tuple(_handle_build_project(payload or {})),
    "create_setup_and_sweep": lambda payload: _respond_tuple(
        _handle_create_setup_and_sweep(payload or {})
    ),
}


if __name__ == "__main__":
    raise SystemExit(main())
