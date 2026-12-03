"""Prepare / submit / query / export with durable RunRecord + action idempotency."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_file, sha256_json, sha256_text
import uuid
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import refuse_registered_inputs, write_new_json_file
from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.records import (
    load_run_record,
    new_run_record,
    run_record_rel,
    run_transaction,
    save_run_record,
)
from antenna_agent.solve.scripted import ScriptedSolveBackend
from antenna_agent.solve.spec import build_solve_spec, solve_spec_digest


def _backend_for(spec: dict[str, Any], backend: Any | None) -> Any:
    if backend is not None:
        return backend
    mode = spec.get("mode") or "scripted"
    if mode == "live":
        return LiveSolveAdapter()
    return ScriptedSolveBackend()


def _action_key(kind: str, spec_hash: str, run_id: str) -> str:
    raw = f"{kind}|{spec_hash}|{run_id}"
    return "act_" + sha256_text(raw)[:20]


def canonical_export_body_hash(payload: dict[str, Any]) -> str:
    """Hash export body excluding claimed ``data_hash`` (never trust the file field)."""
    body = {k: v for k, v in payload.items() if k != "data_hash"}
    return sha256_json(body, compact=False)


def prepare_solve_run(
    workspace: Path,
    *,
    case_id: str,
    run_id: str | None = None,
    thread_id: str | None = None,
    plan_hash: str | None = None,
    dependency_hash: str | None = None,
    dependency_snapshot: dict[str, Any] | None = None,
    work_copy_rel: str | None = None,
    design_name: str | None = None,
    setup_name: str | None = None,
    sweep_name: str | None = None,
    variation: str | None = None,
    port_order: list[str] | None = None,
    reference_impedance_ohm: float | None = 50.0,
    frequencies_ghz: list[float] | None = None,
    band_ghz: list[float] | tuple[float, float] | None = None,
    output_rel: str | None = None,
    mode: str = "scripted",
    aedt_version: str | None = None,
    solve_authorized: bool = False,
    max_solve_attempts: int = 1,
    backend: Any | None = None,
    require_dependency_current: bool = False,
    knowledge_allow_shared: bool | None = None,
    knowledge_allowed_libraries: list[str] | None = None,
) -> dict[str, Any]:
    """Freeze SolveSpec and persist a prepared RunRecord before any submit."""
    rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
    work_hash = None
    if work_copy_rel:
        path = resolve_under_workspace(workspace, work_copy_rel)
        if path.is_file():
            work_hash = sha256_file(path)

    if require_dependency_current and dependency_snapshot is not None:
        from antenna_agent.modeling.dependency_resolve import resolve_live_dependency_blocks

        resolved = resolve_live_dependency_blocks(
            workspace,
            dependency_snapshot,
            case_id=case_id,
            knowledge_allow_shared=knowledge_allow_shared,
            knowledge_allowed_libraries=knowledge_allowed_libraries,
        )
        if not resolved.get("ok"):
            return {
                "ok": False,
                "error": "dependency not current; refuse solve prepare",
                "dependency_resolve": resolved,
                "solve_authorized": False,
            }

    try:
        spec = build_solve_spec(
            case_id=case_id,
            run_id=rid,
            plan_hash=plan_hash,
            dependency_hash=dependency_hash
            or (dependency_snapshot or {}).get("dependency_hash"),
            work_copy_rel=work_copy_rel,
            work_copy_sha256=work_hash,
            design_name=design_name,
            setup_name=setup_name,
            sweep_name=sweep_name,
            variation=variation,
            port_order=port_order,
            reference_impedance_ohm=reference_impedance_ohm,
            frequencies_ghz=frequencies_ghz,
            band_ghz=band_ghz,
            output_rel=output_rel
            or f"reports/development/solve_runs/{case_id}/{rid}_sparam.json",
            mode=mode,
            aedt_version=aedt_version,
            max_solve_attempts=max_solve_attempts,
            solve_authorized=solve_authorized,
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "solve_authorized": False}

    if solve_spec_digest(spec) != spec["spec_hash"]:
        return {"ok": False, "error": "spec_hash self-check failed"}

    existing = load_run_record(workspace, case_id=case_id, run_id=rid)
    if existing is not None:
        if existing.get("spec_hash") == spec["spec_hash"]:
            return {
                "ok": True,
                "reused": True,
                "run_record": existing,
                "spec": existing.get("spec"),
                "action_id": existing.get("action_id"),
            }
        return {
            "ok": False,
            "error": (
                "run_id exists with different spec_hash; "
                "parameter/plan/dependency change requires a new run_id"
            ),
            "existing_spec_hash": existing.get("spec_hash"),
            "new_spec_hash": spec["spec_hash"],
        }

    action_id = _action_key("prepare_submit", spec["spec_hash"], rid)
    record = new_run_record(
        case_id=case_id,
        run_id=rid,
        thread_id=thread_id,
        spec=spec,
        action_id=action_id,
    )
    be = _backend_for(spec, backend)
    ready = be.validate_ready(spec)
    if not ready.get("ok"):
        record["state"] = "failed"
        record["errors"] = list(ready.get("errors") or [])
        rel = save_run_record(workspace, record)
        return {
            "ok": False,
            "run_rel": rel,
            "run_record": record,
            "spec": spec,
            "errors": record["errors"],
        }
    rel = save_run_record(workspace, record)
    return {
        "ok": True,
        "reused": False,
        "run_rel": rel,
        "run_record": record,
        "spec": spec,
        "action_id": action_id,
    }


def submit_solve_run(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    backend: Any | None = None,
    allow_live_analyze: bool = False,
) -> dict[str, Any]:
    """
    Idempotent submit under one exclusive transaction:

    read → decide → reserve attempt → persist → call backend.

    Every prior attempt counts toward ``max_solve_attempts`` (including failed).
    After the submit boundary is crossed, exceptions become ``unknown`` (no blind retry).
    """
    with run_transaction(workspace, case_id, run_id):
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
        if record is None:
            return {"ok": False, "error": "run record missing; prepare first"}
        record = dict(record)
        side = dict(record.get("side_effects") or {})
        record["side_effects"] = side
        spec = record.get("spec") or {}
        state = record.get("state")
        max_attempts = int(spec.get("max_solve_attempts") or 1)
        attempts = int(record.get("submit_attempts") or 0)

        if state in {"running", "succeeded"}:
            return {
                "ok": True,
                "idempotent_skip": True,
                "state": state,
                "run_record": record,
                "note": "already submitted; refuse duplicate Analyze/submit",
            }
        if state == "unknown":
            return {
                "ok": False,
                "error": "state is unknown; reconcile before any resubmit",
                "run_record": record,
            }
        if state == "submitting":
            # Stale submitting means boundary may have been crossed; never treat as soft retry.
            record["state"] = "unknown"
            record["status_detail"] = "stale_submitting_mapped_to_unknown"
            save_run_record(workspace, record, already_locked=True)
            return {
                "ok": False,
                "error": "state was submitting; marked unknown — reconcile before resubmit",
                "run_record": record,
            }
        if state == "cancelled" and record.get("actually_cancelled"):
            return {"ok": False, "error": "run already cancelled", "run_record": record}
        # Budget applies to every real attempt, including failed / prepared-after-fail.
        if attempts >= max_attempts:
            return {
                "ok": False,
                "error": "max_solve_attempts exhausted",
                "run_record": record,
                "submit_attempts": attempts,
                "max_solve_attempts": max_attempts,
            }
        if state not in {"prepared", "failed", "cancel_requested"}:
            return {
                "ok": False,
                "error": f"state_not_submittable:{state}",
                "run_record": record,
            }

        # Recompute frozen Spec identity — refuse tampered body with stale hash.
        if not isinstance(spec, dict):
            return {"ok": False, "error": "spec missing or not an object", "run_record": record}
        recomputed = solve_spec_digest(spec)
        claimed = record.get("spec_hash") or spec.get("spec_hash")
        if claimed != recomputed:
            return {
                "ok": False,
                "error": "spec_hash mismatch: record/spec body tampered; refuse submit",
                "claimed_spec_hash": claimed,
                "recomputed_spec_hash": recomputed,
                "run_record": record,
            }
        expected_action = _action_key("prepare_submit", str(claimed), run_id)
        if record.get("action_id") and record.get("action_id") != expected_action:
            return {
                "ok": False,
                "error": "action_id mismatch with frozen spec_hash/run_id",
                "run_record": record,
            }
        # Work-copy currency when pinned at prepare time.
        # Missing / replaced / hash-mismatched required copies refuse BEFORE backend.
        work_rel = spec.get("work_copy_rel")
        expected_wc = spec.get("work_copy_sha256")
        if work_rel and expected_wc:
            try:
                wc_path = resolve_under_workspace(workspace, str(work_rel))
                if not wc_path.is_file():
                    return {
                        "ok": False,
                        "error": (
                            "work_copy missing since prepare; refuse submit "
                            "(required input not present)"
                        ),
                        "work_copy_rel": work_rel,
                        "run_record": record,
                    }
                now = sha256_file(wc_path)
                if now != expected_wc:
                    return {
                        "ok": False,
                        "error": "work_copy_sha256 changed since prepare; refuse submit",
                        "run_record": record,
                    }
            except PathSafetyError as exc:
                return {
                    "ok": False,
                    "error": f"work_copy path unsafe: {exc}",
                    "run_record": record,
                }
        elif work_rel and not expected_wc:
            # Rel declared but never hashed at prepare — still require file presence.
            try:
                wc_path = resolve_under_workspace(workspace, str(work_rel))
                if not wc_path.is_file():
                    return {
                        "ok": False,
                        "error": "work_copy_rel declared but file missing; refuse submit",
                        "run_record": record,
                    }
            except PathSafetyError as exc:
                return {
                    "ok": False,
                    "error": f"work_copy path unsafe: {exc}",
                    "run_record": record,
                }

        if str(spec.get("mode") or "") == "live":
            if not allow_live_analyze:
                return {
                    "ok": False,
                    "error": "allow_live_analyze required for live submit",
                    "error_type": "unauthorized",
                    "run_record": record,
                }
            if not bool(spec.get("solve_authorized")):
                return {
                    "ok": False,
                    "error": "solve_authorized required for live submit",
                    "error_type": "unauthorized",
                    "run_record": record,
                }
            from antenna_agent.security.approval import require_approval

            target = run_record_rel(case_id, run_id)
            digest = str(claimed)
            bridge_submit = isinstance(backend, LiveSolveAdapter) or backend is None
            if bridge_submit:
                from antenna_agent.hfss.request_identity import solve_content_hash

                if not work_rel:
                    return {"ok": False, "error": "work_copy_rel required", "run_record": record}
                target = str(work_rel)
                digest = solve_content_hash(wc_path, spec["design_name"], spec["setup_name"])
            appr = require_approval(
                "submit_live_solve",
                workspace=workspace,
                target=target,
                content_hash=digest, consume=not bridge_submit, force_token=True,
            )
            if not appr.get("ok"):
                return {"ok": False, **appr, "run_record": record}

        # Reserve under lock before any backend call.
        record["state"] = "submitting"
        record["submit_attempts"] = attempts + 1
        side["submit_boundary_crossed"] = True
        record["side_effects"] = side
        try:
            save_run_record(workspace, record, already_locked=True)
        except Exception as exc:  # noqa: BLE001 — refuse backend if pre-submit persist fails
            return {
                "ok": False,
                "error": f"pre_submit_persist_failed:{type(exc).__name__}:{exc}",
                "run_record": record,
            }

        be = _backend_for(spec, backend)
        try:
            result = be.submit(spec, action_id=str(record.get("action_id")))
        except Exception as exc:  # noqa: BLE001 — boundary crossed; mark unknown
            record = load_run_record(workspace, case_id=case_id, run_id=run_id) or record
            record = dict(record)
            record["state"] = "unknown"
            record["status_detail"] = {
                "phase": "submit",
                "error": str(exc),
                "type": type(exc).__name__,
                "note": "exception after submit boundary; reconcile before retry",
            }
            errs = list(record.get("errors") or [])
            errs.append({"phase": "submit", "error": str(exc), "type": type(exc).__name__})
            record["errors"] = errs
            save_run_record(workspace, record, already_locked=True)
            return {
                "ok": False,
                "state": "unknown",
                "error": "submit_exception_after_boundary",
                "run_record": record,
            }

        record = load_run_record(workspace, case_id=case_id, run_id=run_id) or record
        record = dict(record)
        side = dict(record.get("side_effects") or {})
        new_state = str(result.get("state") or "unknown")
        if new_state not in {
            "running",
            "succeeded",
            "failed",
            "unknown",
            "cancelled",
        }:
            # Never leave durable ``submitting`` after backend returns.
            new_state = "unknown"
            record["status_detail"] = {
                "backend_state": result.get("state"),
                "mapped_to": "unknown",
            }
        record["state"] = new_state
        record["status_detail"] = result
        record["errors"] = list(result.get("errors") or [])
        record["mode_executed"] = spec.get("mode")
        if result.get("external_job_id"):
            side["external_job_id"] = result["external_job_id"]
            side["analyze_submitted"] = new_state in {"running", "succeeded"}
        record["side_effects"] = side
        try:
            save_run_record(workspace, record, already_locked=True)
        except Exception as exc:  # noqa: BLE001 — post-submit persist fail must not rewind to prepared
            record["state"] = "unknown"
            record["status_detail"] = {
                "phase": "post_submit_persist",
                "error": str(exc),
                "type": type(exc).__name__,
            }
            try:
                save_run_record(workspace, record, already_locked=True)
            except Exception:  # noqa: BLE001
                pass
            return {
                "ok": False,
                "state": "unknown",
                "error": "post_submit_persist_failed",
                "run_record": record,
            }
        return {
            "ok": bool(result.get("ok")) and new_state in {"running", "succeeded"},
            "state": new_state,
            "run_record": record,
            "submit_result": result,
        }


def query_solve_run(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    backend: Any | None = None,
    reconcile: bool = True,
) -> dict[str, Any]:
    with run_transaction(workspace, case_id, run_id):
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
        if record is None:
            return {"ok": False, "error": "run record missing"}
        if not reconcile or record.get("state") in {
            "prepared",
            "failed",
            "cancelled",
            "succeeded",
        }:
            return {"ok": True, "run_record": record, "state": record.get("state")}

        spec = record.get("spec") or {}
        be = _backend_for(spec, backend)
        job = (record.get("side_effects") or {}).get("external_job_id")
        try:
            polled = be.poll(spec, external_job_id=job)
        except Exception as exc:  # noqa: BLE001
            record = dict(record)
            record["state"] = "unknown"
            record["status_detail"] = {
                "phase": "poll",
                "error": str(exc),
                "type": type(exc).__name__,
            }
            save_run_record(workspace, record, already_locked=True)
            return {"ok": False, "state": "unknown", "run_record": record}
        st = str(polled.get("state") or "unknown")
        record = dict(record)
        if record.get("state") == "unknown" and st == "unknown":
            record["status_detail"] = polled
            save_run_record(workspace, record, already_locked=True)
            return {"ok": False, "state": "unknown", "run_record": record, "poll": polled}
        if st in {"succeeded", "failed", "running", "unknown", "cancelled"}:
            record["state"] = st
            record["status_detail"] = polled
            if polled.get("convergence") is not None:
                record["convergence"] = polled.get("convergence")
            record["errors"] = list(polled.get("errors") or [])
            save_run_record(workspace, record, already_locked=True)
        return {
            "ok": st == "succeeded",
            "state": record.get("state"),
            "run_record": record,
            "poll": polled,
        }


def export_solve_data(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    backend: Any | None = None,
    protected_inputs: list[str] | None = None,
) -> dict[str, Any]:
    with run_transaction(workspace, case_id, run_id):
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
        if record is None:
            return {"ok": False, "error": "run record missing"}
        if record.get("state") not in {"succeeded", "running"}:
            return {
                "ok": False,
                "error": f"refuse export in state {record.get('state')!r}",
                "run_record": record,
            }
        spec = record.get("spec") or {}
        be = _backend_for(spec, backend)
        # Poll while still holding lock (nested transaction would deadlock) — inline.
        if record.get("state") == "running":
            job = (record.get("side_effects") or {}).get("external_job_id")
            try:
                polled = be.poll(spec, external_job_id=job)
            except Exception as exc:  # noqa: BLE001
                record = dict(record)
                record["state"] = "unknown"
                record["status_detail"] = {
                    "phase": "export_poll",
                    "error": str(exc),
                    "type": type(exc).__name__,
                }
                save_run_record(workspace, record, already_locked=True)
                return {"ok": False, "error": "export_poll_failed", "run_record": record}
            st = str(polled.get("state") or "unknown")
            record = dict(record)
            record["state"] = st
            record["status_detail"] = polled
            if polled.get("convergence") is not None:
                record["convergence"] = polled.get("convergence")
            record["errors"] = list(polled.get("errors") or [])
            save_run_record(workspace, record, already_locked=True)
            if record.get("state") != "succeeded":
                return {
                    "ok": False,
                    "error": f"export blocked; state={record.get('state')}",
                    "run_record": record,
                }

        # Job identity lives on RunRecord side_effects — inject into export spec.
        export_spec = dict(spec)
        job = (record.get("side_effects") or {}).get("external_job_id")
        if job and not export_spec.get("external_job_id"):
            export_spec["external_job_id"] = job
        if export_spec.get("work_copy_rel") and not export_spec.get("work_copy"):
            try:
                export_spec["work_copy"] = str(
                    resolve_under_workspace(workspace, str(export_spec["work_copy_rel"]))
                )
            except PathSafetyError:
                pass
        payload = be.export_sparams(export_spec)
        if not payload.get("ok"):
            record = dict(record)
            record["errors"] = list(payload.get("errors") or [])
            save_run_record(workspace, record, already_locked=True)
            return {"ok": False, "errors": payload.get("errors"), "run_record": record}

        from antenna_agent.metrics.sparam import validate_sparam_dataset

        check = validate_sparam_dataset(payload)
        if not check["ok"]:
            return {
                "ok": False,
                "error": "export payload failed sparam contract",
                "errors": check["errors"],
                "run_record": record,
            }
        # Source mode comes from backend / ledger, never model rewrite to live.
        if payload.get("source_mode") == "live" and (spec.get("mode") or "") != "live":
            return {
                "ok": False,
                "error": "refuse source_mode=live when spec.mode is not live",
                "run_record": record,
            }

        out_rel = str(spec.get("output_rel") or "")
        out_path = resolve_under_workspace(workspace, out_rel)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if protected_inputs:
            refuse_registered_inputs(
                out_path,
                *[
                    resolve_under_workspace(workspace, p)
                    if not Path(p).is_absolute()
                    else Path(p)
                    for p in protected_inputs
                ],
            )
        export_body = dict(payload)
        export_body.pop("data_hash", None)
        export_body["case_id"] = case_id
        export_body["run_id"] = run_id
        export_body["spec_hash"] = record.get("spec_hash")
        export_body["plan_hash"] = spec.get("plan_hash")
        export_body["dependency_hash"] = spec.get("dependency_hash")
        export_body["owner"] = "antenna_agent.sparam_export"
        data_hash = canonical_export_body_hash(export_body)
        export_body["data_hash"] = data_hash

        if out_path.exists():
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                raise PathSafetyError(f"export path occupied with non-object: {out_rel}")
            recomputed = canonical_export_body_hash(existing)
            claimed = existing.get("data_hash")
            if claimed != recomputed:
                raise PathSafetyError(
                    f"export body tampered (claimed data_hash != recomputed): {out_rel}"
                )
            if recomputed != data_hash:
                raise PathSafetyError(
                    f"export path occupied with different content: {out_rel}"
                )
            # Identity checks against ledger / expected export.
            for key in ("owner", "case_id", "run_id", "spec_hash"):
                if existing.get(key) != export_body.get(key):
                    raise PathSafetyError(
                        f"export identity mismatch on {key}: {out_rel}"
                    )
            record = dict(record)
            side = dict(record.get("side_effects") or {})
            record["export_rel"] = out_rel.replace("\\", "/")
            record["data_hash"] = data_hash
            side["export_written"] = True
            record["side_effects"] = side
            save_run_record(workspace, record, already_locked=True)
            return {
                "ok": True,
                "reused": True,
                "export_rel": record["export_rel"],
                "data_hash": data_hash,
                "run_record": record,
            }

        write_new_json_file(out_path, export_body)
        record = dict(record)
        side = dict(record.get("side_effects") or {})
        record["export_rel"] = out_rel.replace("\\", "/")
        record["data_hash"] = data_hash
        side["export_written"] = True
        record["side_effects"] = side
        if record.get("state") != "succeeded":
            record["state"] = "succeeded"
        save_run_record(workspace, record, already_locked=True)
        return {
            "ok": True,
            "reused": False,
            "export_rel": record["export_rel"],
            "data_hash": data_hash,
            "run_record": record,
            "sparam": export_body,
        }


def cancel_solve_run(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    backend: Any | None = None,
) -> dict[str, Any]:
    with run_transaction(workspace, case_id, run_id):
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
        if record is None:
            return {"ok": False, "error": "run record missing"}
        record = dict(record)
        record["cancel_requested"] = True
        if record.get("state") in {"prepared", "failed"} and not (
            record.get("side_effects") or {}
        ).get("analyze_submitted"):
            record["state"] = "cancelled"
            record["actually_cancelled"] = True
            save_run_record(workspace, record, already_locked=True)
            return {"ok": True, "run_record": record, "cancel_result": {"skipped_backend": True}}
        record["state"] = "cancel_requested"
        save_run_record(workspace, record, already_locked=True)
        spec = record.get("spec") or {}
        be = _backend_for(spec, backend)
        job = (record.get("side_effects") or {}).get("external_job_id")
        try:
            res = be.cancel(external_job_id=job)
        except Exception as exc:  # noqa: BLE001
            record = dict(record)
            record["state"] = "unknown"
            record["status_detail"] = {
                "phase": "cancel",
                "error": str(exc),
                "type": type(exc).__name__,
            }
            save_run_record(workspace, record, already_locked=True)
            return {"ok": False, "state": "unknown", "run_record": record}
        record = dict(record)
        record["actually_cancelled"] = bool(res.get("actually_cancelled"))
        if record["actually_cancelled"]:
            record["state"] = "cancelled"
        else:
            record["state"] = "cancel_requested"
            record["errors"] = list(res.get("errors") or [])
        save_run_record(workspace, record, already_locked=True)
        return {"ok": True, "run_record": record, "cancel_result": res}
