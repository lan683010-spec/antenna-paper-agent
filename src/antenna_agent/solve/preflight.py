"""RunBundle validate → inspect chain (schema / inputs / model / policy layers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.solve.live_adapter import LiveSolveAdapter
from antenna_agent.solve.policy import SolvePolicy, default_batch_policy
from antenna_agent.solve.run_bundle import (
    load_run_bundle,
    verify_run_bundle_identity,
)


def validate_run_bundle(
    workspace: Path,
    bundle: dict[str, Any] | str,
    *,
    adapter: LiveSolveAdapter | None = None,
    policy: SolvePolicy | dict[str, Any] | None = None,
    run_live_readonly: bool = False,
) -> dict[str, Any]:
    """Layered readiness report. analyze_authorized follows program policy, default false."""
    pol = (
        policy
        if isinstance(policy, SolvePolicy)
        else (SolvePolicy(**policy) if policy else default_batch_policy())
    )
    if isinstance(bundle, str):
        bundle = load_run_bundle(workspace, bundle)
    identity = verify_run_bundle_identity(bundle)
    blocked: list[str] = []
    if not identity["ok"]:
        blocked.extend(identity.get("errors") or [])

    schema_valid = identity["ok"] and bool(bundle.get("design_name")) and bool(
        bundle.get("setup_name") or bundle.get("mode") == "scripted"
    )
    inputs_current = True
    work_rel = bundle.get("work_copy_rel")
    if work_rel and bundle.get("work_copy_sha256"):
        from antenna_agent.paths import resolve_under_workspace
        from antenna_agent.hashing import sha256_file

        try:
            path = resolve_under_workspace(workspace, str(work_rel))
            if not path.is_file():
                inputs_current = False
                blocked.append(f"work_copy missing: {work_rel}")
            else:
                now = sha256_file(path)
                if now != bundle.get("work_copy_sha256"):
                    inputs_current = False
                    blocked.append("work_copy_sha256 stale")
        except Exception as exc:  # noqa: BLE001
            inputs_current = False
            blocked.append(f"work_copy check failed: {exc}")

    model_verified = False
    setup_verified = False
    readonly_report = None
    if run_live_readonly and bundle.get("mode") == "live":
        ad = adapter or LiveSolveAdapter(workspace=workspace, policy=pol)
        spec = bundle.get("spec") or {
            "mode": "live",
            "design_name": bundle.get("design_name"),
            "setup_name": bundle.get("setup_name"),
            "work_copy_rel": bundle.get("work_copy_rel"),
            "aedt_version": bundle.get("aedt_version"),
            "solve_authorized": False,
        }
        readonly_report = ad.validate_solve_ready(spec)
        model_verified = bool(readonly_report.get("model_verified"))
        setup_verified = bool(readonly_report.get("setup_verified"))
        if not readonly_report.get("ok"):
            blocked.extend(readonly_report.get("errors") or ["readonly precheck failed"])
    elif bundle.get("mode") == "scripted":
        # Offline scripted bundles: model/setup verification is N/A (synthetic).
        model_verified = False
        setup_verified = False

    dependencies_current = True
    if bundle.get("dependency_hash") and bundle.get("require_dependency_current"):
        dependencies_current = False
        blocked.append("dependency currency not re-resolved in this call")

    policy_permits_readonly = bool(pol.allow_readonly_precheck)
    policy_permits_analyze = bool(pol.allow_live_analyze)
    # Authorization requires both policy and an explicit bundle/spec flag when present.
    analyze_authorized = bool(
        pol.allow_live_analyze and (bundle.get("solve_authorized") or bundle.get("authorize_solve"))
    )

    ready = (
        schema_valid
        and identity["ok"]
        and inputs_current
        and dependencies_current
        and (
            bundle.get("mode") == "scripted"
            or (model_verified and setup_verified)
        )
        and not blocked
    )
    # Scripted executable packages can be offline-ready without model_verified.
    if bundle.get("mode") == "scripted" and identity["ok"] and not blocked:
        ready = bool(bundle.get("executable")) and schema_valid

    return {
        "ok": ready,
        "schema_valid": schema_valid,
        "inputs_current": inputs_current,
        "model_verified": model_verified,
        "setup_verified": setup_verified,
        "dependencies_current": dependencies_current,
        "policy_permits_readonly": policy_permits_readonly,
        "policy_permits_analyze": policy_permits_analyze,
        "analyze_authorized": analyze_authorized,
        "ready": ready,
        "blocked_reasons": blocked,
        "bundle_hash": identity.get("recomputed_hash"),
        "identity": identity,
        "readonly_report": readonly_report,
        "layer_note": (
            "schema_valid≠model_verified; analyze_authorized requires policy+explicit flag"
        ),
        "capability": {
            "query_solve_status": "wired_gated",
            "cancel_solve_owned": "wired_gated",
            "live_readonly": "wired" if run_live_readonly else "available",
            "live_analyze": "authorized" if analyze_authorized else "gated_by_policy",
            "live_export": "authorized" if pol.allow_live_export else "gated_by_policy",
        },
    }
