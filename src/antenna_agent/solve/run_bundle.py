"""Auditable first-benchmark RunBundle (prepare only; does not authorize Analyze)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from antenna_agent.modeling.identity import canonical_json, sha256_text
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file
from antenna_agent.solve.policy import SolvePolicy, default_batch_policy
from antenna_agent.solve.spec import build_solve_spec, solve_spec_digest

BUNDLE_OWNER = "antenna_agent.run_bundle"
# Stable identity excludes volatile metadata; claimed hash must match recomputed body.
_HASH_EXCLUDE = frozenset({"bundle_hash", "created_at"})


def _gap(item: str, next_check: str) -> dict[str, str]:
    return {"item": item, "next_check": next_check}


def canonical_bundle_hash(bundle: dict[str, Any]) -> str:
    """Hash stable bundle body — never trust the claimed bundle_hash field."""
    body = {k: v for k, v in bundle.items() if k not in _HASH_EXCLUDE}
    return sha256_text(canonical_json(body))


def verify_run_bundle_identity(bundle: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return {"ok": False, "errors": ["bundle must be object"]}
    if bundle.get("owner") != BUNDLE_OWNER:
        errors.append(f"foreign or missing owner: {bundle.get('owner')!r}")
    if bundle.get("schema_version") not in (1, "1"):
        errors.append(f"unsupported schema_version: {bundle.get('schema_version')!r}")
    if not bundle.get("case_id"):
        errors.append("case_id missing")
    recomputed = canonical_bundle_hash(bundle)
    claimed = bundle.get("bundle_hash")
    if claimed != recomputed:
        errors.append("bundle_hash tampered (claimed != recomputed body)")
    spec = bundle.get("spec")
    if isinstance(spec, dict) and spec.get("spec_hash"):
        if solve_spec_digest(spec) != spec.get("spec_hash"):
            errors.append("embedded spec_hash mismatch")
    return {
        "ok": not errors,
        "errors": errors,
        "recomputed_hash": recomputed,
        "claimed_hash": claimed,
    }


def build_run_bundle(
    workspace: Path,
    *,
    case_id: str,
    design_name: str | None,
    setup_name: str | None,
    port_order: list[str] | None,
    frequencies_ghz: list[float] | None = None,
    band_ghz: list[float] | tuple[float, float] | None = None,
    work_copy_rel: str | None = None,
    plan_hash: str | None = None,
    dependency_hash: str | None = None,
    mode: str = "scripted",
    aedt_version: str | None = None,
    variation: str | None = None,
    sweep_name: str | None = None,
    reference_impedance_ohm: float = 50.0,
    policy: SolvePolicy | dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a self-contained pre-execution bundle with explicit gaps."""
    pol = (
        policy
        if isinstance(policy, SolvePolicy)
        else (SolvePolicy(**policy) if policy else default_batch_policy())
    )
    gaps: list[dict[str, str]] = []
    if not design_name:
        gaps.append(_gap("design_name missing", "supply design from work copy inventory"))
    if not setup_name:
        gaps.append(_gap("setup_name missing", "supply setup from work copy inventory"))
    if not port_order:
        gaps.append(_gap("port_order missing", "map ports from paper evidence; do not invent"))
    if not frequencies_ghz and not band_ghz:
        gaps.append(
            _gap(
                "frequency grid/band missing",
                "record theory estimate conditions or paper targets before solve",
            )
        )
    work_hash = None
    work_exists = False
    if work_copy_rel:
        try:
            path = resolve_under_workspace(workspace, work_copy_rel)
            work_exists = path.is_file()
            if work_exists:
                from antenna_agent.hashing import sha256_file

                work_hash = sha256_file(path)
            else:
                gaps.append(
                    _gap(
                        f"work_copy missing: {work_copy_rel}",
                        "create owned work copy from registered source; do not edit originals",
                    )
                )
        except PathSafetyError as exc:
            gaps.append(_gap(f"work_copy path unsafe: {exc}", "use workspace-relative owned copy"))
    elif mode == "live":
        gaps.append(_gap("work_copy_rel required for live", "register owned work copy path"))

    if case_id.upper().startswith("C01") or case_id == "C01":
        if not port_order:
            gaps.append(
                _gap(
                    "C01 port mapping unknown",
                    "block until paper evidence maps ports; Demo defaults must not fill",
                )
            )
        if not design_name:
            gaps.append(
                _gap(
                    "C01 design/geometry unknown",
                    "block until geometry evidence exists; Demo defaults must not fill",
                )
            )

    executable = not gaps and (
        mode == "scripted"
        or (mode == "live" and work_exists and bool(design_name) and bool(setup_name))
    )
    analyze_authorized = False

    run_id = f"bundle_{case_id}"
    spec = None
    spec_error = None
    try:
        if design_name and setup_name and port_order and (frequencies_ghz or band_ghz):
            spec = build_solve_spec(
                case_id=case_id,
                run_id=run_id,
                plan_hash=plan_hash,
                dependency_hash=dependency_hash,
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
                mode=mode,
                aedt_version=aedt_version,
                solve_authorized=False,
                notes=notes or [],
            )
    except ValueError as exc:
        spec_error = str(exc)
        gaps.append(_gap(f"spec build failed: {exc}", "fix SolveSpec inputs"))

    body = {
        "owner": BUNDLE_OWNER,
        "schema_version": 1,
        "case_id": case_id,
        "created_at": time.time(),
        "mode": mode,
        "design_name": design_name,
        "setup_name": setup_name,
        "sweep_name": sweep_name,
        "variation": variation,
        "port_order": list(port_order or []),
        "frequencies_ghz": list(frequencies_ghz or []),
        "band_ghz": list(band_ghz) if band_ghz else None,
        "reference_impedance_ohm": reference_impedance_ohm,
        "work_copy_rel": work_copy_rel,
        "work_copy_sha256": work_hash,
        "plan_hash": plan_hash,
        "dependency_hash": dependency_hash,
        "aedt_version": aedt_version,
        "spec": spec,
        "spec_hash": (spec or {}).get("spec_hash") if isinstance(spec, dict) else None,
        "spec_error": spec_error,
        "policy": pol.to_dict(),
        "executable": executable,
        "analyze_authorized": analyze_authorized,
        "expected_artifacts": [
            f"reports/development/solve_runs/{case_id}/<run_id>.json",
            f"reports/development/solve_runs/{case_id}/<run_id>_sparam.json",
        ],
        "unknown_handling": {
            "on_submit_exception": "persist unknown; reconcile; never blind resubmit",
            "on_cancel": "cancel_requested vs actually_cancelled are separate",
        },
        "gaps": gaps,
        "notes": notes
        or [
            "RunBundle preparation does not authorize Analyze",
            "Bundle/plan/dependency change invalidates prior operator confirmation",
        ],
        "dry_run_commands": [
            f"prepare_solve_run(case_id={case_id!r}, mode={mode!r})",
            "submit_solve_run  # refused for live without policy.allow_live_analyze",
            "inspect_run / write_inspect_html",
        ],
    }
    body["bundle_hash"] = canonical_bundle_hash(body)
    if isinstance(spec, dict) and solve_spec_digest(spec) != spec.get("spec_hash"):
        body["gaps"].append(_gap("spec_hash self-check failed", "rebuild SolveSpec"))
        body["executable"] = False
        body["bundle_hash"] = canonical_bundle_hash(body)
    return body


def write_run_bundle(
    workspace: Path,
    bundle: dict[str, Any],
    *,
    rel: str | None = None,
) -> dict[str, Any]:
    case_id = str(bundle.get("case_id") or "unknown")
    out_rel = rel or f"reports/development/run_bundles/{case_id}/run_bundle.json"
    path = resolve_under_workspace(workspace, out_rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Always recompute identity of the payload being written.
    verified_new = verify_run_bundle_identity(bundle)
    if not verified_new["ok"]:
        raise PathSafetyError(
            f"refuse to write invalid run bundle: {verified_new.get('errors')}"
        )
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        verified_old = verify_run_bundle_identity(existing)
        if not verified_old["ok"]:
            raise PathSafetyError(
                f"existing run bundle tampered (claimed hash != body): {out_rel}"
            )
        if verified_old["recomputed_hash"] == verified_new["recomputed_hash"]:
            return {
                "ok": True,
                "reused": True,
                "rel": out_rel.replace("\\", "/"),
                "bundle": existing,
            }
        raise PathSafetyError(f"run bundle path occupied with different content: {out_rel}")
    write_new_json_file(path, bundle)
    return {"ok": True, "reused": False, "rel": out_rel.replace("\\", "/"), "bundle": bundle}


def load_run_bundle(workspace: Path, rel: str) -> dict[str, Any]:
    path = resolve_under_workspace(workspace, rel)
    data = json.loads(path.read_text(encoding="utf-8"))
    verified = verify_run_bundle_identity(data)
    if not verified["ok"]:
        raise PathSafetyError(f"run bundle identity failed: {verified.get('errors')}")
    return data


def demo_engineering_bundle(workspace: Path) -> dict[str, Any]:
    """Complete synthetic EngineeringDemo bundle (not a live pass)."""
    return build_run_bundle(
        workspace,
        case_id="EngineeringDemo",
        design_name="DipoleDemo",
        setup_name="Setup1",
        port_order=["P1", "P2"],
        frequencies_ghz=[8.0, 10.0, 12.0],
        mode="scripted",
        notes=["Synthetic demo bundle for offline dry-run"],
    )


def c01_preparation_checklist(workspace: Path) -> dict[str, Any]:
    """C01 checklist with explicit blocks — never filled from Demo defaults."""
    return build_run_bundle(
        workspace,
        case_id="C01",
        design_name=None,
        setup_name=None,
        port_order=None,
        frequencies_ghz=None,
        mode="live",
        notes=[
            "C01 geometry/port mapping unknown → blocked",
            "Do not copy EngineeringDemo defaults into C01",
        ],
    )
