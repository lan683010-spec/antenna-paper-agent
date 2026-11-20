"""Program-held solve authorization (model/env alone never authorize Analyze)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SolvePolicy:
    """Trusted current policy snapshot for one workspace/session."""

    allow_live_analyze: bool = False
    allow_live_export: bool = False
    allow_readonly_precheck: bool = True
    require_run_bundle_hash: str | None = None
    require_work_copy_sha256: str | None = None
    max_solve_attempts: int = 1
    max_cores: int | None = None
    max_wall_time_minutes: float | None = None
    deadline_unix: float | None = None
    run_budget_remaining: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_live_analyze": self.allow_live_analyze,
            "allow_live_export": self.allow_live_export,
            "allow_readonly_precheck": self.allow_readonly_precheck,
            "require_run_bundle_hash": self.require_run_bundle_hash,
            "require_work_copy_sha256": self.require_work_copy_sha256,
            "max_solve_attempts": self.max_solve_attempts,
            "max_cores": self.max_cores,
            "max_wall_time_minutes": self.max_wall_time_minutes,
            "deadline_unix": self.deadline_unix,
            "run_budget_remaining": self.run_budget_remaining,
            "notes": list(self.notes),
        }


def default_batch_policy() -> SolvePolicy:
    """Default: readonly precheck ok; Analyze/export gated off until operator enables."""
    return SolvePolicy(
        allow_live_analyze=False,
        allow_live_export=False,
        allow_readonly_precheck=True,
        notes=[
            "live Analyze gated by policy.allow_live_analyze (default false)",
            "Spec.solve_authorized=true is insufficient without policy.allow_live_analyze",
            "Environment variables alone do not authorize Analyze",
            "Readonly precheck does not require solve_authorized",
            "Backend is wired; expensive actions stay off until trusted authorization",
            "max_cores / wall / deadline are trusted policy fields passed to worker/SDK",
        ],
    )


def authorize_live_submit(
    *,
    spec: dict[str, Any],
    policy: SolvePolicy | dict[str, Any] | None,
    run_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate before any worker side-effect that could Analyze.

    Bundle identity is recomputed from body — claimed bundle_hash alone is insufficient.
    """
    pol = policy if isinstance(policy, SolvePolicy) else SolvePolicy(**(policy or {}))
    errors: list[str] = []
    if not pol.allow_live_analyze:
        errors.append("policy.allow_live_analyze is false")
    if not spec.get("solve_authorized"):
        errors.append("spec.solve_authorized is false")
    if pol.require_run_bundle_hash:
        if run_bundle is None:
            errors.append("require_run_bundle_hash set but run_bundle missing")
        else:
            from antenna_agent.solve.run_bundle import verify_run_bundle_identity

            verified = verify_run_bundle_identity(run_bundle)
            if not verified.get("ok"):
                errors.extend(verified.get("errors") or ["run_bundle identity failed"])
            else:
                recomputed = verified.get("recomputed_hash")
                if recomputed != pol.require_run_bundle_hash:
                    errors.append(
                        f"run_bundle hash mismatch: need {pol.require_run_bundle_hash!r} "
                        f"got recomputed {recomputed!r}"
                    )
                # Embedded spec must match submit spec identity when both present.
                bspec = run_bundle.get("spec") if isinstance(run_bundle.get("spec"), dict) else None
                if bspec and spec.get("spec_hash") and bspec.get("spec_hash") != spec.get("spec_hash"):
                    errors.append("run_bundle embedded spec_hash != submit spec_hash")
    elif run_bundle is not None:
        from antenna_agent.solve.run_bundle import verify_run_bundle_identity

        verified = verify_run_bundle_identity(run_bundle)
        if not verified.get("ok"):
            errors.extend(verified.get("errors") or ["run_bundle identity failed"])
    if pol.require_work_copy_sha256:
        wh = spec.get("work_copy_sha256")
        if wh != pol.require_work_copy_sha256:
            errors.append("work_copy_sha256 does not match policy pin")
    return {
        "ok": not errors,
        "errors": errors,
        "policy": pol.to_dict(),
        "analyze_permitted": not errors,
    }
