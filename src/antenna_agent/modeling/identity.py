"""Recomputable ModelingPlan / config digests (callers cannot self-attest)."""

from __future__ import annotations

from typing import Any

from antenna_agent.hashing import canonical_json
from antenna_agent.hashing import sha256_text

PLAN_DIGEST_FIELDS = (
    "schema_version",
    "case_id",
    "design_name",
    "family_id",
    "length_unit",
    "coordinate_system",
    "entities",
    "materials",
    "ports",
    "boundaries",
    "dependencies",
    "operations",
    "missing",
    "source_kind",
    "paper_explicit",
    # Bound to frozen dependency identity (full snapshot lives separately).
    "dependency_hash",
    "config_hash",
)


def attach_plan_digest(plan: dict[str, Any]) -> dict[str, Any]:
    """Freeze recomputable plan_hash onto the plan object."""
    plan = dict(plan)
    plan["plan_hash"] = plan_content_digest(plan)
    return plan


def plan_content_digest(plan: dict[str, Any]) -> str:
    """Digest of executable plan content + dependency_hash (not runtime flags)."""
    body = {key: plan.get(key) for key in PLAN_DIGEST_FIELDS}
    if "assumptions" in plan:
        body["assumptions"] = plan["assumptions"]
    return sha256_text(canonical_json(body))


def verify_plan_identity(
    plan: dict[str, Any],
    *,
    expected_config_hash: str | None = None,
    expected_plan_hash: str | None = None,
    expected_dependency_hash: str | None = None,
    dependency_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refuse mutated plans that still claim a frozen hash."""
    errors: list[str] = []
    recomputed = plan_content_digest(plan)
    claimed = plan.get("plan_hash")
    if claimed is None:
        errors.append("plan_hash missing; refuse unsigned plan execution")
    elif str(claimed) != recomputed:
        errors.append("plan_hash mismatch: content changed after freeze")
    if expected_plan_hash is not None and str(expected_plan_hash) != recomputed:
        errors.append("expected_plan_hash mismatch")
    if expected_config_hash is not None:
        claimed_cfg = plan.get("config_hash")
        if claimed_cfg != expected_config_hash:
            errors.append("config_hash mismatch versus expected_config_hash")

    plan_dep_hash = plan.get("dependency_hash")
    if expected_dependency_hash is not None and str(plan_dep_hash) != str(
        expected_dependency_hash
    ):
        errors.append("expected_dependency_hash mismatch versus plan.dependency_hash")

    snap = dependency_snapshot
    if snap is None and isinstance(plan.get("dependency_snapshot"), dict):
        cand = plan["dependency_snapshot"]
        if "dependencies" in cand:
            snap = cand

    if snap is not None:
        snap_hash = dependency_digest(snap)
        claimed_snap = snap.get("dependency_hash")
        if claimed_snap not in (None, "") and str(claimed_snap) != snap_hash:
            errors.append("dependency snapshot self-hash mismatch")
        if plan_dep_hash in (None, ""):
            errors.append("plan.dependency_hash missing while snapshot provided")
        elif str(plan_dep_hash) != snap_hash:
            errors.append(
                "plan.dependency_hash does not match provided dependency snapshot"
            )
        stub = plan.get("dependency_snapshot")
        if isinstance(stub, dict) and stub.get("dependency_hash") not in (None, ""):
            if str(stub.get("dependency_hash")) != snap_hash:
                errors.append("plan dependency_snapshot stub hash != full snapshot")

    return {
        "ok": not errors,
        "recomputed_plan_hash": recomputed,
        "claimed_plan_hash": claimed,
        "errors": errors,
    }


DEPENDENCY_DIGEST_FIELDS = (
    "schema_version",
    "dependencies",
    "software",
    "authorization",
    "synthetic_config",
)


def dependency_digest(snapshot: dict[str, Any]) -> str:
    """Recomputable digest of actually-used plan dependencies (not model-attested)."""
    body = {key: snapshot.get(key) for key in DEPENDENCY_DIGEST_FIELDS}
    deps = list(body.get("dependencies") or [])
    body["dependencies"] = sorted(
        deps,
        key=lambda d: (
            str((d or {}).get("kind") or ""),
            str((d or {}).get("evidence_id") or ""),
            str((d or {}).get("field_id") or ""),
            str((d or {}).get("revision_id") or ""),
        ),
    )
    return sha256_text(canonical_json(body))


def verify_dependency_currency(
    snapshot: dict[str, Any],
    live_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check cited knowledge/case dependency rows against resolved live blocks."""
    errors: list[str] = []
    live_by_id = {
        str(b.get("evidence_id")): b
        for b in live_blocks
        if isinstance(b, dict) and b.get("evidence_id")
    }
    claimed = snapshot.get("dependency_hash")
    recomputed = dependency_digest(snapshot)
    if claimed not in (None, "") and str(claimed) != recomputed:
        errors.append("dependency_hash mismatch: snapshot mutated after freeze")

    evidence_deps = [
        d
        for d in (snapshot.get("dependencies") or [])
        if isinstance(d, dict) and d.get("evidence_id")
    ]
    if evidence_deps and not live_by_id:
        errors.append(
            "no live dependency blocks resolved; historical session blocks are not authoritative"
        )

    for dep in evidence_deps:
        eid = str(dep.get("evidence_id"))
        live = live_by_id.get(eid)
        if live is None:
            errors.append(f"dependency evidence unavailable or revoked: {eid}")
            continue
        for field in ("source_hash", "revision_id", "processing_version"):
            if dep.get(field) not in (None, "") and dep.get(field) != live.get(field):
                errors.append(f"dependency field drift {field} for {eid}")
                break
    return {
        "ok": not errors,
        "recomputed_dependency_hash": recomputed,
        "claimed_dependency_hash": claimed,
        "errors": errors,
    }