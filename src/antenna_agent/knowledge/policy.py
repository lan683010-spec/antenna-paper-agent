"""Trusted knowledge access policy (program-injected; never model-elevated)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace

ACCESS_PUBLIC = "public_sample"
ACCESS_PRIVATE = "private_shared"
ACCESS_CASE = "case_private"
ACCESS_PENDING = "pending"


@dataclass(frozen=True)
class KnowledgeAccessPolicy:
    """Intersection of workspace policy and task grant.

    Knowledge registry records ownership/status only; they do not grant access.
    """

    case_id: str | None
    allow_shared: bool = False
    allowed_libraries: frozenset[str] = field(default_factory=frozenset)
    allowed_private_sources: frozenset[str] = field(default_factory=frozenset)
    aedt_version: str | None = None
    pyaedt_version: str | None = None
    require_exact_software_version: bool = True


def load_workspace_shared_policy(workspace: Path) -> frozenset[str]:
    """Load program-managed workspace whitelist only (not registry, not source tree)."""
    rel = "config/knowledge/shared_libraries.json"
    alt = "config/examples/knowledge/shared_libraries.json"
    for candidate_rel in (rel, alt):
        try:
            path = resolve_under_workspace(workspace, candidate_rel)
        except PathSafetyError:
            continue
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            libs = data.get("allowed_shared_libraries") if isinstance(data, dict) else None
            if isinstance(libs, list):
                return frozenset(str(x).lower() for x in libs if str(x).strip())
    return frozenset()


def effective_shared_libraries(policy: KnowledgeAccessPolicy, workspace: Path) -> list[str]:
    """Return libraries visible to this task. allow_shared=False => empty."""
    if not policy.allow_shared:
        return []
    workspace_libs = load_workspace_shared_policy(workspace)
    # Empty task grant means no shared access even if workspace lists libraries.
    if not policy.allowed_libraries:
        return []
    return sorted(workspace_libs & set(policy.allowed_libraries))


def source_visible_under_policy(
    policy: KnowledgeAccessPolicy,
    source: dict[str, Any],
    workspace: Path,
) -> bool:
    """Minimal executable access rules. Never grant from body/registry strings alone."""
    access = str(source.get("access") or ACCESS_PUBLIC)
    if access == ACCESS_PENDING or source.get("status") == "pending":
        return False
    scope = source.get("scope")
    if scope == "case":
        return bool(policy.case_id) and source.get("case_id") == policy.case_id
    if scope != "shared":
        return False
    if not policy.allow_shared:
        return False
    allowed_libs = set(effective_shared_libraries(policy, workspace))
    lib = str(source.get("library_id") or "").lower()
    if lib not in allowed_libs:
        return False
    if access == ACCESS_PUBLIC:
        return True
    if access == ACCESS_PRIVATE:
        sid = str(source.get("source_id") or "")
        return sid in policy.allowed_private_sources
    if access == ACCESS_CASE:
        # Mis-tagged shared row treated as inaccessible.
        return False
    # Unknown access class: refuse (do not fall back to demo widen).
    return False


def operator_policy(
    workspace: Path,
    *,
    case_id: str | None,
    allow_shared: bool = True,
    allowed_libraries: frozenset[str] | None = None,
    allowed_private_sources: frozenset[str] | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
) -> KnowledgeAccessPolicy:
    """Build a trusted operator/CLI policy. Not for model-supplied arguments."""
    if allow_shared:
        libs = allowed_libraries if allowed_libraries is not None else load_workspace_shared_policy(workspace)
    else:
        libs = frozenset()
    return KnowledgeAccessPolicy(
        case_id=case_id,
        allow_shared=bool(allow_shared) and bool(libs),
        allowed_libraries=frozenset(libs),
        allowed_private_sources=frozenset(allowed_private_sources or ()),
        aedt_version=aedt_version,
        pyaedt_version=pyaedt_version,
    )


def policy_snapshot(policy: KnowledgeAccessPolicy, workspace: Path) -> dict[str, Any]:
    """Durable knowledge identity for thread meta / resume checks."""
    return {
        "case_id": policy.case_id,
        "allow_shared": policy.allow_shared,
        "allowed_libraries": sorted(policy.allowed_libraries),
        "allowed_private_sources": sorted(policy.allowed_private_sources),
        "effective_shared_libraries": effective_shared_libraries(policy, workspace),
        "aedt_version": policy.aedt_version,
        "pyaedt_version": policy.pyaedt_version,
    }


def policy_from_snapshot(snapshot: dict[str, Any] | None) -> KnowledgeAccessPolicy | None:
    if not snapshot:
        return None
    return KnowledgeAccessPolicy(
        case_id=snapshot.get("case_id"),
        allow_shared=bool(snapshot.get("allow_shared")),
        allowed_libraries=frozenset(snapshot.get("allowed_libraries") or []),
        allowed_private_sources=frozenset(snapshot.get("allowed_private_sources") or []),
        aedt_version=snapshot.get("aedt_version"),
        pyaedt_version=snapshot.get("pyaedt_version"),
    )


def snapshots_compatible(stored: dict[str, Any] | None, current: dict[str, Any] | None) -> bool:
    if not stored:
        return True
    if not current:
        return False
    list_keys = {"allowed_libraries", "allowed_private_sources"}
    keys = (
        "allow_shared",
        "allowed_libraries",
        "allowed_private_sources",
        "aedt_version",
        "pyaedt_version",
        "case_id",
    )
    for key in keys:
        if key not in stored and key in {"allow_shared", "case_id"}:
            continue
        left = stored.get(key)
        right = current.get(key)
        if key in list_keys:
            left = sorted(left or [])
            right = sorted(right or [])
        elif isinstance(left, list):
            left = sorted(left)
        if isinstance(right, list) and key not in list_keys:
            right = sorted(right)
        if left != right:
            return False
    return True


def refuse_model_auth_args(arguments: dict[str, Any]) -> None:
    banned = (
        "allow_shared",
        "allowed_libraries",
        "allowed_private_sources",
        "library_id",
        "activate",
        "access",
        "registry",
    )
    for key in banned:
        if key in arguments:
            raise PathSafetyError(
                f"model cannot supply knowledge auth argument {key!r}; "
                "access comes from trusted task context only"
            )
