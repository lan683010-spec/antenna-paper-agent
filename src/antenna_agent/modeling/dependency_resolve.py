"""Resolve plan dependencies against trusted current sources (not session history).

Supports KB revisions, case-RAG chunk manifests, and page-span paper evidence.
Synthetic engineering configs are re-read from disk; snapshot flags alone are not proof.
Current task policy is caller-injected; historical authorization snapshots do not grant access.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from antenna_agent.modeling.identity import dependency_digest
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file


SNAPSHOT_DIR_REL = "reports/development/plan_dependencies"
SNAPSHOT_OWNER = "antenna_agent.plan_dependency_snapshot"
DEFAULTS_RULE_VERSION = "dipole_merge_v1"

_CASE_CHUNK_EVIDENCE_ID = re.compile(
    r"^(?P<case_id>[^|]+)\|(?P<doc_id>[^|]+)\|h(?P<source_hash_prefix>[0-9a-fA-F]+)"
    r"\|p(?P<page>\d+)\|c(?P<offset>\d+)\|"
    r"(?P<processing_version>[^|]+)\|cs(?P<chunk_size>\d+)\|co(?P<chunk_overlap>\d+)$"
)


def parse_case_chunk_evidence_id(evidence_id: str) -> dict[str, Any] | None:
    if not isinstance(evidence_id, str):
        return None
    m = _CASE_CHUNK_EVIDENCE_ID.match(evidence_id)
    if not m:
        return None
    return {
        "kind": "case_chunk",
        "case_id": m.group("case_id"),
        "doc_id": m.group("doc_id"),
        "source_hash_prefix": m.group("source_hash_prefix").lower(),
        "page": int(m.group("page")),
        "offset": int(m.group("offset")),
        "processing_version": m.group("processing_version"),
        "chunk_size_chars": int(m.group("chunk_size")),
        "chunk_overlap_chars": int(m.group("chunk_overlap")),
    }


def verify_synthetic_config_currency(
    workspace: Path,
    syn: dict[str, Any] | None,
    *,
    plan_case_id: str | None = None,
) -> dict[str, Any]:
    """Re-read controlled config path; snapshot authorized/hash alone is not enough."""
    from antenna_agent.modeling.dipole import config_hash, load_dipole_config
    from antenna_agent.rag.documents import sha256_file

    errors: list[str] = []
    if not isinstance(syn, dict) or not syn:
        return {
            "ok": False,
            "status": "missing_synthetic_config",
            "errors": ["synthetic_config required for empty evidence deps"],
        }
    if not syn.get("authorized"):
        return {
            "ok": False,
            "status": "unauthorized_synthetic_config",
            "errors": ["synthetic_config.authorized is not true"],
        }
    claimed_case = syn.get("case_id")
    if not claimed_case:
        errors.append("synthetic_config.case_id missing")
    if plan_case_id and claimed_case and str(claimed_case) != str(plan_case_id):
        errors.append(
            f"synthetic_config.case_id {claimed_case!r} != plan case_id {plan_case_id!r}"
        )
    config_rel = syn.get("config_rel")
    if not config_rel:
        errors.append("synthetic_config.config_rel missing; cannot revalidate input")
        return {"ok": False, "status": "config_path_missing", "errors": errors}
    try:
        path = resolve_under_workspace(workspace, str(config_rel))
    except PathSafetyError as exc:
        return {
            "ok": False,
            "status": "config_path_out_of_workspace",
            "errors": errors + [f"config path refused: {exc}"],
        }
    if not path.is_file():
        return {
            "ok": False,
            "status": "config_deleted_or_missing",
            "errors": errors + [f"config file missing: {config_rel}"],
        }

    merge_defaults = bool(syn.get("merge_defaults"))
    rule_ver = syn.get("defaults_rule_version") or DEFAULTS_RULE_VERSION
    if syn.get("defaults_rule_version") not in (None, "", DEFAULTS_RULE_VERSION):
        errors.append(
            f"defaults_rule_version drift: snapshot={syn.get('defaults_rule_version')!r} "
            f"current={DEFAULTS_RULE_VERSION!r}"
        )
    try:
        cfg = load_dipole_config(path, merge_defaults=merge_defaults)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return {
            "ok": False,
            "status": "config_unreadable",
            "errors": errors + [f"config load failed: {exc}"],
        }
    cfg_case = str(cfg.get("case_id") or "")
    expected_case = str(claimed_case or plan_case_id or "")
    if cfg_case and expected_case and cfg_case != expected_case:
        errors.append(
            f"config case_id {cfg_case!r} != trusted {expected_case!r}"
        )
    family = str(cfg.get("family_id") or "")
    if syn.get("family_id") and family and family != str(syn.get("family_id")):
        errors.append(
            f"config family_id drift: file={family!r} snapshot={syn.get('family_id')!r}"
        )
    current_norm = config_hash(cfg)
    claimed_norm = syn.get("config_hash")
    if not claimed_norm:
        errors.append("synthetic_config.config_hash missing")
    elif str(claimed_norm) != current_norm:
        errors.append(
            "config content identity changed versus synthetic_config.config_hash "
            "(normalized config after recorded merge_defaults rule)"
        )
    file_sha = sha256_file(path)
    claimed_file = syn.get("file_sha256")
    if claimed_file and str(claimed_file).lower() != file_sha.lower():
        errors.append(
            "config file_sha256 changed versus freeze "
            "(raw bytes; distinct from normalized config_hash)"
        )
    if errors:
        return {
            "ok": False,
            "status": "config_stale_or_mismatch",
            "errors": errors,
            "current_config_hash": current_norm,
            "current_file_sha256": file_sha,
            "merge_defaults": merge_defaults,
            "defaults_rule_version": rule_ver,
        }
    return {
        "ok": True,
        "status": "config_current",
        "errors": [],
        "current_config_hash": current_norm,
        "current_file_sha256": file_sha,
        "merge_defaults": merge_defaults,
        "defaults_rule_version": rule_ver,
        "config_rel": str(config_rel).replace("\\", "/"),
        "case_id": expected_case,
    }


def _load_case_chunk_live(
    workspace: Path,
    evidence_id: str,
    *,
    expected_case_id: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return (live_block, error). Uses current chunk pointer/manifest only."""
    from antenna_agent.rag.documents import (
        POINTER_OWNER,
        current_pointer_relative,
        load_chunks_json,
    )

    parsed = parse_case_chunk_evidence_id(evidence_id)
    if parsed is None:
        return None, None  # not this kind
    case_id = parsed["case_id"]
    if expected_case_id and case_id != expected_case_id:
        return None, (
            f"case chunk evidence case_id {case_id!r} != trusted {expected_case_id!r}"
        )
    pointer_rel = current_pointer_relative(case_id)
    try:
        pointer_path = resolve_under_workspace(workspace, pointer_rel)
    except PathSafetyError as exc:
        return None, f"case chunk pointer path refused: {exc}"
    if not pointer_path.is_file():
        return None, f"case chunk pointer missing for {case_id}: {pointer_rel}"
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"case chunk pointer unreadable: {exc}"
    if not isinstance(pointer, dict) or pointer.get("owner") != POINTER_OWNER:
        return None, f"foreign or incomplete case chunk pointer: {pointer_rel}"
    if pointer.get("case_id") != case_id:
        return None, "case chunk pointer case_id mismatch"
    manifest_rel = pointer.get("manifest_rel")
    if not manifest_rel:
        return None, "case chunk pointer missing manifest_rel"
    try:
        manifest_path = resolve_under_workspace(workspace, str(manifest_rel))
    except PathSafetyError as exc:
        return None, f"case chunk manifest path refused: {exc}"
    if not manifest_path.is_file():
        return None, f"case chunk manifest missing: {manifest_rel}"
    try:
        chunks = load_chunks_json(manifest_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, f"case chunk manifest load failed: {exc}"
    match = next((c for c in chunks if c.evidence_id == evidence_id), None)
    if match is None:
        return None, f"case chunk evidence not in current manifest: {evidence_id}"
    if not str(match.source_hash).lower().startswith(parsed["source_hash_prefix"]):
        return None, f"case chunk source_hash prefix drift for {evidence_id}"
    if match.processing_version != parsed["processing_version"]:
        return None, f"case chunk processing_version drift for {evidence_id}"
    # Prefer registry hash check when the doc is registered; otherwise require
    # that a source file under the case still matches the chunk source_hash.
    registry_note = None
    try:
        from antenna_agent.papers.registry import (
            load_case_source_manifest,
            require_registered_source,
        )

        manifest = load_case_source_manifest(workspace, case_id)
        if manifest is not None:
            sources = [s for s in (manifest.get("sources") or []) if s.get("doc_id") == match.doc_id]
            if sources:
                checked = require_registered_source(
                    workspace, case_id=case_id, doc_id=match.doc_id
                )
                if str(checked.get("sha256") or "").lower() != str(match.source_hash).lower():
                    return None, (
                        f"registered source hash != chunk source_hash for {evidence_id}"
                    )
            else:
                registry_note = "doc not in papers registry; trusting current chunk manifest + hash prefix"
    except (PathSafetyError, FileNotFoundError, OSError, ValueError) as exc:
        return None, f"case source registry check failed for {evidence_id}: {exc}"

    live = {
        "evidence_id": match.evidence_id,
        "case_id": match.case_id,
        "doc_id": match.doc_id,
        "source_hash": match.source_hash,
        "processing_version": match.processing_version,
        "page": match.page,
        "chunk_id": match.chunk_id,
        "evidence_kind": "case_chunk",
        "scope": "case",
        "text": match.text,
        "chunk_size_chars": match.chunk_size_chars,
        "chunk_overlap_chars": match.chunk_overlap_chars,
    }
    if registry_note:
        live["registry_note"] = registry_note
    return live, None


def _load_page_span_live(
    workspace: Path,
    evidence_id: str,
    *,
    expected_case_id: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve page-span evidence against real page text, not ID/hash alone."""
    from antenna_agent.papers.evidence import (
        parse_page_evidence_id,
        verify_page_span_localization,
    )
    from antenna_agent.papers.registry import require_registered_source

    parsed = parse_page_evidence_id(evidence_id)
    if parsed is None:
        return None, None
    case_id = str(parsed.get("case_id") or "")
    doc_id = str(parsed.get("doc_id") or "")
    if expected_case_id and case_id != expected_case_id:
        return None, (
            f"page evidence case_id {case_id!r} != trusted {expected_case_id!r}"
        )
    try:
        checked = require_registered_source(
            workspace, case_id=case_id, doc_id=doc_id
        )
    except (PathSafetyError, FileNotFoundError, OSError, ValueError) as exc:
        return None, f"page evidence source unavailable: {exc}"
    digest = str(checked.get("sha256") or "")
    claimed = str(parsed.get("source_hash") or "")
    if claimed not in ("", "nohash") and digest.lower() != claimed.lower():
        return None, f"page evidence source_hash drift for {evidence_id}"

    loc = verify_page_span_localization(
        workspace,
        workspace_rel=str(checked.get("workspace_rel") or ""),
        media_type=str(checked.get("media_type") or ""),
        case_id=case_id,
        doc_id=doc_id,
        page=parsed.get("page"),
        char_start=parsed.get("char_start"),
        char_end=parsed.get("char_end"),
        processing_version=parsed.get("processing_version"),
        expected_source_hash=digest,
    )
    if not loc.get("ok"):
        return None, str(loc.get("error") or "page span localization failed")

    live = {
        "evidence_id": evidence_id,
        "case_id": case_id,
        "doc_id": doc_id,
        "source_hash": digest,
        "processing_version": parsed.get("processing_version"),
        "page": loc.get("page"),
        "char_start": loc.get("char_start"),
        "char_end": loc.get("char_end"),
        "excerpt": loc.get("excerpt"),
        "page_text_length": loc.get("page_text_length"),
        "evidence_kind": "page_span",
        "scope": "case",
        "workspace_rel": checked.get("workspace_rel"),
        "localization_verified": True,
    }
    return live, None


def _build_current_policy(
    *,
    workspace: Path,
    policy: Any | None,
    case_id: str | None,
    knowledge_allow_shared: bool | None,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None,
    knowledge_snapshot: dict[str, Any] | None,
    policy_provided: bool,
) -> tuple[Any | None, list[str]]:
    """Build current access policy; never promote historical dep.authorization.

    ``knowledge_allow_shared is None`` and libraries is None means caller did not
    supply those knobs; ``False`` / ``[]`` are explicit denials and must not OR
    back to a snapshot grant.
    """
    from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, policy_from_snapshot

    errors: list[str] = []
    if policy is not None:
        return policy, errors
    if knowledge_snapshot is not None:
        # Caller-supplied *current* snapshot only (not dep.authorization).
        snap_policy = policy_from_snapshot(knowledge_snapshot)
        if snap_policy is None:
            errors.append("knowledge_snapshot present but not a usable policy")
            return None, errors
        # Explicit call-site flags intersect / override snapshot when provided.
        allow = snap_policy.allow_shared
        libs = set(snap_policy.allowed_libraries)
        if knowledge_allow_shared is not None:
            allow = bool(knowledge_allow_shared)
        if knowledge_allowed_libraries is not None:
            libs = {str(x).lower() for x in knowledge_allowed_libraries}
        if knowledge_allow_shared is False:
            allow = False
            libs = set()
        return (
            KnowledgeAccessPolicy(
                case_id=case_id or snap_policy.case_id,
                allow_shared=bool(allow) and bool(libs),
                allowed_libraries=frozenset(libs),
                allowed_private_sources=snap_policy.allowed_private_sources,
                aedt_version=snap_policy.aedt_version,
                pyaedt_version=snap_policy.pyaedt_version,
            ),
            errors,
        )
    if knowledge_allow_shared is None and knowledge_allowed_libraries is None and not policy_provided:
        # No current policy knobs — minimum privilege / needs_policy for KB.
        return (
            KnowledgeAccessPolicy(
                case_id=case_id,
                allow_shared=False,
                allowed_libraries=frozenset(),
            ),
            errors,
        )
    allow = bool(knowledge_allow_shared) if knowledge_allow_shared is not None else False
    if knowledge_allowed_libraries is None:
        libs: set[str] = set()
    else:
        libs = {str(x).lower() for x in knowledge_allowed_libraries}
    if knowledge_allow_shared is False:
        allow = False
        libs = set()
    return (
        KnowledgeAccessPolicy(
            case_id=case_id,
            allow_shared=bool(allow) and bool(libs),
            allowed_libraries=frozenset(libs),
        ),
        errors,
    )


def resolve_live_dependency_blocks(
    workspace: Path,
    snapshot: dict[str, Any] | None,
    *,
    policy: Any | None = None,
    case_id: str | None = None,
    knowledge_allow_shared: bool | None = None,
    knowledge_allowed_libraries: list[str] | tuple[str, ...] | None = None,
    knowledge_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild live evidence rows for declared dependencies from current commits.

    Session/history blocks and frozen authorization snapshots are never accepted
    as authoritative live grants. ``resolve_live`` callers must inject current policy.
    """
    from antenna_agent.knowledge.manage import evidence_still_valid, load_visible_corpus

    errors: list[str] = []
    notes: list[str] = []
    if not isinstance(snapshot, dict):
        return {
            "ok": False,
            "status": "missing_snapshot",
            "live_blocks": [],
            "errors": ["dependency snapshot missing; cannot treat as empty-success"],
            "dependencies_valid": False,
        }

    claimed_hash = snapshot.get("dependency_hash")
    recomputed = dependency_digest(snapshot)
    if claimed_hash not in (None, "") and str(claimed_hash) != recomputed:
        return {
            "ok": False,
            "status": "snapshot_mutated",
            "live_blocks": [],
            "errors": ["dependency_hash mismatch versus recomputed snapshot"],
            "dependencies_valid": False,
            "recomputed_dependency_hash": recomputed,
            "claimed_dependency_hash": claimed_hash,
        }

    deps = list(snapshot.get("dependencies") or [])
    syn = snapshot.get("synthetic_config") or {}
    plan_case = case_id or (syn.get("case_id") if isinstance(syn, dict) else None)

    syn_check: dict[str, Any] | None = None
    if isinstance(syn, dict) and syn.get("authorized"):
        syn_check = verify_synthetic_config_currency(
            workspace, syn, plan_case_id=str(plan_case) if plan_case else None
        )
        if not syn_check.get("ok"):
            # Authorized synthetic claims must stay current even alongside evidence.
            if not deps:
                return {
                    "ok": False,
                    "status": syn_check.get("status") or "config_stale_or_mismatch",
                    "live_blocks": [],
                    "errors": list(syn_check.get("errors") or []),
                    "dependencies_valid": False,
                    "synthetic_config_check": syn_check,
                }
            errors.extend(syn_check.get("errors") or [])

    if not deps:
        if syn.get("authorized") and syn_check and syn_check.get("ok"):
            return {
                "ok": True,
                "status": "synthetic_config_only",
                "live_blocks": [],
                "errors": [],
                "dependencies_valid": True,
                "synthetic_config": syn,
                "synthetic_config_check": syn_check,
                "note": (
                    "Empty evidence deps allowed only after re-reading authorized "
                    "synthetic config path with matching identity"
                ),
            }
        if syn.get("authorized"):
            return {
                "ok": False,
                "status": (syn_check or {}).get("status") or "config_stale_or_mismatch",
                "live_blocks": [],
                "errors": list((syn_check or {}).get("errors") or errors)
                or ["authorized synthetic_config failed currency check"],
                "dependencies_valid": False,
                "synthetic_config_check": syn_check,
            }
        return {
            "ok": False,
            "status": "empty_deps_unauthorized",
            "live_blocks": [],
            "errors": [
                "empty dependency list is not a successful skip; "
                "require authorized synthetic_config or real evidence deps"
            ],
            "dependencies_valid": False,
        }

    current_policy, policy_errors = _build_current_policy(
        workspace=workspace,
        policy=policy,
        case_id=str(plan_case) if plan_case else None,
        knowledge_allow_shared=knowledge_allow_shared,
        knowledge_allowed_libraries=knowledge_allowed_libraries,
        knowledge_snapshot=knowledge_snapshot,
        policy_provided=policy is not None,
    )
    errors.extend(policy_errors)
    if current_policy is None:
        return {
            "ok": False,
            "status": "needs_policy",
            "live_blocks": [],
            "errors": errors or ["current knowledge policy required"],
            "dependencies_valid": False,
        }

    # KB corpus is only authoritative for kb|* rows; notes are informational.
    corpus, corpus_notes = load_visible_corpus(workspace, current_policy)
    notes.extend(list(corpus_notes or [])[:10])
    by_eid = {
        str(c.get("evidence_id")): c
        for c in corpus
        if isinstance(c.get("evidence_id"), str)
    }

    live_blocks: list[dict[str, Any]] = []
    kb_requested = False
    for dep in deps:
        if not isinstance(dep, dict):
            errors.append("dependency entry is not an object")
            continue
        eid = dep.get("evidence_id")
        if not eid:
            if dep.get("kind") in {"synthetic_config", "software", "authorization"}:
                continue
            errors.append("dependency missing evidence_id")
            continue
        eid_s = str(eid)

        # 1) Case-RAG chunk evidence
        case_live, case_err = _load_case_chunk_live(
            workspace, eid_s, expected_case_id=str(plan_case) if plan_case else None
        )
        if case_err is not None:
            errors.append(case_err)
            continue
        if case_live is not None:
            for field in ("source_hash", "revision_id", "processing_version"):
                if dep.get(field) not in (None, "") and dep.get(field) != case_live.get(
                    field
                ):
                    errors.append(f"dependency field drift {field} for {eid_s}")
                    break
            else:
                live_blocks.append(case_live)
            continue

        # 2) Page-span paper evidence
        page_live, page_err = _load_page_span_live(
            workspace, eid_s, expected_case_id=str(plan_case) if plan_case else None
        )
        if page_err is not None:
            errors.append(page_err)
            continue
        if page_live is not None:
            for field in ("source_hash", "revision_id", "processing_version"):
                if dep.get(field) not in (None, "") and dep.get(field) != page_live.get(
                    field
                ):
                    errors.append(f"dependency field drift {field} for {eid_s}")
                    break
            else:
                live_blocks.append(page_live)
            continue

        # 3) Shared / case KB revision rows
        kb_requested = kb_requested or eid_s.startswith("kb|")
        live = by_eid.get(eid_s)
        if live is None:
            errors.append(f"dependency evidence unavailable or revoked: {eid_s}")
            continue
        for field in ("source_hash", "revision_id", "processing_version"):
            if dep.get(field) not in (None, "") and dep.get(field) != live.get(field):
                errors.append(f"dependency field drift {field} for {eid_s}")
                break
        else:
            live_blocks.append(dict(live))

    kb_live = [b for b in live_blocks if str(b.get("evidence_id") or "").startswith("kb|")]
    if kb_live:
        recheck = evidence_still_valid(workspace, kb_live, current_policy)
        if not recheck.get("ok"):
            errors.extend(recheck.get("reasons") or ["kb evidence no longer valid"])
            live_blocks = [
                b
                for b in live_blocks
                if not str(b.get("evidence_id") or "").startswith("kb|")
            ] + list(recheck.get("accepted") or [])

    evidence_dep_count = sum(
        1 for d in deps if isinstance(d, dict) and d.get("evidence_id")
    )
    ok = not errors and len(
        [b for b in live_blocks if b.get("evidence_id")]
    ) == evidence_dep_count

    out_errors = list(errors)
    # Corpus visibility notes are not hard failures unless KB rows were requested
    # and resolution already failed for other reasons — keep them as notes.
    return {
        "ok": ok,
        "status": "resolved" if ok else "needs_evidence",
        "live_blocks": live_blocks,
        "errors": out_errors,
        "notes": notes if kb_requested else [],
        "dependencies_valid": ok,
        "policy_case_id": getattr(current_policy, "case_id", None),
        "policy_allow_shared": getattr(current_policy, "allow_shared", None),
        "recomputed_dependency_hash": recomputed,
        "claimed_dependency_hash": claimed_hash,
        "synthetic_config_check": syn_check,
    }


def persist_dependency_snapshot(
    workspace: Path,
    snapshot: dict[str, Any],
    *,
    case_id: str,
) -> dict[str, Any]:
    """Write immutable full snapshot under reports/development; return controlled ref."""
    digest = snapshot.get("dependency_hash") or dependency_digest(snapshot)
    rel = f"{SNAPSHOT_DIR_REL}/{case_id}/{digest}.json"
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(snapshot)
    payload["dependency_hash"] = digest
    payload["owner"] = SNAPSHOT_OWNER
    payload["case_id"] = case_id
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PathSafetyError(
                f"dependency snapshot path occupied by unreadable file: {rel}: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise PathSafetyError(
                f"dependency snapshot path occupied by non-object: {rel}"
            )
        if existing.get("owner") != SNAPSHOT_OWNER:
            raise PathSafetyError(
                f"foreign dependency snapshot occupies digest path: {rel}"
            )
        if existing.get("case_id") != case_id:
            raise PathSafetyError(
                f"dependency snapshot case_id mismatch on reuse: "
                f"{existing.get('case_id')!r} != {case_id!r}"
            )
        existing_digest = dependency_digest(existing)
        claimed = existing.get("dependency_hash")
        if claimed != digest or existing_digest != digest:
            raise PathSafetyError(
                f"dependency snapshot content mismatch at {rel}; refuse reuse claim"
            )
        # Normative body must match what we would write (owner/case already set).
        check_payload = dict(existing)
        check_payload["owner"] = SNAPSHOT_OWNER
        check_payload["case_id"] = case_id
        check_payload["dependency_hash"] = digest
        if dependency_digest(check_payload) != digest:
            raise PathSafetyError(
                f"dependency snapshot normative digest mismatch at {rel}"
            )
        return {
            "ok": True,
            "snapshot_rel": rel.replace("\\", "/"),
            "dependency_hash": digest,
            "reused": True,
        }
    write_new_json_file(path, payload)
    return {
        "ok": True,
        "snapshot_rel": rel.replace("\\", "/"),
        "dependency_hash": digest,
        "reused": False,
    }


def load_dependency_snapshot(
    workspace: Path,
    snapshot_rel: str | None,
    *,
    expected_hash: str | None = None,
    expected_case_id: str | None = None,
) -> dict[str, Any] | None:
    if not snapshot_rel:
        return None
    path = resolve_under_workspace(workspace, snapshot_rel)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    if data.get("owner") != SNAPSHOT_OWNER:
        raise ValueError(
            f"foreign or unowned dependency snapshot: {snapshot_rel} "
            f"(owner={data.get('owner')!r})"
        )
    if data.get("case_id") in (None, ""):
        raise ValueError(
            f"dependency snapshot missing case_id (not proven): {snapshot_rel}"
        )
    if expected_case_id is not None and data.get("case_id") != expected_case_id:
        raise ValueError(
            f"dependency snapshot case_id mismatch: {data.get('case_id')!r}"
        )
    recomputed = dependency_digest(data)
    claimed = data.get("dependency_hash")
    if claimed and str(claimed) != recomputed:
        raise ValueError("stored dependency snapshot hash mismatch")
    if expected_hash and recomputed != expected_hash:
        raise ValueError("dependency snapshot hash != expected plan dependency_hash")
    return data
