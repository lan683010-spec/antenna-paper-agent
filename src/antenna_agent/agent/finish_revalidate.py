"""Shared finish-answer revalidation for tool path, cache replay, and finalize.

Keeps case-RAG and knowledge citations on one verification path: parse actual
citations first, re-check only cited KB evidence against the live corpus, then
merge live KB rows with retained case blocks for full citation verify.
"""

from __future__ import annotations

from typing import Any

from antenna_agent.rag.generate import verify_citations


def _is_kb_eid(eid: Any) -> bool:
    return isinstance(eid, str) and eid.startswith("kb|")


def _policy_from_ctx(ctx: Any):
    from antenna_agent.knowledge.policy import KnowledgeAccessPolicy

    return KnowledgeAccessPolicy(
        case_id=ctx.case_id,
        allow_shared=bool(ctx.knowledge_allow_shared),
        allowed_libraries=frozenset(ctx.knowledge_allowed_libraries),
        allowed_private_sources=frozenset(ctx.knowledge_allowed_private_sources),
        aedt_version=ctx.knowledge_aedt_version,
        pyaedt_version=ctx.knowledge_pyaedt_version,
    )


def _authorization_still_compatible(ctx: Any, policy: Any) -> tuple[bool, list[str]]:
    if not ctx.knowledge_snapshot:
        return True, []
    from antenna_agent.knowledge.policy import policy_snapshot, snapshots_compatible

    current_snap = policy_snapshot(policy, ctx.workspace)
    stored = {
        "case_id": ctx.knowledge_snapshot.get("case_id", ctx.case_id),
        "allow_shared": ctx.knowledge_snapshot.get(
            "allow_shared", ctx.knowledge_allow_shared
        ),
        "allowed_libraries": ctx.knowledge_snapshot.get("allowed_libraries") or [],
        "allowed_private_sources": ctx.knowledge_snapshot.get("allowed_private_sources")
        or [],
        "aedt_version": ctx.knowledge_snapshot.get(
            "aedt_version", ctx.knowledge_aedt_version
        ),
        "pyaedt_version": ctx.knowledge_snapshot.get(
            "pyaedt_version", ctx.knowledge_pyaedt_version
        ),
    }
    if snapshots_compatible(stored, current_snap):
        return True, []
    return False, ["knowledge authorization changed; re-retrieve before finish"]


def merge_blocks_for_citation_verify(
    *,
    evidence_blocks: list[dict[str, Any]],
    live_kb_accepted: list[dict[str, Any]],
    cited_ids: set[str],
) -> list[dict[str, Any]]:
    """Merge live KB rows with session case (and other non-kb) blocks.

    Uncited historical KB rows are intentionally omitted from the verify set so
    a disabled unused source cannot poison an otherwise valid finish.
    """
    live_by_id = {
        b["evidence_id"]: b
        for b in live_kb_accepted
        if isinstance(b.get("evidence_id"), str)
    }
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in evidence_blocks or []:
        eid = block.get("evidence_id")
        if not isinstance(eid, str) or not eid:
            continue
        if _is_kb_eid(eid):
            if eid not in cited_ids:
                continue
            live = live_by_id.get(eid)
            if live is None:
                continue
            if eid not in seen:
                merged.append(live)
                seen.add(eid)
            continue
        if eid not in seen:
            merged.append(block)
            seen.add(eid)
    # Live KB accepted but not already present (should already be covered).
    for eid, live in live_by_id.items():
        if eid in cited_ids and eid not in seen:
            merged.append(live)
            seen.add(eid)
    return merged


def revalidate_finish_payload(
    result: dict[str, Any],
    *,
    ctx: Any,
    evidence_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-check finish payloads (including idempotent cache replay).

    Idempotent tool payloads may reuse prior computation, but authorization and
    cited-evidence currency must be judged against the live corpus/policy.
    Case-RAG fragments are retained when mixed with validated KB rows.
    """
    if not result.get("finished"):
        return result

    from antenna_agent.knowledge.manage import evidence_still_valid

    citations = list(result.get("citations") or [])
    cited_ids = {
        str(c.get("evidence_id"))
        for c in citations
        if isinstance(c, dict) and isinstance(c.get("evidence_id"), str) and c.get("evidence_id")
    }
    blocks_by_id = {
        str(b["evidence_id"]): b
        for b in (evidence_blocks or [])
        if isinstance(b.get("evidence_id"), str) and b.get("evidence_id")
    }

    cited_kb_ids = {eid for eid in cited_ids if _is_kb_eid(eid)}
    cited_kb_blocks = [blocks_by_id[eid] for eid in cited_kb_ids if eid in blocks_by_id]
    missing_cited = sorted(eid for eid in cited_ids if eid not in blocks_by_id)

    # No KB citations → case-only (or empty) verify against session blocks.
    if not cited_kb_ids:
        if citations and evidence_blocks:
            verification = verify_citations(citations, evidence_blocks)
            if not verification["ok"]:
                out = dict(result)
                out.update(
                    {
                        "answer": None,
                        "answer_status": "citation_rejected",
                        "citations": [],
                        "citation_ok": False,
                        "errors": verification["reasons"],
                        "validity_rechecked": True,
                        "revalidate": {"ok": False, "skipped_uncited_kb": True},
                    }
                )
                return out
            out = dict(result)
            out["citations"] = verification["accepted"]
            out["citation_ok"] = True
            out["validity_rechecked"] = True
            out["revalidate"] = {"ok": True, "skipped": "no_cited_kb"}
            return out
        out = dict(result)
        out["validity_rechecked"] = True
        out["revalidate"] = {"ok": True, "skipped": "no_citations_or_blocks"}
        return out

    if missing_cited:
        out = dict(result)
        out.update(
            {
                "answer": None,
                "answer_status": "citation_rejected",
                "citations": [],
                "citation_ok": False,
                "errors": [f"unknown evidence_id: {eid}" for eid in missing_cited],
                "validity_rechecked": True,
            }
        )
        return out

    policy = _policy_from_ctx(ctx)
    auth_ok, auth_errors = _authorization_still_compatible(ctx, policy)
    if not auth_ok:
        out = dict(result)
        out.update(
            {
                "answer": None,
                "answer_status": "needs_evidence",
                "citations": [],
                "citation_ok": False,
                "errors": auth_errors,
                "validity_rechecked": True,
                "idempotent_replay": result.get("idempotent_replay"),
            }
        )
        return out

    live = evidence_still_valid(ctx.workspace, cited_kb_blocks, policy)
    if not live.get("ok"):
        out = dict(result)
        out.update(
            {
                "answer": None,
                "answer_status": "needs_evidence",
                "citations": [],
                "citation_ok": False,
                "errors": live.get("reasons")
                or ["cited knowledge evidence no longer valid under current knowledge"],
                "validity_rechecked": True,
                "revalidate": live,
                "idempotent_replay": result.get("idempotent_replay"),
            }
        )
        return out

    merged = merge_blocks_for_citation_verify(
        evidence_blocks=list(evidence_blocks or []),
        live_kb_accepted=list(live.get("accepted") or []),
        cited_ids=cited_ids,
    )
    verification = verify_citations(citations, merged)
    out = dict(result)
    out["validity_rechecked"] = True
    out["revalidate"] = live
    if not verification["ok"]:
        out.update(
            {
                "answer": None,
                "answer_status": "citation_rejected",
                "citations": [],
                "citation_ok": False,
                "errors": verification["reasons"],
                "rejected_citations": verification.get("rejected"),
            }
        )
        return out
    out["citations"] = verification["accepted"]
    out["citation_ok"] = True
    return out
