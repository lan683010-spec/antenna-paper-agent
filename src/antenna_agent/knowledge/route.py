"""Role/version/access-aware knowledge routing with optional E5 semantic ranking."""

from __future__ import annotations

import math
import re
from typing import Any

from antenna_agent.knowledge.manage import load_visible_corpus
from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, effective_shared_libraries
from antenna_agent.knowledge.schema import ROLE_TO_EVIDENCE
from antenna_agent.rag.keyword import query_terms, tokenize

# Chinese question terms → English retrieval anchors for official/sample docs.
# Keyword expansion is a supplement; semantic path must not depend only on this table.
_CN_EXPAND: dict[str, tuple[str, ...]] = {
    "自由空间": ("free", "space", "wavelength", "lambda"),
    "波长": ("wavelength", "lambda"),
    "半波": ("half-wave", "half", "wave", "dipole"),
    "偶极子": ("dipole",),
    "端口": ("port", "lumped"),
    "辐射": ("radiation", "boundary"),
    "边界": ("boundary", "radiation"),
    "积分": ("integration", "line"),
    "材料": ("material",),
    "手册": ("manual", "hfss"),
    "公式": ("formula", "wavelength"),
    "示例": ("example", "dipole"),
    "微带": ("patch", "microstrip", "substrate", "permittivity", "εr"),
    "贴片": ("patch", "microstrip"),
    "基板": ("substrate", "dielectric", "permittivity"),
    "轴比": ("axial", "ratio", "polarization"),
    "增益": ("gain", "directivity"),
    "带宽": ("bandwidth", "return", "loss", "vswr"),
    "阵列": ("array", "mutual", "coupling", "grating", "lobe", "scan"),
    "扫频": ("sweep", "interpolating", "delta", "mesh"),
    "栅瓣": ("grating", "lobe", "scan", "angle"),
    "波端口": ("wave", "port"),
    "极化": ("polarization", "cross-pol"),
    "回波损耗": ("return", "loss"),
    "网格": ("mesh",),
}


def infer_question_roles(question: str) -> list[str]:
    q = question.lower()
    roles: list[str] = []
    if re.search(r"\btable\s+(?:[ivxlcdm]+|\d+)\b", q) or any(
        k in q
        for k in (
            "paper",
            "target size",
            "from paper",
            "paper dimension",
            "explicit dimension",
            "论文",
            "目标尺寸",
            "表 i",
        )
    ):
        roles.append("target_paper")
    if any(k in question for k in ("自由空间", "波长", "半波", "理论", "轴比", "增益", "带宽", "微带", "贴片", "基板", "极化", "回波损耗")) or any(
        k in q
        for k in (
            "wavelength",
            "lambda",
            "half-wave",
            "half wave",
            "theory",
            "estimate",
            "ieee std 145",
            "axial ratio",
            "directivity",
            "gain",
            "bandwidth",
            "vswr",
            "return loss",
            "polarization",
            "cross-pol",
            "microstrip",
            "patch",
            "substrate",
            "permittivity",
            "εr",
        )
    ):
        roles.append("theory")
    if any(k in question for k in ("端口", "辐射", "边界", "手册", "扫频", "网格")) or any(
        k in q
        for k in (
            "lumped port",
            "wave port",
            "coaxial",
            "probe",
            "integration line",
            "radiation",
            "boundary",
            "pml",
            "hfss",
            "manual",
            "setup",
            "sweep",
            "interpolating",
            "delta s",
            "mesh",
        )
    ):
        roles.append("solver_manual")
    if any(k in q for k in ("pyaedt", "api", "create_box", "modeler", "lumped_port(", "aedt")):
        roles.append("api_reference")
    if any(
        k in q
        for k in (
            "array",
            "mutual coupling",
            "grating lobe",
            "scan angle",
            "阵列",
            "互耦",
            "栅瓣",
            "扫描角",
        )
    ):
        if "theory" not in roles:
            roles.append("theory")
    if any(k in question for k in ("示例", "模板")) or any(
        k in q for k in ("example", "dipole demo", "3d component", "template")
    ):
        roles.append("modeling_example")
    if not roles:
        roles = ["theory", "solver_manual", "api_reference"]
    return roles


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "for",
        "to",
        "of",
        "in",
        "on",
        "is",
        "be",
        "as",
        "at",
        "by",
        "with",
        "from",
        "this",
        "that",
        "into",
        "not",
        "no",
        "do",
        "does",
        "can",
        "how",
        "what",
        "when",
        "where",
        "which",
        "should",
        "must",
        "的",
        "是",
        "和",
        "与",
        "在",
        "了",
        "吗",
        "什么",
        "如何",
    }
)


def expand_query_terms(question: str) -> list[str]:
    terms = [t for t in query_terms(question) if t not in _STOPWORDS]
    expanded: list[str] = list(terms)
    for cn, en_terms in _CN_EXPAND.items():
        if cn in question:
            expanded.extend(en_terms)
    seen: set[str] = set()
    out: list[str] = []
    for t in expanded:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _keyword_score(question: str, text: str) -> tuple[float, tuple[str, ...]]:
    terms = expand_query_terms(question)
    if not terms:
        return 0.0, ()
    body = text.lower()
    matched = tuple(t for t in terms if t in body)
    return (len(matched) / len(terms)), matched


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (na * nb))


def _try_semantic_rank(
    question: str,
    filtered: list[dict[str, Any]],
    *,
    embedder: Any | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank already access/role/version-filtered chunks with E5 when available."""
    meta: dict[str, Any] = {
        "method": "keyword",
        "vector_attempted": False,
        "vector_ok": False,
        "degraded": False,
        "degrade_reason": None,
    }
    if embedder is None:
        return [], meta
    meta["vector_attempted"] = True
    try:
        q_vec = embedder.embed_queries([question])[0]
        passages = [str(c.get("text") or "")[:2000] for c in filtered]
        if not passages or any(not p.strip() for p in passages):
            meta["degraded"] = True
            meta["degrade_reason"] = "empty_passage"
            return [], meta
        p_vecs = embedder.embed_passages(passages)
        ranked: list[dict[str, Any]] = []
        for chunk, vec in zip(filtered, p_vecs):
            score = _cosine(q_vec, vec)
            ranked.append(
                {
                    **chunk,
                    "score": score,
                    "matched_terms": [],
                    "rank_method": "e5",
                    "evidence_kind": chunk.get("evidence_kind")
                    or ROLE_TO_EVIDENCE.get(str(chunk.get("knowledge_role")), "example_hint"),
                }
            )
        ranked.sort(key=lambda r: r["score"], reverse=True)
        meta["method"] = "e5"
        meta["vector_ok"] = True
        if hasattr(embedder, "info"):
            meta["embedding_model_id"] = getattr(embedder.info, "model_id", None)
            meta["embedding_revision"] = getattr(embedder.info, "revision", None)
        return ranked, meta
    except Exception as exc:  # noqa: BLE001
        meta["degraded"] = True
        meta["degrade_reason"] = f"{type(exc).__name__}: {exc}"
        meta["vector_ok"] = False
        return [], meta


def _locator_fields(hit: dict[str, Any]) -> dict[str, Any]:
    """Preserve real source/locator fields; do not invent URL fragments or PDF pages."""
    source_url = hit.get("source_url") or hit.get("source_url_hint")
    anchor = hit.get("anchor") or hit.get("heading") or hit.get("section")
    locator_kind = hit.get("locator_kind")
    if not locator_kind:
        if hit.get("content_format") == "html" or (
            isinstance(hit.get("extraction_method"), str)
            and "html" in str(hit.get("extraction_method"))
        ):
            locator_kind = "html_anchor" if anchor else "html_structure"
        elif hit.get("page") not in (None, "", 1) or hit.get("extraction_method") == "pdf":
            locator_kind = "pdf_page"
        elif anchor:
            locator_kind = "structure_heading"
        else:
            locator_kind = "chunk_id"
    locator = hit.get("locator")
    if not locator:
        if locator_kind == "html_anchor" and source_url and anchor and not str(anchor).startswith("#"):
            # Only form a fragment when source_url is a real URL and anchor is an id.
            if isinstance(source_url, str) and source_url.startswith(("http://", "https://")):
                locator = f"{source_url}#{anchor}"
            else:
                locator = f"anchor:{anchor}"
        elif locator_kind == "html_anchor" and anchor:
            locator = f"anchor:{anchor}"
        elif locator_kind == "pdf_page":
            locator = f"page:{hit.get('page')}"
        elif anchor:
            locator = f"heading:{anchor}"
        else:
            locator = f"chunk:{hit.get('chunk_id')}"
    out = {
        "source_id": hit.get("source_id"),
        "source_url": source_url,
        "source_url_hint": hit.get("source_url_hint") or source_url,
        "path_rel": hit.get("path_rel"),
        "anchor": anchor,
        "heading": hit.get("heading") or anchor,
        "section": hit.get("section") or hit.get("heading") or anchor,
        "locator_kind": locator_kind,
        "locator": locator,
        "content_format": hit.get("content_format"),
        "extraction_method": hit.get("extraction_method"),
    }
    return {k: v for k, v in out.items() if v not in (None, "")}


def hits_to_context_blocks(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for hit in hits:
        page = hit.get("page")
        # HTML structure locators must not pretend to be PDF page=1 by default.
        if page in (None, "") and (
            hit.get("content_format") == "html"
            or (isinstance(hit.get("extraction_method"), str) and "html" in str(hit.get("extraction_method")))
        ):
            page = None
        elif page in (None, ""):
            page = 1
        block = {
            "evidence_id": hit.get("evidence_id"),
            "chunk_id": hit.get("chunk_id"),
            "case_id": hit.get("case_id") or hit.get("library_id") or "shared",
            "doc_id": hit.get("doc_id") or hit.get("source_id"),
            "page": page,
            "source_hash": hit.get("source_hash"),
            "processing_version": hit.get("processing_version"),
            "revision_id": hit.get("revision_id"),
            "semantic_digest": hit.get("semantic_digest"),
            "knowledge_role": hit.get("knowledge_role"),
            "evidence_kind": hit.get("evidence_kind"),
            "aedt_version": hit.get("aedt_version"),
            "pyaedt_version": hit.get("pyaedt_version"),
            "score": hit.get("score"),
            "text": hit.get("text") or hit.get("excerpt") or "",
            "paper_explicit": False,
        }
        block.update(_locator_fields(hit))
        blocks.append(block)
    return blocks


def route_query(
    workspace,
    question: str,
    *,
    policy: KnowledgeAccessPolicy | None = None,
    case_id: str | None = None,
    roles: list[str] | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    top_k: int = 5,
    allow_shared: bool | None = None,
    allowed_libraries: list[str] | None = None,
    embedder: Any | None = None,
    prefer_semantic: bool = True,
) -> dict[str, Any]:
    """Filter by trusted policy / role / version then rank.

    Access and role filters run before relevance truncation. Semantic E5 ranking
    is used when an embedder is provided and cache loads; otherwise keyword
    ranking runs with an explicit degrade marker (never claimed as vector pass).
    """
    if policy is None:
        from antenna_agent.knowledge.policy import KnowledgeAccessPolicy as KAP

        allow = True if allow_shared is None else bool(allow_shared)
        libs = frozenset(x.lower() for x in (allowed_libraries or []))
        if allow and not libs:
            libs = frozenset()
            allow = False if allow_shared is False else allow
        if allow_shared is False:
            allow = False
            libs = frozenset()
        policy = KAP(
            case_id=case_id,
            allow_shared=allow,
            allowed_libraries=libs,
            aedt_version=aedt_version,
            pyaedt_version=pyaedt_version,
        )
    else:
        case_id = policy.case_id
        if aedt_version is None:
            aedt_version = policy.aedt_version
        if pyaedt_version is None:
            pyaedt_version = policy.pyaedt_version

    wanted = roles or infer_question_roles(question)
    allowed_libs = effective_shared_libraries(policy, workspace)
    corpus, freshness_notes = load_visible_corpus(workspace, policy)

    filtered: list[dict[str, Any]] = []
    reject_reasons: list[str] = list(freshness_notes)
    for chunk in corpus:
        role = chunk.get("knowledge_role")
        if role not in wanted:
            continue
        if aedt_version:
            chunk_ver = chunk.get("aedt_version")
            if not chunk_ver:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: aedt_version unknown; not exact match"
                )
                continue
            if chunk_ver != aedt_version:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: aedt_version {chunk_ver} != {aedt_version}"
                )
                continue
        if pyaedt_version:
            chunk_ver = chunk.get("pyaedt_version")
            if not chunk_ver:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: pyaedt_version unknown; not exact match"
                )
                continue
            if chunk_ver != pyaedt_version:
                reject_reasons.append(f"{chunk.get('source_id')}: pyaedt_version mismatch")
                continue
        if chunk.get("scope") == "case" and (not case_id or chunk.get("case_id") != case_id):
            continue
        filtered.append(chunk)

    ranking_meta: dict[str, Any] = {
        "method": "keyword",
        "vector_attempted": False,
        "vector_ok": False,
        "degraded": False,
        "degrade_reason": None,
    }
    ranked: list[dict[str, Any]] = []
    if prefer_semantic and filtered and embedder is not None:
        try:
            from antenna_agent.knowledge.vector_index import search_filtered_knowledge

            ranked, ranking_meta = search_filtered_knowledge(
                workspace, question, filtered, embedder=embedder, top_k=top_k
            )
        except Exception as exc:  # noqa: BLE001
            ranking_meta = {
                "method": "chroma_error",
                "vector_attempted": True,
                "vector_ok": False,
                "degraded": True,
                "degrade_reason": f"{type(exc).__name__}: {exc}",
            }
            ranked = []
    if prefer_semantic and filtered and not ranked:
        ranked, ranking_meta = _try_semantic_rank(question, filtered, embedder=embedder)

    if not ranked:
        for chunk in filtered:
            score, matched = _keyword_score(question, str(chunk.get("text") or ""))
            ranked.append(
                {
                    **chunk,
                    "score": score,
                    "matched_terms": list(matched),
                    "rank_method": "keyword",
                    "evidence_kind": chunk.get("evidence_kind")
                    or ROLE_TO_EVIDENCE.get(str(chunk.get("knowledge_role")), "example_hint"),
                }
            )
        ranked.sort(key=lambda r: r["score"], reverse=True)
        if ranking_meta.get("vector_attempted") and not ranking_meta.get("vector_ok"):
            ranking_meta["method"] = "keyword_degraded"
        else:
            ranking_meta["method"] = "keyword"

    if ranking_meta.get("method") == "e5":
        hits = [r for r in ranked if r["score"] > 0.15][:top_k]
        if not hits:
            # Fall back to keyword if semantic scores are all weak.
            ranked = []
            for chunk in filtered:
                score, matched = _keyword_score(question, str(chunk.get("text") or ""))
                ranked.append(
                    {
                        **chunk,
                        "score": score,
                        "matched_terms": list(matched),
                        "rank_method": "keyword_after_weak_e5",
                        "evidence_kind": chunk.get("evidence_kind")
                        or ROLE_TO_EVIDENCE.get(
                            str(chunk.get("knowledge_role")), "example_hint"
                        ),
                    }
                )
            ranked.sort(key=lambda r: r["score"], reverse=True)
            ranking_meta["method"] = "keyword_after_weak_e5"
            hits = [r for r in ranked if r["score"] > 0][:top_k]
    else:
        hits = [r for r in ranked if r["score"] > 0][:top_k]

    stop_reason = None
    if not policy.allow_shared and not any(c.get("scope") == "case" for c in corpus):
        if not corpus:
            stop_reason = "no_active_sources"
    if stop_reason is None:
        if not corpus:
            stop_reason = "no_active_sources"
        elif not filtered:
            stop_reason = "role_or_version_filter_empty"
        elif not hits:
            stop_reason = "no_keyword_hit"

    hit_rows = []
    for h in hits:
        row = {
            "source_id": h.get("source_id"),
            "chunk_id": h.get("chunk_id"),
            "evidence_id": h.get("evidence_id"),
            "revision_id": h.get("revision_id"),
            "semantic_digest": h.get("semantic_digest"),
            "knowledge_role": h.get("knowledge_role"),
            "evidence_kind": h.get("evidence_kind"),
            "version": h.get("version"),
            "aedt_version": h.get("aedt_version"),
            "pyaedt_version": h.get("pyaedt_version"),
            "source_hash": h.get("source_hash"),
            "processing_version": h.get("processing_version"),
            "score": h.get("score"),
            "matched_terms": h.get("matched_terms"),
            "rank_method": h.get("rank_method"),
            "gaps": h.get("gaps"),
            "heading": h.get("heading"),
            "text": h.get("text"),
            "excerpt": str(h.get("text") or "")[:800],
            "case_id": h.get("case_id"),
            "library_id": h.get("library_id"),
            "doc_id": h.get("doc_id") or h.get("source_id"),
            "page": h.get("page"),
            "paper_explicit": False,
            "content_format": h.get("content_format"),
            "extraction_method": h.get("extraction_method"),
            "path_rel": h.get("path_rel"),
            "source_url": h.get("source_url") or h.get("source_url_hint"),
            "source_url_hint": h.get("source_url_hint") or h.get("source_url"),
            "anchor": h.get("anchor") or h.get("heading") or h.get("section"),
        }
        row.update(_locator_fields(row))
        if row.get("page") in (None, "") and row.get("locator_kind") not in {
            "html_anchor",
            "html_structure",
        }:
            row["page"] = 1
        hit_rows.append(row)
    blocks = hits_to_context_blocks(hit_rows)
    return {
        "ok": True,
        "question": question,
        "case_id": case_id,
        "inferred_roles": wanted if roles is None else None,
        "requested_roles": wanted,
        "allow_shared": policy.allow_shared,
        "allowed_shared_libraries": allowed_libs,
        "hits": hit_rows,
        "context_blocks": blocks,
        "new_evidence_ids": [b["evidence_id"] for b in blocks if b.get("evidence_id")],
        "reject_notes": reject_reasons[:40],
        "stop_reason": stop_reason,
        "needs_evidence": stop_reason is not None,
        "ranking": ranking_meta,
        "note": (
            "Trusted policy ∩ role/version/access filters precede ranking. "
            "E5 scores are relevance only, not authority. "
            "Keyword expansion ≠ semantic vector pass. "
            "Theory/example values are never paper_explicit."
        ),
    }
