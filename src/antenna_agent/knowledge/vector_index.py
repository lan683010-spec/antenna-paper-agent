"""Persist shared-knowledge chunks via existing rag/index Chroma publish contract."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from antenna_agent.knowledge.manage import load_revision_payload
from antenna_agent.knowledge.registry import get_source
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.rag.documents import DEFAULT_CHUNK_OVERLAP_CHARS, DEFAULT_CHUNK_SIZE_CHARS, ChunkRecord
from antenna_agent.rag.embeddings import LocalE5Embedder
from antenna_agent.rag.index import IndexIdentity, build_or_replace_index, load_case_index_pointer, vector_search
from antenna_agent.rag.resource_id import collection_name
from antenna_agent.report_io import replace_owned_pointer_file

KNOWLEDGE_PERSIST_REL = "indexes/knowledge_chroma"
_KNOWLEDGE_EMBED_MAX = 1600
_KNOWLEDGE_EMBED_OVERLAP = 160
VECTOR_SPLIT_CONTRACT = "character_and_token_windows_v1"
POINTER_DIR_REL = "reports/development/knowledge/vector_pointers"
VECTOR_POINTER_OWNER = "antenna_agent.knowledge_vector_pointer"


def knowledge_case_id(source_id: str) -> str:
    # ChunkRecord case_id charset: letters, digits, _ . -
    return f"kb.{source_id}"


def _split_oversized_knowledge_text(
    text: str,
    *,
    base_chunk_id: str,
    max_chars: int = _KNOWLEDGE_EMBED_MAX,
    overlap: int = _KNOWLEDGE_EMBED_OVERLAP,
    passage_fits: Callable[[str], bool] | None = None,
) -> list[tuple[str, str, tuple[str, ...]]]:
    if len(text) <= max_chars and (passage_fits is None or passage_fits(text)):
        return [(text, base_chunk_id, ())]
    pieces: list[tuple[str, str, tuple[str, ...]]] = []
    start = 0
    part = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if passage_fits is not None and not passage_fits(text[start:end]):
            low, high = start, end
            while high - low > 1:
                middle = (low + high) // 2
                if passage_fits(text[start:middle]):
                    low = middle
                else:
                    high = middle
            if low == start:
                raise ValueError("embedding token budget cannot fit one source character")
            end = low
        piece = text[start:end]
        suffix = f"__split{part}"
        pieces.append((piece, f"{base_chunk_id}{suffix}", ("split_oversized_knowledge_chunk",)))
        part += 1
        if end >= len(text):
            break
        start = end - min(overlap, len(piece) // 2)
    return pieces


def _chunks_to_records(
    source_id: str, revision: dict[str, Any], *,
    passage_fits: Callable[[str], bool] | None = None,
) -> list[ChunkRecord]:
    case_id = knowledge_case_id(source_id)
    records: list[ChunkRecord] = []
    for chunk in revision.get("chunks") or []:
        text = str(chunk.get("text") or "")
        if not text.strip():
            continue
        base_id = str(chunk.get("chunk_id"))
        base_gaps = tuple(chunk.get("gaps") or ())
        for piece, chunk_id, extra_gaps in _split_oversized_knowledge_text(
            text, base_chunk_id=base_id, passage_fits=passage_fits,
        ):
            records.append(
                ChunkRecord(
                    case_id=case_id,
                    doc_id=str(chunk.get("doc_id") or source_id),
                    source_hash=str(chunk.get("source_hash") or revision.get("source_hash") or ""),
                    page=int(chunk.get("page") or 1),
                    section=chunk.get("section") or chunk.get("heading") or chunk.get("anchor"),
                    figure_id=None,
                    chunk_id=chunk_id,
                    evidence_id=str(chunk.get("evidence_id")) + (
                        f"|split:{chunk_id.removeprefix(base_id + '__split')}"
                        if extra_gaps else ""
                    ),
                    text=piece,
                    extraction_method=str(chunk.get("extraction_method") or "knowledge"),
                    processing_version=str(
                        chunk.get("processing_version") or revision.get("processing_version") or ""
                    ),
                    chunk_size_chars=DEFAULT_CHUNK_SIZE_CHARS,
                    chunk_overlap_chars=DEFAULT_CHUNK_OVERLAP_CHARS,
                    gaps=tuple(dict.fromkeys([*base_gaps, *extra_gaps])),
                )
            )
    return records


def publish_source_revision_index(
    workspace: Path,
    source_id: str,
    revision_id: str,
    *,
    embedder: LocalE5Embedder | None = None,
    persist_rel: str = KNOWLEDGE_PERSIST_REL,
) -> dict[str, Any]:
    """Publish one source revision to Chroma. Failures do not roll back registry."""
    revision = load_revision_payload(workspace, source_id, revision_id)
    if not revision:
        return {"ok": False, "error": "revision_missing"}
    if not revision.get("chunks"):
        return {"ok": False, "error": "no_chunks"}
    try:
        emb = embedder or LocalE5Embedder(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"embedder_unavailable:{type(exc).__name__}:{exc}",
            "degraded": True,
        }
    pointer_rel = f"{POINTER_DIR_REL}/{source_id}.json"
    pointer = resolve_under_workspace(workspace, pointer_rel)
    from antenna_agent.hashing import sha256_file, sha256_text
    from antenna_agent.security.approval import assert_approval

    appr_kw: dict[str, Any] = {
        "workspace": workspace,
        "target": pointer_rel.replace("\\", "/"),
        "content_hash": f"sha256:{sha256_text(f'{source_id}|{revision_id}')}",
    }
    if pointer.is_file():
        digest = sha256_file(pointer)
        appr_kw["target_hash"] = f"sha256:{digest}"
    assert_approval("publish_knowledge_vector", **appr_kw)
    records = _chunks_to_records(
        source_id, revision, passage_fits=getattr(emb, "passage_fits", None),
    )
    if not records:
        return {"ok": False, "error": "no_chunks"}

    case_id = knowledge_case_id(source_id)
    identity = IndexIdentity(
        case_id=case_id,
        source_hashes=tuple(sorted({c.source_hash for c in records})),
        chunk_size_chars=DEFAULT_CHUNK_SIZE_CHARS,
        chunk_overlap_chars=DEFAULT_CHUNK_OVERLAP_CHARS,
        embedding_model_id=emb.info.model_id,
        embedding_revision=emb.info.revision,
        embedding_dimension=emb.info.dimension,
        processing_version=str(revision.get("processing_version") or ""),
        normalize=emb.info.normalize,
        query_prefix=emb.info.query_prefix,
        passage_prefix=emb.info.passage_prefix,
    )
    # Bind knowledge revision into identity via processing_version already; also
    # encode revision_id in a sidecar pointer under knowledge/.
    try:
        result = build_or_replace_index(
            workspace=workspace,
            persist_rel=persist_rel,
            identity=identity,
            chunks=records,
            embedder=emb,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "degraded": True}
    meta = {
        "owner": VECTOR_POINTER_OWNER,
        "source_id": source_id,
        "revision_id": revision_id,
        "case_id": case_id,
        "identity_key": identity.key(),
        "collection": result.get("collection") or result.get("collection_name"),
        "persist_rel": persist_rel,
        "source_hash": revision.get("source_hash"),
        "processing_version": revision.get("processing_version"),
        "split_contract": VECTOR_SPLIT_CONTRACT,
        "embedding_model_id": emb.info.model_id,
        "embedding_revision": emb.info.revision,
        "embedding_dimension": emb.info.dimension,
        "publish": {
            "ok": True,
            "collection": result.get("collection") or result.get("collection_name"),
            "count": result.get("count"),
            "identity_key": identity.key(),
        },
    }
    pointer = resolve_under_workspace(workspace, pointer_rel)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = None
        if pointer.is_file():
            previous = json.loads(pointer.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                raise PathSafetyError(f"foreign vector pointer (non-object): {pointer}")
            if previous.get("owner") not in (None, VECTOR_POINTER_OWNER):
                # Legacy W05-R3 pointers lacked owner; only accept same source_id.
                if previous.get("source_id") != source_id:
                    raise PathSafetyError(f"foreign vector pointer: {pointer}")
            expect = (
                {"owner": VECTOR_POINTER_OWNER, "source_id": source_id}
                if previous.get("owner") == VECTOR_POINTER_OWNER
                else None
            )
        else:
            expect = None
        # Legacy W05 pointers lacked owner: migrate in place without delete-first.
        # Only same source_id may be claimed; never treat arbitrary strings as ownership.
        if previous is not None and previous.get("owner") != VECTOR_POINTER_OWNER:
            if previous.get("source_id") != source_id:
                raise PathSafetyError(f"refusing to overwrite unrelated pointer: {pointer}")
            # Atomic replace via temp+os.replace after validating identity fields we know.
            from antenna_agent.report_io import write_new_json_file
            import os
            import uuid as _uuid

            tmp = pointer.with_name(
                f"{pointer.name}.tmp-{os.getpid()}-{_uuid.uuid4().hex}"
            )
            write_new_json_file(tmp, meta)
            os.replace(tmp, pointer)
        else:
            replace_owned_pointer_file(
                pointer,
                meta,
                owner_key=VECTOR_POINTER_OWNER,
                expect_identity=expect,
            )
    except PathSafetyError as exc:
        return {
            "ok": False,
            "error": f"pointer_publish_failed:{exc}",
            "degraded": True,
            "chroma_ok": True,
            "source_id": source_id,
            "revision_id": revision_id,
            "note": "Chroma publish may have succeeded; vector pointer not updated",
        }
    return {"ok": True, "chroma_ok": True, **meta}


def load_source_vector_pointer(workspace: Path, source_id: str) -> dict[str, Any] | None:
    path = resolve_under_workspace(workspace, f"{POINTER_DIR_REL}/{source_id}.json")
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    if data.get("source_id") not in (None, source_id):
        raise PathSafetyError(
            f"vector pointer source_id mismatch at {path}: {data.get('source_id')!r}"
        )
    if data.get("owner") not in (None, VECTOR_POINTER_OWNER):
        raise PathSafetyError(f"foreign knowledge vector pointer: {path}")
    return data


def search_filtered_knowledge(
    workspace: Path,
    question: str,
    filtered_chunks: list[dict[str, Any]],
    *,
    embedder: LocalE5Embedder,
    top_k: int = 5,
    persist_rel: str = KNOWLEDGE_PERSIST_REL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Vector-search only within already policy/role/version-filtered chunks."""
    meta: dict[str, Any] = {
        "method": "chroma",
        "vector_attempted": True,
        "vector_ok": False,
        "degraded": False,
        "degrade_reason": None,
        "embedding_model_id": embedder.info.model_id,
        "embedding_revision": embedder.info.revision,
    }
    if not filtered_chunks:
        meta["degraded"] = True
        meta["degrade_reason"] = "empty_filtered_corpus"
        return [], meta

    by_source: dict[str, list[dict[str, Any]]] = {}
    for chunk in filtered_chunks:
        sid = str(chunk.get("source_id") or "")
        by_source.setdefault(sid, []).append(chunk)

    ranked: dict[str, dict[str, Any]] = {}
    for source_id, chunks in by_source.items():
        pointer = load_source_vector_pointer(workspace, source_id)
        row = get_source(workspace, source_id) or {}
        if not pointer or pointer.get("revision_id") != row.get("current_revision"):
            continue
        allowed_hashes = {str(c.get("source_hash") or "") for c in chunks}
        case_id = knowledge_case_id(source_id)
        try:
            coll = pointer.get("collection")
            if not coll:
                # Recover collection name from case pointer when possible.
                case_ptr = load_case_index_pointer(
                    workspace=workspace, case_id=case_id, persist_rel=persist_rel
                )
                coll = case_ptr.get("collection")
                expected_key = case_ptr.get("identity_key")
            else:
                expected_key = pointer.get("identity_key")
            hits = vector_search(
                workspace=workspace,
                persist_rel=persist_rel,
                collection_name=str(coll),
                case_id=case_id,
                query=question,
                embedder=embedder,
                top_k=max(top_k, 5),
                allowed_source_hashes=allowed_hashes,
                expected_identity_key=str(expected_key) if expected_key else None,
            )
        except Exception as exc:  # noqa: BLE001
            meta["degrade_reason"] = f"{source_id}:{type(exc).__name__}:{exc}"
            continue
        chunk_by_eid = {c.get("evidence_id"): c for c in chunks}
        for hit in hits:
            parent_id = hit.evidence_id
            base = chunk_by_eid.get(parent_id)
            if base is None and "split_oversized_knowledge_chunk" in hit.gaps:
                parent_id, _, suffix = hit.evidence_id.rpartition("|")
                base = chunk_by_eid.get(parent_id)
                if base is not None:
                    # Support the earlier vector-only suffix for existing indexes.
                    part = suffix.removeprefix("split:") if suffix.startswith("split:") else (
                        suffix.removeprefix(f"{base['chunk_id']}__split")
                    )
                    if not part.isdecimal():
                        continue
            if base is None or hit.source_hash != base.get("source_hash"):
                continue
            if parent_id not in ranked or hit.score > ranked[parent_id]["score"]:
                ranked[parent_id] = {
                    **base,
                    "score": hit.score,
                    "rank_method": "chroma",
                    "matched_terms": [],
                    "text": hit.text or base.get("text"),
                    "excerpt": str(hit.text or base.get("text") or "")[:800],
                    "gaps": list(hit.gaps),
                }
            meta["vector_ok"] = True

    if not meta["vector_ok"]:
        meta["degraded"] = True
        meta["degrade_reason"] = meta.get("degrade_reason") or "no_matching_chroma_index"
        meta["method"] = "chroma_unavailable"
        return [], meta

    ordered = sorted(ranked.values(), key=lambda r: (-r["score"], r["evidence_id"]))
    return ordered[:top_k], meta
