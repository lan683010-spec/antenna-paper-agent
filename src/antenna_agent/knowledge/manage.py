"""Ingest / rebuild / disable / stats with registry-authoritative commits."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_file, sha256_json, sha256_text
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from antenna_agent.knowledge.policy import (
    KnowledgeAccessPolicy,
    effective_shared_libraries,
    source_visible_under_policy,
)
from antenna_agent.knowledge.registry import (
    activate_committed_revision,
    get_source,
    list_sources,
    load_registry,
    save_registry,
    transition_source,
    with_registry_lock,
)
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import replace_owned_pointer_file, write_new_json_file

REVISION_DIR_REL = "reports/development/knowledge/revisions"
POINTER_DIR_REL = "reports/development/knowledge/pointers"
STAGING_DIR_REL = "reports/development/knowledge/staging"
POINTER_OWNER = "antenna_agent.knowledge_revision_pointer"
PROCESSING_VERSION = "w05r3-knowledge-v1"
PARSE_CONTRACT = "w05r3-parse-v1"

# Metadata that affects retrieval / citation identity (not mere display notes).
SEMANTIC_FIELDS = (
    "knowledge_role",
    "aedt_version",
    "pyaedt_version",
    "access",
    "scope",
    "library_id",
    "case_id",
    "content_format",
    "parse_contract",
    "encoding_identity",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return sha256_text(text)


def _sha256_file(path: Path) -> str:
    return sha256_file(path)


def _infer_content_format(path: Path | None, source: dict[str, Any]) -> str:
    if source.get("content_format"):
        return str(source["content_format"])
    if path is None:
        return "unknown"
    suffix = path.suffix.lower()
    return {
        ".pdf": "pdf",
        ".json": "json",
        ".md": "markdown",
        ".html": "html",
        ".htm": "html",
        ".txt": "text",
    }.get(suffix, suffix.lstrip(".") or "text")


def semantic_identity(
    source: dict[str, Any],
    *,
    source_hash: str,
    content_format: str | None = None,
) -> dict[str, Any]:
    """Normative identity for a revision (content + retrieval semantics)."""
    identity = {
        "source_hash": source_hash,
        "processing_version": PROCESSING_VERSION,
        "parse_contract": source.get("parse_contract") or PARSE_CONTRACT,
        "knowledge_role": source.get("knowledge_role"),
        "aedt_version": source.get("aedt_version"),
        "pyaedt_version": source.get("pyaedt_version"),
        "access": source.get("access") or "public_sample",
        "scope": source.get("scope"),
        "library_id": source.get("library_id"),
        "case_id": source.get("case_id"),
        "content_format": content_format
        or source.get("content_format")
        or _infer_content_format(None, source),
        "encoding_identity": source.get("encoding_identity")
        or ("pypdf" if (content_format or source.get("content_format")) == "pdf" else "utf-8"),
    }
    if source.get("ingest_options"):
        identity["ingest_options"] = source["ingest_options"]
        from antenna_agent.rag.processing_identity import CHUNK_STRATEGY_STRUCTURED_V1, STRUCTURED_CHUNK_REVISION

        if source["ingest_options"].get("chunk_strategy") == CHUNK_STRATEGY_STRUCTURED_V1:
            identity["structured_chunk_revision"] = STRUCTURED_CHUNK_REVISION
    if source.get("bind_source_version"):
        identity["version"] = source["version"]
    return identity


def semantic_digest(identity: dict[str, Any]) -> str:
    return sha256_json(identity)


def revision_id_for(*, source_id: str, digest: str) -> str:
    return f"{source_id}-{digest[:16]}-{PROCESSING_VERSION}"


def _split_structured_units(text: str) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    parts = re.split(r"(?m)^(##\s+.+|FORMULA:\s*.+)$", text)
    if len(parts) == 1:
        body = text.strip()
        if body:
            units.append({"heading": None, "text": body, "page": 1, "section": None})
        return units
    heading = None
    buf: list[str] = []
    for part in parts:
        if re.match(r"(?m)^(##\s+.+|FORMULA:\s*.+)$", part or ""):
            if buf and "".join(buf).strip():
                units.append(
                    {
                        "heading": heading,
                        "text": "".join(buf).strip(),
                        "page": 1,
                        "section": heading,
                    }
                )
            heading = part.strip()
            buf = []
        else:
            buf.append(part)
    if buf and "".join(buf).strip():
        units.append(
            {
                "heading": heading,
                "text": "".join(buf).strip(),
                "page": 1,
                "section": heading,
            }
        )
    return units


def resolve_source_file(workspace: Path, path_rel: str) -> Path:
    """Resolve knowledge content under workspace only (no source-tree fallback)."""
    path = resolve_under_workspace(workspace, path_rel)
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"knowledge file missing under workspace: {path_rel}. "
        "Run kb seed to materialize bundled samples, or place the file in the workspace."
    )


def _source_ingest_options(
    path: Path, source: dict[str, Any], requested: dict[str, Any] | None,
) -> dict[str, Any]:
    options = {**(source.get("ingest_options") or {}), **{
        key: value for key, value in (requested or {}).items() if value is not None
    }}
    suffix = path.suffix.lower()
    if suffix in {".json", ".html", ".htm"}:
        return {}
    if suffix != ".pdf":
        options.pop("parser", None)
    return options


def extract_chunks_for_source(
    workspace: Path,
    source: dict[str, Any],
    *,
    ingest_options: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    path_rel = source.get("path_rel")
    if not path_rel:
        if source.get("status") == "pending":
            return []
        raise PathSafetyError(f"source has no path_rel: {source.get('source_id')}")
    path = resolve_source_file(workspace, str(path_rel))
    suffix = path.suffix.lower()
    digest = _sha256_file(path)
    content_format = _infer_content_format(path, source)
    chunks: list[dict[str, Any]] = []

    opts = _source_ingest_options(path, source, ingest_options)
    source = {**source, "ingest_options": opts}
    chunk_strategy = opts.get("chunk_strategy")

    if opts:
        from antenna_agent.rag.documents import chunk_pages, load_text_pages
        from antenna_agent.rag.parsers import load_document_pages

        source_rel = str(path_rel).replace("\\", "/")
        page_args = dict(
            case_id=str(source.get("case_id") or source.get("library_id") or "shared"),
            doc_id=str(source["source_id"]),
        )
        if suffix == ".pdf":
            pages = load_document_pages(
                workspace, source_rel, parser=opts.get("parser") or "pypdf", **page_args,
            )
        else:
            pages = load_text_pages(workspace, source_rel, **page_args)
        for rec in chunk_pages(pages, chunk_strategy=chunk_strategy):
            chunks.append(
                {
                    "chunk_id": rec.chunk_id,
                    "heading": rec.section,
                    "text": rec.text,
                    "page": int(rec.page),
                    "section": rec.section,
                    "extraction_method": rec.extraction_method,
                    "gaps": list(rec.gaps),
                    "source_hash": digest,
                    "parse_processing_version": rec.processing_version,
                }
            )
        if not chunks:
            raise ValueError(f"chunking produced no chunks: {path_rel}")
    elif suffix == ".pdf":
        from antenna_agent.rag.documents import load_pdf_pages

        pages = load_pdf_pages(
            workspace,
            str(path_rel).replace("\\", "/"),
            case_id=str(source.get("case_id") or source.get("library_id") or "shared"),
            doc_id=str(source["source_id"]),
        )
        for page in pages:
            text = (page.get("text") or "").strip()
            if not text:
                continue
            chunks.append(
                {
                    "chunk_id": f"{source['source_id']}::p{page['page']}",
                    "heading": page.get("section"),
                    "text": text,
                    "page": int(page["page"]),
                    "section": page.get("section"),
                    "extraction_method": page.get("extraction_method") or "pypdf",
                    "gaps": list(page.get("gaps") or []),
                }
            )
        if not chunks:
            raise ValueError(f"pdf produced no extractable text: {path_rel}")
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        text = json.dumps(data, ensure_ascii=False, indent=2)
        heading = None
        evidence_kind = None
        if isinstance(data, dict) and data.get("kind") == "formula_record":
            heading = data.get("formula_id")
            evidence_kind = "theory_estimate"
        elif isinstance(data, dict) and data.get("kind") == "example_artifact":
            heading = data.get("title")
            evidence_kind = "example_hint"
        chunks.append(
            {
                "chunk_id": f"{source['source_id']}::json0",
                "heading": heading,
                "text": text,
                "page": 1,
                "section": heading,
                "evidence_kind": evidence_kind,
                "extraction_method": "json",
                "executable": False,
            }
        )
    elif suffix in {".html", ".htm"}:
        from antenna_agent.knowledge.html_extract import (
            extract_declared_doc_version,
            extract_html_units,
        )

        raw_html = path.read_text(encoding="utf-8", errors="replace")
        declared = extract_declared_doc_version(raw_html)
        if declared and not source.get("declared_doc_version"):
            source = {**source, "declared_doc_version": declared}
        for unit in extract_html_units(raw_html, source_id=str(source["source_id"])):
            chunks.append(
                {
                    **unit,
                    "declared_doc_version": declared,
                    "source_url_hint": source.get("source_url") or source.get("notes"),
                }
            )
        if not chunks:
            raise ValueError(f"html produced no extractable body units: {path_rel}")
    else:
        # Markdown / text: real headings; page markers if present.
        from antenna_agent.rag.documents import load_text_pages

        try:
            pages = load_text_pages(
                workspace,
                str(path_rel).replace("\\", "/"),
                case_id=str(source.get("case_id") or source.get("library_id") or "shared"),
                doc_id=str(source["source_id"]),
            )
        except Exception:
            pages = None
        if pages and len(pages) > 1:
            for page in pages:
                for index, unit in enumerate(_split_structured_units(page.get("text") or "")):
                    chunks.append(
                        {
                            "chunk_id": f"{source['source_id']}::p{page['page']}u{index}",
                            "heading": unit.get("heading"),
                            "text": unit.get("text"),
                            "page": int(page["page"]),
                            "section": unit.get("section") or unit.get("heading"),
                            "extraction_method": page.get("extraction_method") or "plaintext",
                            "anchor": unit.get("heading"),
                        }
                    )
        else:
            text = path.read_text(encoding="utf-8")
            for index, unit in enumerate(_split_structured_units(text)):
                chunks.append(
                    {
                        "chunk_id": f"{source['source_id']}::u{index}",
                        "heading": unit.get("heading"),
                        "text": unit.get("text"),
                        "page": int(unit.get("page") or 1),
                        "section": unit.get("section") or unit.get("heading"),
                        "extraction_method": "plaintext",
                        "anchor": unit.get("heading"),
                    }
                )

    identity = semantic_identity(source, source_hash=digest, content_format=content_format)
    digest_sem = semantic_digest(identity)
    for chunk in chunks:
        chunk["source_id"] = source["source_id"]
        chunk["scope"] = source.get("scope")
        chunk["case_id"] = source.get("case_id")
        chunk["library_id"] = source.get("library_id")
        chunk["source_hash"] = digest
        chunk["processing_version"] = PROCESSING_VERSION
        chunk["parse_contract"] = identity["parse_contract"]
        chunk["content_format"] = content_format
        chunk["encoding_identity"] = identity["encoding_identity"]
        chunk["knowledge_role"] = source.get("knowledge_role")
        chunk["evidence_kind"] = chunk.get("evidence_kind")
        chunk["version"] = source.get("version")
        chunk["aedt_version"] = source.get("aedt_version")
        chunk["pyaedt_version"] = source.get("pyaedt_version")
        chunk["access"] = source.get("access") or "public_sample"
        chunk["semantic_digest"] = digest_sem
        chunk["doc_id"] = source["source_id"]
        chunk["path_rel"] = source.get("path_rel")
        chunk["source_url"] = source.get("source_url")
        chunk.setdefault("source_url_hint", source.get("source_url") or source.get("notes"))
        # HTML units keep explicit anchors; do not invent page=1 as a PDF claim.
        if content_format == "html":
            chunk.setdefault("page", None)
        else:
            chunk.setdefault("page", 1)
    return chunks


def revision_dir(workspace: Path, source_id: str, revision_id: str) -> Path:
    return resolve_under_workspace(
        workspace, f"{REVISION_DIR_REL}/{source_id}/{revision_id}"
    )


def pointer_path(workspace: Path, source_id: str) -> Path:
    return resolve_under_workspace(workspace, f"{POINTER_DIR_REL}/{source_id}.json")


def staging_path(workspace: Path, source_id: str, revision_id: str) -> Path:
    return resolve_under_workspace(
        workspace, f"{STAGING_DIR_REL}/{source_id}/{revision_id}.json"
    )


def load_revision_payload(workspace: Path, source_id: str, revision_id: str) -> dict[str, Any] | None:
    rev_path = revision_dir(workspace, source_id, revision_id) / "chunks.json"
    if not rev_path.is_file():
        return None
    payload = json.loads(rev_path.read_text(encoding="utf-8"))
    if payload.get("source_id") != source_id or payload.get("revision_id") != revision_id:
        raise PathSafetyError(
            f"revision identity mismatch under {rev_path}: "
            f"expected {source_id}/{revision_id}"
        )
    return payload


def load_published_revision(workspace: Path, source_id: str) -> dict[str, Any] | None:
    """Load the registry-authoritative committed revision.

    Pointer files are derived mirrors. Registry ``current_revision`` is the
    single commit view; mismatched or orphan pointers are refused, not trusted.
    """
    source = get_source(workspace, source_id)
    if not source:
        return None
    rev_id = source.get("current_revision")
    if not isinstance(rev_id, str) or not rev_id:
        return None
    payload = load_revision_payload(workspace, source_id, rev_id)
    if payload is None:
        raise PathSafetyError(
            f"registry current_revision {rev_id!r} missing immutable file for {source_id}"
        )
    # Derived pointer is not authoritative. Foreign owner => refuse. Stale pointer
    # is ignored in favor of registry (single commit view).
    ptr = pointer_path(workspace, source_id)
    pointer_note = None
    if ptr.is_file():
        meta = json.loads(ptr.read_text(encoding="utf-8"))
        if meta.get("owner") != POINTER_OWNER:
            raise PathSafetyError(f"foreign knowledge pointer: {ptr}")
        if meta.get("revision_id") != rev_id:
            pointer_note = (
                f"stale_or_partial_pointer:{meta.get('revision_id')}!={rev_id}"
            )
    payload = dict(payload)
    payload["_registry_status"] = source.get("status")
    payload["_commit_authority"] = "registry"
    if pointer_note:
        payload["_pointer_note"] = pointer_note
    return payload


def check_freshness(workspace: Path, source: dict[str, Any]) -> dict[str, Any]:
    """Compare on-disk source + semantic identity to committed revision."""
    if source.get("status") == "pending":
        return {"fresh": False, "reason": "pending", "action": "exclude"}
    if not source.get("path_rel"):
        return {"fresh": False, "reason": "missing_path", "action": "exclude"}
    try:
        path = resolve_source_file(workspace, str(source["path_rel"]))
    except FileNotFoundError:
        return {"fresh": False, "reason": "source_missing", "action": "stale"}
    digest = _sha256_file(path)
    content_format = _infer_content_format(path, source)
    identity = semantic_identity(source, source_hash=digest, content_format=content_format)
    want_digest = semantic_digest(identity)
    try:
        published = load_published_revision(workspace, source["source_id"])
    except PathSafetyError as exc:
        return {
            "fresh": False,
            "reason": f"corrupt_commit:{exc}",
            "action": "exclude",
        }
    if published is None:
        return {
            "fresh": False,
            "reason": "no_published_revision",
            "disk_hash": digest,
            "action": "exclude",
        }
    if published.get("semantic_digest") != want_digest:
        return {
            "fresh": False,
            "reason": "semantic_or_source_changed",
            "disk_hash": digest,
            "published_digest": published.get("semantic_digest"),
            "wanted_digest": want_digest,
            "action": "stale",
        }
    if published.get("source_hash") != digest:
        return {
            "fresh": False,
            "reason": "source_changed",
            "disk_hash": digest,
            "published_hash": published.get("source_hash"),
            "action": "stale",
        }
    return {
        "fresh": True,
        "disk_hash": digest,
        "revision_id": published.get("revision_id"),
        "semantic_digest": want_digest,
        "action": "use",
    }


def _freeze_build_view(source: dict[str, Any], *, source_hash: str, content_format: str) -> dict[str, Any]:
    identity = semantic_identity(source, source_hash=source_hash, content_format=content_format)
    return {
        "source_id": source["source_id"],
        "status": source.get("status"),
        "path_rel": source.get("path_rel"),
        "version": source.get("version"),
        "retrievable": source.get("retrievable"),
        "source_hash": source_hash,
        "semantic_identity": identity,
        "semantic_digest": semantic_digest(identity),
        "current_revision": source.get("current_revision"),
        "frozen_at_utc": _now(),
    }


def _commit_view_compatible(
    frozen: dict[str, Any],
    current: dict[str, Any],
    *,
    disk_hash: str,
    content_format: str | None = None,
) -> str | None:
    """Return refusal reason if commit must abort; None if ok."""
    status = current.get("status")
    if status in {"disabled", "archived", "pending"}:
        return f"source_status_{status}_during_commit"
    if current.get("path_rel") != frozen["path_rel"] or current.get("version") != frozen["version"]:
        return "source_metadata_changed_during_build"
    fmt = content_format or (frozen.get("semantic_identity") or {}).get("content_format")
    identity = semantic_identity(current, source_hash=disk_hash, content_format=fmt)
    if semantic_digest(identity) != frozen.get("semantic_digest"):
        return "semantic_identity_changed_during_build"
    if disk_hash != frozen.get("source_hash"):
        return "source_hash_changed_during_build"
    if status == "disabled":
        return "source_disabled_during_build"
    return None


def ingest_source(
    workspace: Path,
    source_id: str,
    *,
    activate: bool = True,
    after_chunks_write: Callable[[], None] | None = None,
    after_revision_write: Callable[[], None] | None = None,
    before_commit: Callable[[], None] | None = None,
    before_pointer: Callable[[Path], None] | None = None,
    after_registry_before_pointer: Callable[[], None] | None = None,
    before_activate: Callable[[], None] | None = None,
    publish_vector_index: bool = False,
    knowledge_embedder: Any | None = None,
    ingest_options: dict[str, Any] | None = None,
    source_version: str | None = None,
    approval_hook: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build immutable revision off-lock; commit under registry lock with CAS.

    Registry ``current_revision`` is the sole authoritative publish. Derived
    pointer is written only after a successful registry save. Readers never see
    an uncommitted staging revision.
    """
    source = get_source(workspace, source_id)
    if not source:
        raise PathSafetyError(f"unknown source: {source_id}")
    if source.get("status") in {"pending", "disabled", "archived"}:
        return {
            "ok": False,
            "status": source.get("status"),
            "reason": source.get("pending_reason")
            or f"cannot ingest source in status {source.get('status')}",
            "source_id": source_id,
        }
    path = resolve_source_file(workspace, str(source["path_rel"]))
    digest = _sha256_file(path)
    content_format = _infer_content_format(path, source)
    frozen = _freeze_build_view(source, source_hash=digest, content_format=content_format)
    build_source = {**source, "ingest_options": _source_ingest_options(path, source, ingest_options)}
    bind_source_version = source_version is not None and source_version != source.get("version")
    if bind_source_version:
        build_source.update(version=source_version, bind_source_version=True)
    build_identity = semantic_identity(build_source, source_hash=digest, content_format=content_format)
    sem = semantic_digest(build_identity)
    rev_id = revision_id_for(source_id=source_id, digest=sem)
    rev_dir = revision_dir(workspace, source_id, rev_id)
    chunks_path = rev_dir / "chunks.json"

    published = None
    try:
        published = load_published_revision(workspace, source_id)
    except PathSafetyError:
        published = None
    if (
        published
        and published.get("semantic_digest") == sem
        and published.get("revision_id") == rev_id
        and chunks_path.is_file()
    ):
        if activate and source.get("status") != "active":
            act = activate_committed_revision(
                workspace,
                source_id,
                expected_revision=rev_id,
                event="activated_existing_revision",
                allow_from_disabled=False,
                approval_hook=approval_hook,
            )
            if not act.get("ok"):
                return {
                    "ok": False,
                    "source_id": source_id,
                    "reason": act.get("reason") or "cannot_activate",
                    "status": act.get("status") or (act.get("source") or {}).get("status"),
                    "revision_id": rev_id,
                    "content_unchanged": True,
                    "retrievable": False,
                }
        latest = get_source(workspace, source_id)
        return {
            "ok": True,
            "source_id": source_id,
            "source_hash": digest,
            "revision_id": rev_id,
            "semantic_digest": sem,
            "content_unchanged": True,
            "retrievable": bool((latest or {}).get("retrievable"))
            if not activate
            else bool((latest or {}).get("status") == "active"),
        }

    chunks = extract_chunks_for_source(
        workspace,
        {**build_source, "source_hash": digest},
    )
    for chunk in chunks:
        chunk["revision_id"] = rev_id
        chunk["evidence_id"] = (
            f"kb|{source_id}|r{rev_id}|{chunk['chunk_id']}|{PROCESSING_VERSION}"
        )

    rev_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "revision_id": rev_id,
        "source_id": source_id,
        "source_hash": digest,
        "semantic_digest": sem,
        "semantic_identity": build_identity,
        "processing_version": PROCESSING_VERSION,
        "parse_contract": build_identity["parse_contract"],
        "chunk_count": len(chunks),
        "chunks": chunks,
        "built_at_utc": _now(),
        "path_rel": source.get("path_rel"),
        "knowledge_role": source.get("knowledge_role"),
        "version": build_source.get("version"),
        "aedt_version": source.get("aedt_version"),
        "pyaedt_version": source.get("pyaedt_version"),
        "access": source.get("access") or "public_sample",
        "scope": source.get("scope"),
        "case_id": source.get("case_id"),
        "library_id": source.get("library_id"),
        "content_format": content_format,
        "commit_status": "built_uncommitted",
        "build_freeze": frozen,
    }

    # Write immutable revision body (not yet authoritative). Staging marker records
    # incomplete publish for recovery diagnostics without making it readable.
    stage = staging_path(workspace, source_id, rev_id)
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage_payload = {
        "owner": POINTER_OWNER,
        "source_id": source_id,
        "revision_id": rev_id,
        "commit_status": "staging",
        "built_at_utc": _now(),
    }
    if stage.exists():
        replace_owned_pointer_file(
            stage,
            stage_payload,
            owner_key=POINTER_OWNER,
            expect_identity={"source_id": source_id, "revision_id": rev_id},
        )
    else:
        write_new_json_file(stage, stage_payload)
    if after_chunks_write:
        after_chunks_write()

    if chunks_path.exists():
        existing = json.loads(chunks_path.read_text(encoding="utf-8"))
        if existing.get("semantic_digest") != sem:
            raise PathSafetyError(f"revision path collision with different digest: {chunks_path}")
    else:
        write_new_json_file(chunks_path, payload)
    if after_revision_write:
        after_revision_write()

    # Final commit boundary: re-read under lock; refuse stale publishes.
    if before_commit:
        before_commit()
    # Compatibility: before_pointer historically injected mid-publish races.
    if before_pointer:
        before_pointer(pointer_path(workspace, source_id))

    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        row = reg["sources"].get(source_id)
        if not row:
            raise PathSafetyError(f"unknown source at commit: {source_id}")
        # Re-hash disk under the same decision window.
        disk_hash = _sha256_file(path)
        refuse = _commit_view_compatible(
            frozen,
            row,
            disk_hash=disk_hash,
            content_format=content_format,
        )
        if refuse:
            # Leave staging marker; do not advance registry or pointer.
            return {
                "ok": False,
                "source_id": source_id,
                "reason": refuse,
                "status": row.get("status"),
                "revision_id": None,
                "built_revision_id": rev_id,
                "published_revision": row.get("current_revision"),
                "content_unchanged": False,
                "retrievable": bool(row.get("retrievable")),
            }
        row = dict(row)
        row["source_hash"] = disk_hash
        row["chunk_count"] = len(chunks)
        row["index_identity"] = rev_id
        row["current_revision"] = rev_id
        row["semantic_digest"] = sem
        row["content_format"] = content_format
        row["parse_contract"] = build_identity["parse_contract"]
        if build_source["ingest_options"]:
            row["ingest_options"] = build_source["ingest_options"]
        if bind_source_version:
            row.update(version=source_version, bind_source_version=True)
        # Activation is decided in the same locked commit as revision publish.
        # Disabled/archived already refused by _commit_view_compatible.
        if activate:
            row["status"] = "active"
            row["retrievable"] = True
            commit_event = "ingested_and_activated"
        else:
            row["status"] = "indexed"
            row["retrievable"] = False
            commit_event = "ingested"
        row.setdefault("history", []).append(
            {
                "at": _now(),
                "event": commit_event,
                "status": row["status"],
                "revision": rev_id,
                "semantic_digest": sem,
            }
        )
        reg["sources"][source_id] = row
        reg.setdefault("index_snapshots", {})[source_id] = {
            "current": rev_id,
            "source_hash": disk_hash,
            "semantic_digest": sem,
            "pointer_rel": f"{POINTER_DIR_REL}/{source_id}.json",
            "built_at_utc": _now(),
            "authority": "registry",
        }
        # Authoritative commit (+ optional activate) in one save.
        if approval_hook is None:
            save_registry(workspace, reg)
        else:
            save_registry(workspace, reg, approval_hook=approval_hook)

    if after_registry_before_pointer:
        after_registry_before_pointer()

    # Derived pointer — only after registry success. Readers use registry first.
    pointer = pointer_path(workspace, source_id)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer_payload = {
        "owner": POINTER_OWNER,
        "source_id": source_id,
        "revision_id": rev_id,
        "source_hash": digest,
        "semantic_digest": sem,
        "processing_version": PROCESSING_VERSION,
        "revision_rel": f"{REVISION_DIR_REL}/{source_id}/{rev_id}/chunks.json".replace("\\", "/"),
        "commit_status": "committed",
        "derived_from": "registry",
        "published_at_utc": _now(),
    }
    replace_owned_pointer_file(
        pointer,
        pointer_payload,
        owner_key=POINTER_OWNER,
        expect_identity={"source_id": source_id} if pointer.exists() else None,
    )
    # Clear staging marker on success.
    if stage.is_file():
        try:
            stage.unlink()
        except OSError:
            pass

    # Optional post-commit activation window for content_unchanged-style races on
    # derived-pointer path: if caller asked to activate but a concurrent disable
    # landed after commit, refuse rather than disabled→active.
    if activate:
        if before_activate:
            before_activate()
        latest = get_source(workspace, source_id)
        if latest and latest.get("status") == "active" and latest.get("retrievable"):
            pass
        else:
            act = activate_committed_revision(
                workspace,
                source_id,
                expected_revision=rev_id,
                event="activated_after_ingest",
                allow_from_disabled=False,
                approval_hook=approval_hook,
            )
            if not act.get("ok"):
                return {
                    "ok": False,
                    "source_id": source_id,
                    "reason": act.get("reason") or "disabled_before_activation",
                    "status": act.get("status") or (act.get("source") or {}).get("status"),
                    "revision_id": rev_id,
                    "semantic_digest": sem,
                    "content_unchanged": False,
                    "retrievable": False,
                    "committed": True,
                }
    index_note = None
    if publish_vector_index:
        try:
            from antenna_agent.knowledge.vector_index import publish_source_revision_index

            index_note = publish_source_revision_index(
                workspace,
                source_id,
                rev_id,
                embedder=knowledge_embedder,
            )
        except Exception as exc:  # noqa: BLE001
            index_note = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    latest = get_source(workspace, source_id)
    return {
        "ok": True,
        "source_id": source_id,
        "source_hash": digest,
        "revision_id": rev_id,
        "semantic_digest": sem,
        "chunk_count": len(chunks),
        "content_unchanged": False,
        "retrievable": bool((latest or {}).get("retrievable")),
        "status": (latest or {}).get("status"),
        "vector_index": index_note,
    }


def disable_source(workspace: Path, source_id: str) -> dict[str, Any]:
    row = transition_source(
        workspace,
        source_id,
        "disabled",
        event="disabled",
        extra={"retrievable": False},
    )
    return {"ok": True, "source": row}


def mark_stale_if_changed(workspace: Path, source_id: str) -> dict[str, Any]:
    source = get_source(workspace, source_id)
    if not source:
        return {"ok": False, "error": "missing source"}
    freshness = check_freshness(workspace, source)
    if freshness.get("action") == "stale":
        row = transition_source(
            workspace,
            source_id,
            "stale",
            event="source_or_semantics_changed",
            extra={
                "retrievable": False,
                "observed_hash": freshness.get("disk_hash"),
                "observed_digest": freshness.get("wanted_digest"),
            },
        )
        return {"ok": True, "stale": True, "source": row, "freshness": freshness}
    return {"ok": True, "stale": False, "freshness": freshness}


def revise_semantic_metadata(
    workspace: Path,
    source_id: str,
    fields: dict[str, Any],
    *,
    event: str = "semantic_metadata_revised",
) -> dict[str, Any]:
    """Validated semantic-field update that retires the current retrieval view.

    Access/authorization is not stored here — callers change task policy separately.
    Changing retrieval semantics forces a new revision on next ingest; current
    published body is marked non-retrievable (stale) so labels cannot diverge.
    """
    allowed = set(SEMANTIC_FIELDS) | {"version", "title", "notes", "encoding_identity"}
    unknown = sorted(set(fields) - allowed)
    if unknown:
        raise PathSafetyError(f"unsupported metadata fields: {unknown}")
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        row = reg["sources"].get(source_id)
        if not row:
            raise PathSafetyError(f"unknown source: {source_id}")
        for key, value in fields.items():
            row[key] = value
        # Retire current retrieval immediately when semantic fields change.
        semantic_touched = any(k in SEMANTIC_FIELDS for k in fields)
        if semantic_touched and row.get("status") == "active":
            row["status"] = "stale"
            row["retrievable"] = False
        row.setdefault("history", []).append(
            {
                "at": _now(),
                "event": event,
                "status": row.get("status"),
                "fields": sorted(fields),
                "previous_revision": row.get("current_revision"),
            }
        )
        reg["sources"][source_id] = row
        save_registry(workspace, reg)
        return row


def health_and_stats(workspace: Path) -> dict[str, Any]:
    sources = list_sources(workspace)
    by_scope: dict[str, int] = {}
    by_role: dict[str, int] = {}
    by_status: dict[str, int] = {}
    chunks = 0
    retrievable = 0
    pending = []
    stale = []
    for row in sources:
        by_scope[row.get("scope") or "?"] = by_scope.get(row.get("scope") or "?", 0) + 1
        by_role[row.get("knowledge_role") or "?"] = by_role.get(row.get("knowledge_role") or "?", 0) + 1
        by_status[row.get("status") or "?"] = by_status.get(row.get("status") or "?", 0) + 1
        chunks += int(row.get("chunk_count") or 0)
        if row.get("retrievable"):
            retrievable += 1
        if row.get("status") == "pending":
            pending.append(row.get("source_id"))
        if row.get("status") == "stale":
            stale.append(row.get("source_id"))
    return {
        "source_count": len(sources),
        "chunk_count": chunks,
        "retrievable_sources": retrievable,
        "by_scope": by_scope,
        "by_role": by_role,
        "by_status": by_status,
        "pending_sources": pending,
        "stale_sources": stale,
        "index_model": {
            "type": "registry_authoritative_revision",
            "processing_version": PROCESSING_VERSION,
            "parse_contract": PARSE_CONTRACT,
        },
        "checked_at_utc": _now(),
    }


def load_visible_corpus(
    workspace: Path,
    policy: KnowledgeAccessPolicy,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load committed revision chunks visible under trusted policy; apply freshness."""
    docs: list[dict[str, Any]] = []
    notes: list[str] = []
    for row in list_sources(workspace):
        if row.get("status") != "active" or not row.get("retrievable"):
            continue
        if not source_visible_under_policy(policy, row, workspace):
            notes.append(f"{row['source_id']}: access_denied")
            continue
        freshness = check_freshness(workspace, row)
        if freshness.get("action") == "stale":
            notes.append(f"{row['source_id']}: stale ({freshness.get('reason')})")
            try:
                mark_stale_if_changed(workspace, row["source_id"])
            except Exception as exc:  # noqa: BLE001
                notes.append(f"{row['source_id']}: stale_transition_failed {exc}")
            continue
        if not freshness.get("fresh"):
            notes.append(f"{row['source_id']}: excluded ({freshness.get('reason')})")
            continue
        try:
            published = load_published_revision(workspace, row["source_id"])
        except PathSafetyError as exc:
            notes.append(f"{row['source_id']}: corrupt_commit {exc}")
            continue
        if not published:
            notes.append(f"{row['source_id']}: missing published revision")
            continue
        # Registry semantic labels must agree with the committed revision identity.
        sem = published.get("semantic_identity") or {}
        mismatch = False
        for field in ("aedt_version", "pyaedt_version", "knowledge_role", "access"):
            committed = sem.get(field, published.get(field))
            if row.get(field) != committed:
                notes.append(
                    f"{row['source_id']}: registry/revision label mismatch on {field}"
                )
                mismatch = True
                break
        if mismatch:
            continue
        for chunk in published.get("chunks") or []:
            docs.append(dict(chunk))
    return docs, notes


def evidence_still_valid(
    workspace: Path,
    blocks: list[dict[str, Any]],
    policy: KnowledgeAccessPolicy,
) -> dict[str, Any]:
    """Re-check historical context blocks against current committed corpus/policy."""
    corpus, notes = load_visible_corpus(workspace, policy)
    by_eid = {c.get("evidence_id"): c for c in corpus if c.get("evidence_id")}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reasons: list[str] = list(notes[:20])
    for block in blocks:
        eid = block.get("evidence_id")
        live = by_eid.get(eid) if isinstance(eid, str) else None
        if live is None:
            rejected.append(block)
            reasons.append(f"evidence unavailable or revoked: {eid}")
            continue
        for field in ("source_hash", "revision_id", "processing_version", "page", "doc_id"):
            if block.get(field) not in (None, "") and block.get(field) != live.get(field):
                rejected.append(block)
                reasons.append(f"evidence field drift {field} for {eid}")
                break
        else:
            accepted.append(live)
    return {
        "ok": len(rejected) == 0 and len(accepted) == len(blocks) and len(blocks) > 0,
        "accepted": accepted,
        "rejected": rejected,
        "reasons": reasons,
    }
