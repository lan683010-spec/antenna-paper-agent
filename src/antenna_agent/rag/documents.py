"""Workspace-bound document loading, hashing, and chunking."""

from __future__ import annotations

import json

from antenna_agent.hashing import sha256_file as _sha256_file
from antenna_agent.hashing import sha256_json
from antenna_agent.hashing import sha256_text as _sha256_text
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from antenna_agent.optional_deps import require_langchain_documents, require_pypdf
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.rag.resource_id import chunk_case_dir_rel, chunk_pointer_rel
from antenna_agent.report_io import (
    refuse_registered_inputs,
    replace_owned_pointer_file,
    write_new_json_file,
)

PROCESSING_VERSION = "w01r2-f02-v1"
DEFAULT_CHUNK_SIZE_CHARS = 400
DEFAULT_CHUNK_OVERLAP_CHARS = 80
POINTER_OWNER = "antenna_agent.chunk_manifest_pointer"


PAGE_LOCATOR_PRECISE = "precise"
PAGE_LOCATOR_MULTI = "multi_page"
PAGE_LOCATOR_UNVERIFIED = "unverified"
PAGE_LOCATOR_UNKNOWN_LEGACY = "unknown_legacy"


def derive_page_locator(
    *,
    page: int,
    page_span: list[int] | tuple[int, ...] | None,
    gaps: list[str] | tuple[str, ...] | None,
    page_verified: bool | None = None,
) -> tuple[tuple[int, ...], str]:
    """Return ``(page_span, page_locator_status)`` without inventing precision."""
    gap_list = [str(g) for g in (gaps or [])]
    span_vals = [int(p) for p in (page_span or []) if int(p) > 0]
    span = tuple(sorted(dict.fromkeys(span_vals)))
    multi = (
        "physical_page_uncertain" in gap_list
        or any(g.startswith("multi_page_provenance=") for g in gap_list)
        or len(span) > 1
    )
    if multi:
        if not span and page > 0:
            span = (page,)
        return span, PAGE_LOCATOR_MULTI
    if page <= 0 or "physical_page_unverified" in gap_list or page_verified is False:
        return span, PAGE_LOCATOR_UNVERIFIED
    if span:
        return span, PAGE_LOCATOR_PRECISE
    if page > 0:
        return (page,), PAGE_LOCATOR_PRECISE
    return (), PAGE_LOCATOR_UNVERIFIED


@dataclass(frozen=True)
class ChunkRecord:
    case_id: str
    doc_id: str
    source_hash: str
    page: int
    section: str | None
    figure_id: str | None
    chunk_id: str
    evidence_id: str
    text: str
    extraction_method: str
    processing_version: str
    chunk_size_chars: int
    chunk_overlap_chars: int
    gaps: tuple[str, ...] = ()
    page_span: tuple[int, ...] = ()
    page_locator_status: str = PAGE_LOCATOR_UNKNOWN_LEGACY

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data["gaps"] = list(self.gaps)
        data["page_span"] = list(self.page_span)
        data.pop("text", None)
        return data


def sha256_text(text: str) -> str:
    return _sha256_text(text)


def sha256_file(path: Path) -> str:
    return _sha256_file(path)


def _require_ids(case_id: str, doc_id: str) -> None:
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string")
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if re.search(r"[^A-Za-z0-9_.-]", case_id):
        raise ValueError(f"case_id contains unsupported characters: {case_id!r}")
    if re.search(r"[^A-Za-z0-9_.-]", doc_id):
        raise ValueError(f"doc_id contains unsupported characters: {doc_id!r}")


def make_evidence_id(
    *,
    case_id: str,
    doc_id: str,
    source_hash: str,
    page: int,
    offset: int,
    processing_version: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> str:
    """Stable unique evidence identity across case/doc/version/split settings."""
    return (
        f"{case_id}|{doc_id}|h{source_hash[:16]}|p{page}|c{offset}|"
        f"{processing_version}|cs{chunk_size_chars}|co{chunk_overlap_chars}"
    )


def load_text_pages(
    workspace: Path,
    relative_path: str,
    *,
    case_id: str,
    doc_id: str,
) -> list[dict[str, Any]]:
    _require_ids(case_id, doc_id)
    path = resolve_under_workspace(workspace, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"text source missing: {relative_path}")
    raw = path.read_text(encoding="utf-8")
    source_hash = sha256_file(path)
    if "\f" in raw:
        pages = raw.split("\f")
    elif "\n---PAGE---\n" in raw:
        pages = raw.split("\n---PAGE---\n")
    else:
        pages = [raw]
    records: list[dict[str, Any]] = []
    for index, page_text in enumerate(pages, start=1):
        records.append(
            {
                "case_id": case_id,
                "doc_id": doc_id,
                "source_hash": source_hash,
                "page": index,
                "text": page_text.strip("\n"),
                "extraction_method": "plaintext",
                "section": None,
                "figure_id": None,
                "gaps": [],
                "source_path": relative_path.replace("\\", "/"),
            }
        )
    return records


def load_pdf_pages(
    workspace: Path,
    relative_path: str,
    *,
    case_id: str,
    doc_id: str,
) -> list[dict[str, Any]]:
    _require_ids(case_id, doc_id)
    PdfReader = require_pypdf()
    path = resolve_under_workspace(workspace, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"pdf source missing: {relative_path}")
    source_hash = sha256_file(path)
    reader = PdfReader(str(path))
    records: list[dict[str, Any]] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        gaps: list[str] = []
        try:
            resources = page.get("/Resources")
            if resources and resources.get("/XObject"):
                gaps.append("image_size_unparsed")
        except Exception:  # noqa: BLE001
            gaps.append("image_resource_unparsed")
        records.append(
            {
                "case_id": case_id,
                "doc_id": doc_id,
                "source_hash": source_hash,
                "page": index,
                "text": text,
                "extraction_method": "pypdf",
                "section": None,
                "figure_id": None,
                "gaps": gaps,
                "source_path": relative_path.replace("\\", "/"),
            }
        )
    if not records:
        raise ValueError(f"pdf produced zero pages: {relative_path}")
    return records


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    chunk_size_chars: int = DEFAULT_CHUNK_SIZE_CHARS,
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    processing_version: str | None = None,
    chunk_strategy: str | None = None,
) -> list[ChunkRecord]:
    if chunk_size_chars < 32:
        raise ValueError("chunk_size_chars must be >= 32")
    if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be in [0, chunk_size_chars)")

    from antenna_agent.rag.processing_identity import (
        CHUNK_STRATEGY_LEGACY,
        CHUNK_STRATEGY_STRUCTURED_V1,
        CHUNK_STRATEGY_TABLE_ROWS,
        parse_identity_from_pages,
        resolve_batch_processing_version,
        resolve_chunk_strategy,
    )
    from antenna_agent.rag.table_chunking import chunk_page_text

    if chunk_strategy is not None and chunk_strategy not in {
        CHUNK_STRATEGY_LEGACY, CHUNK_STRATEGY_TABLE_ROWS, CHUNK_STRATEGY_STRUCTURED_V1,
    }:
        raise ValueError(f"unknown chunk strategy: {chunk_strategy}")

    # Detect conflicting reuse of the same case/doc_id for different content.
    seen_doc_hash: dict[tuple[str, str], str] = {}
    for page in pages:
        key = (str(page["case_id"]), str(page["doc_id"]))
        source_hash = str(page["source_hash"])
        prior = seen_doc_hash.get(key)
        if prior is None:
            seen_doc_hash[key] = source_hash
        elif prior != source_hash:
            raise ValueError(
                f"doc_id {page['doc_id']!r} in case {page['case_id']!r} maps to "
                f"conflicting source hashes ({prior[:12]}... vs {source_hash[:12]}...)"
            )

    # Bind a correct identity automatically for non-legacy backends. Callers may
    # still pass an explicit processing_version; the default historical string is
    # never silently reused for docling/table-row content.
    identity = parse_identity_from_pages(pages)
    methods = identity.get("extraction_methods") or []
    per_backend = sorted({str(m) for m in methods if m})
    required_version = resolve_batch_processing_version(
        [
            {
                "backend": method,
                "backend_version": identity.get("backend_version")
                if method == "docling"
                else None,
                "chunk_strategy": chunk_strategy or resolve_chunk_strategy(backend=method),
                "parse_options": {
                    "page_policy": "physical_prov_v1",
                    "item_locator": "per_item_v1",
                }
                if method == "docling"
                else None,
            }
            for method in per_backend
        ]
        or [{"backend": "pypdf"}]
    )
    if chunk_strategy == CHUNK_STRATEGY_STRUCTURED_V1 and processing_version is not None:
        # A supplied batch version can include more sources than this call.
        batch_prefix = f"{PROCESSING_VERSION}+batch+{CHUNK_STRATEGY_STRUCTURED_V1}+"
        if not processing_version.startswith(batch_prefix):
            processing_version = required_version
    if processing_version is None or processing_version == PROCESSING_VERSION:
        processing_version = required_version
    bound_version = processing_version

    _, RecursiveCharacterTextSplitter = require_langchain_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=chunk_overlap_chars,
        length_function=len,
        separators=["\n\n", "\n", "。", ". ", " ", ""],
        strip_whitespace=chunk_strategy != CHUNK_STRATEGY_STRUCTURED_V1,
    )

    def _prose_split(text: str) -> list[str]:
        return [d.page_content for d in splitter.create_documents([text])]

    chunks: list[ChunkRecord] = []
    seen_ids: set[str] = set()
    # Offsets are per (case, doc, page) so item-expanded docling pages do not collide.
    page_offsets: dict[tuple[str, str, int], int] = {}
    structured_sections: dict[tuple[str, str], str | None] = {}

    def _emit_unit(
        *,
        page: dict[str, Any],
        text_body: str,
        unit_gaps: list[str],
        unit_span: list[int] | tuple[int, ...],
        unit_verified: bool | None,
    ) -> None:
        nonlocal chunks
        backend = str(page.get("extraction_method") or "pypdf")
        strategy = chunk_strategy or resolve_chunk_strategy(backend=backend)
        if chunk_strategy == CHUNK_STRATEGY_LEGACY and backend == "docling":
            strategy = CHUNK_STRATEGY_TABLE_ROWS
        structured = strategy == CHUNK_STRATEGY_STRUCTURED_V1
        doc_key = (str(page["case_id"]), str(page["doc_id"]))
        pieces = chunk_page_text(
            text_body,
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
            strategy=strategy,
            prose_splitter=_prose_split,
            section=page.get("section") or structured_sections.get(doc_key) if structured else None,
        )
        if structured and pieces:
            structured_sections[doc_key] = pieces[-1][2]
        figure_id = None
        page_section = page.get("section")
        if not structured:
            for line in text_body.splitlines():
                stripped = line.strip()
                if stripped.lower().startswith("fig.") or stripped.startswith("图"):
                    figure_id = stripped[:80]
                if stripped.lower().startswith("section") or stripped.startswith("节"):
                    page_section = stripped[:80]

        page_no = int(page["page"])
        page_gaps = [str(g) for g in unit_gaps]
        if page_no <= 0 and "physical_page_unverified" not in page_gaps:
            page_gaps.append("physical_page_unverified")
        page_span, locator_status = derive_page_locator(
            page=page_no,
            page_span=unit_span,
            gaps=page_gaps,
            page_verified=unit_verified,
        )
        offset_key = (str(page["case_id"]), str(page["doc_id"]), page_no)
        offset = page_offsets.get(offset_key, 0)
        for text, extra_gaps, piece_section in pieces:
            section = piece_section if piece_section is not None else page_section
            if structured:
                figure_id = next((
                    line.strip()[:80] for line in text.splitlines()
                    if line.strip().lower().startswith(("fig.", "figure ", "图"))
                ), None)
            eid = make_evidence_id(
                case_id=str(page["case_id"]),
                doc_id=str(page["doc_id"]),
                source_hash=str(page["source_hash"]),
                page=page_no,
                offset=offset,
                processing_version=bound_version,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
            )
            if eid in seen_ids:
                raise ValueError(f"duplicate evidence_id generated: {eid}")
            seen_ids.add(eid)
            gaps = tuple(dict.fromkeys([*page_gaps, *[str(g) for g in extra_gaps]]))
            chunks.append(
                ChunkRecord(
                    case_id=str(page["case_id"]),
                    doc_id=str(page["doc_id"]),
                    source_hash=str(page["source_hash"]),
                    page=page_no,
                    section=section,
                    figure_id=figure_id,
                    chunk_id=eid,
                    evidence_id=eid,
                    text=text,
                    extraction_method=page["extraction_method"],
                    processing_version=bound_version,
                    chunk_size_chars=chunk_size_chars,
                    chunk_overlap_chars=chunk_overlap_chars,
                    gaps=gaps,
                    page_span=page_span,
                    page_locator_status=locator_status,
                )
            )
            offset += 1
        page_offsets[offset_key] = offset

    for page in pages:
        item_rows = page.get("items")
        if isinstance(item_rows, list) and item_rows:
            for row in item_rows:
                _emit_unit(
                    page=page,
                    text_body=str(row.get("text") or ""),
                    unit_gaps=[str(g) for g in (row.get("gaps") or [])],
                    unit_span=row.get("page_span") or [int(page["page"])],
                    unit_verified=row.get("page_verified"),
                )
            continue
        page_gaps = [str(g) for g in (page.get("gaps") or [])]
        _emit_unit(
            page=page,
            text_body=str(page.get("text") or ""),
            unit_gaps=page_gaps,
            unit_span=page.get("page_span") or [int(page["page"])],
            unit_verified=page.get("page_verified"),
        )
    return chunks


def chunks_to_jsonable(chunks: list[ChunkRecord]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        item = asdict(chunk)
        item["gaps"] = list(chunk.gaps)
        out.append(item)
    return out


def manifest_relative_path(
    *,
    case_id: str,
    processing_version: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    source_hashes: tuple[str, ...],
) -> str:
    digest = sha256_json(
        {
            "case_id": case_id,
            "processing_version": processing_version,
            "chunk_size_chars": chunk_size_chars,
            "chunk_overlap_chars": chunk_overlap_chars,
            "source_hashes": list(source_hashes),
        },
        ensure_ascii=True,
    )[:16]
    return f"{chunk_case_dir_rel(case_id)}/{digest}.json"


def current_pointer_relative(case_id: str) -> str:
    return chunk_pointer_rel(case_id)


def write_chunk_manifest_safe(
    *,
    workspace: Path,
    chunks: list[ChunkRecord],
    registered_inputs: list[Path],
    case_id: str,
    processing_version: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    activate: bool = True,
) -> dict[str, Any]:
    """Write an immutable chunk manifest; optionally activate the case pointer.

    When ``activate=False``, the manifest is retained for audit/staging but the
    active ``current.json`` pointer is left unchanged (used when a later vector
    publish may still fail).
    """
    if not chunks:
        raise ValueError("cannot write empty chunk manifest")
    hashes = tuple(sorted({c.source_hash for c in chunks}))
    rel = manifest_relative_path(
        case_id=case_id,
        processing_version=processing_version,
        chunk_size_chars=chunk_size_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        source_hashes=hashes,
    )
    out_path = resolve_under_workspace(workspace, rel)
    refuse_registered_inputs(out_path, *registered_inputs)
    payload = {
        "schema_version": 1,
        "case_id": case_id,
        "processing_version": processing_version,
        "chunk_size_chars": chunk_size_chars,
        "chunk_overlap_chars": chunk_overlap_chars,
        "source_hashes": list(hashes),
        "chunks": chunks_to_jsonable(chunks),
    }
    if out_path.exists():
        # Identical rebuild is allowed only if content matches; never clobber different data.
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise PathSafetyError(
                f"chunk manifest already exists with different content: {out_path}"
            )
    else:
        write_new_json_file(out_path, payload)

    result = {
        "manifest_rel": rel,
        "manifest_path": str(out_path),
        "pointer_rel": current_pointer_relative(case_id),
        "pointer_path": str(resolve_under_workspace(workspace, current_pointer_relative(case_id))),
        "chunk_count": len(chunks),
        "activated": False,
    }
    if activate:
        activated = activate_chunk_pointer(
            workspace=workspace,
            registered_inputs=registered_inputs,
            case_id=case_id,
            manifest_rel=rel,
            processing_version=processing_version,
            source_hashes=hashes,
            chunk_count=len(chunks),
        )
        result.update(activated)
        result["activated"] = True
    return result


def activate_chunk_pointer(
    *,
    workspace: Path,
    registered_inputs: list[Path],
    case_id: str,
    manifest_rel: str,
    processing_version: str,
    source_hashes: tuple[str, ...],
    chunk_count: int,
) -> dict[str, Any]:
    """Point the case's active chunk pointer at an already-written manifest."""
    pointer_rel = current_pointer_relative(case_id)
    pointer_path = resolve_under_workspace(workspace, pointer_rel)
    refuse_registered_inputs(pointer_path, *registered_inputs)
    pointer_payload = {
        "owner": POINTER_OWNER,
        "case_id": case_id,
        "manifest_rel": manifest_rel,
        "processing_version": processing_version,
        "source_hashes": list(source_hashes),
        "chunk_count": chunk_count,
    }
    expect = None
    if pointer_path.exists():
        from antenna_agent.security.approval import assert_approval

        digest = _sha256_file(pointer_path)
        bind = _sha256_text(f"{processing_version}|{manifest_rel}|{chunk_count}")
        assert_approval(
            "replace_chunk_pointer",
            workspace=workspace,
            target=pointer_rel.replace("\\", "/"),
            target_hash=f"sha256:{digest}",
            content_hash=f"sha256:{bind}",
        )
        try:
            existing_ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing_ptr = None
        if isinstance(existing_ptr, dict) and "case_id" in existing_ptr:
            expect = {"case_id": case_id}
        elif isinstance(existing_ptr, dict):
            raise PathSafetyError(
                f"legacy chunk pointer missing case_id at {pointer_path}; "
                "rebuild/migrate rather than guessing ownership"
            )
    replace_owned_pointer_file(
        pointer_path,
        pointer_payload,
        owner_key=POINTER_OWNER,
        expect_identity=expect,
    )
    return {
        "pointer_rel": pointer_rel,
        "pointer_path": str(pointer_path),
    }


def load_chunks_json(path: Path) -> list[ChunkRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["chunks"] if isinstance(data, dict) and "chunks" in data else data
    chunks: list[ChunkRecord] = []
    for item in items:
        gaps = tuple(item.get("gaps") or [])
        raw_span = item.get("page_span")
        if raw_span is None:
            # Old manifests omit locator fields — do not invent "precise".
            span: tuple[int, ...] = ()
            locator = PAGE_LOCATOR_UNKNOWN_LEGACY
        else:
            span, locator = derive_page_locator(
                page=int(item["page"]),
                page_span=raw_span,
                gaps=gaps,
                page_verified=item.get("page_verified"),
            )
            if item.get("page_locator_status") in {
                PAGE_LOCATOR_PRECISE,
                PAGE_LOCATOR_MULTI,
                PAGE_LOCATOR_UNVERIFIED,
                PAGE_LOCATOR_UNKNOWN_LEGACY,
            }:
                locator = str(item["page_locator_status"])
        chunks.append(
            ChunkRecord(
                case_id=item["case_id"],
                doc_id=item["doc_id"],
                source_hash=item["source_hash"],
                page=int(item["page"]),
                section=item.get("section"),
                figure_id=item.get("figure_id"),
                chunk_id=item["chunk_id"],
                evidence_id=item.get("evidence_id") or item["chunk_id"],
                text=item["text"],
                extraction_method=item["extraction_method"],
                processing_version=item["processing_version"],
                chunk_size_chars=int(item.get("chunk_size_chars") or DEFAULT_CHUNK_SIZE_CHARS),
                chunk_overlap_chars=int(
                    item.get("chunk_overlap_chars") or DEFAULT_CHUNK_OVERLAP_CHARS
                ),
                gaps=gaps,
                page_span=span,
                page_locator_status=locator,
            )
        )
    return chunks


def ensure_under_workspace(workspace: Path, relative: str) -> Path:
    try:
        return resolve_under_workspace(workspace, relative)
    except PathSafetyError:
        raise
