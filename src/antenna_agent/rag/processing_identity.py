"""Stable processing_version that binds parser + chunk-strategy identity.

Keeps the evidence_id field layout unchanged: the version string is still one
``|``-separated segment. Default pypdf/plaintext + legacy chunking continues to
emit the historical ``PROCESSING_VERSION`` so existing indexes stay readable
without reinterpretation. Docling (and any non-legacy chunk strategy) gets a
deterministic suffix that does not include wall-clock time or absolute paths.
"""

from __future__ import annotations

from typing import Any

from antenna_agent.hashing import sha256_text
from antenna_agent.rag.documents import PROCESSING_VERSION

CHUNK_STRATEGY_LEGACY = "legacy_v1"
CHUNK_STRATEGY_TABLE_ROWS = "tablerows_v1"
CHUNK_STRATEGY_STRUCTURED_V1 = "structured_v1"
STRUCTURED_CHUNK_REVISION = 2


def resolve_chunk_strategy(*, backend: str) -> str:
    """Select chunk strategy from the concrete backend (not the request ``auto``)."""
    if backend == "docling":
        return CHUNK_STRATEGY_TABLE_ROWS
    return CHUNK_STRATEGY_LEGACY


def resolve_processing_version(
    *,
    backend: str,
    backend_version: str | None = None,
    chunk_strategy: str | None = None,
    parse_options: dict[str, Any] | None = None,
) -> str:
    """Return the processing_version for one concrete parse+chunk configuration."""
    strategy = chunk_strategy or resolve_chunk_strategy(backend=backend)
    if backend in {"pypdf", "plaintext"} and strategy == CHUNK_STRATEGY_LEGACY:
        return PROCESSING_VERSION

    options = parse_options or {}
    # Only stable, output-affecting keys; never absolute paths or timestamps.
    stable_options = {
        key: options[key]
        for key in sorted(options)
        if key
        in {
            "page_policy",
            "item_locator",
            "table_header_repeat",
            "header_counts_toward_limit",
        }
    }
    material = {
        "base": PROCESSING_VERSION,
        "backend": backend,
        "backend_version": backend_version or "",
        "chunk_strategy": strategy,
        "options": stable_options,
    }
    if strategy == CHUNK_STRATEGY_STRUCTURED_V1:
        material["structured_revision"] = STRUCTURED_CHUNK_REVISION
    digest = sha256_text(repr(sorted(material.items())))[:10]
    bv = (backend_version or "unknown").replace("|", "_").replace(" ", "")
    return f"{PROCESSING_VERSION}+{backend}+{bv}+{strategy}+{digest}"


def parse_identity_from_pages(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive the concrete backend identity recorded on loaded pages."""
    if not pages:
        return {
            "backend": None,
            "backend_version": None,
            "requested_is_not_backend": True,
        }
    methods = sorted({str(p.get("extraction_method") or "") for p in pages})
    backend = methods[0] if len(methods) == 1 else "mixed"
    version = None
    for page in pages:
        if page.get("docling_version"):
            version = str(page["docling_version"])
            break
        if page.get("parser_version"):
            version = str(page["parser_version"])
            break
    return {
        "backend": backend,
        "backend_version": version,
        "extraction_methods": methods,
    }


def resolve_batch_processing_version(parts: list[dict[str, Any]]) -> str:
    """Compose one index identity from per-source parse/chunk identities.

    A single-source batch collapses to that source's version. Mixed sources get a
    stable ``batch`` digest over the sorted per-source versions so the overall
    index cannot collide with a pure pypdf legacy revision.
    """
    if not parts:
        return PROCESSING_VERSION
    versions: list[str] = []
    for part in parts:
        versions.append(
            resolve_processing_version(
                backend=str(part.get("backend") or "pypdf"),
                backend_version=part.get("backend_version"),
                chunk_strategy=part.get("chunk_strategy"),
                parse_options=part.get("parse_options"),
            )
        )
    unique = sorted(set(versions))
    if len(unique) == 1:
        return unique[0]
    digest = sha256_text("|".join(unique))[:10]
    strategy_marker = (
        f"+{CHUNK_STRATEGY_STRUCTURED_V1}"
        if any(part.get("chunk_strategy") == CHUNK_STRATEGY_STRUCTURED_V1 for part in parts)
        else ""
    )
    return f"{PROCESSING_VERSION}+batch{strategy_marker}+{digest}"
