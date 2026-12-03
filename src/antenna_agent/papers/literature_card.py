"""Canonical ``literature_card_v1`` schema and 3-gate copyright/license filter.

Compliance boundary:
- IEEE Xplore API Terms of Use restrict automated indexing and AI dataset/benchmark
  use of closed-access IEEE content.
- Gate 1 (Discovery): bibliographic metadata may be fetched via open scholarly
  registries (Crossref, OpenAlex, arXiv).
- Gate 2 (License verification): only items with an explicitly verified open
  license (``CC-BY*``, ``CC0*``, ``arXiv*``) or ``user_private_local`` may enter
  fulltext / RAG indexing.
- Gate 3 (Fallback): closed-access or unverified-license items are locked to
  ``status="pending_license"`` and ``ingestion_mode="metadata_only"`` — their
  full text is NEVER ingested into shared RAG.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

LITERATURE_CARD_SCHEMA = "literature_card_v1"

ALLOWED_INGESTION_MODES = frozenset({"fulltext_rag", "metadata_only", "private_local_rag"})
ALLOWED_GATE_STATUSES = frozenset({"verified_open", "verified_private_local", "pending_license"})

_OPEN_LICENSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^cc[-_ ]?by(?:[-_ ]?(?:sa|nc|nd|nc-sa|nc-nd))?(?:[-_ ]?\d(?:\.\d)?)?$", re.I),
    re.compile(r"^https?://creativecommons\.org/licenses/by(?:-(?:sa|nc|nd|nc-sa|nc-nd))?/\d(?:\.\d)?/?$", re.I),
    re.compile(r"^cc0(?:[-_ ]?1\.0)?$", re.I),
    re.compile(r"^https?://creativecommons\.org/publicdomain/zero/1\.0/?$", re.I),
    re.compile(r"^arxiv(?:[-_ ]?(?:nonexclusive|perpetual|license|1\.0))?$", re.I),
    re.compile(r"^https?://arxiv\.org/licenses/", re.I),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_license_token(raw_license: str | None) -> str:
    """Normalize a raw license URL/SPDX string into a compact canonical label."""
    if not raw_license:
        return ""
    text = str(raw_license).strip()
    if not text:
        return ""
    low = text.lower().rstrip("/")
    if low == "user_private_local":
        return "user_private_local"
    if "creativecommons.org/licenses/by" in low:
        tail = low.split("creativecommons.org/licenses/", 1)[1]
        parts = [p for p in tail.split("/") if p]
        if len(parts) >= 2:
            return f"CC-{parts[0].upper()}-{parts[1]}"
        return f"CC-{parts[0].upper()}"
    if "creativecommons.org/publicdomain/zero" in low:
        return "CC0-1.0"
    if "arxiv.org/licenses/" in low or low.startswith("arxiv"):
        return "arXiv-nonexclusive"
    if low.startswith("cc-by") or low.startswith("cc by"):
        return re.sub(r"\s+", "-", text.upper())
    if low.startswith("cc0"):
        return "CC0-1.0"
    return text


def evaluate_license_gate(
    license_str: str | None,
    *,
    is_oa: bool | None = None,
    user_private_local: bool = False,
) -> dict[str, Any]:
    """Apply the 3-gate compliance rule to a literature item.

    Returns:
        dict with keys ``license``, ``license_verified`` (bool),
        ``gate_status`` (verified_open | verified_private_local | pending_license),
        ``ingestion_mode`` (fulltext_rag | private_local_rag | metadata_only),
        ``allow_fulltext_rag`` (bool), ``access`` (public_sample | private),
        and ``reason`` (str).
    """
    if user_private_local or normalize_license_token(license_str) == "user_private_local":
        return {
            "license": "user_private_local",
            "license_verified": True,
            "gate_status": "verified_private_local",
            "ingestion_mode": "private_local_rag",
            "allow_fulltext_rag": True,
            "access": "private_shared",
            "reason": "User-supplied local private PDF/document; restricted to local private workspace.",
        }

    raw = str(license_str or "").strip()
    norm = normalize_license_token(raw)
    matched_open = bool(raw) and any(
        pat.match(raw) or pat.match(norm) for pat in _OPEN_LICENSE_PATTERNS
    )
    if matched_open and (is_oa is not False):
        return {
            "license": norm or raw,
            "license_verified": True,
            "gate_status": "verified_open",
            "ingestion_mode": "fulltext_rag",
            "allow_fulltext_rag": True,
            "access": "public_sample",
            "reason": f"Verified open license ({norm or raw}); eligible for fulltext/abstract RAG.",
        }

    return {
        "license": norm or raw or "unverified",
        "license_verified": False,
        "gate_status": "pending_license",
        "ingestion_mode": "metadata_only",
        "allow_fulltext_rag": False,
        "access": "public_sample",
        "reason": (
            "License missing, closed-access, or not on open-license whitelist; "
            "locked to metadata_only (full text excluded from RAG)."
        ),
    }


def build_literature_card(
    *,
    title: str,
    source_provider: str,
    doi: str | None = None,
    arxiv_id: str | None = None,
    year: int | None = None,
    venue: str | None = None,
    authors: list[str] | None = None,
    topics: list[str] | None = None,
    source_url: str | None = None,
    license_str: str | None = None,
    is_oa: bool | None = None,
    user_private_local: bool = False,
    abstract: str | None = None,
    key_metrics: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Construct a canonical ``literature_card_v1`` record after applying the license gate."""
    gate = evaluate_license_gate(
        license_str,
        is_oa=is_oa,
        user_private_local=user_private_local,
    )
    clean_doi = str(doi).strip().lower() if doi else None
    if clean_doi and clean_doi.startswith("https://doi.org/"):
        clean_doi = clean_doi[len("https://doi.org/") :]
    elif clean_doi and clean_doi.startswith("http://doi.org/"):
        clean_doi = clean_doi[len("http://doi.org/") :]

    clean_arxiv = str(arxiv_id).strip() if arxiv_id else None
    card_id_seed = clean_doi or clean_arxiv or re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48]
    card_id = f"lit.{re.sub(r'[^a-z0-9._-]+', '_', card_id_seed.lower()).strip('_')}"

    # Enforce Gate 3: if not verified open/private, strip abstract/fulltext body
    # so closed-access copyrighted text never leaks into RAG chunks.
    safe_abstract = (abstract or "").strip() if gate["allow_fulltext_rag"] else ""

    return {
        "schema_version": LITERATURE_CARD_SCHEMA,
        "card_id": card_id,
        "title": str(title).strip(),
        "authors": [str(a).strip() for a in (authors or []) if str(a).strip()],
        "year": int(year) if year is not None else None,
        "venue": str(venue).strip() if venue else None,
        "doi": clean_doi,
        "arxiv_id": clean_arxiv,
        "source_provider": str(source_provider).strip().lower(),
        "source_url": str(source_url).strip()
        if source_url
        else (f"https://doi.org/{clean_doi}" if clean_doi else None),
        "topics": sorted({str(t).strip().lower() for t in (topics or []) if str(t).strip()}),
        "license": gate["license"],
        "license_verified": gate["license_verified"],
        "gate_status": gate["gate_status"],
        "ingestion_mode": gate["ingestion_mode"],
        "access": gate["access"],
        "gate_reason": gate["reason"],
        "evidence_kind": "frontier_reference",
        "paper_explicit": False,
        "abstract": safe_abstract,
        "key_metrics": dict(key_metrics or {}),
        "notes": str(notes).strip() if notes else "",
        "synced_at": _now_iso(),
    }


def validate_literature_card(card: dict[str, Any]) -> list[str]:
    """Return a list of schema/compliance errors (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(card, dict):
        return ["card must be a dict"]
    if card.get("schema_version") != LITERATURE_CARD_SCHEMA:
        errors.append(f"schema_version must be {LITERATURE_CARD_SCHEMA!r}")
    if not str(card.get("title") or "").strip():
        errors.append("title must be non-empty")
    if not str(card.get("card_id") or "").strip():
        errors.append("card_id must be non-empty")
    if card.get("gate_status") not in ALLOWED_GATE_STATUSES:
        errors.append(f"invalid gate_status: {card.get('gate_status')!r}")
    if card.get("ingestion_mode") not in ALLOWED_INGESTION_MODES:
        errors.append(f"invalid ingestion_mode: {card.get('ingestion_mode')!r}")
    if not isinstance(card.get("license_verified"), bool):
        errors.append("license_verified must be bool")
    if card.get("paper_explicit") is not False:
        errors.append("literature cards must set paper_explicit=False")
    # Hard Gate 3 invariant: unverified license cannot claim fulltext_rag or carry abstract text.
    if card.get("license_verified") is False:
        if card.get("ingestion_mode") != "metadata_only":
            errors.append("unverified license card must use ingestion_mode='metadata_only'")
        if str(card.get("abstract") or "").strip():
            errors.append("unverified license card must not retain abstract/fulltext body")
    year = card.get("year")
    if year is not None and (not isinstance(year, int) or year < 1900 or year > 2100):
        errors.append(f"invalid year: {year!r}")
    return errors


def render_literature_card_markdown(card: dict[str, Any]) -> str:
    """Render a validated literature card to structured Markdown for KB ingestion."""
    title = card.get("title") or "Untitled"
    year = card.get("year") or "n.d."
    venue = card.get("venue") or "unknown venue"
    doi = card.get("doi") or ""
    arxiv_id = card.get("arxiv_id") or ""
    authors = ", ".join((card.get("authors") or [])[:8]) or "unknown"
    topics = ", ".join(card.get("topics") or []) or "general_antenna"
    lines = [
        f"## {title} ({year})",
        "",
        f"- **Card ID**: `{card.get('card_id')}`",
        f"- **Authors**: {authors}",
        f"- **Venue**: {venue} | **Year**: {year}",
        f"- **DOI**: {doi or 'N/A'} | **arXiv**: {arxiv_id or 'N/A'}",
        f"- **Source URL**: {card.get('source_url') or 'N/A'}",
        f"- **Topics**: {topics}",
        f"- **License**: `{card.get('license')}` (verified={card.get('license_verified')}, mode=`{card.get('ingestion_mode')}`)",
        f"- **Evidence**: `{card.get('evidence_kind', 'frontier_reference')}` (`paper_explicit=False`)",
    ]
    if card.get("license_verified") and card.get("abstract"):
        lines.extend(["", "### Abstract / Verified Summary", "", str(card["abstract"])])
    if card.get("key_metrics"):
        lines.extend(["", "### Key Reported Metrics", ""])
        for k, v in card["key_metrics"].items():
            lines.append(f"- `{k}`: {v}")
    if card.get("notes"):
        lines.extend(["", f"Notes: {card['notes']}"])
    lines.append("")
    return "\n".join(lines)
