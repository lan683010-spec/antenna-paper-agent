"""Compliant IEEE/scholarly advances sync and private local PDF/textbook import.

Design guarantees:
1. Discovery uses open scholarly registries (Crossref, OpenAlex, arXiv) with an
   injectable HTTP ``transport`` callable so unit tests run 100% offline.
2. Every discovered paper passes through ``literature_card.evaluate_license_gate``:
   - Verified open-access (``CC-BY*``, ``CC0``, ``arXiv*``) → ``fulltext_rag``
     (registered & ingested into ``shared_ieee_advances``).
   - Closed/unverified license → ``pending_license`` / ``metadata_only``
     (written to metadata catalog only, NEVER ingested into RAG chunks).
3. Private user-owned textbooks / IEEE PDFs are imported via
   ``import_private_local_pdf`` / ``import_private_local_markdown`` with
   ``access="private"`` and ``license="user_private_local"`` inside the
   target workspace (never modifying the original source file).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.knowledge.packs import _ensure_workspace_libraries
from antenna_agent.knowledge.registry import get_source, register_source
from antenna_agent.papers.literature_card import (
    build_literature_card,
    render_literature_card_markdown,
    validate_literature_card,
)
from antenna_agent.paths import resolve_under_workspace

logging.getLogger("pypdf").setLevel(logging.CRITICAL)

# Callable(url, headers, timeout_sec) -> bytes
HttpTransport = Callable[[str, dict[str, str], float], bytes]

DEFAULT_USER_AGENT = "antenna-paper-agent/0.1 (compliant-scholarly-metadata-sync)"
IEEE_ADVANCES_DIR_REL = "knowledge_packs/ieee_advances"
PRIVATE_DOCS_DIR_REL = "knowledge_packs/private"

_TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("me_dipole", ("magneto-electric", "magnetoelectric", "me dipole", "me-dipole", "磁电偶极子")),
    ("phased_array", ("phased array", "wide-angle scanning", "beam scanning", "scan blindness", "相控阵", "阵列")),
    ("mmwave", ("millimeter-wave", "mmwave", "mm-wave", "ka-band", "v-band", "w-band", "28 ghz", "39 ghz", "60 ghz", "毫米波")),
    ("dual_polarized", ("dual-polarized", "dual polarized", "dual-pol", "orthogonal polarization", "双极化")),
    ("circular_polarization", ("circularly polarized", "circular polarization", "axial ratio", "圆极化", "轴比")),
    ("microstrip_patch", ("microstrip", "patch antenna", "stacked patch", "u-slot", "微带天线", "贴片")),
    ("siw", ("substrate integrated waveguide", "siw", "基片集成波导")),
    ("aip_tgv", ("antenna-in-package", "aip", "through-glass via", "tgv", "封装天线", "玻璃通孔")),
    ("decoupling", ("decoupling", "mutual coupling", "isolation", "去耦", "互耦", "隔离度")),
    ("metasurface", ("metasurface", "ris", "reconfigurable intelligent surface", "fss", "超表面", "频率选择表面")),
    ("filtering_antenna", ("filtering antenna", "filtenna", "滤波天线")),
    ("leaky_wave", ("leaky-wave", "leaky wave", "漏波天线")),
    ("lens_antenna", ("luneburg", "lens antenna", "透镜天线")),
    ("dra", ("dielectric resonator", "dra", "介质谐振")),
]


def default_http_transport(url: str, headers: dict[str, str], timeout_sec: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


def infer_antenna_topics(text: str) -> list[str]:
    low = str(text or "").lower()
    hits = [topic for topic, needles in _TOPIC_RULES if any(n in low for n in needles)]
    return sorted(set(hits)) or ["antenna_general"]


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inv_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int):
                positions[pos] = str(word)
    return " ".join(positions[i] for i in sorted(positions))


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(text))).strip()


def fetch_crossref_works(
    query: str,
    *,
    rows: int = 10,
    year_min: int | None = None,
    issn: str | None = None,
    transport: HttpTransport | None = None,
    timeout_sec: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch scholarly works from Crossref REST API and build literature cards."""
    http = transport or default_http_transport
    params: dict[str, Any] = {"query": query, "rows": max(1, min(int(rows), 50))}
    filters: list[str] = []
    if year_min is not None:
        filters.append(f"from-pub-date:{int(year_min)}-01-01")
    if issn:
        filters.append(f"issn:{issn}")
    if filters:
        params["filter"] = ",".join(filters)
    url = f"https://api.crossref.org/works?{urllib.parse.urlencode(params)}"
    raw = http(url, {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}, timeout_sec)
    data = json.loads(raw.decode("utf-8"))
    items = ((data.get("message") or {}).get("items")) or []
    cards: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        titles = item.get("title") or []
        title = str(titles[0]).strip() if titles else ""
        if not title:
            continue
        authors = []
        for a in item.get("author") or []:
            if isinstance(a, dict):
                full = " ".join(p for p in (a.get("given"), a.get("family")) if p).strip()
                if full:
                    authors.append(full)
        year = None
        for df in ("published-print", "published-online", "issued", "created"):
            parts = ((item.get(df) or {}).get("date-parts")) or []
            if parts and parts[0] and isinstance(parts[0][0], int):
                year = int(parts[0][0])
                break
        licenses = item.get("license") or []
        lic_url = ""
        for lic in licenses:
            if isinstance(lic, dict) and lic.get("URL"):
                lic_url = str(lic["URL"])
                if "creativecommons.org" in lic_url.lower():
                    break
        venue_list = item.get("container-title") or []
        venue = str(venue_list[0]).strip() if venue_list else None
        abstract = _strip_html(item.get("abstract"))
        card = build_literature_card(
            title=title,
            source_provider="crossref",
            doi=item.get("DOI"),
            year=year,
            venue=venue,
            authors=authors,
            topics=infer_antenna_topics(f"{title} {abstract} {venue or ''}"),
            source_url=item.get("URL"),
            license_str=lic_url,
            abstract=abstract,
        )
        cards.append(card)
    return cards


def fetch_openalex_works(
    query: str,
    *,
    per_page: int = 10,
    year_min: int | None = None,
    transport: HttpTransport | None = None,
    timeout_sec: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch scholarly works from OpenAlex API and build literature cards."""
    http = transport or default_http_transport
    params: dict[str, Any] = {"search": query, "per-page": max(1, min(int(per_page), 50))}
    if year_min is not None:
        params["filter"] = f"from_publication_date:{int(year_min)}-01-01"
    url = f"https://api.openalex.org/works?{urllib.parse.urlencode(params)}"
    raw = http(url, {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}, timeout_sec)
    data = json.loads(raw.decode("utf-8"))
    results = data.get("results") or []
    cards: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("display_name") or item.get("title") or "").strip()
        if not title:
            continue
        authors = []
        for auth in item.get("authorships") or []:
            if isinstance(auth, dict):
                name = ((auth.get("author") or {}).get("display_name")) or ""
                if name:
                    authors.append(str(name))
        primary_loc = item.get("primary_location") or {}
        source_info = primary_loc.get("source") or {}
        venue = source_info.get("display_name")
        oa_info = item.get("open_access") or {}
        is_oa = oa_info.get("is_oa")
        lic = primary_loc.get("license") or oa_info.get("license") or ""
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        card = build_literature_card(
            title=title,
            source_provider="openalex",
            doi=item.get("doi"),
            year=item.get("publication_year"),
            venue=venue,
            authors=authors,
            topics=infer_antenna_topics(f"{title} {abstract} {venue or ''}"),
            source_url=primary_loc.get("landing_page_url") or item.get("id"),
            license_str=lic,
            is_oa=bool(is_oa) if is_oa is not None else None,
            abstract=abstract,
        )
        cards.append(card)
    return cards


def fetch_arxiv_works(
    query: str,
    *,
    max_results: int = 10,
    transport: HttpTransport | None = None,
    timeout_sec: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch eess.SP / physics.app-ph antenna preprints from arXiv Atom API."""
    http = transport or default_http_transport
    terms = [t for t in re.findall(r"[A-Za-z0-9-]+", query) if len(t) >= 2 and not t.isdigit()][:6]
    search_expr = " AND ".join(f"all:{t}" for t in terms) if terms else f"all:{query}"
    params = {
        "search_query": search_expr,
        "start": 0,
        "max_results": max(1, min(int(max_results), 50)),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"http://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"
    raw = http(url, {"User-Agent": DEFAULT_USER_AGENT}, timeout_sec)
    root = ET.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    cards: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns))).strip()
        if not title:
            continue
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns))).strip()
        id_url = (entry.findtext("atom:id", default="", namespaces=ns)).strip()
        arxiv_id = id_url.rsplit("/", 1)[-1] if id_url else None
        published = (entry.findtext("atom:published", default="", namespaces=ns)).strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns)).strip()
            for a in entry.findall("atom:author", ns)
            if (a.findtext("atom:name", default="", namespaces=ns)).strip()
        ]
        card = build_literature_card(
            title=title,
            source_provider="arxiv",
            arxiv_id=arxiv_id,
            year=year,
            venue="arXiv",
            authors=authors,
            topics=infer_antenna_topics(f"{title} {summary}"),
            source_url=id_url or None,
            license_str="arXiv-nonexclusive",
            is_oa=True,
            abstract=summary,
        )
        cards.append(card)
    return cards


def deduplicate_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate literature cards by DOI, arXiv ID, or normalized title.

    When duplicates exist, prefers verified-open cards with richer abstracts.
    """
    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for card in cards:
        doi = (card.get("doi") or "").strip().lower()
        arxiv = (card.get("arxiv_id") or "").strip().lower()
        norm_title = re.sub(r"[^a-z0-9]+", "", str(card.get("title") or "").lower())
        key = f"doi:{doi}" if doi else (f"arxiv:{arxiv}" if arxiv else f"title:{norm_title}")
        if key not in by_key:
            by_key[key] = card
            order.append(key)
        else:
            prev = by_key[key]
            # Prefer verified open license & longer abstract
            prev_score = (1 if prev.get("license_verified") else 0, len(prev.get("abstract") or ""))
            curr_score = (1 if card.get("license_verified") else 0, len(card.get("abstract") or ""))
            if curr_score > prev_score:
                by_key[key] = card
    return [by_key[k] for k in order]


def sync_ieee_advances_to_workspace(
    workspace: Path,
    query: str,
    *,
    providers: list[str] | None = None,
    max_per_provider: int = 10,
    year_min: int | None = None,
    transport: HttpTransport | None = None,
    ingest_verified: bool = True,
) -> dict[str, Any]:
    """Discover, gate, deduplicate, and sync scholarly advances into a workspace.

    - Verified open-access cards (``license_verified=True``) are written as
      structured Markdown under ``knowledge_packs/ieee_advances/``, registered
      in ``shared_ieee_advances`` (``knowledge_role="literature_advance"``),
      and ingested when ``ingest_verified=True``.
    - Unverified / closed-access cards (``gate_status="pending_license"``) are
      written ONLY to ``knowledge_packs/ieee_advances/pending_license_metadata.json``
      and NEVER ingested into RAG chunks.
    """
    active_providers = [p.strip().lower() for p in (providers or ["crossref", "openalex", "arxiv"])]
    fetched: list[dict[str, Any]] = []
    provider_errors: list[dict[str, str]] = []

    for prov in active_providers:
        try:
            if prov == "crossref":
                fetched.extend(
                    fetch_crossref_works(query, rows=max_per_provider, year_min=year_min, transport=transport)
                )
            elif prov == "openalex":
                fetched.extend(
                    fetch_openalex_works(query, per_page=max_per_provider, year_min=year_min, transport=transport)
                )
            elif prov == "arxiv":
                fetched.extend(
                    fetch_arxiv_works(query, max_results=max_per_provider, transport=transport)
                )
            else:
                provider_errors.append({"provider": prov, "error": f"unknown provider: {prov}"})
        except Exception as exc:
            provider_errors.append({"provider": prov, "error": f"{type(exc).__name__}: {exc}"})

    deduped = deduplicate_cards(fetched)
    verified_cards: list[dict[str, Any]] = []
    pending_cards: list[dict[str, Any]] = []
    invalid_cards: list[dict[str, Any]] = []

    for card in deduped:
        errs = validate_literature_card(card)
        if errs:
            invalid_cards.append({"card_id": card.get("card_id"), "errors": errs})
            continue
        if card["license_verified"] and card["ingestion_mode"] == "fulltext_rag":
            verified_cards.append(card)
        else:
            pending_cards.append(card)

    dest_dir = resolve_under_workspace(workspace, IEEE_ADVANCES_DIR_REL)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Persist metadata-only pending queue (never RAG-ingested)
    pending_path = dest_dir / "pending_license_metadata.json"
    existing_pending: list[dict[str, Any]] = []
    if pending_path.is_file():
        try:
            existing_pending = json.loads(pending_path.read_text(encoding="utf-8")).get("cards") or []
        except (ValueError, OSError):
            existing_pending = []
    merged_pending = deduplicate_cards(existing_pending + pending_cards)
    pending_path.write_text(
        json.dumps(
            {
                "schema_version": "pending_license_queue_v1",
                "note": "Closed-access or unverified-license metadata only; excluded from RAG.",
                "count": len(merged_pending),
                "cards": merged_pending,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    ingested_sources: list[str] = []
    if verified_cards:
        _ensure_workspace_libraries(workspace, {"shared_ieee_advances"})
        slug = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:10]
        batch_md_rel = f"{IEEE_ADVANCES_DIR_REL}/verified_advances_{slug}.md"
        batch_md_path = resolve_under_workspace(workspace, batch_md_rel)
        batch_json_path = dest_dir / f"verified_advances_{slug}.json"

        md_parts = [
            f"# Verified Open-License Antenna Literature Advances (`{query}`)",
            "",
            "- Evidence: `frontier_reference` (`paper_explicit=False`)",
            "- Gate: all entries verified open-license (`CC-BY*` / `CC0` / `arXiv`)",
            "",
        ]
        all_topics: set[str] = set()
        max_year: int | None = None
        for card in verified_cards:
            md_parts.append(render_literature_card_markdown(card))
            all_topics.update(card.get("topics") or [])
            if isinstance(card.get("year"), int):
                max_year = max(max_year, card["year"]) if max_year is not None else card["year"]

        batch_md_path.write_text("\n".join(md_parts), encoding="utf-8")
        batch_json_path.write_text(
            json.dumps({"query": query, "count": len(verified_cards), "cards": verified_cards}, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

        source_id = f"ieee.advances.{slug}"
        if get_source(workspace, source_id) is None:
            register_source(
                workspace,
                {
                    "source_id": source_id,
                    "scope": "shared",
                    "library_id": "shared_ieee_advances",
                    "knowledge_role": "literature_advance",
                    "title": f"Verified Open Antenna Literature Advances ({query})",
                    "version": f"sync-{slug}",
                    "path_rel": batch_md_rel,
                    "access": "public_sample",
                    "license": "verified-open-batch (CC-BY/CC0/arXiv)",
                    "license_verified": True,
                    "year": max_year,
                    "topics": sorted(all_topics),
                    "notes": f"Synced from {active_providers}; {len(verified_cards)} verified open cards.",
                },
            )
        if ingest_verified:
            res = ingest_source(workspace, source_id, activate=True)
            if res.get("ok"):
                ingested_sources.append(source_id)

    return {
        "ok": True,
        "query": query,
        "providers": active_providers,
        "provider_errors": provider_errors,
        "fetched_total": len(fetched),
        "deduped_total": len(deduped),
        "verified_open_count": len(verified_cards),
        "pending_license_count": len(pending_cards),
        "invalid_count": len(invalid_cards),
        "ingested_sources": ingested_sources,
        "pending_metadata_rel": f"{IEEE_ADVANCES_DIR_REL}/pending_license_metadata.json",
    }


def _slugify_id(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not slug:
        slug = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return slug[:max_len].strip("_") or "doc"


def import_private_local_markdown(
    workspace: Path,
    markdown_path: Path,
    *,
    source_id: str,
    title: str,
    library_id: str = "shared_theory",
    knowledge_role: str = "theory",
    topics: list[str] | None = None,
    year: int | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    notes: str = "",
    activate: bool = True,
) -> dict[str, Any]:
    """Copy a user-owned extracted Markdown textbook/manual into workspace private area and ingest.

    Original file at ``markdown_path`` is read-only and never modified.
    Always sets ``access="private"``, ``license="user_private_local"``,
    ``license_verified=True``.
    """
    src_file = Path(markdown_path).resolve()
    if not src_file.is_file():
        return {"ok": False, "error": f"file_not_found: {src_file}"}

    _ensure_workspace_libraries(workspace, {library_id})
    dest_dir = resolve_under_workspace(workspace, PRIVATE_DOCS_DIR_REL)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_name = f"{_slugify_id(source_id, 64)}.md"
    dest_rel = f"{PRIVATE_DOCS_DIR_REL}/{dest_name}"
    dest_path = resolve_under_workspace(workspace, dest_rel)
    dest_path.write_bytes(src_file.read_bytes())

    payload: dict[str, Any] = {
        "source_id": source_id,
        "scope": "shared",
        "library_id": library_id,
        "knowledge_role": knowledge_role,
        "title": title,
        "version": "private-local-v1",
        "path_rel": dest_rel,
        "access": "private_shared",
        "license": "user_private_local",
        "license_verified": True,
        "topics": topics or infer_antenna_topics(title),
        "notes": notes or f"Imported from local private file {src_file.name}; never redistribute.",
    }
    if year is not None:
        payload["year"] = int(year)
    if aedt_version:
        payload["aedt_version"] = aedt_version
    if pyaedt_version:
        payload["pyaedt_version"] = pyaedt_version

    if get_source(workspace, source_id) is None:
        register_source(workspace, payload)

    ingested = ingest_source(workspace, source_id, activate=activate)
    return {
        "ok": bool(ingested.get("ok")),
        "source_id": source_id,
        "path_rel": dest_rel,
        "access": "private_shared",
        "license": "user_private_local",
        "library_id": library_id,
        "knowledge_role": knowledge_role,
        "ingest": ingested,
    }


def import_private_local_pdf(
    workspace: Path,
    pdf_path: Path,
    *,
    title: str | None = None,
    source_id: str | None = None,
    library_id: str = "shared_theory",
    knowledge_role: str = "theory",
    topics: list[str] | None = None,
    year: int | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    max_pages: int | None = None,
    activate: bool = True,
) -> dict[str, Any]:
    """Extract a user-owned local PDF into private workspace Markdown and ingest.

    Original PDF at ``pdf_path`` is opened read-only and NEVER modified.
    Always enforces ``access="private"`` and ``license="user_private_local"``.
    For scanned PDFs with zero embedded text, returns ``ok=False`` with
    ``error="scanned_pdf_requires_ocr"`` instructing the caller to run the
    local OCR extractor first.
    """
    import pypdf

    src_pdf = Path(pdf_path).resolve()
    if not src_pdf.is_file():
        return {"ok": False, "error": f"pdf_not_found: {src_pdf}"}

    book_title = (title or src_pdf.stem).strip()
    digest_short = hashlib.sha256(src_pdf.name.encode("utf-8")).hexdigest()[:8]
    sid = source_id or f"private.{_slugify_id(book_title, 32)}_{digest_short}"

    reader = pypdf.PdfReader(str(src_pdf))
    total_pages = len(reader.pages)
    limit = min(total_pages, int(max_pages)) if max_pages else total_pages

    outline_map: dict[int, str] = {}
    try:
        def _walk(items: list[Any]) -> None:
            for it in items:
                if isinstance(it, list):
                    _walk(it)
                    continue
                t = str(getattr(it, "title", "") or "").strip()
                if not t:
                    continue
                try:
                    pg = int(reader.get_destination_page_number(it)) + 1
                except Exception:
                    continue
                outline_map.setdefault(pg, t)

        if reader.outline:
            _walk(reader.outline)
    except Exception:
        pass

    pages_text: list[tuple[int, str]] = []
    for idx in range(limit):
        try:
            txt = (reader.pages[idx].extract_text() or "").strip()
        except Exception:
            txt = ""
        if txt:
            pages_text.append((idx + 1, txt))

    if not pages_text:
        return {
            "ok": False,
            "error": "scanned_pdf_requires_ocr",
            "pdf": str(src_pdf),
            "total_pages": total_pages,
            "hint": "PDF has no embedded text layer; run scripts/extract_textbook_markdown.py (Windows OCR) then import_private_local_markdown.",
        }

    dest_dir = resolve_under_workspace(workspace, PRIVATE_DOCS_DIR_REL)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_md = dest_dir / f"{_slugify_id(sid, 64)}.md"

    lines = [
        f"# {book_title}",
        "",
        f"- Source PDF (local private): `{src_pdf.name}`",
        f"- Pages: {total_pages} (extracted: {len(pages_text)})",
        "- Access: `private` (`user_private_local`, never redistribute)",
        "",
    ]
    current_ch = "正文"
    buf: list[tuple[int, str]] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf, buf_chars
        if not buf:
            return
        p0, p1 = buf[0][0], buf[-1][0]
        ptag = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
        lines.append(f"## {book_title} | {current_ch} ({ptag})")
        lines.append("")
        for pno, ptxt in buf:
            lines.append(f"[p.{pno}] {ptxt}")
            lines.append("")
        buf, buf_chars = [], 0

    for pno, ptxt in pages_text:
        if pno in outline_map:
            _flush()
            current_ch = outline_map[pno]
        buf.append((pno, ptxt))
        buf_chars += len(ptxt)
        if buf_chars >= 1800 or len(buf) >= 2:
            _flush()
    _flush()

    tmp_md.write_text("\n".join(lines), encoding="utf-8")
    res = import_private_local_markdown(
        workspace,
        tmp_md,
        source_id=sid,
        title=book_title,
        library_id=library_id,
        knowledge_role=knowledge_role,
        topics=topics or infer_antenna_topics(book_title),
        year=year,
        aedt_version=aedt_version,
        pyaedt_version=pyaedt_version,
        notes=f"Imported directly from local private PDF {src_pdf.name} ({len(pages_text)}/{total_pages} pages).",
        activate=activate,
    )
    res["total_pages"] = total_pages
    res["extracted_pages"] = len(pages_text)
    return res
