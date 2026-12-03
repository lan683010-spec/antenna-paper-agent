"""Policy-gated online web and academic search (OFF by default).

Safety & evidence guarantees:
- ``allow_web_search`` defaults to ``False``. Calling ``web_search`` without
  explicit operator authorization returns ``ok=False, error_type="disabled"``
  and performs ZERO network requests.
- Every returned hit gets a deterministic evidence ID ``web:<sha256[:12]>:<rank>``,
  ``evidence_kind="web_search_external"``, ``paper_explicit=False``, and a
  context block suitable for direct registration in ``state["evidence_blocks"]``
  so citation verification and compaction reconciliation stay consistent.
- Providers supported:
  - ``academic``: free open scholarly search (Crossref + OpenAlex + arXiv)
  - ``ddg``: free DuckDuckGo HTML endpoint (no API key required)
  - ``tavily`` / ``brave`` / ``serper``: optional, activated only when the
    corresponding env var (``TAVILY_API_KEY``, ``BRAVE_API_KEY``,
    ``SERPER_API_KEY``) is set; keys are NEVER logged or echoed in outputs.
  - ``deepseek_search``: DeepSeek official web search API, activated only when
    explicitly requested with ``DEEPSEEK_API_KEY`` set; NEVER part of ``auto``
    fallback so ``auto`` stays zero-fee by default.
  - ``auto``: uses configured API provider if available, otherwise ``ddg`` +
    ``academic`` for antenna/RF queries.
- All HTTP calls go through an injectable ``transport`` callable so unit tests
  are 100% offline and deterministic.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from antenna_agent.knowledge.ieee_sync import (
    DEFAULT_USER_AGENT,
    fetch_arxiv_works,
    fetch_crossref_works,
    fetch_openalex_works,
)

# Callable(url, headers, data_bytes_or_None, timeout_sec) -> bytes
WebTransport = Callable[[str, dict[str, str], bytes | None, float], bytes]

ALLOWED_WEB_PROVIDERS = frozenset(
    {"auto", "ddg", "academic", "tavily", "brave", "serper", "deepseek_search"}
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_web_transport(
    url: str,
    headers: dict[str, str],
    data: bytes | None = None,
    timeout_sec: float = 15.0,
) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


def _strip_tags(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", html.unescape(cleaned)).strip()


def _make_evidence_id(query: str, url: str, rank: int) -> str:
    seed = f"{query.strip().lower()}|{url.strip()}|{rank}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"web:{digest}:{rank}"


def _search_ddg(
    query: str,
    *,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    url = f"https://html.duckduckgo.com/html/?{urllib.parse.urlencode({'q': query})}"
    raw = transport(
        url,
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) antenna-paper-agent/0.1",
            "Accept": "text/html,application/xhtml+xml",
        },
        None,
        timeout_sec,
    )
    body = raw.decode("utf-8", errors="replace")
    # Parse result links and snippets from DDG lite/html markup
    link_matches = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        body,
        flags=re.S | re.I,
    )
    snippet_matches = re.findall(
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
        body,
        flags=re.S | re.I,
    )
    snippets = [_strip_tags(a or b) for a, b in snippet_matches]

    hits: list[dict[str, Any]] = []
    for idx, (href, raw_title) in enumerate(link_matches[:max_results]):
        target_url = html.unescape(href)
        # Unwrap DDG redirect parameter uddg= when present
        if "uddg=" in target_url:
            parsed = urllib.parse.urlparse(target_url)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("uddg"):
                target_url = qs["uddg"][0]
        title = _strip_tags(raw_title)
        snippet = snippets[idx] if idx < len(snippets) else ""
        if not title and not target_url:
            continue
        hits.append(
            {
                "title": title or target_url,
                "url": target_url,
                "snippet": snippet,
                "provider": "ddg",
            }
        )
    return hits


def _search_tavily(
    query: str,
    *,
    api_key: str,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
    ).encode("utf-8")
    raw = transport(
        "https://api.tavily.com/search",
        {"Content-Type": "application/json", "User-Agent": DEFAULT_USER_AGENT},
        payload,
        timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    hits: list[dict[str, Any]] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        hits.append(
            {
                "title": str(item.get("title") or "").strip(),
                "url": str(item.get("url") or "").strip(),
                "snippet": str(item.get("content") or "").strip(),
                "provider": "tavily",
            }
        )
    return hits


def _search_brave(
    query: str,
    *,
    api_key: str,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    url = f"https://api.search.brave.com/res/v1/web/search?{urllib.parse.urlencode({'q': query, 'count': max_results})}"
    raw = transport(
        url,
        {
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
            "User-Agent": DEFAULT_USER_AGENT,
        },
        None,
        timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    results = ((data.get("web") or {}).get("results")) or []
    hits: list[dict[str, Any]] = []
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        hits.append(
            {
                "title": str(item.get("title") or "").strip(),
                "url": str(item.get("url") or "").strip(),
                "snippet": str(item.get("description") or "").strip(),
                "provider": "brave",
            }
        )
    return hits


def _search_serper(
    query: str,
    *,
    api_key: str,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    payload = json.dumps({"q": query, "num": max_results}).encode("utf-8")
    raw = transport(
        "https://google.serper.dev/search",
        {
            "Content-Type": "application/json",
            "X-API-KEY": api_key,
            "User-Agent": DEFAULT_USER_AGENT,
        },
        payload,
        timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    hits: list[dict[str, Any]] = []
    for item in (data.get("organic") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        hits.append(
            {
                "title": str(item.get("title") or "").strip(),
                "url": str(item.get("link") or "").strip(),
                "snippet": str(item.get("snippet") or "").strip(),
                "provider": "serper",
            }
        )
    return hits


def _search_deepseek(
    query: str,
    *,
    api_key: str,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    payload = json.dumps(
        {"query": query, "count": max_results, "need_content": False}
    ).encode("utf-8")
    raw = transport(
        "https://api.deepseek.com/v1/tools/search",
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": DEFAULT_USER_AGENT,
        },
        payload,
        timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    items = data.get("results") or data.get("data") or []
    hits: list[dict[str, Any]] = []
    for item in items[:max_results]:
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet") or item.get("summary") or item.get("content") or ""
        hit: dict[str, Any] = {
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "snippet": str(snippet).strip(),
            "provider": "deepseek_search",
        }
        if item.get("rerank_score") is not None:
            hit["rerank_score"] = item.get("rerank_score")
        hits.append(hit)
    return hits


def _search_academic(
    query: str,
    *,
    max_results: int,
    transport: WebTransport,
    timeout_sec: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    def _get_only(url: str, headers: dict[str, str], t: float) -> bytes:
        return transport(url, headers, None, t)

    per = max(2, min(max_results, 6))
    cards: list[dict[str, Any]] = []
    errors: list[str] = []
    for name, fn in (
        ("openalex", lambda: fetch_openalex_works(query, per_page=per, transport=_get_only, timeout_sec=timeout_sec)),
        ("arxiv", lambda: fetch_arxiv_works(query, max_results=per, transport=_get_only, timeout_sec=timeout_sec)),
        ("crossref", lambda: fetch_crossref_works(query, rows=per, transport=_get_only, timeout_sec=timeout_sec)),
    ):
        try:
            cards.extend(fn())
        except Exception as exc:
            errors.append(f"{name}:{type(exc).__name__}")
    hits: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for card in cards:
        url = str(card.get("source_url") or "")
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        year = card.get("year")
        venue = card.get("venue") or card.get("source_provider")
        snippet_parts = [f"({year}, {venue})" if year else f"({venue})"]
        if card.get("doi"):
            snippet_parts.append(f"DOI: {card['doi']}")
        if card.get("abstract"):
            snippet_parts.append(str(card["abstract"])[:280])
        hits.append(
            {
                "title": str(card.get("title") or ""),
                "url": url,
                "snippet": " | ".join(snippet_parts),
                "provider": f"academic:{card.get('source_provider')}",
                "doi": card.get("doi"),
                "year": year,
                "license": card.get("license"),
                "license_verified": card.get("license_verified"),
            }
        )
        if len(hits) >= max_results:
            break
    return hits, errors


def web_search(
    query: str,
    *,
    allow_web_search: bool = False,
    provider: str = "auto",
    max_results: int = 5,
    timeout_sec: float = 15.0,
    transport: WebTransport | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run a policy-gated online web/academic search.

    NEVER makes network calls unless ``allow_web_search=True``.
    """
    if not allow_web_search:
        return {
            "ok": False,
            "error_type": "disabled",
            "error": (
                "web_search is disabled by policy (allow_web_search=False). "
                "Enable explicitly with --allow-web-search to permit external queries."
            ),
            "query": query,
            "hits": [],
            "context_blocks": [],
            "new_evidence_ids": [],
            "network_executed": False,
        }

    q = str(query or "").strip()
    if not q:
        return {
            "ok": False,
            "error_type": "invalid",
            "error": "query must be non-empty",
            "hits": [],
            "context_blocks": [],
            "new_evidence_ids": [],
            "network_executed": False,
        }

    prov = str(provider or "auto").strip().lower()
    if prov not in ALLOWED_WEB_PROVIDERS:
        return {
            "ok": False,
            "error_type": "invalid",
            "error": f"unsupported web_search provider: {provider!r}",
            "hits": [],
            "context_blocks": [],
            "new_evidence_ids": [],
            "network_executed": False,
        }

    limit = max(1, min(int(max_results), 15))
    http = transport or default_web_transport
    environ = env if env is not None else os.environ

    raw_hits: list[dict[str, Any]] = []
    errors: list[str] = []
    providers_used: list[str] = []

    def _try_keyed(target: str) -> bool:
        if target == "tavily" and environ.get("TAVILY_API_KEY"):
            providers_used.append("tavily")
            raw_hits.extend(
                _search_tavily(
                    q,
                    api_key=str(environ["TAVILY_API_KEY"]),
                    max_results=limit,
                    transport=http,
                    timeout_sec=timeout_sec,
                )
            )
            return True
        if target == "brave" and environ.get("BRAVE_API_KEY"):
            providers_used.append("brave")
            raw_hits.extend(
                _search_brave(
                    q,
                    api_key=str(environ["BRAVE_API_KEY"]),
                    max_results=limit,
                    transport=http,
                    timeout_sec=timeout_sec,
                )
            )
            return True
        if target == "serper" and environ.get("SERPER_API_KEY"):
            providers_used.append("serper")
            raw_hits.extend(
                _search_serper(
                    q,
                    api_key=str(environ["SERPER_API_KEY"]),
                    max_results=limit,
                    transport=http,
                    timeout_sec=timeout_sec,
                )
            )
            return True
        if target == "deepseek_search" and environ.get("DEEPSEEK_API_KEY"):
            providers_used.append("deepseek_search")
            raw_hits.extend(
                _search_deepseek(
                    q,
                    api_key=str(environ["DEEPSEEK_API_KEY"]),
                    max_results=limit,
                    transport=http,
                    timeout_sec=timeout_sec,
                )
            )
            return True
        return False

    if prov in {"tavily", "brave", "serper", "deepseek_search"}:
        try:
            if not _try_keyed(prov):
                return {
                    "ok": False,
                    "error_type": "not_configured",
                    "error": f"API key env var not set for provider {prov!r}",
                    "query": q,
                    "hits": [],
                    "context_blocks": [],
                    "new_evidence_ids": [],
                    "network_executed": False,
                }
        except Exception as exc:
            errors.append(f"{prov}:{type(exc).__name__}")
    elif prov == "ddg":
        providers_used.append("ddg")
        try:
            raw_hits.extend(_search_ddg(q, max_results=limit, transport=http, timeout_sec=timeout_sec))
        except Exception as exc:
            errors.append(f"ddg:{type(exc).__name__}")
    elif prov == "academic":
        providers_used.append("academic")
        acad_hits, acad_errs = _search_academic(q, max_results=limit, transport=http, timeout_sec=timeout_sec)
        raw_hits.extend(acad_hits)
        errors.extend(acad_errs)
    else:  # auto
        used_keyed = False
        for candidate in ("tavily", "brave", "serper"):
            try:
                if _try_keyed(candidate):
                    used_keyed = True
                    break
            except Exception as exc:
                errors.append(f"{candidate}:{type(exc).__name__}")
        if not used_keyed:
            providers_used.append("ddg")
            try:
                raw_hits.extend(_search_ddg(q, max_results=limit, transport=http, timeout_sec=timeout_sec))
            except Exception as exc:
                errors.append(f"ddg:{type(exc).__name__}")
            if len(raw_hits) < limit:
                providers_used.append("academic")
                acad_hits, acad_errs = _search_academic(
                    q, max_results=limit - len(raw_hits), transport=http, timeout_sec=timeout_sec
                )
                raw_hits.extend(acad_hits)
                errors.extend(acad_errs)

    retrieved_at = _now_iso()
    final_hits: list[dict[str, Any]] = []
    context_blocks: list[dict[str, Any]] = []
    new_evidence_ids: list[str] = []

    for rank, item in enumerate(raw_hits[:limit], start=1):
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        eid = _make_evidence_id(q, url or title, rank)
        row = {
            "rank": rank,
            "evidence_id": eid,
            "evidence_kind": "web_search_external",
            "paper_explicit": False,
            "title": title,
            "url": url,
            "snippet": snippet,
            "provider": item.get("provider"),
            "retrieved_at": retrieved_at,
        }
        if item.get("doi"):
            row["doi"] = item["doi"]
        if item.get("year"):
            row["year"] = item["year"]
        if item.get("rerank_score") is not None:
            row["rerank_score"] = item["rerank_score"]
        final_hits.append(row)
        new_evidence_ids.append(eid)
        context_blocks.append(
            {
                "evidence_id": eid,
                "chunk_id": eid,
                "case_id": None,
                "doc_id": f"web:{item.get('provider') or 'external'}",
                "page": 1,
                "section": title[:120],
                "source_url": url,
                "evidence_kind": "web_search_external",
                "paper_explicit": False,
                "text": f"[WEB_EXTERNAL] {title}\nURL: {url}\n{snippet}".strip(),
            }
        )

    return {
        "ok": bool(final_hits) or not errors,
        "query": q,
        "provider_requested": prov,
        "providers_used": providers_used,
        "hit_count": len(final_hits),
        "hits": final_hits,
        "context_blocks": context_blocks,
        "new_evidence_ids": new_evidence_ids,
        "errors": errors,
        "evidence_kind": "web_search_external",
        "paper_explicit": False,
        "network_executed": True,
        "retrieved_at": retrieved_at,
    }
