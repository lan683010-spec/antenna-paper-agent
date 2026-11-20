"""Extract bounded, anchored text units from official HTML without navigation noise."""

from __future__ import annotations

from antenna_agent.hashing import sha256_text
import re
from typing import Any

_SCRIPT_RE = re.compile(r"(?is)<script\b[^>]*>.*?</script>")
_STYLE_RE = re.compile(r"(?is)<style\b[^>]*>.*?</style>")
_NAV_RE = re.compile(r"(?is)<nav\b[^>]*>.*?</nav>")
_HEADER_RE = re.compile(r"(?is)<header\b[^>]*>.*?</header>")
_FOOTER_RE = re.compile(r"(?is)<footer\b[^>]*>.*?</footer>")
_TAG_RE = re.compile(r"(?is)<[^>]+>")
_WS_RE = re.compile(r"[ \t]+\n")
_MULTI_NL = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(
    r"(?is)<(h[1-4])\b([^>]*)>(.*?)</\1>"
)
_ID_RE = re.compile(r"""(?is)\bid\s*=\s*["']([^"']+)["']""")
_ARTICLE_RE = re.compile(r"(?is)<article\b[^>]*>(.*?)</article>")
_MAIN_RE = re.compile(r"(?is)<main\b[^>]*>(.*?)</main>")
_BODY_RE = re.compile(r"(?is)<body\b[^>]*>(.*?)</body>")
_VERSION_META_RE = re.compile(
    r'(?is)<meta\b[^>]*name=["\']docsearch:version["\'][^>]*content=["\']([^"\']+)["\']'
    r'|<meta\b[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']docsearch:version["\']'
)


def extract_declared_doc_version(html: str) -> str | None:
    match = _VERSION_META_RE.search(html or "")
    if not match:
        return None
    return (match.group(1) or match.group(2) or "").strip() or None


def _strip_noise(html: str) -> str:
    text = _SCRIPT_RE.sub(" ", html)
    text = _STYLE_RE.sub(" ", text)
    text = _NAV_RE.sub(" ", text)
    text = _HEADER_RE.sub(" ", text)
    text = _FOOTER_RE.sub(" ", text)
    return text


def _html_to_text(fragment: str) -> str:
    text = _TAG_RE.sub(" ", fragment)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&#8212;", "—")
        .replace("&quot;", '"')
    )
    text = _WS_RE.sub("\n", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def _main_content_html(html: str) -> tuple[str, str]:
    cleaned = _strip_noise(html)
    for name, pattern in (("article", _ARTICLE_RE), ("main", _MAIN_RE), ("body", _BODY_RE)):
        match = pattern.search(cleaned)
        if match and match.group(1).strip():
            return match.group(1), name
    return cleaned, "full_document"


def extract_html_units(
    html: str,
    *,
    source_id: str,
    max_unit_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Return bounded text units with section anchors (not whole-page DOCTYPE blobs)."""
    content, region = _main_content_html(html)
    units: list[dict[str, Any]] = []
    headings = list(_HEADING_RE.finditer(content))
    if not headings:
        plain = _html_to_text(content)
        for index, start in enumerate(range(0, max(len(plain), 1), max_unit_chars)):
            piece = plain[start : start + max_unit_chars].strip()
            if not piece:
                continue
            units.append(
                {
                    "chunk_id": f"{source_id}::{region}u{index}",
                    "heading": None,
                    "section": region,
                    "anchor": region,
                    "text": piece,
                    "page": 1,
                    "extraction_method": "html_main_text",
                }
            )
        return units

    for index, match in enumerate(headings):
        tag = match.group(1).lower()
        attrs = match.group(2) or ""
        title = _html_to_text(match.group(3) or "") or f"{tag}_{index}"
        anchor_match = _ID_RE.search(attrs)
        anchor = anchor_match.group(1) if anchor_match else re.sub(r"\W+", "-", title.lower()).strip("-")
        start = match.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
        body = _html_to_text(content[start:end])
        if not body and not title:
            continue
        combined = f"{title}\n\n{body}".strip() if body else title
        for part_i, offset in enumerate(range(0, max(len(combined), 1), max_unit_chars)):
            piece = combined[offset : offset + max_unit_chars].strip()
            if not piece:
                continue
            units.append(
                {
                    "chunk_id": f"{source_id}::{anchor or region}u{index}p{part_i}",
                    "heading": title,
                    "section": title,
                    "anchor": anchor or region,
                    "text": piece,
                    "page": 1,
                    "extraction_method": "html_heading_units",
                    "html_region": region,
                }
            )
    # Drop near-empty / navigation-only leftovers.
    return [u for u in units if len(u.get("text") or "") >= 40]


def content_fingerprint(text: str) -> str:
    return sha256_text(text)
