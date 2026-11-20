"""Structure-aware chunks preserve the parser's original text spans."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Callable

from antenna_agent.rag.table_chunking import chunk_table_segment, split_prose_and_tables

_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+\S|Section(?:\s+|\.\s*)\S|[IVXLCDM]+\.\s+\S|"
    r"\d+(?:\.\d+)*\.?\s+(?!(?:[kMGT]?Hz|mm|cm|in|dB|GHz)\b)[^\W\d_])",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^(?:Fig(?:ure)?\.?\s*\d|Table\s+(?:\d|[IVXLCDM]+\b)|[图表]\s*\d)", re.I)
_MATH_DELIMITERS = {"$$": "$$", r"\[": r"\]"}


def split_prose_structured(
    prose: str, *, section: str | None = None,
) -> Iterator[tuple[str, str | None]]:
    """Split at headings, captions and paragraphs, keeping math with its explanation."""
    lines: list[str] = []
    paragraph_end = False
    keep_next_paragraph = False
    close_math = None
    for line in prose.splitlines(keepends=True):
        value = line.strip()
        if close_math:
            lines.append(line)
            if value.endswith(close_math):
                close_math = None
            continue
        if not value:
            lines.append(line)
            paragraph_end = True
            continue
        heading = bool(_HEADING_RE.match(value))
        caption = bool(_CAPTION_RE.match(value))
        opener = next((marker for marker in _MATH_DELIMITERS if value.startswith(marker)), None)
        if heading or caption or opener or (paragraph_end and not keep_next_paragraph):
            if lines and any(item.strip() for item in lines):
                yield "".join(lines), section
                lines = []
        if heading:
            section = value
        if opener and not value[len(opener):].endswith(_MATH_DELIMITERS[opener]):
            close_math = _MATH_DELIMITERS[opener]
        keep_next_paragraph = heading or opener is not None
        paragraph_end = False
        lines.append(line)
    if lines:
        yield "".join(lines), section


def chunk_structured_page_text(
    text: str,
    *,
    chunk_size_chars: int,
    prose_splitter: Callable[[str], list[str]],
    section: str | None = None,
) -> list[tuple[str, tuple[str, ...], str | None]]:
    """Carry section metadata through prose and tables without inserting it in text."""
    pieces: list[tuple[str, tuple[str, ...], str | None]] = []
    for segment in split_prose_and_tables(text, preserve_text=True):
        if segment.kind == "table":
            for chunk_text, gaps in chunk_table_segment(
                segment.text, chunk_size_chars=chunk_size_chars, preserve_text=True,
            ):
                pieces.append((chunk_text, gaps, section))
            continue
        for block_text, section in split_prose_structured(segment.text, section=section):
            if not block_text.strip():
                continue
            if len(block_text) <= chunk_size_chars:
                pieces.append((block_text, segment.gaps, section))
            else:
                pieces.extend(
                    (sub, ("structured_prose_split",), section)
                    for sub in prose_splitter(block_text) if sub.strip()
                )
    return pieces
