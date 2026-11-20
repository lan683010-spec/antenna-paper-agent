"""Markdown-table aware chunking: keep header+units with each data-row group.

Rules:
- Prose uses the caller-provided character splitter.
- Tables are detected as GitHub-style markdown pipe tables.
- Each table chunk repeats the header block (title lines above the table when
  present, header row, and separator). Header text counts toward ``chunk_size``.
- Rows are kept whole; cells are never split to invent field alignment.
- If ``header + one data row`` already exceeds ``chunk_size``, emit that pair
  anyway and record gap ``table_row_exceeds_chunk_size``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")


@dataclass(frozen=True)
class TextSegment:
    kind: str  # "prose" | "table"
    text: str
    gaps: tuple[str, ...] = ()


def _is_sep(line: str) -> bool:
    return bool(_SEP_RE.match(line))


def _is_row(line: str, *, optional_pipes: bool = False) -> bool:
    row = _ROW_RE.match(line) or (optional_pipes and "|" in line.strip().strip("|"))
    return bool(row) and not _is_sep(line)


def split_prose_and_tables(text: str, *, preserve_text: bool = False) -> list[TextSegment]:
    """Split page text into alternating prose and markdown-table segments."""
    lines = text.splitlines(keepends=preserve_text)
    separator = "" if preserve_text else "\n"
    segments: list[TextSegment] = []
    buf: list[str] = []
    i = 0

    def flush_prose() -> None:
        nonlocal buf
        if buf:
            prose = separator.join(buf)
            segments.append(TextSegment(kind="prose", text=prose if preserve_text else prose.strip("\n")))
            buf = []

    while i < len(lines):
        if (
            i + 1 < len(lines)
            and _is_row(lines[i], optional_pipes=preserve_text)
            and _is_sep(lines[i + 1])
            and (preserve_text or (i + 2 < len(lines) and _is_row(lines[i + 2])))
        ):
            flush_prose()
            # Optional caption/title: up to 2 non-empty prose lines immediately above.
            title_lines: list[str] = []
            if not preserve_text and segments and segments[-1].kind == "prose":
                prior = segments[-1].text.splitlines()
                take = []
                while prior and len(take) < 2:
                    cand = prior[-1]
                    if not cand.strip():
                        prior.pop()
                        continue
                    if _is_row(cand) or _is_sep(cand):
                        break
                    take.insert(0, prior.pop())
                if take:
                    leftover = "\n".join(prior).strip("\n")
                    if leftover:
                        segments[-1] = TextSegment(kind="prose", text=leftover)
                    else:
                        segments.pop()
                    title_lines = take

            header = lines[i]
            sep = lines[i + 1]
            i += 2
            data_rows: list[str] = []
            while i < len(lines) and _is_row(lines[i], optional_pipes=preserve_text):
                data_rows.append(lines[i])
                i += 1
            table_body = separator.join([*title_lines, header, sep, *data_rows])
            segments.append(TextSegment(kind="table", text=table_body))
            continue
        buf.append(lines[i])
        i += 1
    flush_prose()
    if preserve_text:
        return segments
    return [s for s in segments if s.text.strip()]


def chunk_table_segment(
    table_text: str,
    *,
    chunk_size_chars: int,
    preserve_text: bool = False,
) -> list[tuple[str, tuple[str, ...]]]:
    """Split one markdown table into (chunk_text, gaps) pairs with header repeat."""
    lines = table_text.splitlines(keepends=preserve_text)
    separator = "" if preserve_text else "\n"
    # Find separator to locate header block.
    sep_idx = next((idx for idx, line in enumerate(lines) if _is_sep(line)), None)
    if sep_idx is None or sep_idx == 0:
        return [(table_text, ("table_structure_unparsed",))]
    header_lines = lines[: sep_idx + 1]
    data_rows = [line for line in lines[sep_idx + 1 :] if _is_row(line, optional_pipes=preserve_text)]
    if not data_rows:
        return [(table_text, ())]

    out: list[tuple[str, tuple[str, ...]]] = []
    current_rows: list[str] = []

    def emit(rows: list[str], gaps: tuple[str, ...] = ()) -> None:
        body = separator.join([*header_lines, *rows])
        out.append((body, gaps))

    for row in data_rows:
        candidate = current_rows + [row]
        rendered = separator.join([*header_lines, *candidate])
        if len(rendered) <= chunk_size_chars:
            current_rows = candidate
            continue
        if current_rows:
            emit(current_rows)
            current_rows = []
            rendered_one = separator.join([*header_lines, row])
            if len(rendered_one) <= chunk_size_chars:
                current_rows = [row]
            else:
                emit([row], ("table_row_exceeds_chunk_size",))
            continue
        # Single row already too long with header.
        emit([row], ("table_row_exceeds_chunk_size",))
        current_rows = []

    if current_rows:
        emit(current_rows)
    return out


def chunk_page_text(
    text: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    strategy: str,
    prose_splitter: Callable[[str], list[str]],
    section: str | None = None,
) -> list[tuple[str, tuple[str, ...], str | None]]:
    """Return (text, extra_gaps, optional section) chunks for one page."""
    from antenna_agent.rag.processing_identity import (
        CHUNK_STRATEGY_STRUCTURED_V1,
        CHUNK_STRATEGY_TABLE_ROWS,
    )
    from antenna_agent.rag.structured_chunking import chunk_structured_page_text

    if strategy == CHUNK_STRATEGY_STRUCTURED_V1:
        return chunk_structured_page_text(
            text,
            chunk_size_chars=chunk_size_chars,
            prose_splitter=prose_splitter,
            section=section,
        )

    if strategy != CHUNK_STRATEGY_TABLE_ROWS:
        return [
            (piece, (), None)
            for piece in prose_splitter(text)
            if piece.strip()
        ]

    pieces: list[tuple[str, tuple[str, ...], str | None]] = []
    for segment in split_prose_and_tables(text):
        if segment.kind == "prose":
            for piece in prose_splitter(segment.text):
                if piece.strip():
                    pieces.append((piece, (), None))
        else:
            for chunk_text, gaps in chunk_table_segment(
                segment.text, chunk_size_chars=chunk_size_chars
            ):
                pieces.append((chunk_text, gaps, None))
    return pieces
