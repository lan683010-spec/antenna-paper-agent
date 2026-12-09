"""Parameter evidence extraction with strict symbol↔value binding (no guessing)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace

# Default symbol aliases; cases may extend via config without hardcoding C01 answers.
_DEFAULT_SYMBOL_ALIASES: dict[str, list[str]] = {
    "d1": [r"d\s*1", r"d₁"],
    "d2": [r"d\s*2", r"d₂"],
    "Xf": [r"x\s*f", r"Xf", r"X_f"],
    "dp": [r"d\s*p", r"dₚ", r"Dp"],
    "dv": [r"d\s*v", r"dᵥ"],
    "hs": [r"h\s*s", r"hₛ", r"Hs"],
    "hf": [r"h\s*f", r"h_f", r"Hf"],
    "lg": [r"l\s*g", r"Lg"],
    "lp": [r"l\s*p", r"Lp"],
}

# Supported atomic units only. Unknown units are unsupported (not stripped to null).
_SUPPORTED_UNITS = (
    "mm",
    "cm",
    "m",
    "um",
    "μm",
    "µm",
    "mil",
    "in",
    "ghz",
    "mhz",
    "deg",
    "°",
    "ohm",
    "Ω",
    "kohm",
    "kΩ",
    "mohm",
    "mΩ",
    "pf",
    "nh",
)
_UNIT_ALT = "|".join(re.escape(u) for u in _SUPPORTED_UNITS)

# Operator + complete numeric token. Incomplete exponents / trailing ops rejected by terminator.
_ASSIGN_HEAD = re.compile(r"^\s*(?:=|:)\s*", re.DOTALL)
# Fraction whitelist: integers only, no eval. Number must not continue into incomplete exp.
_FRAC_BODY = re.compile(
    rf"^\s*(?P<num>\d+)\s*/\s*(?P<den>[1-9]\d*)(?![eE\d./])"
    rf"(?:\s*(?P<unit>{_UNIT_ALT}))?",
    re.I | re.DOTALL,
)
_NUM_BODY = re.compile(
    rf"^\s*(?P<sign>[-+]?)(?P<value>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    rf"(?![eE\d./])"
    rf"(?:\s*(?P<unit>{_UNIT_ALT}))?",
    re.I | re.DOTALL,
)

# Tokens that look numeric but are figure/page/citation labels — never dimensions.
_FIG_OR_CITE = re.compile(
    r"(?i)(?:fig(?:ure)?\.?\s*\d|table\s+[ivxlcdm\d]|\[?\s*fig\.?\s*\d|\bp\.?\s*\d+\b)"
)

# Parseable page-span evidence identity (full source_hash token; never truncated stubs).
_PAGE_EVIDENCE_ID = re.compile(
    r"^ev:(?P<case_id>[^:]+):(?P<doc_id>[^:]+):"
    r"p(?P<page>[^:]+):(?P<char_start>[^:]+):(?P<char_end>[^:]+):"
    r"(?P<source_hash>[^:]+)"
    r"(?::v(?P<processing_version>[^:]+))?$"
)


def load_case_doubt_issues(workspace: Path | None, case_id: str) -> list[dict[str, Any]]:
    """Load case-local known doubts; never inject C01 answers into unrelated cases."""
    if workspace is None:
        return []
    rel = f"cases/{case_id}/known_doubts.json"
    try:
        path = resolve_under_workspace(workspace, rel)
    except Exception:  # noqa: BLE001
        return []
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("case_id") != case_id:
        return []
    issues = data.get("issues") or []
    return [i for i in issues if isinstance(i, dict)]


def known_c01_doubt_issues() -> list[dict[str, Any]]:
    """Legacy helper for C01-only fixtures; prefer cases/C01/known_doubts.json."""
    return [
        {
            "issue_id": "C01_d1_d2_geometry_reference",
            "symbols": ["d1", "d2"],
            "kind": "geometry_reference_ambiguity",
            "known_from_development": True,
            "candidates": [
                {
                    "interpretation": "Table I printed values as absolute dimensions",
                    "status": "candidate",
                },
                {
                    "interpretation": "Arrow endpoints / reference points may differ from table",
                    "status": "candidate",
                },
            ],
            "needs_check": [
                "Fig.2 arrow endpoints for d1/d2",
                "unit consistency with surrounding geometry",
                "equivalence vs engineering variables before any edit",
            ],
            "current_conclusion": (
                "Paper text may state values; geometry_equivalence_verified remains false "
                "until reference points are checked. Not a solver correction authorization."
            ),
            "correction_verified": False,
            "geometry_equivalence_verified": False,
        },
        {
            "issue_id": "C01_Xf_feed_offset",
            "symbols": ["Xf"],
            "kind": "feed_offset_ambiguity",
            "known_from_development": True,
            "candidates": [
                {"interpretation": "feed offset from element center", "status": "candidate"},
                {"interpretation": "offset relative to another local datum", "status": "candidate"},
            ],
            "needs_check": ["Fig.2 / related feed figure datum", "engineering variable mapping"],
            "current_conclusion": (
                "Engineering use of a numeric candidate does not confirm paper correctness. "
                "correction_verified stays false; no variable updates in W03."
            ),
            "correction_verified": False,
            "geometry_equivalence_verified": False,
        },
    ]


def load_case_symbol_aliases(
    workspace: Path | None, case_id: str
) -> dict[str, list[str]] | None:
    """Load case-local symbol aliases from cases/<case_id>/symbol_aliases.json."""
    if workspace is None:
        return None
    rel = f"cases/{case_id}/symbol_aliases.json"
    try:
        path = resolve_under_workspace(workspace, rel)
    except Exception:  # noqa: BLE001
        return None
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("case_id") != case_id:
        return None
    raw_aliases = data.get("aliases")
    if not isinstance(raw_aliases, dict):
        return None
    out: dict[str, list[str]] = {}
    for sym, pats in raw_aliases.items():
        if isinstance(sym, str) and sym.strip() and isinstance(pats, list):
            cleaned = [str(p) for p in pats if isinstance(p, str) and p.strip()]
            if cleaned:
                out[sym.strip()] = cleaned
    return out or None


def _compile_symbol_pattern(aliases: list[str]) -> re.Pattern[str]:
    body = "|".join(f"(?:{a})" for a in aliases)
    return re.compile(rf"(?<![A-Za-z0-9_εɛΔλθφ])(?:{body})(?![A-Za-z0-9_])", re.I)


def resolve_symbol_patterns(
    *,
    symbols: list[str] | None = None,
    alias_config: dict[str, list[str]] | None = None,
) -> dict[str, re.Pattern[str]]:
    merged = {k: list(v) for k, v in _DEFAULT_SYMBOL_ALIASES.items()}
    if alias_config:
        for key, aliases in alias_config.items():
            merged[key] = list(aliases)
    wanted = list(merged) if symbols is None else list(symbols)
    out: dict[str, re.Pattern[str]] = {}
    for symbol in wanted:
        aliases = merged.get(symbol) or [re.escape(symbol)]
        out[symbol] = _compile_symbol_pattern(aliases)
    return out


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    u = unit.strip().lower().replace("µ", "u").replace("μ", "u")
    aliases = {"°": "deg", "ω": "ohm", "kω": "kohm", "mω": "mohm"}
    return aliases.get(u, u)


def _parse_number(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


_LENGTH_TO_MM = {
    "m": 1000.0,
    "cm": 10.0,
    "mm": 1.0,
    "um": 0.001,
    "in": 25.4,
    "mil": 0.0254,
}
_FREQ_TO_MHZ = {
    "hz": 1e-6,
    "khz": 1e-3,
    "mhz": 1.0,
    "ghz": 1000.0,
}
_RESISTANCE_TO_OHM = {"ohm": 1.0, "kohm": 1000.0, "mohm": 0.001}
_CAPACITANCE_TO_PF = {"pf": 1.0}
_INDUCTANCE_TO_NH = {"nh": 1.0}


def _to_common_quantity(value: float, unit: str) -> tuple[float, str] | None:
    if unit in _LENGTH_TO_MM:
        return value * _LENGTH_TO_MM[unit], "length_mm"
    if unit in _FREQ_TO_MHZ:
        return value * _FREQ_TO_MHZ[unit], "freq_mhz"
    if unit in _RESISTANCE_TO_OHM:
        return value * _RESISTANCE_TO_OHM[unit], "resistance_ohm"
    if unit in _CAPACITANCE_TO_PF:
        return value * _CAPACITANCE_TO_PF[unit], "capacitance_pf"
    if unit in _INDUCTANCE_TO_NH:
        return value * _INDUCTANCE_TO_NH[unit], "inductance_nh"
    return None


def _same_quantity(a: dict[str, Any], b: dict[str, Any]) -> bool | None:
    """True if comparable equal; False if conflicting; None if units unknown/incomparable."""
    va = _parse_number(str(a.get("value")))
    vb = _parse_number(str(b.get("value")))
    if va is None or vb is None:
        return None
    ua = _normalize_unit(a.get("unit"))
    ub = _normalize_unit(b.get("unit"))
    if ua is None or ub is None:
        if ua is None and ub is None:
            return abs(va - vb) <= 1e-12 * max(1.0, abs(va), abs(vb))
        return None
    left = _to_common_quantity(va, ua)
    right = _to_common_quantity(vb, ub)
    if left is None or right is None or left[1] != right[1]:
        return None
    return abs(left[0] - right[0]) <= 1e-9 * max(1.0, abs(left[0]), abs(right[0]))


def _extract_assignment(
    text: str, match: re.Match[str]
) -> dict[str, Any] | None:
    """Bind value only via a *complete* assignment token after the symbol.

    Rejects truncated prefixes: unknown units, incomplete exponents (`1.2e`),
    and unparsed arithmetic (`1/2` without whitelist fraction form). Never uses
    eval / free Python. Returns None → mention/unsupported, not a wrong explicit.
    """
    after = text[match.end() :]
    head = _ASSIGN_HEAD.match(after)
    if not head:
        return None
    rest = after[head.end() :]

    # Reject figure/table context masquerading as assignment.
    if re.search(r"(?i)fig(?:ure)?\.?\s*$", text[max(0, match.start() - 12) : match.start()]):
        return None

    bound: dict[str, Any] | None = None
    consumed = 0
    frac = _FRAC_BODY.match(rest)
    if frac:
        num_i = int(frac.group("num"))
        den_i = int(frac.group("den"))
        unit = frac.group("unit")
        value_str = f"{num_i / den_i:.12g}"
        raw = f"{num_i}/{den_i}" + (f" {unit}" if unit else "")
        bound = {
            "raw": raw.strip(),
            "value": value_str,
            "unit": unit,
            "binding": "explicit_assignment",
            "fraction": f"{num_i}/{den_i}",
            "unit_known": unit is not None,
        }
        consumed = frac.end()
    else:
        num = _NUM_BODY.match(rest)
        if not num:
            # Incomplete / unsupported expression (e.g. 1.2e mm, 1+2 mm, unknown unit).
            return None
        # Guard: if the match stopped before an alphanumeric continuation that is
        # not a terminator, treat as incomplete (belt-and-suspenders with (?!\S)).
        sign = num.group("sign") or ""
        value = num.group("value")
        unit = num.group("unit")
        raw = f"{sign}{value}" + (f" {unit}" if unit else "")
        if _parse_number(f"{sign}{value}") is None:
            return None
        bound = {
            "raw": raw.strip(),
            "value": f"{sign}{value}",
            "unit": unit,
            "binding": "explicit_assignment",
            "unit_known": unit is not None,
        }
        consumed = num.end()

    assert bound is not None
    # Figure-only bare integers: "= 4(a)" near Fig.
    nearby = text[max(0, match.start() - 24) : match.end() + head.end() + consumed + 8]
    if (
        bound.get("unit") is None
        and re.fullmatch(r"\d+", str(bound.get("value") or ""))
        and _FIG_OR_CITE.search(nearby)
    ):
        return None
    if bound.get("unit") is None and "(" in rest[consumed : consumed + 4]:
        if _FIG_OR_CITE.search(nearby):
            return None

    trailing = rest[consumed:]
    if not _assignment_trailing_ok(trailing, had_unit=bool(bound.get("unit"))):
        return None

    bound["char_start"] = match.start()
    bound["char_end"] = match.end() + head.end() + consumed
    bound["dimension_complete"] = bool(bound.get("unit_known"))
    return bound


def _assignment_trailing_ok(trailing: str, *, had_unit: bool) -> bool:
    """Accept EOS/punctuation/prose; reject unknown-unit tokens and leftover operators."""
    if trailing == "" or trailing.isspace():
        return True
    if re.match(r"^\s*[,;.]", trailing):
        return True
    if re.match(r"^\s*\b(?:and|with)\b", trailing, re.I):
        return True
    if re.match(r"^\s*[+/^]", trailing):
        return False
    tok_match = re.match(r"^\s+(\S+)", trailing)
    if not tok_match:
        return False
    tok = tok_match.group(1).rstrip(".,;:")
    if not had_unit and re.fullmatch(r"[A-Za-zµμ°]{1,16}", tok):
        # Single alphabetic token after a bare number → unknown unit, not prose.
        if tok.lower() not in {"and", "with"}:
            return False
    # Whitespace then prose / more sentence content.
    return bool(re.match(r"^\s+\S", trailing))


_DISCOVERY_SYMBOL = re.compile(
    r"(?<![A-Za-z0-9_εɛΔλθφ])(?P<symbol>(?:[εɛΔλ])?[A-Za-z](?:[A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)?)"
    r"(?![A-Za-z0-9_])(?=\s*=)"
)
_DISCOVERY_STOPWORDS = frozenset({"is", "at", "in", "of", "to", "for"})
_DISCOVERY_LABEL_PREFIX = re.compile(
    r"(?i)(?:fig(?:ure)?\.?|table|p(?:age)?\.?|eq(?:uation)?\.?|ref(?:erence)?\.?)\s*$"
)
_PLAIN_TABLE_ROW = re.compile(
    r"^\s*(?P<label>[A-Za-z][^()\r\n]{1,80}?)\(\s*"
    r"(?P<symbol>(?:[εɛΔλ])?[A-Za-z](?:[A-Za-z0-9_]*))\s*\)\s+"
    r"(?P<value>[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)
_DIMENSIONLESS_LABEL = re.compile(
    r"(?i)(?:dielectric\s+constant|permittivity|loss\s+tangent|vswr|ratio|factor)"
)


def _iter_plain_table_rows(norm: str) -> list[dict[str, Any]]:
    """Extract parameter rows from pypdf-style plain-text tables with a single header unit."""
    lines = norm.splitlines(keepends=True)
    starts: list[int] = []
    cursor = 0
    for line in lines:
        starts.append(cursor)
        cursor += len(line)
    out: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        raw = lines[index].strip()
        if not raw or raw.startswith("|"):
            index += 1
            continue
        header_matches = list(_HEADER_UNIT.finditer(raw))
        units = {_normalize_unit(m.group(1)) for m in header_matches if _normalize_unit(m.group(1))}
        if len(units) != 1 or len(raw) > 80:
            index += 1
            continue
        header_unit = next(iter(units))
        row_at = index + 1
        blanks = 0
        while row_at < len(lines):
            row_text = lines[row_at].strip()
            if not row_text:
                blanks += 1
                if blanks > 1:
                    break
                row_at += 1
                continue
            blanks = 0
            if row_text.startswith("|"):
                break
            m = _PLAIN_TABLE_ROW.match(row_text)
            if m:
                label = m.group("label").strip()
                symbol = m.group("symbol").strip()
                value = m.group("value").strip()
                unit = None if _DIMENSIONLESS_LABEL.search(label) else header_unit
                char_start = starts[row_at]
                char_end = char_start + len(lines[row_at].rstrip("\r\n"))
                out.append(
                    {
                        "symbol": symbol,
                        "symbol_raw": f"{label} ({symbol})",
                        "value": value,
                        "unit": unit,
                        "snippet": row_text,
                        "char_start": char_start,
                        "char_end": char_end,
                    }
                )
                row_at += 1
                continue
            # Allow non-symbol numeric rows (e.g. "Inner radius of co-axial feed 0.12") inside same table.
            if re.match(r"^[A-Za-z][^.\r\n]{2,60}\s+[-+]?(?:\d+\.\d+|\d+)\s*$", row_text):
                row_at += 1
                continue
            break
        index = max(row_at, index + 1)
    return out


def discover_candidate_symbols(
    pages: list[dict[str, Any]], *, max_symbols: int = 40
) -> list[str]:
    """Discover explicitly assigned parameter names (inline and table rows) in first-appearance order."""
    if type(max_symbols) is not int or max_symbols < 1:
        raise ValueError("max_symbols must be a positive integer")
    discovered: list[str] = []
    seen: set[str] = set()
    for page in pages:
        text = page.get("text") or ""
        if not isinstance(text, str):
            continue
        norm = text.replace("\r\n", "\n")
        for match in _DISCOVERY_SYMBOL.finditer(norm):
            symbol = match.group("symbol")
            folded = symbol.casefold()
            if folded in seen or folded in _DISCOVERY_STOPWORDS:
                continue
            prefix = norm[max(0, match.start() - 16) : match.start()]
            if _DISCOVERY_LABEL_PREFIX.search(prefix):
                continue
            if _extract_assignment(norm, match) is None:
                continue
            seen.add(folded)
            discovered.append(symbol)
            if len(discovered) >= max_symbols:
                return discovered
        for row in _iter_plain_table_rows(norm):
            symbol = row["symbol"]
            folded = symbol.casefold()
            if folded in seen or folded in _DISCOVERY_STOPWORDS:
                continue
            seen.add(folded)
            discovered.append(symbol)
            if len(discovered) >= max_symbols:
                return discovered
    return discovered


def find_symbol_mentions(
    pages: list[dict[str, Any]],
    *,
    symbols: list[str] | None = None,
    alias_config: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    patterns = resolve_symbol_patterns(symbols=symbols, alias_config=alias_config)
    hits: list[dict[str, Any]] = []
    for page in pages:
        text = page.get("text") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        # Normalize soft line breaks for cross-line assignments: "x f =\n0.7 mm"
        norm = text.replace("\r\n", "\n")
        for symbol, pat in patterns.items():
            for match in pat.finditer(norm):
                snippet_lo = max(0, match.start() - 40)
                snippet_hi = min(len(norm), match.end() + 60)
                snippet = norm[snippet_lo:snippet_hi].replace("\n", " ").strip()
                bound = _extract_assignment(norm, match)
                mention = {
                    "symbol": symbol,
                    "symbol_raw": match.group(0),
                    "page": page.get("page"),
                    "doc_id": page.get("doc_id"),
                    "case_id": page.get("case_id"),
                    "source_hash": page.get("source_hash"),
                    "extraction_method": page.get("extraction_method"),
                    "snippet": snippet,
                    "gaps": list(page.get("gaps") or []),
                    "char_start": match.start(),
                    "char_end": match.end(),
                }
                if bound is None:
                    mention["status"] = "mention_only"
                    mention["bound_value"] = None
                else:
                    mention["status"] = "candidate"
                    mention["bound_value"] = bound
                hits.append(mention)
        hits.extend(_markdown_table_mentions(page, norm, patterns))
        hits.extend(_plain_table_mentions(page, norm, patterns))
    return hits


_HEADER_UNIT = re.compile(
    r"(?i)(?:values?|length|freq(?:uency)?|width|height|size)\s*"
    r"\(\s*(mm|cm|µm|μm|um|mil|in|ghz|mhz|khz|hz|m)\s*\)"
)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}")
_TABLE_NUMBER = re.compile(r"^[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]\d+)?$")


def _split_table_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [cell.strip() for cell in body.split("|")]


def _symbol_in_cell(cell: str, symbol: str) -> bool:
    text = cell.strip()
    if text == symbol:
        return True
    alias = re.fullmatch(rf".*\(\s*{re.escape(symbol)}\s*\)", text)
    return alias is not None


def _markdown_table_mentions(
    page: dict[str, Any],
    norm: str,
    patterns: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract parameter cells only when the header states exactly one unit."""
    lines = norm.splitlines(keepends=True)
    starts: list[int] = []
    cursor = 0
    for line in lines:
        starts.append(cursor)
        cursor += len(line)
    mentions: list[dict[str, Any]] = []
    index = 0
    while index + 1 < len(lines):
        if not lines[index].strip().startswith("|") or not re.search(r"-{3,}", lines[index + 1]):
            index += 1
            continue
        header = _split_table_row(lines[index])
        units = []
        for cell in header:
            found = _HEADER_UNIT.search(cell)
            if found:
                units.append(_normalize_unit(found.group(1)))
        unique = {unit for unit in units if unit}
        if len(unique) != 1:
            index += 1
            continue
        unit = next(iter(unique))
        row_at = index + 2
        while row_at < len(lines) and lines[row_at].strip().startswith("|"):
            cells = _split_table_row(lines[row_at])
            for symbol in patterns:
                label_at = next(
                    (col for col, cell in enumerate(cells[:2]) if _symbol_in_cell(cell, symbol)),
                    None,
                )
                if label_at is None:
                    continue
                value_cells = [
                    cell
                    for col, cell in enumerate(cells)
                    if col != label_at and _TABLE_NUMBER.fullmatch(cell)
                ]
                if len(value_cells) != 1:
                    continue
                value = value_cells[0]
                char_start = starts[row_at]
                char_end = char_start + len(lines[row_at].rstrip("\r\n"))
                mentions.append(
                    {
                        "symbol": symbol,
                        "symbol_raw": cells[label_at],
                        "page": page.get("page"),
                        "doc_id": page.get("doc_id"),
                        "case_id": page.get("case_id"),
                        "source_hash": page.get("source_hash"),
                        "extraction_method": page.get("extraction_method"),
                        "snippet": " ".join(cells),
                        "gaps": list(page.get("gaps") or []),
                        "char_start": char_start,
                        "char_end": char_end,
                        "status": "candidate",
                        "bound_value": {
                            "raw": f"{value} {unit}",
                            "value": value,
                            "unit": unit,
                            "binding": "table_cell_assignment",
                            "unit_known": True,
                            "dimension_complete": True,
                            "char_start": char_start,
                            "char_end": char_end,
                        },
                    }
                )
            row_at += 1
        index = row_at
    return mentions


def _plain_table_mentions(
    page: dict[str, Any],
    norm: str,
    patterns: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract parameter mentions from pypdf-style plain-text tables."""
    mentions: list[dict[str, Any]] = []
    wanted_exact = {sym: sym for sym in patterns}
    wanted_fold = {sym.casefold(): sym for sym in patterns}
    for row in _iter_plain_table_rows(norm):
        raw_sym = row["symbol"]
        target = wanted_exact.get(raw_sym) or wanted_fold.get(raw_sym.casefold())
        if target is None:
            continue
        unit = row["unit"]
        value = row["value"]
        mentions.append(
            {
                "symbol": target,
                "symbol_raw": row["symbol_raw"],
                "page": page.get("page"),
                "doc_id": page.get("doc_id"),
                "case_id": page.get("case_id"),
                "source_hash": page.get("source_hash"),
                "extraction_method": page.get("extraction_method"),
                "snippet": row["snippet"],
                "gaps": list(page.get("gaps") or []),
                "char_start": row["char_start"],
                "char_end": row["char_end"],
                "status": "candidate",
                "bound_value": {
                    "raw": f"{value} {unit}" if unit else value,
                    "value": value,
                    "unit": unit,
                    "binding": "table_cell_assignment",
                    "unit_known": unit is not None,
                    "dimension_complete": unit is not None,
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                },
            }
        )
    return mentions


def _candidate_key(bound: dict[str, Any]) -> tuple[str, str]:
    return (str(bound.get("value")), (_normalize_unit(bound.get("unit")) or ""))


def make_page_evidence_id(
    *,
    case_id: str | None,
    doc_id: str | None,
    page: Any,
    char_start: Any,
    char_end: Any,
    source_hash: str | None,
    processing_version: str | None = None,
) -> str:
    """Parseable page-span identity with full source hash (never truncated)."""
    digest = str(source_hash) if source_hash else "nohash"
    if ":" in digest:
        raise ValueError("source_hash must not contain ':' for page evidence ids")
    base = (
        f"ev:{case_id or 'case'}:{doc_id or 'doc'}:"
        f"p{page}:{char_start}:{char_end}:{digest}"
    )
    if processing_version:
        if ":" in str(processing_version):
            raise ValueError("processing_version must not contain ':'")
        return f"{base}:v{processing_version}"
    return base


def parse_page_evidence_id(evidence_id: str) -> dict[str, Any] | None:
    """Parse a page-span evidence id; unknown formats return None (no silent accept)."""
    if not isinstance(evidence_id, str):
        return None
    m = _PAGE_EVIDENCE_ID.match(evidence_id)
    if not m:
        return None
    return {
        "kind": "page_span",
        "case_id": m.group("case_id"),
        "doc_id": m.group("doc_id"),
        "page": m.group("page"),
        "char_start": m.group("char_start"),
        "char_end": m.group("char_end"),
        "source_hash": m.group("source_hash"),
        "processing_version": m.group("processing_version"),
        "semantics_verified": False,
        "geometry_equivalence_verified": False,
    }


def verify_page_span_localization(
    workspace: Path,
    *,
    workspace_rel: str,
    media_type: str,
    case_id: str,
    doc_id: str,
    page: Any,
    char_start: Any,
    char_end: Any,
    processing_version: Any = None,
    expected_source_hash: str | None = None,
) -> dict[str, Any]:
    """Load the registered source and verify page/char span against real text.

    File hash match alone is not localization proof. Missing pages, out-of-bounds
    or inverted spans, and non-integer locators are rejected.
    """
    from antenna_agent.hashing import sha256_file
    from antenna_agent.rag.documents import load_pdf_pages, load_text_pages

    try:
        page_i = int(str(page))
        start_i = int(str(char_start))
        end_i = int(str(char_end))
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": (
                f"page/char locators must be integers; "
                f"got page={page!r} start={char_start!r} end={char_end!r}"
            ),
        }
    if page_i < 1:
        return {"ok": False, "error": f"page number out of range: {page_i}"}
    if start_i < 0 or end_i < 0:
        return {"ok": False, "error": "char_start/char_end must be non-negative"}
    if start_i >= end_i:
        return {
            "ok": False,
            "error": f"inverted or empty span: start={start_i} end={end_i}",
        }

    path = resolve_under_workspace(workspace, workspace_rel)
    if not path.is_file():
        return {"ok": False, "error": f"source file missing: {workspace_rel}"}
    digest = sha256_file(path)
    if expected_source_hash and digest.lower() != str(expected_source_hash).lower():
        return {
            "ok": False,
            "error": (
                f"source hash mismatch while localizing: got {digest} "
                f"expected {expected_source_hash}"
            ),
        }

    media = (media_type or "").lower()
    suffix = path.suffix.lower()
    try:
        if media in {"text/plain", "text"} or suffix in {".txt", ".md"}:
            pages = load_text_pages(
                workspace, workspace_rel, case_id=case_id, doc_id=doc_id
            )
        elif media in {"application/pdf", "pdf"} or suffix == ".pdf":
            pages = load_pdf_pages(
                workspace, workspace_rel, case_id=case_id, doc_id=doc_id
            )
        else:
            # Prefer text loader for unknown plaintext-ish media; refuse opaque binaries.
            if suffix in {".txt", ".md", ""}:
                pages = load_text_pages(
                    workspace, workspace_rel, case_id=case_id, doc_id=doc_id
                )
            else:
                return {
                    "ok": False,
                    "error": f"unsupported media_type for page localization: {media_type!r}",
                }
    except (OSError, ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": f"page load failed: {exc}"}

    by_page = {int(p["page"]): p for p in pages if p.get("page") is not None}
    if page_i not in by_page:
        return {
            "ok": False,
            "error": (
                f"page {page_i} does not exist in source "
                f"(available={sorted(by_page)} )"
            ),
        }
    text = str(by_page[page_i].get("text") or "")
    n = len(text)
    if end_i > n:
        return {
            "ok": False,
            "error": (
                f"char span out of bounds on page {page_i}: "
                f"end={end_i} page_text_length={n}"
            ),
        }
    if start_i > n:
        return {
            "ok": False,
            "error": (
                f"char_start out of bounds on page {page_i}: "
                f"start={start_i} page_text_length={n}"
            ),
        }
    excerpt = text[start_i:end_i]
    return {
        "ok": True,
        "page": page_i,
        "char_start": start_i,
        "char_end": end_i,
        "excerpt": excerpt,
        "page_text_length": n,
        "source_hash": digest,
        "processing_version": processing_version,
        "case_id": case_id,
        "doc_id": doc_id,
        "workspace_rel": workspace_rel.replace("\\", "/"),
    }


def _chunk_field(chunk: Any, name: str) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(name)
    return getattr(chunk, name, None)


def _compact_ws(text: str) -> str:
    return " ".join(str(text).replace("\n", " ").split())


def assignment_span_in_text(
    text: str,
    *,
    symbol: str | None,
    symbol_raw: str | None = None,
    raw_expression: str | None,
) -> dict[str, Any] | None:
    """Locate a complete ``symbol [=:] value`` span; same-page same-value other symbols fail.

    Reuses ``_extract_assignment`` so support checks match extraction binding rules.
    """
    if not text or not raw_expression or not symbol:
        return None
    value_needle = _compact_ws(raw_expression)
    if not value_needle:
        return None
    patterns = resolve_symbol_patterns(symbols=[symbol])
    pat = patterns.get(symbol)
    if pat is None:
        return None
    norm = text.replace("\r\n", "\n")
    for match in pat.finditer(norm):
        bound = _extract_assignment(norm, match)
        if bound is None:
            continue
        if _compact_ws(bound.get("raw") or "") != value_needle:
            continue
        return {
            "matched": norm[match.start() : bound["char_end"]],
            "symbol_form": match.group(0),
            "raw_expression": bound.get("raw"),
            "char_start": bound.get("char_start"),
            "char_end": bound.get("char_end"),
        }
    return None


def chunk_supports_row_occurrence(
    chunk: Any,
    *,
    case_id: str | None,
    doc_id: str | None,
    source_hash: str | None,
    page: Any,
    raw_expression: str | None,
    symbol: str | None,
    symbol_raw: str | None = None,
) -> bool:
    """Require full source identity + the target symbol's own assignment span."""
    return (
        matching_assignment_span(
            chunk,
            case_id=case_id,
            doc_id=doc_id,
            source_hash=source_hash,
            page=page,
            raw_expression=raw_expression,
            symbol=symbol,
            symbol_raw=symbol_raw,
        )
        is not None
    )


def matching_assignment_span(
    chunk: Any,
    *,
    case_id: str | None,
    doc_id: str | None,
    source_hash: str | None,
    page: Any,
    raw_expression: str | None,
    symbol: str | None,
    symbol_raw: str | None = None,
) -> dict[str, Any] | None:
    """Identity checks plus one assignment-span lookup."""
    if _chunk_field(chunk, "case_id") != case_id:
        return None
    if _chunk_field(chunk, "doc_id") != doc_id:
        return None
    chunk_hash = _chunk_field(chunk, "source_hash")
    if not chunk_hash or not source_hash or str(chunk_hash) != str(source_hash):
        return None
    chunk_page = _chunk_field(chunk, "page")
    if chunk_page is None or page is None or int(chunk_page) != int(page):
        return None
    text = str(_chunk_field(chunk, "text") or "")
    if not text or not raw_expression:
        return None
    return assignment_span_in_text(
        text,
        symbol=symbol,
        symbol_raw=symbol_raw,
        raw_expression=raw_expression,
    )


def attach_evidence_ids(
    rows: list[dict[str, Any]],
    chunks: list[Any] | None,
    *,
    processing_version: str | None = None,
) -> list[dict[str, Any]]:
    """Attach only identity-matched chunk ids or parseable page-span references."""
    for row in rows:
        ids: list[str] = []
        refs: list[dict[str, Any]] = []
        symbol = str(row.get("symbol") or "")

        def _accept(
            eid: str,
            *,
            kind: str,
            location_verified: bool,
            supports_value: bool,
            **meta: Any,
        ) -> None:
            if eid in ids:
                return
            ids.append(eid)
            refs.append(
                {
                    "evidence_id": eid,
                    "kind": kind,
                    "location_verified": bool(location_verified),
                    "supports_value": bool(supports_value),
                    "semantics_verified": False,
                    "geometry_equivalence_verified": False,
                    "bound_symbol": symbol,
                    **meta,
                }
            )

        for cand in row.get("candidates") or []:
            raw_expr = cand.get("raw_expression")
            for occ in cand.get("occurrences") or []:
                case_id = row.get("case_id") or occ.get("case_id")
                doc_id = occ.get("doc_id") or row.get("doc_id")
                source_hash = occ.get("source_hash") or row.get("source_hash")
                page = occ.get("page")
                symbol_raw = occ.get("symbol_raw") or row.get("symbol_raw")
                if chunks:
                    for chunk in chunks:
                        eid = _chunk_field(chunk, "evidence_id")
                        if not eid:
                            continue
                        span = matching_assignment_span(
                            chunk,
                            case_id=case_id,
                            doc_id=doc_id,
                            source_hash=source_hash,
                            page=page,
                            raw_expression=str(raw_expr) if raw_expr else None,
                            symbol=symbol,
                            symbol_raw=str(symbol_raw) if symbol_raw else None,
                        )
                        if span is None:
                            continue
                        _accept(
                            str(eid),
                            kind="chunk",
                            location_verified=True,
                            supports_value=True,
                            case_id=case_id,
                            doc_id=doc_id,
                            page=page,
                            source_hash=source_hash,
                            matched_assignment=span.get("matched"),
                            symbol_form=span.get("symbol_form"),
                        )
                # Page-span from this occurrence's own char range for THIS symbol.
                if (
                    source_hash
                    and doc_id
                    and page is not None
                    and occ.get("char_start") is not None
                    and occ.get("char_end") is not None
                    and raw_expr
                ):
                    span_id = make_page_evidence_id(
                        case_id=case_id,
                        doc_id=doc_id,
                        page=page,
                        char_start=occ.get("char_start"),
                        char_end=occ.get("char_end"),
                        source_hash=str(source_hash),
                        processing_version=processing_version,
                    )
                    parsed = parse_page_evidence_id(span_id)
                    if parsed is not None:
                        if not occ.get("evidence_id"):
                            occ["evidence_id"] = span_id
                        _accept(
                            span_id,
                            kind="page_span",
                            location_verified=True,
                            supports_value=True,
                            case_id=case_id,
                            doc_id=doc_id,
                            page=page,
                            source_hash=source_hash,
                            char_start=occ.get("char_start"),
                            char_end=occ.get("char_end"),
                            raw_expression=raw_expr,
                            symbol_raw=symbol_raw,
                        )

        if row.get("status") == "mention_only":
            # Mentions get a page-span locator only; not a value-support claim.
            span_id = make_page_evidence_id(
                case_id=row.get("case_id"),
                doc_id=row.get("doc_id"),
                page=row.get("source_page"),
                char_start="mention",
                char_end=symbol,
                source_hash=row.get("source_hash"),
                processing_version=processing_version,
            )
            if parse_page_evidence_id(span_id) is not None:
                _accept(
                    span_id,
                    kind="page_span_mention",
                    location_verified=True,
                    supports_value=False,
                    case_id=row.get("case_id"),
                    doc_id=row.get("doc_id"),
                    page=row.get("source_page"),
                    source_hash=row.get("source_hash"),
                )

        row["evidence_ids"] = ids
        row["evidence_refs"] = refs
        if "case_id" not in row:
            for hit in row.get("all_mentions") or []:
                if hit.get("case_id"):
                    row["case_id"] = hit["case_id"]
                    break
    return rows


def build_parameter_evidence_table(
    pages: list[dict[str, Any]],
    *,
    case_id: str,
    symbols: list[str] | None = None,
    alias_config: dict[str, list[str]] | None = None,
    include_known_doubts: bool | None = None,
    workspace: Path | None = None,
    chunks: list[Any] | None = None,
    processing_version: str | None = None,
) -> dict[str, Any]:
    if alias_config is None and workspace is not None:
        alias_config = load_case_symbol_aliases(workspace, case_id)
    if symbols is not None:
        selected_symbols = symbols
        symbol_mode = "explicit"
    elif case_id == "C01":
        selected_symbols = None
        symbol_mode = "c01_default"
    else:
        selected_symbols = discover_candidate_symbols(pages)
        symbol_mode = "auto_discovered"
    mentions = find_symbol_mentions(
        pages, symbols=selected_symbols, alias_config=alias_config
    )
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for hit in mentions:
        by_symbol.setdefault(hit["symbol"], []).append(hit)

    rows: list[dict[str, Any]] = []
    requested = selected_symbols or (
        []
        if symbol_mode == "auto_discovered" and not selected_symbols
        else list(resolve_symbol_patterns(alias_config=alias_config))
    )
    for symbol in sorted(set(requested) | set(by_symbol)):
        hits = by_symbol.get(symbol) or []
        if not hits:
            rows.append(
                {
                    "case_id": case_id,
                    "symbol": symbol,
                    "symbol_raw": None,
                    "value": None,
                    "unit": None,
                    "raw_expression": None,
                    "status": "missing",
                    "source_page": None,
                    "evidence_ids": [],
                    "applicability": "unknown",
                    "conflict_or_gap": "no_mention_in_extracted_text",
                    "geometry_equivalence_verified": False,
                    "candidates": [],
                    "all_mentions": [],
                }
            )
            continue

        bound_hits = [h for h in hits if h.get("bound_value")]
        mention_only = [h for h in hits if not h.get("bound_value")]
        if not bound_hits:
            rows.append(
                {
                    "case_id": case_id,
                    "symbol": symbol,
                    "symbol_raw": hits[0].get("symbol_raw"),
                    "value": None,
                    "unit": None,
                    "raw_expression": None,
                    "status": "mention_only",
                    "source_page": hits[0].get("page"),
                    "doc_id": hits[0].get("doc_id"),
                    "source_hash": hits[0].get("source_hash"),
                    "snippet": hits[0].get("snippet"),
                    "extraction_method": hits[0].get("extraction_method"),
                    "evidence_ids": [],
                    "applicability": "unverified_geometry_mapping",
                    "conflict_or_gap": "mention_without_explicit_assignment",
                    "geometry_equivalence_verified": False,
                    "candidates": [],
                    "all_mentions": hits,
                    "note": (
                        "Symbol mentioned but no explicit assignment binding; "
                        "figure/page numbers are not dimension values."
                    ),
                }
            )
            continue

        # Collapse candidates by comparable quantity; keep provenance for each.
        groups: list[dict[str, Any]] = []
        for hit in bound_hits:
            bound = dict(hit["bound_value"])
            placed = False
            for group in groups:
                same = _same_quantity(group["repr"], bound)
                if same is True:
                    group["supports"].append(
                        {
                            "page": hit.get("page"),
                            "doc_id": hit.get("doc_id"),
                            "source_hash": hit.get("source_hash"),
                            "snippet": hit.get("snippet"),
                            "symbol_raw": hit.get("symbol_raw"),
                            "raw_expression": bound.get("raw"),
                            "char_start": bound.get("char_start"),
                            "char_end": bound.get("char_end"),
                        }
                    )
                    placed = True
                    break
                if same is False:
                    continue
                # incomparable units → treat as separate candidate group
            if not placed:
                groups.append(
                    {
                        "repr": bound,
                        "supports": [
                            {
                                "page": hit.get("page"),
                                "doc_id": hit.get("doc_id"),
                                "source_hash": hit.get("source_hash"),
                                "snippet": hit.get("snippet"),
                                "symbol_raw": hit.get("symbol_raw"),
                                "raw_expression": bound.get("raw"),
                                "char_start": bound.get("char_start"),
                                "char_end": bound.get("char_end"),
                            }
                        ],
                    }
                )

        candidates = []
        for group in groups:
            rep = group["repr"]
            candidates.append(
                {
                    "value": rep.get("value"),
                    "unit": rep.get("unit"),
                    "raw_expression": rep.get("raw"),
                    "binding": rep.get("binding") or "explicit_assignment",
                    "occurrences": group["supports"],
                }
            )

        if len(candidates) == 1:
            only = candidates[0]
            first_occ = (only.get("occurrences") or [{}])[0]
            rows.append(
                {
                    "case_id": case_id,
                    "symbol": symbol,
                    "symbol_raw": first_occ.get("symbol_raw"),
                    "value": only.get("value"),
                    "unit": only.get("unit"),
                    "raw_expression": only.get("raw_expression"),
                    "status": "paper_explicit",
                    "source_page": first_occ.get("page"),
                    "doc_id": first_occ.get("doc_id"),
                    "source_hash": first_occ.get("source_hash"),
                    "snippet": first_occ.get("snippet"),
                    "extraction_method": bound_hits[0].get("extraction_method"),
                    "evidence_ids": [],
                    "applicability": "unverified_geometry_mapping",
                    "conflict_or_gap": (
                        "figure_gaps:" + ",".join(bound_hits[0].get("gaps") or [])
                        if bound_hits[0].get("gaps")
                        else None
                    ),
                    "geometry_equivalence_verified": False,
                    "candidates": candidates,
                    "all_mentions": hits,
                    "mention_only_count": len(mention_only),
                }
            )
        else:
            # Mutually exclusive candidates: never auto-pick the first.
            rows.append(
                {
                    "case_id": case_id,
                    "symbol": symbol,
                    "symbol_raw": bound_hits[0].get("symbol_raw"),
                    "value": None,
                    "unit": None,
                    "raw_expression": None,
                    "status": "conflict",
                    "source_page": None,
                    "doc_id": bound_hits[0].get("doc_id"),
                    "source_hash": bound_hits[0].get("source_hash"),
                    "snippet": None,
                    "extraction_method": bound_hits[0].get("extraction_method"),
                    "evidence_ids": [],
                    "applicability": "unverified_geometry_mapping",
                    "conflict_or_gap": "mutually_exclusive_explicit_assignments",
                    "geometry_equivalence_verified": False,
                    "candidates": candidates,
                    "all_mentions": hits,
                    "note": (
                        "Multiple explicit assignments disagree; value left null. "
                        "Do not default to the first candidate."
                    ),
                }
            )

    attach_evidence_ids(rows, chunks, processing_version=processing_version)

    if include_known_doubts is None:
        include_known_doubts = False
    doubts: list[dict[str, Any]] = []
    if include_known_doubts:
        doubts = load_case_doubt_issues(workspace, case_id)
        if not doubts and case_id == "C01":
            doubts = known_c01_doubt_issues()

    source_hashes = sorted(
        {
            str(p.get("source_hash"))
            for p in pages
            if isinstance(p, dict) and p.get("source_hash")
        }
    )
    total_symbols = len(rows)
    bound_count = sum(bool(row.get("candidates")) for row in rows)
    bound_ratio = bound_count / total_symbols if total_symbols else 0.0
    table_or_image_hint = any(
        re.search(r"(?i)\bTable\s+(?:I|1)\b|\bFig\.", str(page.get("text") or ""))
        or bool(page.get("has_images") or page.get("images") or page.get("image_count"))
        for page in pages
        if isinstance(page, dict)
    )
    extraction_diagnostics = {
        "symbol_mode": symbol_mode,
        "symbol_discovery": (
            "auto_empty"
            if symbol_mode == "auto_discovered" and not selected_symbols
            else symbol_mode
        ),
        "total_symbols": total_symbols,
        "bound_count": bound_count,
        "bound_ratio": bound_ratio,
        "table_or_image_hint": table_or_image_hint,
        "vision_recommended": bool(
            table_or_image_hint
            and (
                total_symbols == 0
                or bound_ratio < 0.25
                or (symbol_mode == "auto_discovered" and bound_count < 4)
            )
        ),
    }
    return {
        "case_id": case_id,
        "schema_version": 2,
        "language": "zh-CN",
        "rows": rows,
        "extraction_diagnostics": extraction_diagnostics,
        "doubt_issues": doubts,
        "source_hashes": source_hashes,
        "processing_version": processing_version,
        "geometry_equivalence_verified": False,
        "correction_verified": False,
        "hfss_executed": False,
        "solve_authorized": False,
        "owner": "antenna_agent.parameter_evidence",
        "note": (
            "Only explicit assignments bind values. Figure/page/citation numbers are not "
            "dimensions. Conflicts leave value=null. geometry_equivalence_verified and "
            "correction_verified remain false until separately verified."
        ),
    }
