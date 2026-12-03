"""Rebuildable derived SQLite FTS5 catalog over the knowledge registry.

``reports/development/knowledge/registry.json`` (``current_revision``) remains
the single source of truth. This module only *derives* a query index from the
registry plus committed revision chunks; the SQLite file can be deleted and
rebuilt at any time without losing information.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.knowledge.manage import load_revision_payload
from antenna_agent.knowledge.registry import load_registry
from antenna_agent.knowledge.route import expand_query_terms, infer_question_roles
from antenna_agent.knowledge.schema import ROLE_TO_EVIDENCE
from antenna_agent.paths import resolve_under_workspace

CATALOG_REL = "indexes/knowledge_catalog.sqlite"
CATALOG_SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY,
    scope TEXT,
    case_id TEXT,
    library_id TEXT,
    knowledge_role TEXT,
    evidence_kind TEXT,
    title TEXT,
    version TEXT,
    aedt_version TEXT,
    pyaedt_version TEXT,
    access TEXT,
    status TEXT,
    license TEXT,
    license_verified INTEGER,
    doi TEXT,
    year INTEGER,
    topics TEXT,
    source_url TEXT,
    source_hash TEXT,
    current_revision TEXT,
    chunk_count INTEGER
);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    revision_id TEXT,
    library_id TEXT,
    knowledge_role TEXT,
    evidence_kind TEXT,
    aedt_version TEXT,
    pyaedt_version TEXT,
    year INTEGER,
    topics TEXT,
    heading TEXT,
    page INTEGER,
    text TEXT NOT NULL,
    source_url TEXT
);
CREATE INDEX idx_chunks_source ON chunks(source_id);
CREATE INDEX idx_chunks_library ON chunks(library_id);
CREATE INDEX idx_chunks_role ON chunks(knowledge_role);
CREATE TABLE materials (
    name TEXT NOT NULL,
    alias TEXT,
    freq_ghz REAL,
    er REAL,
    tan_delta REAL,
    thicknesses_mm TEXT,
    source_ref TEXT,
    source_id TEXT,
    PRIMARY KEY (name, freq_ghz)
);
"""

_FTS_SQL = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    heading,
    chunk_id UNINDEXED,
    source_id UNINDEXED,
    tokenize='unicode61'
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def catalog_path(workspace: Path) -> Path:
    return resolve_under_workspace(workspace, CATALOG_REL)


def _fts5_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE temp._fts5_probe")
        return True
    except sqlite3.Error:
        return False


def _source_rows(registry: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for source_id, row in (registry.get("sources") or {}).items():
        if not isinstance(row, dict):
            continue
        if row.get("status") != "active" or not row.get("retrievable"):
            continue
        if not row.get("current_revision"):
            continue
        rows.append(row)
    return sorted(rows, key=lambda r: str(r.get("source_id") or ""))


def _material_rows_from_chunks(source: dict[str, Any], chunks: list[dict[str, Any]]) -> list[tuple]:
    """Parse material_datasheet JSON chunks into structured material rows."""
    rows: list[tuple] = []
    if source.get("knowledge_role") != "material_datasheet":
        return rows
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            continue
        materials = data.get("materials") if isinstance(data, dict) else None
        if not isinstance(materials, list):
            continue
        for entry in materials:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            name = str(entry["name"])
            aliases = [str(a) for a in (entry.get("aliases") or [])]
            thicknesses = json.dumps(entry.get("standard_thicknesses_mm") or [], ensure_ascii=False)
            source_ref = str(entry.get("source_ref") or "")
            points = entry.get("frequency_points")
            if not isinstance(points, list) or not points:
                points = [
                    {
                        "freq_ghz": entry.get("reference_frequency_ghz"),
                        "er": entry.get("er"),
                        "tan_delta": entry.get("tan_delta"),
                    }
                ]
            for point in points:
                if not isinstance(point, dict):
                    continue
                freq = point.get("freq_ghz")
                if freq is None:
                    continue
                rows.append(
                    (
                        name,
                        json.dumps(aliases, ensure_ascii=False),
                        float(freq),
                        point.get("er"),
                        point.get("tan_delta"),
                        thicknesses,
                        source_ref,
                        str(source.get("source_id") or ""),
                    )
                )
    return rows


def rebuild_catalog(workspace: Path) -> dict[str, Any]:
    """Rebuild the derived catalog from registry.json + committed revisions.

    Builds into a temporary file and atomically replaces the previous catalog,
    so readers never observe a half-written index.
    """
    registry = load_registry(workspace)
    sources = _source_rows(registry)

    final_path = catalog_path(workspace)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(f"{final_path.name}.tmp-{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.executescript(_SCHEMA_SQL)
        fts_ok = _fts5_available(conn)
        if fts_ok:
            conn.execute(_FTS_SQL)
        chunk_total = 0
        material_total = 0
        for source in sources:
            source_id = str(source.get("source_id"))
            revision_id = str(source.get("current_revision"))
            payload = load_revision_payload(workspace, source_id, revision_id)
            if payload is None:
                continue
            topics = source.get("topics")
            topics_json = json.dumps(topics, ensure_ascii=False) if topics else None
            license_verified = source.get("license_verified")
            conn.execute(
                "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    source_id,
                    source.get("scope"),
                    source.get("case_id"),
                    source.get("library_id"),
                    source.get("knowledge_role"),
                    source.get("evidence_kind"),
                    source.get("title"),
                    source.get("version"),
                    source.get("aedt_version"),
                    source.get("pyaedt_version"),
                    source.get("access"),
                    source.get("status"),
                    source.get("license"),
                    None if license_verified is None else int(bool(license_verified)),
                    source.get("doi"),
                    source.get("year"),
                    topics_json,
                    source.get("source_url"),
                    source.get("source_hash"),
                    revision_id,
                    int(source.get("chunk_count") or 0),
                ),
            )
            chunks = payload.get("chunks") or []
            for chunk in chunks:
                chunk_id = str(chunk.get("chunk_id") or "")
                if not chunk_id:
                    continue
                heading = chunk.get("heading") or chunk.get("section")
                text = str(chunk.get("text") or "")
                page = chunk.get("page")
                evidence_kind = (
                    chunk.get("evidence_kind")
                    or source.get("evidence_kind")
                    or ROLE_TO_EVIDENCE.get(str(source.get("knowledge_role")))
                )
                conn.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        chunk_id,
                        source_id,
                        revision_id,
                        source.get("library_id"),
                        source.get("knowledge_role"),
                        evidence_kind,
                        source.get("aedt_version"),
                        source.get("pyaedt_version"),
                        source.get("year"),
                        topics_json,
                        heading,
                        int(page) if isinstance(page, int) else None,
                        text,
                        source.get("source_url"),
                    ),
                )
                if fts_ok:
                    conn.execute(
                        "INSERT INTO chunks_fts (text, heading, chunk_id, source_id) VALUES (?,?,?,?)",
                        (text, str(heading or ""), chunk_id, source_id),
                    )
                chunk_total += 1
            for row in _material_rows_from_chunks(source, chunks):
                conn.execute("INSERT OR REPLACE INTO materials VALUES (?,?,?,?,?,?,?,?)", row)
                material_total += 1
        conn.execute(
            "INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)",
            (str(CATALOG_SCHEMA_VERSION),),
        )
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('built_at_utc', ?)", (_now(),))
        conn.execute(
            "INSERT OR REPLACE INTO meta VALUES ('registry_updated_at_utc', ?)",
            (str(registry.get("updated_at_utc") or ""),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta VALUES ('source_count', ?)", (str(len(sources)),)
        )
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('chunk_count', ?)", (str(chunk_total),))
        conn.execute(
            "INSERT OR REPLACE INTO meta VALUES ('fts5', ?)", ("1" if fts_ok else "0",)
        )
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp_path, final_path)
    return {
        "ok": True,
        "catalog_rel": CATALOG_REL,
        "source_count": len(sources),
        "chunk_count": chunk_total,
        "material_count": material_total,
        "fts5": fts_ok,
        "derived_from": "registry.json current_revision",
    }


def _quote_fts_term(term: str) -> str:
    """Quote one FTS5 term so punctuation (S(1,1), dB(S11), C++) is literal."""
    cleaned = term.replace('"', '""')
    return f'"{cleaned}"'


def build_fts_query(question: str, *, max_terms: int = 24) -> str | None:
    """CN→EN expand then build a safe OR-ed FTS5 MATCH expression."""
    terms = expand_query_terms(question)
    if not terms:
        raw = question.strip()
        if not raw:
            return None
        terms = [raw]
    terms = terms[:max_terms]
    return " OR ".join(_quote_fts_term(t) for t in terms)


def _row_to_hit(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "chunk_id": row["chunk_id"],
        "source_id": row["source_id"],
        "revision_id": row["revision_id"],
        "library_id": row["library_id"],
        "knowledge_role": row["knowledge_role"],
        "evidence_kind": row["evidence_kind"],
        "aedt_version": row["aedt_version"],
        "pyaedt_version": row["pyaedt_version"],
        "year": row["year"],
        "topics": json.loads(row["topics"]) if row["topics"] else None,
        "heading": row["heading"],
        "page": row["page"],
        "text": row["text"],
        "excerpt": str(row["text"] or "")[:800],
        "source_url": row["source_url"],
        "score": row["score"],
    }


def _structured_where(
    filters: dict[str, Any],
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for column in ("library_id", "knowledge_role", "aedt_version", "pyaedt_version"):
        value = filters.get(column)
        if value:
            clauses.append(f"c.{column} = ?")
            params.append(str(value))
    topics = filters.get("topics")
    if topics:
        if isinstance(topics, str):
            topics = [topics]
        for topic in topics:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(c.topics) WHERE json_each.value = ?)"
            )
            params.append(str(topic))
    if filters.get("year_min") is not None:
        clauses.append("c.year >= ?")
        params.append(int(filters["year_min"]))
    if filters.get("year_max") is not None:
        clauses.append("c.year <= ?")
        params.append(int(filters["year_max"]))
    where = (" AND " + " AND ".join(clauses)) if clauses else ""
    return where, params


def _search_materials(
    conn: sqlite3.Connection,
    *,
    material_name: str | None,
    freq_ghz: float | None,
) -> list[dict[str, Any]]:
    if not material_name and freq_ghz is None:
        return []
    clauses: list[str] = []
    params: list[Any] = []
    if material_name:
        needle = str(material_name).strip().lower()
        clauses.append(
            "(LOWER(m.name) = ? OR EXISTS (SELECT 1 FROM json_each(m.alias) "
            "WHERE LOWER(json_each.value) = ?) OR LOWER(m.name) LIKE ?)"
        )
        params.extend([needle, needle, f"%{needle}%"])
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT m.* FROM materials m{where} ORDER BY m.name, m.freq_ghz", params
    ).fetchall()
    by_name: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        by_name.setdefault(str(row["name"]), []).append(row)
    out: list[dict[str, Any]] = []
    for name, group in sorted(by_name.items()):
        if freq_ghz is not None:
            row = min(group, key=lambda r: abs(float(r["freq_ghz"]) - float(freq_ghz)))
        else:
            row = group[0]
        out.append(
            {
                "name": name,
                "aliases": json.loads(row["alias"]) if row["alias"] else [],
                "freq_ghz": row["freq_ghz"],
                "freq_match": "nearest" if freq_ghz is not None else "reference",
                "er": row["er"],
                "tan_delta": row["tan_delta"],
                "standard_thicknesses_mm": json.loads(row["thicknesses_mm"])
                if row["thicknesses_mm"]
                else [],
                "source_ref": row["source_ref"],
                "source_id": row["source_id"],
                "evidence_kind": "theory_estimate",
            }
        )
    return out


def search_catalog(
    workspace: Path,
    query: str,
    *,
    library_id: str | None = None,
    knowledge_role: str | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    topics: list[str] | str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    material_name: str | None = None,
    freq_ghz: float | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """FTS5 full-text search with CN→EN expansion plus structured filters.

    Never raises on FTS5 punctuation (``S(1,1)``, ``dB(S11)``, ``C++``): every
    term is double-quoted before MATCH. Falls back to LIKE ranking when the
    SQLite build lacks FTS5.
    """
    path = catalog_path(workspace)
    if not path.is_file():
        return {
            "ok": False,
            "error": "catalog_missing",
            "hint": "run rebuild_catalog(workspace) first",
            "catalog_rel": CATALOG_REL,
        }
    filters = {
        "library_id": library_id,
        "knowledge_role": knowledge_role,
        "aedt_version": aedt_version,
        "pyaedt_version": pyaedt_version,
        "topics": topics,
        "year_min": year_min,
        "year_max": year_max,
    }
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        fts_ok = _fts5_available(conn) and bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
            ).fetchone()
        )
        materials = _search_materials(conn, material_name=material_name, freq_ghz=freq_ghz)
        where, params = _structured_where(filters)
        hits: list[dict[str, Any]] = []
        method = "fts5"
        match = build_fts_query(query)
        if match is None and not materials:
            return {"ok": False, "error": "empty_query", "catalog_rel": CATALOG_REL}
        if fts_ok and match is not None:
            cand_limit = max(int(top_k) * 6, 30)
            sql = (
                "SELECT c.*, bm25(chunks_fts) AS score FROM chunks_fts "
                "JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id "
                f"WHERE chunks_fts MATCH ?{where} "
                "ORDER BY score LIMIT ?"
            )
            try:
                rows = conn.execute(sql, [match, *params, cand_limit]).fetchall()
            except sqlite3.Error:
                rows = []
                fts_ok = False
            hits = [_row_to_hit(row) for row in rows]
            cjk_tokens = re.findall(r"[\u4e00-\u9fff]{2,}", str(query or ""))[:8]
            ascii_tokens = [
                tok
                for tok in re.findall(r"[A-Za-z][A-Za-z0-9_./-]{1,}", str(query or ""))
                if tok.lower() not in {"the", "and", "for", "with", "from", "ghz", "mhz", "mm", "db"}
            ][:8]
            inferred_roles = [] if knowledge_role else infer_question_roles(str(query or ""))
            bm25_by_id = {
                h["chunk_id"]: float(h["score"])
                for h in hits
                if isinstance(h.get("score"), (int, float))
            }
            query_norm = re.sub(r"\s+", " ", str(query or "").strip().lower())

            if cjk_tokens:
                weighted_terms = [(tok, 1.5) for tok in cjk_tokens] + [
                    (tok, 2.5) for tok in ascii_tokens
                ]
                or_clauses: list[str] = []
                or_params: list[Any] = []
                score_terms: list[str] = []
                score_params: list[Any] = []
                for tok, weight in weighted_terms:
                    pat = f"%{tok.lower()}%"
                    or_clauses.append(
                        "(LOWER(c.text) LIKE ? OR LOWER(COALESCE(c.heading, '')) LIKE ?)"
                    )
                    or_params.extend([pat, pat])
                    score_terms.append(
                        f"(CASE WHEN LOWER(c.text) LIKE ? OR LOWER(COALESCE(c.heading, '')) LIKE ? THEN {weight} ELSE 0.0 END)"
                    )
                    score_params.extend([pat, pat])
                like_sql = (
                    f"SELECT c.*, -({' + '.join(score_terms)}) AS score FROM chunks c "
                    f"WHERE ({' OR '.join(or_clauses)}){where} "
                    f"ORDER BY score ASC, c.chunk_id ASC LIMIT ?"
                )
                like_rows = conn.execute(
                    like_sql,
                    [*score_params, *or_params, *params, max(cand_limit * 2, 60)],
                ).fetchall()
                merged_map = {h["chunk_id"]: dict(h) for h in hits}
                for row in like_rows:
                    h = _row_to_hit(row)
                    merged_map.setdefault(h["chunk_id"], h)
                ranked = []
                for h in merged_map.values():
                    text = str(h.get("text") or "").lower()
                    heading = str(h.get("heading") or "").lower()
                    token_score = 0.0
                    for tok, weight in weighted_terms:
                        needle = tok.lower()
                        if needle in text or needle in heading:
                            token_score -= weight
                        if needle in heading:
                            token_score -= 1.5
                    role = h.get("knowledge_role")
                    role_bonus = 0.0
                    if role in inferred_roles:
                        role_bonus = -3.5 if inferred_roles == [role] or role in {
                            "benchmark", "material_datasheet", "api_reference"
                        } else -2.5
                    source_id = str(h.get("source_id") or "")
                    if "benchmark" in inferred_roles and source_id.startswith("benchmarks."):
                        role_bonus = -3.5
                    bm = bm25_by_id.get(h["chunk_id"])
                    h["score"] = (
                        (max(bm, -12.0) * 0.45 if bm is not None else 0.0)
                        + token_score
                        + role_bonus
                    )
                    ranked.append(h)
                ranked.sort(
                    key=lambda item: (
                        float(item.get("score") or 0.0),
                        float(bm25_by_id.get(item["chunk_id"], 0.0)),
                        str(item.get("chunk_id") or ""),
                    )
                )
                hits = ranked[: int(top_k)]
            else:
                # Keep exact titles in the pool even when generic OR terms fill the BM25 top 30.
                if query_norm and len(query_norm) >= 12:
                    exact_rows = conn.execute(
                        "SELECT c.*, NULL AS score FROM chunks c "
                        "WHERE (LOWER(c.text) LIKE ? OR LOWER(COALESCE(c.heading, '')) LIKE ?)"
                        f"{where} LIMIT 10",
                        [f"%{query_norm}%", f"%{query_norm}%", *params],
                    ).fetchall()
                    merged = {h["chunk_id"]: h for h in hits}
                    for row in exact_rows:
                        h = _row_to_hit(row)
                        merged.setdefault(h["chunk_id"], h)
                    hits = list(merged.values())
                # BM25 remains primary for English; exact titles and headings only augment it.
                for h in hits:
                    text = str(h.get("text") or "").lower()
                    heading = str(h.get("heading") or "").lower()
                    heading_norm = re.sub(r"\s+", " ", heading).strip()
                    bonus = 0.0
                    if query_norm and len(query_norm) >= 12:
                        if heading_norm == query_norm:
                            bonus -= 50.0
                        elif query_norm in heading_norm:
                            bonus -= 40.0
                        elif query_norm in text:
                            bonus -= 30.0
                    bonus -= 0.35 * sum(
                        1 for tok in ascii_tokens if tok.lower() in heading
                    )
                    if h.get("knowledge_role") in inferred_roles:
                        bonus -= 1.5
                    h["score"] = float(h.get("score") or 0.0) + bonus
                hits.sort(
                    key=lambda item: (
                        float(item.get("score") or 0.0), str(item.get("chunk_id") or "")
                    )
                )
                hits = hits[: int(top_k)]
        if not fts_ok and match is not None:
            method = "like_degraded"
            terms = expand_query_terms(query) or [query.strip()]
            like_clauses = []
            like_params: list[Any] = []
            for term in terms[:24]:
                like_clauses.append("LOWER(c.text) LIKE ?")
                like_params.append(f"%{term.lower()}%")
            sql = (
                "SELECT c.*, NULL AS score FROM chunks c "
                f"WHERE ({' OR '.join(like_clauses)}){where} "
                "ORDER BY c.chunk_id LIMIT ?"
            )
            rows = conn.execute(sql, [*like_params, *params, int(top_k)]).fetchall()
            hits = [_row_to_hit(row) for row in rows]
        return {
            "ok": True,
            "query": query,
            "fts_query": match,
            "method": method,
            "filters": {k: v for k, v in filters.items() if v not in (None, [], "")},
            "hits": hits,
            "materials": materials,
            "catalog_rel": CATALOG_REL,
            "derived_from": "registry.json current_revision",
        }
    finally:
        conn.close()


def catalog_stats(workspace: Path) -> dict[str, Any]:
    path = catalog_path(workspace)
    if not path.is_file():
        return {"ok": False, "error": "catalog_missing", "catalog_rel": CATALOG_REL}
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        meta = {
            str(row["key"]): str(row["value"])
            for row in conn.execute("SELECT key, value FROM meta").fetchall()
        }
        by_role = {
            str(row["knowledge_role"]): int(row["n"])
            for row in conn.execute(
                "SELECT knowledge_role, COUNT(*) AS n FROM chunks GROUP BY knowledge_role"
            ).fetchall()
        }
        by_library = {
            str(row["library_id"]): int(row["n"])
            for row in conn.execute(
                "SELECT library_id, COUNT(*) AS n FROM chunks GROUP BY library_id"
            ).fetchall()
        }
        materials = int(
            conn.execute("SELECT COUNT(DISTINCT name) AS n FROM materials").fetchone()["n"]
        )
        return {
            "ok": True,
            "catalog_rel": CATALOG_REL,
            "meta": meta,
            "chunks_by_role": by_role,
            "chunks_by_library": by_library,
            "materials": materials,
        }
    finally:
        conn.close()
