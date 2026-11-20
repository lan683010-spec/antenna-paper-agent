"""Standalone Docling extractor, run in its own interpreter.

Docling pulls torch/transformers and must not be installed into the main
``.venv-agent`` (it would fight sentence-transformers). This worker therefore
imports nothing from ``antenna_agent``: it is executed by path, takes JSON-ish
CLI arguments, and writes a JSON payload to ``--out``.

Page policy:
- Collect every provenance ``page_no`` (1-based PDF physical page).
- Multi-page items keep ``page_span`` and are marked uncertain; they are NOT
  silently assigned to a single verified page.
- Missing provenance is gap-tagged and placed under page ``0`` (unverified),
  never fabricated as page 1.
- Each item keeps its own locator gaps in ``items[]`` so a precise caption is
  not polluted by a neighbouring multi-page span on the same page.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any


def _item_text(item: Any) -> str:
    """Best-effort text for one Docling item (text items, tables, formulas)."""
    try:
        text = getattr(item, "text", None)
        if text:
            return str(text).strip()
    except Exception:  # noqa: BLE001
        pass
    for name in ("export_to_markdown", "export_to_text"):
        fn = getattr(item, name, None)
        if callable(fn):
            try:
                rendered = fn()
            except Exception:  # noqa: BLE001
                continue
            if rendered:
                return str(rendered).strip()
    return ""


def _item_pages(item: Any) -> list[int]:
    """Return sorted unique 1-based physical page numbers from provenance."""
    prov = getattr(item, "prov", None) or []
    pages: list[int] = []
    for entry in prov:
        page = getattr(entry, "page_no", None)
        if page is None:
            continue
        try:
            number = int(page)
        except (TypeError, ValueError):
            continue
        if number >= 1 and number not in pages:
            pages.append(number)
    return pages


def _item_kind(item: Any) -> str:
    name = type(item).__name__.lower()
    if "table" in name:
        return "table"
    if "picture" in name or "figure" in name:
        return "picture"
    return "text"


def extract(source: str, *, case_id: str, doc_id: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "pages": [],
        "extraction_method": "docling",
        "docling_version": None,
        "gaps": [],
        "error": None,
        "page_policy": "physical_prov_v1",
    }
    try:
        import docling

        payload["docling_version"] = getattr(docling, "__version__", "unknown")
        from docling.document_converter import DocumentConverter

        result = DocumentConverter().convert(source)
        document = result.document

        by_page: dict[int, list[dict[str, Any]]] = {}
        missing_page = 0
        multi_page_items = 0

        for item, _level in document.iterate_items():
            text = _item_text(item)
            if not text:
                continue
            pages = _item_pages(item)
            kind = _item_kind(item)
            item_gaps: list[str] = []
            if kind == "table":
                item_gaps.append("contains_table_item")
            if kind == "picture":
                item_gaps.append("contains_picture_item")

            if not pages:
                missing_page += 1
                item_gaps.extend(["physical_page_unverified", "page_provenance_missing"])
                by_page.setdefault(0, []).append(
                    {
                        "text": text,
                        "gaps": item_gaps,
                        "page_span": [],
                        "page_verified": False,
                    }
                )
                continue

            if len(pages) > 1:
                multi_page_items += 1
                target = min(pages)
                item_gaps.append(
                    f"multi_page_provenance={','.join(str(p) for p in pages)}"
                )
                item_gaps.append("physical_page_uncertain")
                by_page.setdefault(target, []).append(
                    {
                        "text": text,
                        "gaps": item_gaps,
                        "page_span": pages,
                        "page_verified": False,
                    }
                )
            else:
                target = pages[0]
                by_page.setdefault(target, []).append(
                    {
                        "text": text,
                        "gaps": item_gaps,
                        "page_span": [target],
                        "page_verified": True,
                    }
                )

        if missing_page:
            payload["gaps"].append(f"items_without_page_provenance={missing_page}")
        if multi_page_items:
            payload["gaps"].append(f"items_with_multi_page_provenance={multi_page_items}")
        if not by_page:
            payload["error"] = "docling produced no text items"
            return payload

        pages_out = []
        for page_no in sorted(by_page):
            items = by_page[page_no]
            pages_out.append(
                {
                    "case_id": case_id,
                    "doc_id": doc_id,
                    "page": page_no,
                    "text": "\n\n".join(str(it["text"]) for it in items),
                    "extraction_method": "docling",
                    "section": None,
                    "figure_id": None,
                    # Aggregate fields remain for inspect; item list is authoritative
                    # for chunk locator fidelity.
                    "page_span": sorted(
                        {
                            int(p)
                            for it in items
                            for p in (it.get("page_span") or [])
                            if int(p) > 0
                        }
                    )
                    or ([page_no] if page_no > 0 else []),
                    "page_verified": page_no > 0
                    and all(bool(it.get("page_verified")) for it in items),
                    "gaps": list(
                        dict.fromkeys(
                            str(g) for it in items for g in (it.get("gaps") or [])
                        )
                    ),
                    "items": items,
                }
            )
        payload["pages"] = pages_out
        payload["ok"] = True
    except Exception as exc:  # noqa: BLE001
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc(limit=4)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Docling page extractor (isolated worker)")
    parser.add_argument("--source", required=True)
    parser.add_argument("--case-id", default="inspect")
    parser.add_argument("--doc-id", default="inspect")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    payload = extract(args.source, case_id=args.case_id, doc_id=args.doc_id)
    text = json.dumps(payload, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
