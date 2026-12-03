"""Extract curated high-value sections from locally installed ANSYS HFSS Help PDFs.

Reads the user's locally installed ``G:\\ANSYS Inc\\v261\\AnsysEM\\Help\\HFSS\\``
official PDF documentation (read-only) and emits structured Markdown packs into
a local private knowledge workspace (``access="private"`` — never committed to
public repositories).

Selectively retains the high-value antenna engineering chapters and guides:
- ``antennamdgd.pdf`` (Antenna Modeling Guide)
- ``GSG/HFSS Floquet Ports.pdf``
- ``GSG/An Introduction to Multi-Frequency Adaptive Meshing in HFSS.pdf``
- ``GSG/HFSS Probe Feed Patch Antenna.pdf``
- ``GSG/HFSS Skin Depth Seeding.pdf``
- Curated core technical chapters of ``HFSS.pdf``:
  Ch. 5 (Assigning Materials), Ch. 10 (Defining Mesh Operations),
  Ch. 16 (Specifying Solution Settings), Ch. 17 (Assigning Boundaries),
  Ch. 18 (Assigning Hybrid Regions), Ch. 19 (Assigning Excitations),
  Ch. 21 (Assigning Arrays), Ch. 23 (Postprocessing — Antenna/Far-Field/S-Param
  subsections), Ch. 27 (Meshing In HFSS), Ch. 28 (HFSS Technical Notes — core
  antenna/FEM/port/boundary subsections).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import pypdf

logging.getLogger("pypdf").setLevel(logging.CRITICAL)

# Top-level HFSS.pdf chapters to extract (matched by prefix) and max pages per
# chapter to keep the knowledge base focused, dense, and free of GUI bloat.
CURATED_HFSS_CHAPTERS: list[tuple[str, str, int]] = [
    ("5 - Assigning Materials", "Ch5_Assigning_Materials", 45),
    ("10 - Defining Mesh Operations", "Ch10_Mesh_Operations", 40),
    ("16 - Specifying Solution Settings", "Ch16_Solution_Settings", 85),
    ("17 - Assigning Boundaries in HFSS", "Ch17_Boundaries", 75),
    ("18 - Assigning Hybrid Regions in HFSS", "Ch18_Hybrid_Regions", 45),
    ("19 - Assigning Excitations for HFSS", "Ch19_Excitations", 120),
    ("21 - Assigning Arrays in HFSS", "Ch21_Arrays", 85),
    ("23 - Postprocessing and Generating Reports", "Ch23_Postprocessing_Core", 90),
    ("27 - Meshing In HFSS", "Ch27_Meshing", 75),
    ("28 - HFSS Technical Notes", "Ch28_Technical_Notes_Core", 120),
]

CURATED_GSG_FILES: list[tuple[str, str]] = [
    ("antennamdgd.pdf", "HFSS Antenna Application Modeling Guide"),
    ("GSG/An Introduction to Multi-Frequency Adaptive Meshing in HFSS.pdf", "HFSS Multi-Frequency Adaptive Meshing Guide"),
    ("GSG/HFSS Floquet Ports.pdf", "HFSS Floquet Ports Getting Started Guide"),
    ("GSG/HFSS Probe Feed Patch Antenna.pdf", "HFSS Probe Feed Patch Antenna Guide"),
    ("GSG/HFSS Skin Depth Seeding.pdf", "HFSS Skin Depth Seeding Guide"),
]


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    # Drop repetitive Ansys page headers/footers
    filtered = [
        ln
        for ln in lines
        if ln
        and not ln.startswith("ANSYS, Inc.")
        and not ln.startswith("©")
        and not re.match(r"^\d+-\d+$", ln)
    ]
    return "\n".join(filtered)


def _extract_hfss_gsg_bundle(hfss_help_dir: Path, out_md: Path) -> dict[str, Any]:
    lines = [
        "# ANSYS HFSS 2026.1 Local Official Antenna & Getting-Started Guides (Curated)",
        "",
        "- Source: Local AnsysEM v261 Help PDFs (private local install; never redistributed)",
        "- `aedt_version = 2026.1` | `knowledge_role = solver_manual` | `access = private`",
        "",
    ]
    extracted_docs = 0
    extracted_pages = 0
    for rel, title in CURATED_GSG_FILES:
        pdf_path = hfss_help_dir / rel
        if not pdf_path.is_file():
            continue
        reader = pypdf.PdfReader(str(pdf_path))
        extracted_docs += 1
        buf: list[tuple[int, str]] = []
        buf_chars = 0
        for idx, page in enumerate(reader.pages):
            txt = _clean_text(page.extract_text() or "")
            if len(txt) < 40:
                continue
            extracted_pages += 1
            buf.append((idx + 1, txt))
            buf_chars += len(txt)
            if buf_chars >= 2200 or len(buf) >= 3:
                p0, p1 = buf[0][0], buf[-1][0]
                ptag = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
                lines.append(f"## {title} ({ptag})")
                lines.append("")
                for pno, ptxt in buf:
                    lines.append(f"[p.{pno}] {ptxt}")
                    lines.append("")
                buf, buf_chars = [], 0
        if buf:
            p0, p1 = buf[0][0], buf[-1][0]
            ptag = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
            lines.append(f"## {title} ({ptag})")
            lines.append("")
            for pno, ptxt in buf:
                lines.append(f"[p.{pno}] {ptxt}")
                lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "output_md": str(out_md),
        "docs": extracted_docs,
        "pages": extracted_pages,
        "bytes": out_md.stat().st_size,
    }


def _extract_hfss_core_chapters(hfss_help_dir: Path, out_md: Path) -> dict[str, Any]:
    pdf_path = hfss_help_dir / "HFSS.pdf"
    if not pdf_path.is_file():
        return {"ok": False, "error": f"HFSS.pdf not found under {hfss_help_dir}"}

    reader = pypdf.PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    # Collect top-level chapter page boundaries from PDF outline
    top_entries: list[tuple[str, int]] = []
    for item in reader.outline or []:
        if isinstance(item, list):
            continue
        title = str(getattr(item, "title", "") or "").strip()
        try:
            pg0 = int(reader.get_destination_page_number(item))
        except Exception:
            continue
        top_entries.append((title, pg0))

    # Also build sub-heading map for richer chunk headings
    sub_headings: dict[int, str] = {}

    def _walk_sub(items: list[Any], depth: int = 0) -> None:
        for it in items:
            if isinstance(it, list):
                _walk_sub(it, depth + 1)
                continue
            if depth in (1, 2):
                t = str(getattr(it, "title", "") or "").strip()
                if not t:
                    continue
                try:
                    p = int(reader.get_destination_page_number(it))
                except Exception:
                    continue
                if p not in sub_headings:
                    sub_headings[p] = t

    _walk_sub(reader.outline or [])

    lines = [
        "# ANSYS HFSS 2026.1 Official Technical Manual — Curated Core Chapters",
        "",
        "- Source: Local `HFSS.pdf` (AnsysEM v261 Help, 4799 pages total; curated antenna/EM chapters only)",
        "- `aedt_version = 2026.1` | `knowledge_role = solver_manual` | `access = private`",
        "",
    ]
    chapter_stats: list[dict[str, Any]] = []
    total_extracted = 0

    for prefix, slug, max_pg in CURATED_HFSS_CHAPTERS:
        match_idx = None
        for i, (t, _) in enumerate(top_entries):
            if t.startswith(prefix):
                match_idx = i
                break
        if match_idx is None:
            continue
        ch_title, start_pg = top_entries[match_idx]
        end_pg = top_entries[match_idx + 1][1] if match_idx + 1 < len(top_entries) else total_pages
        actual_end = min(end_pg, start_pg + max_pg)

        cur_sub = ch_title
        buf: list[tuple[int, str]] = []
        buf_chars = 0
        ch_pages = 0

        def _flush_ch() -> None:
            nonlocal buf, buf_chars
            if not buf:
                return
            p0, p1 = buf[0][0], buf[-1][0]
            ptag = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
            lines.append(f"## HFSS Manual | {ch_title} — {cur_sub} ({ptag})")
            lines.append("")
            for pno, ptxt in buf:
                lines.append(f"[HFSS.pdf p.{pno}] {ptxt}")
                lines.append("")
            buf, buf_chars = [], 0

        for pg0 in range(start_pg, actual_end):
            if pg0 in sub_headings:
                _flush_ch()
                cur_sub = sub_headings[pg0]
            try:
                txt = _clean_text(reader.pages[pg0].extract_text() or "")
            except Exception:
                txt = ""
            if len(txt) < 50:
                continue
            ch_pages += 1
            total_extracted += 1
            buf.append((pg0 + 1, txt))
            buf_chars += len(txt)
            if buf_chars >= 2400 or len(buf) >= 2:
                _flush_ch()
        _flush_ch()
        chapter_stats.append(
            {
                "chapter": ch_title,
                "slug": slug,
                "page_range": [start_pg + 1, actual_end],
                "extracted_pages": ch_pages,
            }
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "ok": True,
        "output_md": str(out_md),
        "chapters": chapter_stats,
        "total_extracted_pages": total_extracted,
        "bytes": out_md.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract curated local HFSS 2026.1 Help PDFs.")
    parser.add_argument(
        "--hfss-help-dir",
        default=r"G:\ANSYS Inc\v261\AnsysEM\Help\HFSS",
        help="Path to local AnsysEM Help/HFSS directory",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output staging directory (outside public git repo)",
    )
    args = parser.parse_args(argv)
    t0 = time.time()
    help_dir = Path(args.hfss_help_dir)
    out_dir = Path(args.out_dir)

    gsg_res = _extract_hfss_gsg_bundle(help_dir, out_dir / "hfss_2026_1_local_gsg_antenna_guides.md")
    core_res = _extract_hfss_core_chapters(help_dir, out_dir / "hfss_2026_1_local_manual_core_chapters.md")
    print(
        json.dumps(
            {
                "ok": True,
                "elapsed_sec": round(time.time() - t0, 2),
                "gsg_bundle": gsg_res,
                "core_chapters": core_res,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
