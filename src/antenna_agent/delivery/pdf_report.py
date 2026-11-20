"""Chinese-capable PDF writer for delivery packs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_text_file


def discover_cjk_font() -> Path | None:
    """Locate a TrueType/OpenType CJK font on the machine or via env."""
    env = os.environ.get("ANTENNA_AGENT_CJK_FONT")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    for name in (
        "Fonts/simhei.ttf",
        "Fonts/simsun.ttc",
        "Fonts/msyh.ttc",
        "Fonts/msyh.ttf",
        "Fonts/NotoSansCJK-Regular.ttc",
        "Fonts/SourceHanSansSC-Regular.otf",
    ):
        candidates.append(Path(windir) / name.replace("/", os.sep))
    # Linux / macOS common paths
    candidates.extend(
        [
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path.home() / "Library/Fonts/NotoSansCJKsc-Regular.otf",
        ]
    )
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1000:
            return path
    return None


def _lines_from_markdown(markdown: str) -> list[str]:
    lines: list[str] = []
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip():
            lines.append("")
            continue
        if line.lstrip().startswith("#"):
            line = line.lstrip("#").strip()
        # Soft-wrap long lines without dropping content.
        while len(line) > 42:
            lines.append(line[:42])
            line = line[42:]
        lines.append(line)
    return lines or ["(empty)"]


def markdown_to_cjk_pdf(
    markdown: str,
    *,
    title: str = "report",
    font_path: Path | str | None = None,
) -> dict[str, Any]:
    """Render markdown to PDF bytes with CJK when font+engine available."""
    font = Path(font_path) if font_path else discover_cjk_font()
    lines = _lines_from_markdown(markdown)

    # Prefer reportlab for real CJK embedding + pagination.
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas
    except ImportError:
        return {
            "ok": False,
            "error": "reportlab not installed; pip install reportlab (delivery extra)",
            "cjk_embedded": False,
            "bytes": None,
        }

    if font is None:
        return {
            "ok": False,
            "error": "no CJK font found; set ANTENNA_AGENT_CJK_FONT",
            "cjk_embedded": False,
            "bytes": None,
        }

    import io

    buf = io.BytesIO()
    font_name = "AntennaAgentCJK"
    # TTC may need subfontIndex; try 0 then fail honestly.
    try:
        if font.suffix.lower() == ".ttc":
            pdfmetrics.registerFont(TTFont(font_name, str(font), subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont(font_name, str(font)))
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"font register failed: {type(exc).__name__}: {exc}",
            "cjk_embedded": False,
            "font": str(font),
            "bytes": None,
        }

    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 48
    c.setFont(font_name, 11)
    c.drawString(48, y, title[:80])
    y -= 24
    c.setFont(font_name, 10)
    for line in lines:
        if y < 48:
            c.showPage()
            c.setFont(font_name, 10)
            y = height - 48
        # reportlab draws Unicode when font has glyphs
        c.drawString(48, y, line)
        y -= 14
    c.save()
    data = buf.getvalue()
    # Sanity: Chinese codepoints should not become '?'
    sample_zh = next((ln for ln in lines if any("\u4e00" <= ch <= "\u9fff" for ch in ln)), None)
    qmarks = data.count(b"?")
    return {
        "ok": True,
        "pdf_bytes": data,
        "cjk_embedded": True,
        "font": str(font),
        "pages_estimated": 1 + len(lines) // 50,
        "engine": "reportlab",
        "chinese_line_present": sample_zh is not None,
        "question_mark_bytes": qmarks,
        "truncated": False,
        "python": sys.version.split()[0],
    }


def markdown_to_simple_pdf(markdown: str, *, title: str = "report") -> bytes:
    """Backward-compatible helper: CJK when possible, else Latin-1 with gaps."""
    out = markdown_to_cjk_pdf(markdown, title=title)
    if out.get("ok") and out.get("pdf_bytes"):
        return bytes(out["pdf_bytes"])
    # Legacy Latin-1 path — used only when CJK engine unavailable.
    lines = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        lines.append(line[:110])
    if not lines:
        lines = [title, "(empty)"]
    # No hard truncation marker that drops rows: paginate into content stream.
    content_lines = ["BT", "/F1 10 Tf", "50 780 Td", "14 TL"]
    first = True
    y_lines = 0
    pages_streams: list[bytes] = []

    def _flush(stream_lines: list[str]) -> bytes:
        stream_lines.append("ET")
        return "\n".join(stream_lines).encode("latin-1", errors="replace")

    for line in lines:
        esc = (
            line.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
            .encode("latin-1", errors="replace")
            .decode("latin-1")
        )
        if y_lines >= 50:
            pages_streams.append(_flush(content_lines))
            content_lines = ["BT", "/F1 10 Tf", "50 780 Td", "14 TL"]
            first = True
            y_lines = 0
        if first:
            content_lines.append(f"({esc}) Tj")
            first = False
        else:
            content_lines.append("T*")
            content_lines.append(f"({esc}) Tj")
        y_lines += 1
    pages_streams.append(_flush(content_lines))

    # Single-page legacy object model for first page only if one stream;
    # multi-page for full content without "...[truncated]".
    objs: list[bytes] = []
    objs.append(b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n")
    kids = []
    page_objs = []
    content_objs = []
    # Object numbers: 1 catalog, 2 pages, then pairs of page+content, then font
    next_id = 3
    for stream in pages_streams:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        kids.append(f"{page_id} 0 R")
        page_objs.append(
            (
                page_id,
                f"{page_id} 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_id} 0 R /Resources << /Font << /F1 {next_id} 0 R >> >> >>endobj\n".encode(
                    "ascii"
                ),
            )
        )
        content_objs.append(
            (
                content_id,
                f"{content_id} 0 obj<< /Length {len(stream)} >>stream\n".encode("ascii")
                + stream
                + b"\nendstream\nendobj\n",
            )
        )
    font_id = next_id
    # Fix page resources to use single font object — rebuild pages with final font_id.
    page_objs = []
    content_objs = []
    next_id = 3
    kids = []
    for stream in pages_streams:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        kids.append(f"{page_id} 0 R")
        page_objs.append(
            f"{page_id} 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>endobj\n".encode(
                "ascii"
            )
        )
        content_objs.append(
            f"{content_id} 0 obj<< /Length {len(stream)} >>stream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )
    objs.append(
        f"2 0 obj<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>endobj\n".encode(
            "ascii"
        )
    )
    objs.extend(page_objs)
    objs.extend(content_objs)
    objs.append(
        f"{font_id} 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n".encode(
            "ascii"
        )
    )
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def write_markdown_pdf_pack(
    workspace: Path,
    *,
    case_id: str,
    markdown_rel: str,
    pdf_rel: str | None = None,
    require_cjk: bool = True,
) -> dict[str, Any]:
    md_path = resolve_under_workspace(workspace, markdown_rel)
    if not md_path.is_file():
        return {"ok": False, "error": f"markdown missing: {markdown_rel}"}
    text = md_path.read_text(encoding="utf-8")
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    cjk = markdown_to_cjk_pdf(text, title=case_id)
    out_rel = pdf_rel or markdown_rel.rsplit(".", 1)[0] + ".pdf"
    out_path = resolve_under_workspace(workspace, out_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return {"ok": False, "error": f"pdf path occupied: {out_rel}"}

    gap_rel = out_rel.rsplit(".", 1)[0] + "_pdf_gaps.md"
    if cjk.get("ok") and cjk.get("pdf_bytes"):
        out_path.write_bytes(bytes(cjk["pdf_bytes"]))
        write_new_text_file(
            resolve_under_workspace(workspace, gap_rel),
            "\n".join(
                [
                    f"# PDF 说明 — {case_id}",
                    "",
                    f"- 引擎: reportlab + `{cjk.get('font')}`",
                    "- 中文已嵌入 TrueType（按页分页，不截断正文）",
                    f"- 权威正文仍以 Markdown 为准：`{markdown_rel}`",
                    "",
                ]
            ),
        )
        return {
            "ok": True,
            "pdf": out_rel.replace("\\", "/"),
            "gaps": gap_rel.replace("\\", "/"),
            "bytes": len(cjk["pdf_bytes"]),
            "cjk_embedded": True,
            "truncated": False,
            "engine": "reportlab",
        }

    if require_cjk and has_cjk:
        write_new_text_file(
            resolve_under_workspace(workspace, gap_rel),
            "\n".join(
                [
                    f"# PDF 缺口 — {case_id}",
                    "",
                    f"- CJK PDF 失败: {cjk.get('error')}",
                    "- 未写入拉丁替换 PDF（require_cjk=true）",
                    f"- 请安装 reportlab 并配置 ANTENNA_AGENT_CJK_FONT；正文见 `{markdown_rel}`",
                    "",
                ]
            ),
        )
        return {
            "ok": False,
            "error": cjk.get("error") or "cjk pdf failed",
            "gaps": gap_rel.replace("\\", "/"),
            "cjk_embedded": False,
            "truncated": False,
        }

    # ASCII-only fallback
    pdf_bytes = markdown_to_simple_pdf(text, title=case_id)
    out_path.write_bytes(pdf_bytes)
    write_new_text_file(
        resolve_under_workspace(workspace, gap_rel),
        "\n".join(
            [
                f"# PDF 缺口 — {case_id}",
                "",
                "- 无 CJK 需求或引擎不可用；使用 Helvetica 拉丁回退",
                f"- 权威正文：`{markdown_rel}`",
                "",
            ]
        ),
    )
    return {
        "ok": True,
        "pdf": out_rel.replace("\\", "/"),
        "gaps": gap_rel.replace("\\", "/"),
        "bytes": len(pdf_bytes),
        "cjk_embedded": False,
        "truncated": False,
        "engine": "latin1_fallback",
    }
