"""Extract text from searchable or scanned PDF textbooks into structured Markdown.

Supports:
- Searchable PDFs (embedded text layer via ``pypdf``)
- Scanned image PDFs on Windows via ``pypdfium2`` rendering + native Windows
  ``Windows.Media.Ocr.OcrEngine`` (``zh-Hans-CN`` / ``en-US``) in a single
  persistent PowerShell worker process (fast, offline, zero external binaries).

Original PDF files are NEVER modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pypdf

logging.getLogger("pypdf").setLevel(logging.CRITICAL)

_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])")


def _clean_ocr_text(text: str) -> str:
    """Collapse spurious single spaces inserted by Windows OCR between CJK chars."""
    if not text:
        return ""
    lines = [_CJK_SPACE_RE.sub("", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)

_PS_OCR_WORKER = r"""
param(
    [Parameter(Mandatory=$true)][string]$LanguageTag
)
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$lang = [Windows.Globalization.Language]::new($LanguageTag)
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $ocr) {
    [Console]::Error.WriteLine("OCR engine unavailable for language: $LanguageTag")
    exit 2
}

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line -or $line -eq '__EXIT__') { break }
    $imgPath = $line.Trim()
    if (-not $imgPath) { continue }
    try {
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        try {
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $res = Await ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $lines = @()
                foreach ($l in $res.Lines) { $lines += $l.Text }
                $payload = @{ ok = $true; text = ($lines -join "`n") } | ConvertTo-Json -Compress
            } finally {
                $bitmap.Dispose()
            }
        } finally {
            $stream.Dispose()
        }
    } catch {
        $payload = @{ ok = $false; error = $_.Exception.Message; text = "" } | ConvertTo-Json -Compress
    }
    [Console]::Out.WriteLine($payload)
    [Console]::Out.Flush()
}
"""


def _extract_outline_map(reader: pypdf.PdfReader) -> dict[int, str]:
    """Map 1-based page number -> deepest outline/TOC heading starting on that page."""
    mapping: dict[int, str] = {}
    try:
        outline = reader.outline
    except Exception:
        return mapping
    if not outline:
        return mapping

    def _walk(items: list[Any]) -> None:
        for item in items:
            if isinstance(item, list):
                _walk(item)
                continue
            title = str(getattr(item, "title", "") or "").strip()
            if not title:
                continue
            try:
                pg = int(reader.get_destination_page_number(item)) + 1
            except Exception:
                continue
            # Keep the first (highest-level) chapter heading on a page, or join if multiple
            if pg not in mapping:
                mapping[pg] = title
            elif title not in mapping[pg] and len(mapping[pg]) < 120:
                mapping[pg] = f"{mapping[pg]} / {title}"

    _walk(outline)
    return mapping


def _sample_has_text_layer(reader: pypdf.PdfReader, sample_count: int = 12) -> bool:
    n = len(reader.pages)
    if n == 0:
        return False
    step = max(1, n // sample_count)
    hits = 0
    for idx in range(0, n, step):
        try:
            txt = (reader.pages[idx].extract_text() or "").strip()
        except Exception:
            txt = ""
        if len(txt) >= 40:
            hits += 1
    return hits >= max(2, min(sample_count, n) // 3)


def extract_pdf_to_markdown(
    pdf_path: Path,
    out_md_path: Path,
    *,
    book_title: str,
    author: str = "",
    language: str = "zh-Hans-CN",
    scale: float = 1.8,
    max_pages: int | None = None,
    force_ocr: bool = False,
) -> dict[str, Any]:
    """Extract a PDF into structured ``##`` Markdown chunks with page & TOC anchors."""
    t0 = time.time()
    reader = pypdf.PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    limit = min(total_pages, max_pages) if max_pages else total_pages
    outline_map = _extract_outline_map(reader)
    use_text_layer = (not force_ocr) and _sample_has_text_layer(reader)

    pages_text: list[tuple[int, str]] = []
    mode = "pypdf_text" if use_text_layer else f"win_ocr:{language}"

    if use_text_layer:
        for idx in range(limit):
            try:
                txt = (reader.pages[idx].extract_text() or "").strip()
            except Exception:
                txt = ""
            if txt:
                pages_text.append((idx + 1, txt))
    else:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        with tempfile.TemporaryDirectory(prefix="kb_ocr_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            ps_script = tmp_root / "ocr_worker.ps1"
            ps_script.write_text(_PS_OCR_WORKER, encoding="utf-8")

            proc = subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps_script),
                    "-LanguageTag",
                    language,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                for idx in range(limit):
                    img_path = tmp_root / f"page_{idx}.png"
                    page = doc[idx]
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil()
                    pil_img.save(img_path)
                    bitmap.close()
                    page.close()

                    proc.stdin.write(str(img_path) + "\n")
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline()
                    try:
                        img_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    if not resp_line:
                        break
                    try:
                        resp = json.loads(resp_line)
                    except json.JSONDecodeError:
                        resp = {"ok": False, "text": ""}
                    txt = _clean_ocr_text(str(resp.get("text") or "").strip())
                    if txt:
                        pages_text.append((idx + 1, txt))
                    if (idx + 1) % 50 == 0 or (idx + 1) == limit:
                        elapsed = time.time() - t0
                        print(
                            f"[OCR] {book_title}: {idx + 1}/{limit} pages "
                            f"({len(pages_text)} non-empty, {elapsed:.1f}s)",
                            flush=True,
                        )
            finally:
                try:
                    proc.stdin.write("__EXIT__\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                doc.close()

    # Group pages into clean ## sections (grouped by TOC chapter or every 2 pages
    # so every chunk stays ~1200-3000 chars and keeps exact page attribution).
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"# {book_title}",
        "",
        f"- Source file (local user private copy): `{pdf_path.name}`",
        f"- Author / Edition: {author or 'see title'}",
        f"- Total pages: {total_pages} (extracted: {limit}, non-empty: {len(pages_text)})",
        f"- Extraction mode: `{mode}`",
        "- Access: `private` (local user-owned textbook, never redistributed)",
        "",
    ]

    if outline_map:
        lines.append("## 目录与章节索引 (Table of Contents)")
        lines.append("")
        for pg in sorted(outline_map):
            lines.append(f"- p.{pg}: {outline_map[pg]}")
        lines.append("")

    current_chapter = "正文"
    buf_pages: list[tuple[int, str]] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf_pages, buf_chars
        if not buf_pages:
            return
        p_start = buf_pages[0][0]
        p_end = buf_pages[-1][0]
        page_tag = f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}"
        lines.append(f"## {book_title} | {current_chapter} ({page_tag})")
        lines.append("")
        for pno, ptxt in buf_pages:
            lines.append(f"[p.{pno}] {ptxt}")
            lines.append("")
        buf_pages = []
        buf_chars = 0

    for pno, ptxt in pages_text:
        if pno in outline_map:
            _flush()
            current_chapter = outline_map[pno]
        buf_pages.append((pno, ptxt))
        buf_chars += len(ptxt)
        if buf_chars >= 1800 or len(buf_pages) >= 2:
            _flush()
    _flush()

    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    elapsed = time.time() - t0
    return {
        "ok": True,
        "pdf": str(pdf_path),
        "output_md": str(out_md_path),
        "book_title": book_title,
        "mode": mode,
        "total_pages": total_pages,
        "extracted_pages": limit,
        "non_empty_pages": len(pages_text),
        "outline_entries": len(outline_map),
        "md_bytes": out_md_path.stat().st_size,
        "elapsed_sec": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract textbook PDF to structured Markdown.")
    parser.add_argument("--pdf", required=True, help="Path to source PDF (read-only)")
    parser.add_argument("--out", required=True, help="Output Markdown path")
    parser.add_argument("--title", required=True, help="Book title")
    parser.add_argument("--author", default="", help="Author / edition info")
    parser.add_argument("--lang", default="zh-Hans-CN", help="Windows OCR language tag")
    parser.add_argument("--scale", type=float, default=1.8, help="PDF render scale for OCR")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit")
    parser.add_argument("--force-ocr", action="store_true", help="Force OCR even if text exists")
    args = parser.parse_args(argv)

    result = extract_pdf_to_markdown(
        Path(args.pdf),
        Path(args.out),
        book_title=args.title,
        author=args.author,
        language=args.lang,
        scale=args.scale,
        max_pages=args.max_pages,
        force_ocr=args.force_ocr,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
