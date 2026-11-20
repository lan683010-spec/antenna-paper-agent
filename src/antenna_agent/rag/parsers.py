"""Page-extraction backend registry.

Default behaviour is unchanged: ``.txt`` uses the plaintext loader and ``.pdf``
uses pypdf, exactly as before. This module only makes the choice explicit and
inspectable, so a better parser can be plugged in without touching call sites.

Backends:
  pypdf    in-process, always available with the ``[rag]`` extra
  docling  isolated interpreter (``.venv-parse`` / ``ANTENNA_AGENT_DOCLING_PYTHON``)
  mineru   declared only; no adapter in this build

Backend contract: a loader returns ``list[dict]`` pages with at least
``text``, ``page`` (1-based; ``0`` = physical page unverified),
``extraction_method`` and ``gaps`` (list of machine-readable strings).
``documents.load_pdf_pages`` already satisfies it for pypdf.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from antenna_agent.paths import resolve_under_workspace

PARSER_AUTO = "auto"
SUPPORTED_PARSERS: tuple[str, ...] = (PARSER_AUTO, "pypdf", "docling", "mineru")

# backend -> module used for the availability probe
_PROBE_MODULE = {
    "pypdf": "pypdf",
    "docling": "docling",
    "mineru": "mineru",
}

# pypdf runs in-process. docling runs in a separate interpreter (its torch stack
# must not be installed into .venv-agent); mineru is declared but not adapted.
_IMPLEMENTED = {"pypdf", "docling"}

_DOCLING_ENV = "ANTENNA_AGENT_DOCLING_PYTHON"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKER = Path(__file__).resolve().with_name("_docling_worker.py")
_probe_cache: dict[tuple[str, str], dict[str, Any]] = {}

# Windows STATUS_ACCESS_VIOLATION (0xC0000005) as unsigned and signed DWORD.
_NATIVE_CRASH_RETURNCODES = {0xC0000005, 3221225477, -1073741819}


class ParserUnavailable(RuntimeError):
    """Raised when the requested extraction backend cannot be used."""


def _module_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def docling_python() -> Path | None:
    """Locate the isolated interpreter that has docling installed."""
    override = os.environ.get(_DOCLING_ENV, "").strip()
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(_REPO_ROOT / ".venv-parse" / "Scripts" / "python.exe")
    candidates.append(_REPO_ROOT / ".venv-parse" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _probe_docling() -> dict[str, Any]:
    """Import docling inside its own interpreter; cache the result."""
    python_exe = docling_python()
    cache_key = ("docling", str(python_exe) if python_exe else "")
    if cache_key in _probe_cache:
        return _probe_cache[cache_key]
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "error": None,
        "python": str(python_exe) if python_exe else None,
    }
    if python_exe is not None:
        try:
            proc = subprocess.run(
                [
                    str(python_exe),
                    "-c",
                    "import docling, sys; sys.stdout.write(getattr(docling,'__version__','unknown'))",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["installed"] = True
                info["version"] = proc.stdout.strip()
            else:
                info["error"] = (proc.stderr or "import failed").strip()[-400:]
        except (OSError, subprocess.SubprocessError) as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
    _probe_cache[cache_key] = info
    return info


def backend_status() -> dict[str, dict[str, Any]]:
    """Report every known backend without installing anything."""
    out: dict[str, dict[str, Any]] = {}
    for name, module in _PROBE_MODULE.items():
        implemented = name in _IMPLEMENTED
        if name == "docling":
            probe = _probe_docling()
            installed = bool(probe["installed"])
            if implemented and installed:
                note = f"ready in {probe['python']} (docling {probe['version']})"
            elif implemented:
                note = (
                    "adapter present; docling not importable"
                    + (f" ({probe['error']})" if probe["error"] else "")
                )
            else:  # pragma: no cover - kept for symmetry
                note = "adapter missing"
            out[name] = {
                "installed": installed,
                "implemented": implemented,
                "usable": implemented and installed,
                "python": probe["python"],
                "version": probe["version"],
                "note": note,
            }
            continue
        installed = _module_installed(module)
        if implemented and installed:
            note = "ready"
        elif implemented:
            note = f"adapter present but {module} is not installed"
        else:
            note = "not installed; adapter not implemented in this build"
        out[name] = {
            "installed": installed,
            "implemented": implemented,
            "usable": implemented and installed,
            "note": note,
        }
    return out


def resolve_backend(parser: str, *, suffix: str) -> str:
    """Map ``auto``/explicit parser to a concrete loader name."""
    name = (parser or PARSER_AUTO).strip().lower()
    if name not in SUPPORTED_PARSERS:
        raise ValueError(
            f"unknown parser {parser!r}; choose one of {', '.join(SUPPORTED_PARSERS)}"
        )
    ext = suffix.lower()
    if name == PARSER_AUTO:
        return "plaintext" if ext in {".txt", ".md", ".text"} else "pypdf"
    if ext in {".txt", ".md", ".text"}:
        # No PDF backend can read plaintext; keep the honest loader instead of failing.
        return "plaintext"
    return name


def _decode_subprocess_bytes(data: bytes | None) -> str:
    """Decode worker pipes without raising; prefer UTF-8 then common Windows encodings."""
    if not data:
        return ""
    for encoding in ("utf-8", "gbk", "cp936", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def classify_worker_failure(*, returncode: int, produced_output: bool) -> str:
    """Classify a finished worker process for retry policy.

    Exit status is authoritative: a native crash or non-zero exit is never
    treated as success merely because an output file exists.
    """
    if returncode in _NATIVE_CRASH_RETURNCODES:
        return "native_crash"
    if returncode != 0:
        return "worker_error"
    if not produced_output:
        return "missing_output"
    return "exit_ok_with_file"


def _run_docling_worker_once(
    *,
    python_exe: Path,
    source: Path,
    case_id: str,
    doc_id: str,
    out_path: Path,
    timeout: int,
    cwd: Path,
) -> dict[str, Any]:
    bootstrap = (
        "import runpy, sys; "
        f"sys.argv = ['_docling_worker', '--source', {json.dumps(str(source))}, "
        f"'--case-id', {json.dumps(case_id)}, '--doc-id', {json.dumps(doc_id)}, "
        f"'--out', {json.dumps(str(out_path))}]; "
        f"runpy.run_path({json.dumps(str(_WORKER))}, run_name='__main__')"
    )
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", bootstrap],
            capture_output=True,
            text=False,
            timeout=timeout,
            cwd=str(cwd),
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "returncode": None,
            "category": "timeout",
            "elapsed_ms": elapsed_ms,
            "stdout": _decode_subprocess_bytes(exc.stdout if isinstance(exc.stdout, bytes) else None),
            "stderr": _decode_subprocess_bytes(exc.stderr if isinstance(exc.stderr, bytes) else None),
            "produced_output": out_path.is_file(),
            "error": f"docling worker timed out after {timeout}s",
        }
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    produced = out_path.is_file()
    category = classify_worker_failure(
        returncode=int(proc.returncode), produced_output=produced
    )
    return {
        "returncode": int(proc.returncode),
        "category": category,
        "elapsed_ms": elapsed_ms,
        "stdout": _decode_subprocess_bytes(proc.stdout),
        "stderr": _decode_subprocess_bytes(proc.stderr),
        "produced_output": produced,
        "error": None,
    }


def _load_with_docling(
    workspace: Path,
    relative_path: str,
    *,
    case_id: str,
    doc_id: str,
    timeout: int = 900,
    _worker_runner=None,
) -> list[dict[str, Any]]:
    """Run the isolated Docling worker and normalise its pages.

    Native crashes (Windows ``0xC0000005``) start one fresh worker retry.
    Configuration / input failures are not blindly retried. Failures never
    fall back to pypdf.
    """
    from antenna_agent.hashing import sha256_file

    status = backend_status().get("docling", {})
    python_exe = docling_python()
    if python_exe is None or not status.get("usable"):
        raise ParserUnavailable(
            "parser 'docling' is not available: "
            f"python={status.get('python')} installed={status.get('installed')} "
            f"({status.get('note')}). Install docling in the isolated env and set "
            f"{_DOCLING_ENV} to that interpreter. The default pypdf path is unaffected."
        )
    path = resolve_under_workspace(workspace, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"pdf source missing: {relative_path}")

    runner = _worker_runner or _run_docling_worker_once
    attempts: list[dict[str, Any]] = []
    payload: dict[str, Any] | None = None

    def _try_read_payload(out_path: Path) -> tuple[dict[str, Any] | None, str | None]:
        if not out_path.is_file():
            return None, "missing_output"
        try:
            raw = out_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"corrupt_payload:{type(exc).__name__}"
        if not isinstance(data, dict):
            return None, "invalid_payload_type"
        if not data.get("ok"):
            return None, f"business_error:{data.get('error')}"
        if not (data.get("pages") or []):
            return None, "zero_pages"
        return data, None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Fresh output path per attempt so a crashed run cannot leave a partial file
        # that a retry would misread as success.
        for attempt_idx in range(1, 3):
            out_path = tmp_path / f"pages_attempt{attempt_idx}.json"
            # Run via runpy with cwd=tmp: executing the file directly would put
            # src/antenna_agent/rag on sys.path[0], where keyword.py shadows the
            # stdlib "keyword" module and breaks interpreter start-up.
            result = runner(
                python_exe=python_exe,
                source=path,
                case_id=case_id,
                doc_id=doc_id,
                out_path=out_path,
                timeout=timeout,
                cwd=tmp_path,
            )
            category = result.get("category")
            # Reclassify with authoritative exit status even if the runner pre-labelled
            # the attempt (injected tests may pass a stale category).
            if result.get("returncode") is not None:
                category = classify_worker_failure(
                    returncode=int(result["returncode"]),
                    produced_output=bool(out_path.is_file()),
                )
            attempt_rec = {
                "attempt": attempt_idx,
                "returncode": result.get("returncode"),
                "category": category,
                "elapsed_ms": result.get("elapsed_ms"),
                "stderr_tail": (result.get("stderr") or "")[-400:],
                "stdout_tail": (result.get("stdout") or "")[-200:],
                "accepted": False,
            }
            attempts.append(attempt_rec)
            if category == "timeout" or result.get("category") == "timeout":
                raise ParserUnavailable(
                    f"docling worker timed out after {timeout}s "
                    f"(attempts={attempts})"
                )
            # Native crash: discard any file left behind; retry once in a new process.
            if category == "native_crash":
                if out_path.is_file():
                    try:
                        out_path.unlink()
                    except OSError:
                        pass
                if attempt_idx == 1:
                    continue
                detail = (result.get("stderr") or result.get("stdout") or "").strip()[-400:]
                raise ParserUnavailable(
                    "docling worker native crash after retry "
                    f"(rc={result.get('returncode')}, attempts={attempts}): {detail}"
                )
            if category != "exit_ok_with_file":
                detail = (result.get("stderr") or result.get("stdout") or "").strip()[-400:]
                raise ParserUnavailable(
                    "docling worker failed "
                    f"(rc={result.get('returncode')}, category={category}, "
                    f"attempts={attempts}): {detail}"
                )
            parsed, parse_error = _try_read_payload(out_path)
            if parsed is None:
                attempt_rec["category"] = parse_error or "corrupt_payload"
                # Corrupt / business-failed payload after clean exit: do not retry.
                raise ParserUnavailable(
                    "docling worker exit 0 but payload unusable "
                    f"(reason={parse_error}, attempts={attempts})"
                )
            attempt_rec["accepted"] = True
            payload = parsed
            break

    if payload is None:
        raise ParserUnavailable(f"docling worker produced no output (attempts={attempts})")
    pages_raw = payload.get("pages") or []
    if not pages_raw:
        raise ParserUnavailable("docling produced zero pages")

    source_hash = sha256_file(path)
    doc_gaps = [str(g) for g in (payload.get("gaps") or [])]
    pages: list[dict[str, Any]] = []
    for item in pages_raw:
        page_no = int(item["page"])
        gaps = [str(g) for g in (item.get("gaps") or [])]
        for gap in doc_gaps:
            if gap not in gaps:
                gaps.append(gap)
        page_span = [int(p) for p in (item.get("page_span") or [page_no])]
        page_verified = bool(item.get("page_verified"))
        if page_no <= 0 and "physical_page_unverified" not in gaps:
            gaps.append("physical_page_unverified")
            page_verified = False
        item_rows = []
        for row in item.get("items") or []:
            row_gaps = [str(g) for g in (row.get("gaps") or [])]
            for gap in doc_gaps:
                if gap not in row_gaps:
                    row_gaps.append(gap)
            item_rows.append(
                {
                    "text": str(row.get("text") or ""),
                    "gaps": row_gaps,
                    "page_span": [int(p) for p in (row.get("page_span") or [page_no])],
                    "page_verified": bool(row.get("page_verified")),
                }
            )
        pages.append(
            {
                "case_id": case_id,
                "doc_id": doc_id,
                "source_hash": source_hash,
                "page": page_no,
                "page_span": page_span,
                "page_verified": page_verified,
                "text": str(item["text"]),
                "items": item_rows,
                "extraction_method": "docling",
                "section": None,
                "figure_id": None,
                "gaps": gaps,
                "source_path": relative_path.replace("\\", "/"),
                "docling_version": payload.get("docling_version"),
                "parser_attempts": attempts,
            }
        )
    return pages


def load_document_pages(
    workspace: Path,
    relative_path: str,
    *,
    case_id: str,
    doc_id: str,
    parser: str = PARSER_AUTO,
) -> list[dict[str, Any]]:
    """Load one document through the resolved backend."""
    from antenna_agent.rag import documents

    suffix = Path(relative_path).suffix
    backend = resolve_backend(parser, suffix=suffix)
    if backend == "plaintext":
        return documents.load_text_pages(
            workspace, relative_path, case_id=case_id, doc_id=doc_id
        )
    if backend == "pypdf":
        return documents.load_pdf_pages(
            workspace, relative_path, case_id=case_id, doc_id=doc_id
        )
    if backend == "docling":
        return _load_with_docling(
            workspace, relative_path, case_id=case_id, doc_id=doc_id
        )
    status = backend_status().get(backend, {})
    raise ParserUnavailable(
        f"parser {backend!r} is not available in this build "
        f"(installed={status.get('installed')}, implemented={status.get('implemented')}). "
        "Install the library and add an adapter in antenna_agent.rag.parsers that "
        "returns pages with text/page/extraction_method/gaps. "
        "The default pypdf path is unaffected."
    )


def inspect_document(
    workspace: Path,
    relative_path: str,
    *,
    case_id: str = "inspect",
    doc_id: str = "inspect",
    parser: str = PARSER_AUTO,
) -> dict[str, Any]:
    """Measure what an extractor actually recovered from one file.

    Answers "how much text did we lose before chunking" without building an
    index: per-page character counts, empty pages, and image-related gaps.
    """
    path = resolve_under_workspace(workspace, relative_path)
    if not path.is_file():
        return {"ok": False, "error": f"source missing: {relative_path}"}
    backend_requested = parser
    suffix = Path(relative_path).suffix
    concrete = resolve_backend(parser, suffix=suffix)
    pages = load_document_pages(
        workspace, relative_path, case_id=case_id, doc_id=doc_id, parser=parser
    )
    chars = [len(str(p.get("text") or "")) for p in pages]
    empty = [int(p["page"]) for p, n in zip(pages, chars) if n == 0 and int(p["page"]) > 0]
    method = pages[0].get("extraction_method") if pages else concrete
    # pages_with_images is a pypdf-specific signal (image_size_unparsed gap).
    if method == "docling":
        pages_with_images: list[int] | None = None
        images_status = "unsupported"
        images_note = (
            "docling does not emit pypdf's image_size_unparsed gap; "
            "pages_with_images is unknown/unsupported for this backend"
        )
    else:
        pages_with_images = [
            int(p["page"])
            for p in pages
            if "image_size_unparsed" in (p.get("gaps") or [])
        ]
        images_status = "pypdf_gap"
        images_note = (
            "pages_with_images lists pages with image_size_unparsed gaps; "
            "empty means no such gap, not proof that figures are absent"
        )
    unverified_pages = [int(p["page"]) for p in pages if int(p["page"]) <= 0]
    uncertain = [
        {
            "page": int(p["page"]),
            "page_span": p.get("page_span"),
            "page_verified": p.get("page_verified"),
        }
        for p in pages
        if not p.get("page_verified", True) or int(p["page"]) <= 0
    ]
    return {
        "ok": True,
        "source": relative_path.replace("\\", "/"),
        "source_bytes": path.stat().st_size,
        "backend": method,
        "backend_requested": backend_requested,
        "pages": len([p for p in pages if int(p["page"]) > 0]),
        "chars_total": sum(chars),
        "chars_per_page": chars,
        "empty_pages": empty,
        "pages_with_images": pages_with_images,
        "images_status": images_status,
        "images_note": images_note,
        "unverified_page_buckets": unverified_pages,
        "uncertain_page_records": uncertain,
        "chars_mean": round(sum(chars) / len(chars), 1) if chars else 0.0,
        "backends": backend_status(),
        "note": (
            "empty_pages > 0 usually means a scanned page or a failed extraction; "
            "pages_with_images is backend-dependent (see images_status). "
            "This measures extraction only - it is not a retrieval-quality score."
        ),
    }
