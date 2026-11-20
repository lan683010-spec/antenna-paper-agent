"""Shared report serialization and exclusive/safe file creation."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from antenna_agent.json_util import dumps_report
from antenna_agent.paths import PathSafetyError, resolve_under_workspace


def emit_stdout_json(report: dict[str, Any]) -> None:
    """Write JSON report as UTF-8 bytes to stdout (locale-independent)."""
    payload = dumps_report(report).encode("utf-8")
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(payload)
        buffer.flush()
        return
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="strict")
        except (OSError, ValueError, AttributeError):
            pass
    sys.stdout.write(payload.decode("utf-8"))
    sys.stdout.flush()


def write_new_bytes(path: Path, payload: bytes) -> None:
    """Exclusively create a new file; never overwrite an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise PathSafetyError(
            f"refusing to overwrite existing file: {path}"
        ) from exc
    except OSError as exc:
        raise PathSafetyError(
            f"unable to create file: {path}: {exc}"
        ) from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    except OSError as exc:
        raise PathSafetyError(f"unable to write file: {path}: {exc}") from exc


def write_new_report_file(path: Path, report: dict[str, Any]) -> None:
    """Exclusively create a new UTF-8 JSON report file."""
    write_new_bytes(path, dumps_report(report).encode("utf-8"))


def write_new_text_file(path: Path, text: str) -> None:
    write_new_bytes(path, text.encode("utf-8"))


def write_new_json_file(path: Path, data: Any) -> None:
    write_new_text_file(
        path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def write_new_file_in(workspace: Path, rel: str, payload: bytes) -> Path:
    path = resolve_under_workspace(workspace, rel)
    write_new_bytes(path, payload)
    return path


def write_new_text_in(workspace: Path, rel: str, text: str) -> Path:
    return write_new_file_in(workspace, rel, text.encode("utf-8"))


def write_new_json_in(workspace: Path, rel: str, data: Any) -> Path:
    return write_new_text_in(
        workspace,
        rel,
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def replace_owned_pointer_in(
    workspace: Path,
    rel: str,
    data: dict[str, Any],
    *,
    owner_key: str,
    expect_identity: dict[str, Any] | None = None,
) -> Path:
    path = resolve_under_workspace(workspace, rel)
    replace_owned_pointer_file(
        path,
        data,
        owner_key=owner_key,
        expect_identity=expect_identity,
    )
    return path


def refuse_registered_inputs(output: Path, *inputs: Path) -> None:
    """Refuse writing onto any registered input path (missing inputs included)."""
    out_resolved = output.resolve()
    for item in inputs:
        try:
            item_resolved = item.resolve()
        except OSError as exc:
            raise PathSafetyError(f"unable to inspect input path: {item}") from exc
        if out_resolved == item_resolved:
            raise PathSafetyError(
                f"refusing to overwrite registered input path as output: {item}"
            )
        try:
            if item.exists() and output.exists() and output.samefile(item):
                raise PathSafetyError(
                    f"refusing to overwrite registered input path as output: {item}"
                )
        except OSError:
            continue


def _assert_pointer_identity(
    existing: dict[str, Any],
    *,
    owner_key: str,
    expect: dict[str, Any] | None,
) -> None:
    if existing.get("owner") != owner_key:
        raise PathSafetyError("refusing to replace foreign pointer file: owner mismatch")
    if expect is None:
        return
    for key, value in expect.items():
        if key not in existing:
            raise PathSafetyError(
                f"refusing legacy pointer lacking identity field {key!r}; "
                "rebuild/migrate the pointer with full case_id and storage namespace "
                "rather than guessing ownership"
            )
        if existing[key] != value:
            raise PathSafetyError(
                f"refusing to replace pointer with mismatched {key}: "
                f"existing={existing[key]!r} expected={value!r}"
            )


def replace_owned_pointer_file(
    path: Path,
    data: dict[str, Any],
    *,
    owner_key: str,
    expect_identity: dict[str, Any] | None = None,
) -> None:
    """Atomically replace a pointer after owner + full identity checks.

    Temporary files are uniquely and exclusively created for this call. Seeing
    another ``.tmp-*`` sibling must never cause deletion of that sibling.
    Failure cleans only this call's temp file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PathSafetyError(
                f"refusing to replace non-application pointer file: {path}"
            ) from exc
        if not isinstance(existing, dict):
            raise PathSafetyError(
                f"refusing to replace non-object pointer file: {path}"
            )
        _assert_pointer_identity(existing, owner_key=owner_key, expect=expect_identity)

    tmp: Path | None = None
    for _ in range(8):
        candidate = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
        try:
            write_new_json_file(candidate, data)
            tmp = candidate
            break
        except PathSafetyError:
            continue
    if tmp is None:
        raise PathSafetyError(f"unable to create exclusive pointer temp file near {path}")
    try:
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None and tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class ExclusiveFileLock:
    """Single-writer lock via O_EXCL lock file (same-case concurrent writers refuse)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        try:
            self._fd = os.open(self.path, flags, 0o644)
        except FileExistsError as exc:
            raise PathSafetyError(
                f"another writer holds the case index lock: {self.path}; "
                "single-writer only for this case/storage namespace"
            ) from exc
        os.write(self._fd, f"pid={os.getpid()}\n".encode("utf-8"))

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        try:
            if self.path.exists():
                self.path.unlink()
        except OSError:
            pass

    def __enter__(self) -> ExclusiveFileLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
