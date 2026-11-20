"""Strict JSON helpers (duplicate-key rejection, structured load errors)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonLoadError(ValueError):
    """Invalid UTF-8, malformed JSON, or duplicate object keys."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JsonLoadError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise JsonLoadError(f"unable to read file: {path}: {exc}") from exc

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JsonLoadError(f"invalid UTF-8: {path}: {exc}") from exc

    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except JsonLoadError:
        raise
    except json.JSONDecodeError as exc:
        raise JsonLoadError(f"invalid JSON: {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise JsonLoadError("JSON root must be an object")
    return data


def dumps_report(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
