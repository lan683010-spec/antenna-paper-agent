"""Strict budget validators and HTTP attempt accounting helpers."""

from __future__ import annotations

import math
from typing import Any


class BudgetError(ValueError):
    pass


def require_positive_int(value: Any, *, name: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetError(f"{name} must be an int (bool not allowed), got {type(value).__name__}")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise BudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


def require_positive_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BudgetError(f"{name} must be a finite number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise BudgetError(f"{name} must be a finite positive number, got {value!r}")
    return number


def coalesce_budget(value: Any, default: int, *, name: str) -> int:
    """Use default only when value is None; never treat 0 as missing."""
    if value is None:
        return require_positive_int(default, name=name)
    return require_positive_int(value, name=name)
