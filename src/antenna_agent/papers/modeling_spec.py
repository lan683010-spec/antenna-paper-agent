"""Paper modeling contract; structural validity is not physical verification.

All helpers are pure. Unknown quantities use null, never fabricated zeroes.
Conflicting evidence is retained in ``unknowns`` for downstream review.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any

MODELING_SPEC_SCHEMA = "paper_modeling_spec_v1"
ALLOWED_PROVENANCES = frozenset({"paper_explicit", "derived", "engineering_assumption", "unknown"})
LENGTH_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 0.001, "µm": 0.001, "mil": 0.0254, "in": 25.4}
EXTENSION_UNITS = frozenset({"ohm", "kohm", "nH", "uH", "pF", "fF", "1/mm", "1/m", "deg", "dimensionless"})
REQUIRED_KEYS = frozenset({
    "schema_version", "case_id", "source_pdf", "source_sha256", "extractor",
    "antenna_type", "frequency_band_ghz", "target_metrics", "stackup",
    "parameters", "topology_notes", "unknowns", "raw_vision_tables",
})
REQUIRED_METRICS = frozenset({"element_s11_band_ghz", "element_s11_threshold_db",
    "element_isolation_db", "element_gain_dbi", "array_size",
    "array_active_s11_band_ghz", "array_scan_range_deg"})


def _number(value: Any) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def normalize_length_mm(value: float, unit: str) -> float:
    """Convert a finite length to mm without rounding or accepting implicit units."""
    if not _number(value):
        raise ValueError("Length must be a finite number")
    if not isinstance(unit, str) or unit not in LENGTH_UNITS:
        raise ValueError("Unsupported length unit")
    result = value * LENGTH_UNITS[unit]
    if not math.isfinite(result):
        raise ValueError("Normalized length must be finite")
    return result


def validate_modeling_spec(spec: dict) -> dict:
    """Validate shape, provenance, units and numerical domain; never verify claims.

    Parameter units are lengths. Other quantities belong in the explicitly
    unit-suffixed frequency/metrics/stackup fields. Additional evidence fields
    are allowed. Null values are retained with warnings; builders must gate them.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(spec, dict):
        return {"ok": False, "errors": ["spec must be an object"], "warnings": []}

    def require(obj: dict, keys: set | frozenset, path: str) -> None:
        for key in sorted(keys - obj.keys()):
            errors.append(f"{path}.{key}: required")

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, float) and not math.isfinite(obj):
            errors.append(f"{path}: non-finite number")
        elif isinstance(obj, dict):
            if "provenance" in obj:
                provenance = obj["provenance"]
                if not isinstance(provenance, str) or provenance not in ALLOWED_PROVENANCES:
                    errors.append(f"{path}: invalid provenance")
                if provenance == "paper_explicit" and not (isinstance(obj.get("source_ref"), str) and obj["source_ref"].strip()):
                    errors.append(f"{path}: paper_explicit requires source_ref")
            if "unit" in obj:
                extended = path.startswith((
                    "spec.curve_equations",
                    "spec.curve_definitions",
                    "spec.lumped_elements",
                    "spec.raw_vision_tables",
                ))
                allowed_units = EXTENSION_UNITS | LENGTH_UNITS.keys() if extended else LENGTH_UNITS
                if not isinstance(obj["unit"], str) or obj["unit"] not in allowed_units:
                    errors.append(f"{path}: invalid {'extended' if extended else 'length'} unit")
            for key, value in obj.items():
                if not isinstance(key, str):
                    errors.append(f"{path}: object keys must be strings")
                    continue
                if "thickness" in key.lower() and value is not None and not isinstance(value, dict):
                    if not _number(value) or value <= 0:
                        errors.append(f"{path}.{key}: thickness must be positive")
                walk(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                walk(value, f"{path}[{i}]")
        elif obj is not None and not isinstance(obj, (str, bool, int, float)):
            errors.append(f"{path}: not a JSON value")

    require(spec, REQUIRED_KEYS, "spec")
    walk(spec, "spec")
    if spec.get("schema_version") != MODELING_SPEC_SCHEMA:
        errors.append("schema_version: unsupported schema")
    for name in ("case_id", "source_pdf", "antenna_type"):
        if not isinstance(spec.get(name), str) or not spec[name].strip():
            errors.append(f"{name}: nonempty string required")
    if not isinstance(spec.get("source_sha256"), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", spec["source_sha256"]):
        errors.append("source_sha256: 64 hexadecimal characters required")
    for name in ("extractor", "frequency_band_ghz", "target_metrics", "parameters", "topology_notes"):
        if not isinstance(spec.get(name), dict):
            errors.append(f"{name}: object required")
    for name in ("stackup", "unknowns", "raw_vision_tables"):
        if not isinstance(spec.get(name), list):
            errors.append(f"{name}: array required")
    extractor = spec.get("extractor")
    if isinstance(extractor, dict):
        require(extractor, {"backend", "provider", "model", "base_url", "pages_rendered", "dpi"}, "extractor")
        if extractor.get("backend") != "openai_compatible_vision":
            errors.append("extractor.backend: unsupported backend")
        for key in ("provider", "model", "base_url"):
            if not isinstance(extractor.get(key), str) or not extractor[key].strip():
                errors.append(f"extractor.{key}: nonempty string required")
        pages = extractor.get("pages_rendered")
        if not isinstance(pages, list) or not pages or any(type(p) is not int or p < 1 for p in pages):
            errors.append("extractor.pages_rendered: nonempty one-based integer pages required")
        if not _number(extractor.get("dpi")) or extractor["dpi"] < 250:
            errors.append("extractor.dpi: at least 250 required")
    band = spec.get("frequency_band_ghz")
    if isinstance(band, dict):
        require(band, {"f_min", "f_max", "f0", "provenance", "source_ref"}, "frequency_band_ghz")
        for key in ("f_min", "f_max", "f0"):
            value = band.get(key)
            if value is None:
                warnings.append(f"frequency_band_ghz.{key}: unknown")
            elif not _number(value) or value <= 0:
                errors.append(f"frequency_band_ghz.{key}: positive GHz value required")
        lo, hi = band.get("f_min"), band.get("f_max")
        if _number(lo) and _number(hi) and lo >= hi:
            errors.append("frequency_band_ghz: f_min must be below f_max")
    metrics = spec.get("target_metrics")
    if isinstance(metrics, dict):
        require(metrics, REQUIRED_METRICS, "target_metrics")
        for key in REQUIRED_METRICS:
            value = metrics.get(key)
            if value is None:
                warnings.append(f"target_metrics.{key}: unknown")
            elif key == "array_size":
                if not isinstance(value, str) or not value.strip():
                    errors.append("target_metrics.array_size: string or null required")
            elif key in {"element_s11_band_ghz", "array_active_s11_band_ghz", "element_gain_dbi"}:
                if not isinstance(value, list) or len(value) != 2 or not all(_number(x) for x in value):
                    errors.append(f"target_metrics.{key}: two finite numbers required")
                elif key.endswith("band_ghz") and not (0 < value[0] < value[1]):
                    errors.append(f"target_metrics.{key}: increasing positive GHz band required")
            elif not _number(value):
                errors.append(f"target_metrics.{key}: finite number or null required")
    stackup = spec.get("stackup")
    if isinstance(stackup, list):
        orders, ids = [], []
        for i, layer in enumerate(stackup):
            path = f"stackup[{i}]"
            if not isinstance(layer, dict):
                errors.append(f"{path}: object required")
                continue
            require(layer, {"layer_id", "order_bottom_to_top", "material", "permittivity", "loss_tangent", "thickness_mm", "role", "provenance", "source_ref"}, path)
            for key in ("layer_id", "material", "role"):
                if not isinstance(layer.get(key), str) or not layer[key].strip():
                    errors.append(f"{path}.{key}: nonempty string required")
            ids.append(layer.get("layer_id"))
            orders.append(layer.get("order_bottom_to_top"))
            for key in ("thickness_mm", "permittivity", "loss_tangent"):
                value = layer.get(key)
                if value is None:
                    warnings.append(f"{path}.{key}: unknown")
                elif not _number(value) or value < 0 or (key != "loss_tangent" and value == 0):
                    errors.append(f"{path}.{key}: invalid physical value")
        if orders != list(range(1, len(stackup) + 1)) or any(type(x) is not int for x in orders):
            errors.append("stackup: list must be ordered bottom-to-top with contiguous integer orders starting at 1")
        if len({str(x) for x in ids}) != len(ids):
            errors.append("stackup: duplicate layer_id")
        if not stackup:
            warnings.append("stackup: no layers extracted")
    parameters = spec.get("parameters")
    if isinstance(parameters, dict):
        for symbol, param in parameters.items():
            path = f"parameters.{symbol}"
            if not isinstance(param, dict):
                errors.append(f"{path}: object required")
                continue
            require(param, {"value", "unit", "description", "provenance", "source_ref"}, path)
            if not isinstance(param.get("description"), str) or not param["description"].strip():
                errors.append(f"{path}: geometric description required")
            value = param.get("value")
            if value is None:
                warnings.append(f"{path}: unknown value")
                if param.get("provenance") != "unknown":
                    errors.append(f"{path}: null value requires unknown provenance")
            elif not _number(value):
                errors.append(f"{path}: finite numeric value required")
            elif (re.fullmatch(r"h\d*", str(symbol)) or "thickness" in str(param.get("description", "")).lower()) and value <= 0:
                errors.append(f"{path}: thickness must be positive")
    notes = spec.get("topology_notes")
    if isinstance(notes, dict):
        require(notes, {"radiator", "feed", "vias", "blindness_mitigation", "coordinate_conventions"}, "topology_notes")
        for key, value in notes.items():
            if not isinstance(value, str):
                errors.append(f"topology_notes.{key}: string required")
    if spec.get("unknowns"):
        warnings.append("unknowns: unresolved evidence exists; schema validity is not model readiness")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def merge_text_and_vision_specs(text_spec: dict, vision_spec: dict, *, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> dict:
    """Merge evidence without mutating inputs or silently replacing disagreements.

    The first observation remains selected. Every differing observation (including
    normalized numeric conflicts) is retained under unknowns with its full path.
    Consumers MUST resolve these before building. Missing fields are filled;
    differing layer lists are compared by layer_id, never by positional zip.
    """
    for key in ("case_id", "source_sha256", "source_pdf"):
        if text_spec.get(key) and vision_spec.get(key) and text_spec[key] != vision_spec[key]:
            raise ValueError(f"Cannot merge different {key}")
    conflicts: list[dict] = []

    def merge(left: Any, right: Any, path: str) -> Any:
        if left == right:
            return copy.deepcopy(left)
        if isinstance(left, dict) and isinstance(right, dict):
            if {"value", "unit"} <= left.keys() and {"value", "unit"} <= right.keys():
                equivalent = False
                try:
                    equivalent = math.isclose(normalize_length_mm(left["value"], left["unit"]), normalize_length_mm(right["value"], right["unit"]), rel_tol=rel_tol, abs_tol=abs_tol)
                except ValueError:
                    pass
                result = copy.deepcopy(left)
                result.setdefault("observations", []).append(copy.deepcopy(right))
                if not equivalent:
                    conflicts.append({"kind": "numeric_conflict", "path": path, "text": copy.deepcopy(left), "vision": copy.deepcopy(right), "resolution": "unresolved; first observation retained"})
                elif left.get("description") != right.get("description"):
                    conflicts.append({"kind": "geometry_review", "path": path, "text": copy.deepcopy(left), "vision": copy.deepcopy(right)})
                return result
            result = copy.deepcopy(left)
            for key, value in right.items():
                result[key] = merge(result[key], value, f"{path}.{key}" if path else key) if key in result else copy.deepcopy(value)
            return result
        if isinstance(left, list) and isinstance(right, list):
            if path == "stackup":
                if not all(isinstance(x, dict) and isinstance(x.get("layer_id"), str) for x in left + right):
                    raise ValueError("Stackup merge requires layer_id")
                result = copy.deepcopy(left)
                for layer in right:
                    match = next((i for i, old in enumerate(result) if old["layer_id"] == layer["layer_id"]), None)
                    if match is None:
                        result.append(copy.deepcopy(layer))
                    else:
                        result[match] = merge(result[match], layer, f"stackup.{layer['layer_id']}")
                return result
            if path in {"unknowns", "raw_vision_tables"}:
                return copy.deepcopy(left + [x for x in right if x not in left])
        if _number(left) and _number(right) and math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol):
            return copy.deepcopy(left)
        conflicts.append({"kind": "numeric_conflict" if _number(left) and _number(right) else "evidence_conflict", "path": path, "text": copy.deepcopy(left), "vision": copy.deepcopy(right), "resolution": "unresolved; first observation retained"})
        return copy.deepcopy(left)

    result = merge(text_spec, vision_spec, "")
    result.setdefault("unknowns", []).extend(conflicts)
    return result
