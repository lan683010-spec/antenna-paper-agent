"""Minimal JSON-Schema subset validator for tool arguments (no extra dependency)."""

from __future__ import annotations

from typing import Any


class SchemaValidationError(ValueError):
    def __init__(self, message: str, *, path: str = "$") -> None:
        super().__init__(f"{path}: {message}")
        self.path = path
        self.message = message


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (isinstance(value, (int, float)) and not isinstance(value, bool))
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return False


def validate_against_schema(value: Any, schema: dict[str, Any], *, path: str = "$") -> Any:
    """Validate ``value`` against a small JSON Schema subset used by tool definitions."""
    if "enum" in schema:
        if value not in schema["enum"]:
            raise SchemaValidationError(
                f"value {value!r} not in enum {schema['enum']!r}", path=path
            )

    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, t) for t in types):
            raise SchemaValidationError(
                f"expected type {expected!r}, got {_type_name(value)}", path=path
            )

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise SchemaValidationError(
                f"string shorter than minLength {schema['minLength']}", path=path
            )
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise SchemaValidationError(
                f"string longer than maxLength {schema['maxLength']}", path=path
            )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaValidationError(
                f"value {value} below minimum {schema['minimum']}", path=path
            )
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaValidationError(
                f"value {value} above maximum {schema['maximum']}", path=path
            )

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        for i, item in enumerate(value):
            validate_against_schema(item, item_schema, path=f"{path}[{i}]")

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in value:
                raise SchemaValidationError(f"missing required property {key!r}", path=path)
        additional = schema.get("additionalProperties", True)
        for key, child in value.items():
            if key in props:
                validate_against_schema(child, props[key], path=f"{path}.{key}")
            elif additional is False:
                raise SchemaValidationError(
                    f"additional property {key!r} is not allowed", path=path
                )
            elif isinstance(additional, dict):
                validate_against_schema(child, additional, path=f"{path}.{key}")

    return value


def tool_parameters_schema(tool_schemas: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for entry in tool_schemas:
        fn = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(fn, dict) and fn.get("name") == name:
            params = fn.get("parameters")
            if isinstance(params, dict):
                return params
            raise SchemaValidationError(f"tool {name!r} missing parameters schema")
    raise SchemaValidationError(f"unknown tool {name!r}")
