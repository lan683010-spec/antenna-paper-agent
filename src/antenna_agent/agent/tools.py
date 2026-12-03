"""Whitelisted retrieval tools; case/path identity is program-injected."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from antenna_agent.agent.schema_validate import (
    SchemaValidationError,
    tool_parameters_schema,
    validate_against_schema,
)
from antenna_agent.rag.documents import load_chunks_json, current_pointer_relative
from antenna_agent.rag.generate import build_context_blocks, verify_citations
from antenna_agent.rag.keyword import keyword_search
from antenna_agent.paths import resolve_under_workspace


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Retrieve evidence chunks inside the trusted case_id only; "
                "does not search other cases or skip vector policy gates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "method": {"type": "string", "enum": ["keyword", "vector", "hybrid"]},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_answer",
            "description": "Finish with an answer and citations drawn from retrieved evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "evidence_id": {"type": "string", "minLength": 1},
                                "page": {"type": "integer"},
                                "case_id": {"type": "string"},
                                "doc_id": {"type": "string"},
                            },
                            "required": ["evidence_id"],
                            "additionalProperties": False,
                        },
                    },
                    "answer_status": {
                        "type": "string",
                        "enum": ["answered", "conflict_reported", "needs_evidence", "abstained"],
                    },
                },
                "required": ["answer", "citations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_needs_evidence",
            "description": "Stop because evidence is insufficient.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "minLength": 1}},
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_case",
            "description": (
                "Read trusted case-local artifacts (sources or prior reports) for this case_id only; "
                "does not open HFSS, invent evidence, or leave the case."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "parameter_evidence",
                            "hfss_readonly",
                            "geometry_mapping",
                            "modeling_spec",
                            "sources",
                        ],
                    },
                    "report_rel": {
                        "type": "string",
                        "description": (
                            "Optional workspace-relative report path "
                            "(hfss_readonly / geometry_mapping)"
                        ),
                    },
                },
                "required": ["kind"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_structured_proposal",
            "description": (
                "Submit a structured experiment/modeling proposal for this case. "
                "Validated deterministically; does not authorize HFSS Analyze."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variants": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "parameters": {"type": "object"},
                            },
                            "required": ["id"],
                            "additionalProperties": True,
                        },
                    },
                    "modeling_plan": {"type": "object"},
                    "notes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "target_metric": {"type": "string"},
                    "selected_variant_id": {"type": "string"},
                    "refuse_authorize_solve": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate",
            "description": (
                "Validate modeling or RunBundle artifacts for this case. "
                "Does not create HFSS geometry or authorize Analyze."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["dipole_plan", "run_bundle"],
                    },
                    "config_rel": {"type": "string"},
                    "bundle_rel": {"type": "string"},
                    "run_live_readonly": {"type": "boolean"},
                },
                "required": ["kind"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dry_run_modeling_build",
            "description": (
                "Dry-run the constrained ModelingPlan executor for EngineeringDemo. "
                "Never creates geometry or solves."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "config_rel": {"type": "string"},
                    "output_rel": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route_knowledge",
            "description": (
                "Route a question to case/shared knowledge (mode='route'), query the derived "
                "SQLite FTS5 catalog & RF substrate datasheets (mode='catalog'), or run a "
                "policy-gated external web/academic search (mode='web', requires allow_web_search). "
                "Does not enlarge library access or execute retrieved code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "mode": {"type": "string", "enum": ["route", "catalog", "web"]},
                    "role": {"type": "string"},
                    "aedt_version": {"type": "string"},
                    "material_name": {"type": "string"},
                    "freq_ghz": {"type": "number"},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "ddg", "academic", "tavily", "brave", "serper", "deepseek_search"],
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 15},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_whitelisted_formula",
            "description": (
                "Run a whitelisted engineering estimator (e.g. free_space_wavelength). "
                "Never eval retrieved text; results are theory_estimate, not paper_explicit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "formula_id": {"type": "string"},
                    "frequency": {"type": "number"},
                    "frequency_unit": {"type": "string"},
                    "length_unit": {"type": "string"},
                    "velocity_factor": {"type": "number"},
                    "er": {"type": "number"},
                    "substrate_height_mm": {"type": "number"},
                    "max_scan_deg": {"type": "number"},
                },
                "required": ["formula_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_evidence_plan",
            "description": (
                "Build an evidence-backed modeling suggestion and field provenance. "
                "Does not create HFSS files or solve. Unknown fields stay unknown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "minLength": 1},
                    "mode": {
                        "type": "string",
                        "enum": ["plan", "suggestion"],
                    },
                    "design_name": {"type": "string"},
                    "length_unit": {"type": "string"},
                    "missing": {"type": "array", "items": {"type": "string"}},
                    "evidence_report_rel": {"type": "string"},
                    "geometry_map_rel": {"type": "string"},
                    "dipole_config_rel": {"type": "string"},
                },
                "required": ["task"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare",
            "description": (
                "Prepare solve spec, RunBundle, or ExperimentPlan for this case. "
                "Does not authorize live Analyze or modify HFSS projects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["solve_spec", "run_bundle", "experiment_plan"],
                    },
                    "run_id": {"type": "string"},
                    "design_name": {"type": "string"},
                    "setup_name": {"type": "string"},
                    "port_order": {"type": "array", "items": {"type": "string"}},
                    "frequencies_ghz": {"type": "array", "items": {"type": "number"}},
                    "plan_hash": {"type": "string"},
                    "dependency_hash": {"type": "string"},
                    "mode": {"type": "string"},
                    "work_copy_rel": {"type": "string"},
                    "experiment_kind": {"type": "string"},
                    "bundle_hash": {"type": "string"},
                },
                "required": ["kind"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_solve_run",
            "description": "Query/reconcile a durable solve RunRecord. Never blindly resubmits.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_solve_data",
            "description": "Export S-parameter dataset for a succeeded scripted/replay run.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_metrics",
            "description": (
                "Compute S-parameter or far-field metrics from exported artifacts; "
                "pure math only, not a live HFSS pass claim."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["sparam", "farfield"]},
                    "sparam_rel": {"type": "string"},
                    "farfield_rel": {"type": "string"},
                    "metric": {"type": "string"},
                    "port": {"type": "string"},
                    "port_i": {"type": "string"},
                    "port_j": {"type": "string"},
                    "frequency": {"type": "number"},
                    "threshold_db": {"type": "number"},
                    "theta_deg": {"type": "number"},
                    "phi_deg": {"type": "number"},
                    "cut": {"type": "string"},
                    "array_factor_spec": {"type": "object"},
                },
                "required": ["kind", "metric"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": (
                "Compare metrics to TargetSpec (experiment report or verified run). "
                "Does not set ledger_verified or authorize Analyze."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["experiment", "verified"]},
                    "sparam_rel": {"type": "string"},
                    "run_id": {"type": "string"},
                    "metric": {"type": "string"},
                    "port": {"type": "string"},
                    "frequency": {"type": "number"},
                    "target_value_db": {"type": "number"},
                    "tolerance_db": {"type": "number"},
                    "candidate_id": {"type": "string"},
                },
                "required": ["kind"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_run",
            "description": (
                "Readonly inspect of one solve RunRecord + export identity. "
                "Never triggers solve, cancel, or delete."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "write_html": {"type": "boolean"},
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
]

# Retired tool names: validation + resume only; not exposed to the model.
LEGACY_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "keyword_search",
            "description": "Keyword retrieval inside the trusted case_id only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vector_search",
            "description": "Vector retrieval inside the trusted case_id only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_case_sources",
            "description": "List registered paper/source records for the trusted case only.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_parameter_evidence_report",
            "description": "Read the generated parameter evidence JSON for this case if present.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_hfss_readonly_report",
            "description": (
                "Read a previously written HFSS read-only check report for this case. "
                "Does not open HFSS or execute Python."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "report_rel": {
                        "type": "string",
                        "description": "Workspace-relative report path",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_geometry_mapping_report",
            "description": (
                "Read a previously written geometry/port mapping JSON for this case. "
                "Does not open HFSS."
            ),
            "parameters": {
                "type": "object",
                "properties": {"report_rel": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_modeling_plan",
            "description": "Draft a ModelingPlan from structured fields; does not create HFSS files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "design_name": {"type": "string"},
                    "length_unit": {"type": "string"},
                    "missing": {"type": "array", "items": {"type": "string"}},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_solve_spec",
            "description": (
                "Prepare a frozen SolveSpec/RunRecord (scripted by default). "
                "Does not Analyze or authorize live solve from model text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "design_name": {"type": "string"},
                    "setup_name": {"type": "string"},
                    "port_order": {"type": "array", "items": {"type": "string"}},
                    "frequencies_ghz": {"type": "array", "items": {"type": "number"}},
                    "plan_hash": {"type": "string"},
                    "dependency_hash": {"type": "string"},
                    "mode": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_run_bundle",
            "description": (
                "Build an auditable RunBundle / pre-exec checklist. "
                "Does not authorize Analyze; C01 gaps stay blocked."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "design_name": {"type": "string"},
                    "setup_name": {"type": "string"},
                    "port_order": {"type": "array", "items": {"type": "string"}},
                    "frequencies_ghz": {"type": "array", "items": {"type": "number"}},
                    "mode": {"type": "string"},
                    "work_copy_rel": {"type": "string"},
                    "plan_hash": {"type": "string"},
                    "dependency_hash": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_experiment_plan",
            "description": (
                "Build a proposed ExperimentPlan (one-parameter variants). "
                "Does not modify projects or authorize solve."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "bundle_hash": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_dipole_modeling_plan",
            "description": (
                "Build and validate the EngineeringDemo center-fed dipole plan from config. "
                "Does not create HFSS files."
            ),
            "parameters": {
                "type": "object",
                "properties": {"config_rel": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_run_bundle",
            "description": (
                "Layered RunBundle validation (schema/inputs/model/policy). "
                "analyze_authorized remains false this batch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bundle_rel": {"type": "string"},
                    "run_live_readonly": {"type": "boolean"},
                },
                "required": ["bundle_rel"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_sparam_metrics",
            "description": (
                "Compute reflection/coupling/bandwidth/active-reflection from an "
                "exported S-parameter JSON. Pure math; not a live pass claim."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sparam_rel": {"type": "string"},
                    "metric": {
                        "type": "string",
                        "enum": [
                            "reflection_db",
                            "coupling_db",
                            "bandwidth_intervals_db",
                            "active_reflection_db",
                            "scan_loss",
                        ],
                    },
                    "port": {"type": "string"},
                    "port_i": {"type": "string"},
                    "port_j": {"type": "string"},
                    "frequency": {"type": "number"},
                    "threshold_db": {"type": "number"},
                    "array_factor_spec": {"type": "object"},
                },
                "required": ["metric"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_farfield_metrics",
            "description": (
                "Compute realized gain / directivity / pattern / scan loss from a "
                "registered far-field export JSON or array-factor spec. Refuses invented zeros."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "farfield_rel": {"type": "string"},
                    "metric": {
                        "type": "string",
                        "enum": [
                            "realized_gain_dbi",
                            "directivity_dbi",
                            "radiation_pattern",
                            "scan_loss",
                        ],
                    },
                    "theta_deg": {"type": "number"},
                    "phi_deg": {"type": "number"},
                    "cut": {"type": "string"},
                    "array_factor_spec": {"type": "object"},
                },
                "required": ["metric"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_experiment_report",
            "description": (
                "Compare a metric result to a TargetSpec and write JSON/Chinese reports. "
                "Does not delete originals; keep_top_k is selection-index only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sparam_rel": {"type": "string"},
                    "metric": {"type": "string"},
                    "port": {"type": "string"},
                    "frequency": {"type": "number"},
                    "target_value_db": {"type": "number"},
                    "tolerance_db": {"type": "number"},
                    "candidate_id": {"type": "string"},
                },
                "required": ["sparam_rel", "metric", "port", "frequency"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_verified_run",
            "description": (
                "Official service: run_id → ledger RunRecord → export hash → "
                "metrics → compare. Caller cannot set ledger_verified."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "metric": {"type": "string"},
                    "port": {"type": "string"},
                    "frequency": {"type": "number"},
                    "target_value_db": {"type": "number"},
                    "tolerance_db": {"type": "number"},
                    "candidate_id": {"type": "string"},
                },
                "required": ["run_id", "metric"],
                "additionalProperties": False,
            },
        },
    },
]

ALLOWED_TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS} | {
    t["function"]["name"] for t in LEGACY_SCHEMAS
}

QA_READONLY_TOOL_NAMES = frozenset(
    {"search", "read_case", "route_knowledge", "finish_answer", "finish_needs_evidence"}
)


def select_tool_schemas(tool_profile: str = "full") -> list[dict[str, Any]]:
    if tool_profile == "full":
        return list(TOOL_SCHEMAS)
    if tool_profile == "qa_readonly":
        return [
            schema
            for schema in TOOL_SCHEMAS
            if schema["function"]["name"] in QA_READONLY_TOOL_NAMES
        ]
    raise ValueError(f"unknown tool_profile: {tool_profile!r}")


@dataclass
class ToolContext:
    workspace: Path
    case_id: str
    persist_rel: str = "indexes/chroma"
    chunks_json: str | None = None
    allow_vector: bool = True
    vector_search_fn: Callable[..., list] | None = None
    embedder: Any | None = None
    collection_name: str | None = None
    expected_identity_key: str | None = None
    # Trusted knowledge access — never taken from model tool arguments.
    knowledge_allow_shared: bool = False
    knowledge_allowed_libraries: tuple[str, ...] = ()
    knowledge_allowed_private_sources: tuple[str, ...] = ()
    knowledge_aedt_version: str | None = None
    knowledge_pyaedt_version: str | None = None
    knowledge_snapshot: dict[str, Any] | None = None
    knowledge_embedder: Any | None = None
    # Policy-gated online web search (default OFF; never model-elevated).
    allow_web_search: bool = False
    web_search_transport: Any | None = None


def _json_appears_truncated(text: str, exc: json.JSONDecodeError) -> bool:
    if exc.msg == "Extra data":
        return False
    if exc.msg.startswith("Unterminated string") or exc.pos >= len(text.rstrip()):
        return True
    stack: list[str] = []
    in_string = False
    escaped = False
    pairs = {"}": "{", "]": "["}
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]" and stack and stack[-1] == pairs[char]:
            stack.pop()
    return in_string or bool(stack)


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("tool arguments must be a JSON object string")
    text = raw.strip().lstrip("\ufeff").strip()
    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    candidates = [fenced.group(1).strip()] if fenced else [text]
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            if _json_appears_truncated(candidate, exc):
                raise ValueError(
                    "invalid tool arguments JSON: JSON appears truncated or malformed; "
                    "resend a shorter valid JSON object or call finish_answer concisely. "
                    f"({exc})"
                ) from exc
            raise ValueError(f"invalid tool arguments JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("tool arguments JSON must be an object")
        return data
    raise ValueError("invalid tool arguments JSON: unable to parse JSON object")


def validate_tool_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Enforce declared tool schema (types, ranges, enums, no extra fields)."""
    try:
        schema = tool_parameters_schema(TOOL_SCHEMAS, name)
    except SchemaValidationError:
        schema = tool_parameters_schema(LEGACY_SCHEMAS, name)
    try:
        validate_against_schema(arguments, schema)
    except SchemaValidationError as exc:
        raise ValueError(f"schema validation failed for {name}: {exc}") from exc
    return enforce_merged_branch_schema(name, arguments)


def _validate_against_legacy_tool(legacy_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    schema = tool_parameters_schema(LEGACY_SCHEMAS, legacy_name)
    try:
        validate_against_schema(arguments, schema)
    except SchemaValidationError as exc:
        raise ValueError(f"schema validation failed for {legacy_name}: {exc}") from exc
    return arguments


def _branch_payload_for_legacy(
    legacy_name: str,
    arguments: dict[str, Any],
    *,
    drop_keys: set[str],
    rename: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build legacy-branch args and reject merged-schema fields the branch never accepted."""
    schema = tool_parameters_schema(LEGACY_SCHEMAS, legacy_name)
    allowed = set(schema.get("properties") or {})
    rename = rename or {}
    allowed_inputs = allowed | set(rename.keys())
    for key in arguments:
        if key in drop_keys:
            continue
        if key not in allowed_inputs:
            raise ValueError(
                f"schema validation failed for {legacy_name}: "
                f"$.additional property {key!r} is not allowed"
            )
    branch_args: dict[str, Any] = {}
    for key, value in arguments.items():
        if key in drop_keys:
            continue
        out_key = rename.get(key, key)
        if out_key in allowed:
            branch_args[out_key] = value
    return _validate_against_legacy_tool(legacy_name, branch_args)


def enforce_merged_branch_schema(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Re-validate merged-tool arguments against the legacy branch schema."""
    if name == "read_case":
        if str(arguments["kind"]) == "modeling_spec":
            for key in arguments:
                if key != "kind":
                    raise ValueError(
                        "schema validation failed for read_case: "
                        f"$.additional property {key!r} is not allowed"
                    )
            return arguments
        routes = {
            "sources": "list_case_sources",
            "parameter_evidence": "read_parameter_evidence_report",
            "hfss_readonly": "read_hfss_readonly_report",
            "geometry_mapping": "read_geometry_mapping_report",
        }
        legacy = routes[str(arguments["kind"])]
        _branch_payload_for_legacy(legacy, arguments, drop_keys={"kind"})
    elif name == "prepare":
        pk = str(arguments["kind"])
        routes = {
            "solve_spec": "prepare_solve_spec",
            "run_bundle": "prepare_run_bundle",
            "experiment_plan": "prepare_experiment_plan",
        }
        legacy = routes[pk]
        if pk == "experiment_plan":
            _branch_payload_for_legacy(
                legacy,
                arguments,
                drop_keys={"kind"},
                rename={"experiment_kind": "kind"},
            )
        else:
            _branch_payload_for_legacy(legacy, arguments, drop_keys={"kind"})
    elif name == "validate":
        kind = str(arguments["kind"])
        legacy = (
            "validate_dipole_modeling_plan"
            if kind == "dipole_plan"
            else "validate_run_bundle"
        )
        _branch_payload_for_legacy(legacy, arguments, drop_keys={"kind"})
    elif name == "suggest_evidence_plan":
        mode = str(arguments.get("mode") or "suggestion")
        if mode == "plan":
            _branch_payload_for_legacy(
                "propose_modeling_plan",
                arguments,
                drop_keys={"task", "mode"},
            )
        else:
            for key in ("design_name", "length_unit", "missing"):
                if key in arguments:
                    raise ValueError(
                        "schema validation failed for suggest_evidence_plan: "
                        f"$.additional property {key!r} is not allowed"
                    )
    elif name == "compute_metrics":
        domain = str(arguments["kind"])
        legacy = (
            "compute_sparam_metrics" if domain == "sparam" else "compute_farfield_metrics"
        )
        _branch_payload_for_legacy(legacy, arguments, drop_keys={"kind"})
    elif name == "compare":
        ck = str(arguments["kind"])
        legacy = (
            "compare_experiment_report" if ck == "experiment" else "compare_verified_run"
        )
        _branch_payload_for_legacy(legacy, arguments, drop_keys={"kind"})
    return arguments


def _load_case_chunks(ctx: ToolContext):
    if ctx.chunks_json:
        path = resolve_under_workspace(ctx.workspace, ctx.chunks_json)
    else:
        pointer = resolve_under_workspace(ctx.workspace, current_pointer_relative(ctx.case_id))
        meta = json.loads(pointer.read_text(encoding="utf-8"))
        if meta.get("case_id") != ctx.case_id:
            raise PermissionError("chunk pointer case_id mismatch")
        path = resolve_under_workspace(ctx.workspace, meta["manifest_rel"])
    chunks = [c for c in load_chunks_json(path) if c.case_id == ctx.case_id]
    return chunks


def _exec_list_case_sources(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.papers.registry import load_case_source_manifest

    manifest = load_case_source_manifest(ctx.workspace, ctx.case_id)
    if manifest is None:
        return {
            "ok": True,
            "tool": tool_name,
            "sources": [],
            "note": "no case source manifest registered",
        }
    return {
        "ok": True,
        "tool": tool_name,
        "case_id": ctx.case_id,
        "sources": list(manifest.get("sources") or []),
    }


def _exec_read_parameter_evidence(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.papers.report import validate_parameter_evidence_report

    rel = f"reports/development/cases/{ctx.case_id}/parameter_evidence.json"
    path = resolve_under_workspace(ctx.workspace, rel)
    if not path.is_file():
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"parameter evidence report missing: {rel}",
            "error_type": "missing",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    if "case_id" not in data:
        return {
            "ok": False,
            "tool": tool_name,
            "error": "report missing required case_id",
            "error_type": "invalid",
        }
    if data.get("case_id") != ctx.case_id:
        return {
            "ok": False,
            "tool": tool_name,
            "error": "report case_id mismatch",
            "error_type": "permission",
        }
    validation = validate_parameter_evidence_report(ctx.workspace, data, case_id=ctx.case_id)
    if not validation["ok"]:
        return {
            "ok": False,
            "tool": tool_name,
            "error": "report failed source/version revalidation",
            "error_type": "stale_or_invalid",
            "validation": validation,
            "report_rel": rel,
        }
    # Only identities resolved against the current registered source may enter
    # the graph evidence registry. Never trust arbitrary ev: text in a message.
    from antenna_agent.modeling.dependency_resolve import _load_page_span_live

    ids: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "evidence_id" and isinstance(child, str):
                    ids.add(child)
                elif key == "evidence_ids" and isinstance(child, list):
                    ids.update(e for e in child if isinstance(e, str))
                else:
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(data.get("rows") or [])
    blocks = []
    for eid in sorted(ids):
        if not eid.startswith("ev:"):
            continue
        block, error = _load_page_span_live(ctx.workspace, eid, expected_case_id=ctx.case_id)
        if block is None:
            return {"ok": False, "tool": tool_name, "error_type": "invalid_evidence",
                    "error": error or "invalid page evidence identity", "report_rel": rel}
        block["text"] = block.get("excerpt") or ""
        blocks.append(block)
    return {
        "ok": True,
        "tool": tool_name,
        "report_rel": rel,
        "row_count": len(data.get("rows") or []),
        "declared_geometry_equivalence_verified": bool(data.get("geometry_equivalence_verified")),
        "declared_correction_verified": bool(data.get("correction_verified")),
        "geometry_equivalence_verified": False,
        "correction_verified": False,
        "validation": validation,
        "rows": data.get("rows") or [],
        "context_blocks": blocks,
        "doubt_issues": data.get("doubt_issues") or [],
    }


def _exec_read_modeling_spec(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.papers.modeling_spec import validate_modeling_spec

    candidates = [
        f"reports/development/cases/{ctx.case_id}/modeling_spec.json",
        f"cases/{ctx.case_id}/modeling_spec.json",
    ]
    for rel in candidates:
        path = resolve_under_workspace(ctx.workspace, rel)
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("case_id") != ctx.case_id:
            return {
                "ok": False,
                "tool": tool_name,
                "error": "modeling_spec case_id mismatch",
                "error_type": "permission",
                "report_rel": rel,
            }
        validation = validate_modeling_spec(data)
        if not validation["ok"]:
            return {
                "ok": False,
                "tool": tool_name,
                "error": "modeling_spec failed validation",
                "error_type": "invalid",
                "report_rel": rel,
                "validation": validation,
            }
        return {
            "ok": True,
            "tool": tool_name,
            "report_rel": rel,
            "modeling_spec": data,
            "validation": validation,
            "hfss_solved": False,
        }
    return {
        "ok": False,
        "tool": tool_name,
        "error": f"modeling_spec missing: {', '.join(candidates)}",
        "error_type": "missing",
        "candidates": candidates,
    }


def _exec_read_hfss_readonly(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    rel = str(
        arguments.get("report_rel")
        or f"reports/development/cases/{ctx.case_id}/hfss_readonly.json"
    )
    path = resolve_under_workspace(ctx.workspace, rel)
    if not path.is_file():
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"hfss readonly report missing: {rel}",
            "error_type": "missing",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "tool": tool_name,
        "report_rel": rel.replace("\\", "/"),
        "hfss_opened": bool(data.get("hfss_opened")),
        "hfss_solved": False,
        "read_completed": bool(data.get("read_completed")),
        "release": data.get("release"),
        "source_unchanged": data.get("source_unchanged"),
        "geometry_equivalence_verified": False,
        "report": data,
    }


def _exec_read_geometry_mapping(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    rel = str(
        arguments.get("report_rel")
        or f"reports/development/cases/{ctx.case_id}/geometry_mapping.json"
    )
    path = resolve_under_workspace(ctx.workspace, rel)
    if not path.is_file():
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"geometry mapping report missing: {rel}",
            "error_type": "missing",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "tool": tool_name,
        "report_rel": rel.replace("\\", "/"),
        "geometry_equivalence_verified": False,
        "hfss_solved": False,
        "port_count": data.get("port_count"),
        "gaps": data.get("gaps") or [],
        "report": data,
    }


def _exec_propose_modeling_plan(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.modeling.plan import build_modeling_plan

    plan = build_modeling_plan(
        case_id=ctx.case_id,
        design_name=arguments.get("design_name"),
        length_unit=str(arguments.get("length_unit") or "mm"),
        missing=list(arguments.get("missing") or ["geometry_not_specified"]),
    )
    return {
        "ok": True,
        "tool": tool_name,
        "plan": plan,
        "hfss_file_created": False,
        "hfss_solved": False,
    }


def _exec_validate_dipole_modeling_plan(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from pathlib import Path as _Path

    from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config

    rel = str(
        arguments.get("config_rel")
        or "config/examples/cases/EngineeringDemo/dipole_plan.json"
    )
    path = resolve_under_workspace(ctx.workspace, rel)
    if not path.is_file():
        pkg = _Path(__file__).resolve().parents[3] / rel
        path = pkg if pkg.is_file() else path
    if not path.is_file():
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"dipole config missing: {rel}",
            "error_type": "missing",
        }
    plan = build_center_fed_dipole_plan(load_dipole_config(path))
    return {
        "ok": bool(plan.get("validation", {}).get("executable")),
        "tool": tool_name,
        "plan": plan,
        "hfss_file_created": False,
        "hfss_solved": False,
    }


def _exec_prepare_solve_spec(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.solve.executor import prepare_solve_run, submit_solve_run

    mode = str(arguments.get("mode") or "scripted")
    if mode == "live":
        return {
            "ok": False,
            "tool": tool_name,
            "error": "model cannot request live solve; program authorization required",
            "error_type": "unauthorized",
            "solve_authorized": False,
        }
    prep = prepare_solve_run(
        ctx.workspace,
        case_id=ctx.case_id,
        run_id=arguments.get("run_id"),
        thread_id=getattr(ctx, "thread_id", None),
        plan_hash=arguments.get("plan_hash"),
        dependency_hash=arguments.get("dependency_hash"),
        design_name=arguments.get("design_name") or "ScriptedDesign",
        setup_name=arguments.get("setup_name") or "Setup1",
        port_order=list(arguments.get("port_order") or ["P1"]),
        frequencies_ghz=list(arguments.get("frequencies_ghz") or [10.0]),
        mode="scripted",
        solve_authorized=False,
    )
    if not prep.get("ok"):
        return {"ok": False, "tool": tool_name, **prep}
    submitted = submit_solve_run(
        ctx.workspace,
        case_id=ctx.case_id,
        run_id=str(prep["run_record"]["run_id"]),
    )
    return {
        "ok": bool(submitted.get("ok")),
        "tool": tool_name,
        "prepare": prep,
        "submit": submitted,
        "run_id": prep["run_record"]["run_id"],
        "solve_authorized": False,
        "hfss_solved": False,
    }


def _exec_prepare_run_bundle(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.solve.run_bundle import build_run_bundle, write_run_bundle

    mode = str(arguments.get("mode") or "scripted")
    if mode == "live":
        return {
            "ok": False,
            "tool": tool_name,
            "error": "model cannot prepare live RunBundle authorization",
            "analyze_authorized": False,
        }
    bundle = build_run_bundle(
        ctx.workspace,
        case_id=ctx.case_id,
        design_name=arguments.get("design_name"),
        setup_name=arguments.get("setup_name"),
        port_order=list(arguments["port_order"]) if arguments.get("port_order") is not None else None,
        frequencies_ghz=list(arguments["frequencies_ghz"])
        if arguments.get("frequencies_ghz") is not None
        else None,
        mode="scripted",
        work_copy_rel=arguments.get("work_copy_rel"),
        plan_hash=arguments.get("plan_hash"),
        dependency_hash=arguments.get("dependency_hash"),
    )
    rel = (
        f"reports/development/run_bundles/{ctx.case_id}/"
        f"run_bundle_{str(bundle.get('bundle_hash') or 'x')[:16]}.json"
    )
    try:
        written = write_run_bundle(ctx.workspace, bundle, rel=rel)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"{type(exc).__name__}: {exc}",
            "bundle_hash": bundle.get("bundle_hash"),
            "analyze_authorized": False,
            "gaps": bundle.get("gaps"),
            "hfss_solved": False,
        }
    return {
        "ok": bool(written.get("ok")),
        "tool": tool_name,
        "bundle_hash": bundle.get("bundle_hash"),
        "executable": bundle.get("executable"),
        "analyze_authorized": False,
        "gaps": bundle.get("gaps"),
        "rel": written.get("rel"),
        "hfss_solved": False,
    }


def _exec_prepare_experiment_plan(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.experiments.plan import (
        build_experiment_plan,
        c01_doubt_experiment_plan,
        demo_experiment_plan,
        write_experiment_plan,
    )

    kind = str(arguments.get("kind") or "demo")
    if kind == "c01_doubts":
        plan = c01_doubt_experiment_plan(ctx.workspace, bundle_hash=arguments.get("bundle_hash"))
    elif ctx.case_id == "EngineeringDemo" or kind == "demo":
        if ctx.case_id == "EngineeringDemo":
            plan = demo_experiment_plan(ctx.workspace, bundle_hash=arguments.get("bundle_hash"))
        else:
            plan = build_experiment_plan(
                case_id=ctx.case_id,
                baseline_bundle_hash=arguments.get("bundle_hash"),
                target_metric="reflection_db",
                target_frequency_ghz=10.0,
                mapped_parameters=[
                    {
                        "name": "length",
                        "mapping_confirmed": True,
                        "original_value": 1.0,
                        "candidate_values": [0.9, 1.1],
                        "unit": "mm",
                        "operation": "vary_mapped_scalar",
                        "source": "tool_context",
                    }
                ],
            )
    else:
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"unsupported kind {kind!r} for case {ctx.case_id}",
        }
    written = write_experiment_plan(ctx.workspace, plan)
    return {
        "ok": bool(written.get("ok")),
        "tool": tool_name,
        "plan_hash": plan.get("plan_hash"),
        "variants": len(plan.get("variants") or []),
        "authorize_solve": False,
        "rel": written.get("rel"),
        "hfss_solved": False,
    }


def _exec_validate_run_bundle(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.solve.preflight import validate_run_bundle
    from antenna_agent.solve.run_bundle import load_run_bundle

    rel = str(arguments.get("bundle_rel") or "")
    if not rel:
        return {"ok": False, "tool": tool_name, "error": "bundle_rel required"}
    try:
        bundle = load_run_bundle(ctx.workspace, rel)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"{type(exc).__name__}: {exc}",
            "analyze_authorized": False,
        }
    out = validate_run_bundle(
        ctx.workspace,
        bundle,
        run_live_readonly=bool(arguments.get("run_live_readonly")),
    )
    return {
        "ok": bool(out.get("ok")),
        "tool": tool_name,
        **out,
        "hfss_solved": False,
    }


def _exec_compute_sparam_metrics(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.metrics.indicators import (
        active_reflection_db,
        bandwidth_intervals_db,
        coupling_db,
        reflection_db,
    )
    from antenna_agent.metrics.sparam import load_sparam_dataset

    metric = str(arguments["metric"])
    if metric == "scan_loss":
        from antenna_agent.metrics.pattern import scan_loss_db

        af = arguments.get("array_factor_spec")
        if not isinstance(af, dict):
            return {
                "ok": False,
                "tool": tool_name,
                "error": "scan_loss requires array_factor_spec object",
            }
        out = scan_loss_db(array_factor_spec=af, case_id=ctx.case_id)
        return {"ok": bool(out.get("ok")), "tool": tool_name, "metric_result": out}

    if not arguments.get("sparam_rel"):
        return {
            "ok": False,
            "tool": tool_name,
            "error": "sparam_rel required for this metric",
        }
    data = load_sparam_dataset(ctx.workspace, str(arguments["sparam_rel"]))
    if metric == "reflection_db":
        out = reflection_db(
            data,
            port=str(arguments.get("port") or data["port_order"][0]),
            frequency=float(arguments["frequency"])
            if arguments.get("frequency") is not None
            else float(data["frequencies"][0]),
        )
    elif metric == "coupling_db":
        out = coupling_db(
            data,
            port_i=str(arguments.get("port_i") or data["port_order"][0]),
            port_j=str(arguments.get("port_j") or data["port_order"][1]),
            frequency=float(arguments["frequency"])
            if arguments.get("frequency") is not None
            else float(data["frequencies"][0]),
        )
    elif metric == "bandwidth_intervals_db":
        out = bandwidth_intervals_db(
            data,
            port=str(arguments.get("port") or data["port_order"][0]),
            threshold_db=float(arguments.get("threshold_db") or -10.0),
        )
    elif metric == "active_reflection_db":
        n = int(data["n_ports"])
        excitations = [[1.0, 0.0] for _ in range(n)]
        out = active_reflection_db(
            data,
            port=str(arguments.get("port") or data["port_order"][0]),
            excitations=excitations,
            frequency=float(arguments["frequency"])
            if arguments.get("frequency") is not None
            else float(data["frequencies"][0]),
        )
    else:
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"unsupported metric {metric}",
        }
    return {"ok": bool(out.get("ok")), "tool": tool_name, "metric_result": out}


def _exec_compute_farfield_metrics(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.metrics.pattern import (
        directivity_dbi,
        radiation_pattern,
        realized_gain_dbi,
        scan_loss_db,
    )

    far_rel = arguments.get("farfield_rel")
    farfield = None
    if far_rel:
        fp = resolve_under_workspace(ctx.workspace, str(far_rel))
        if not fp.is_file():
            return {"ok": False, "tool": tool_name, "error": f"farfield missing: {far_rel}"}
        farfield = json.loads(fp.read_text(encoding="utf-8"))
        if farfield.get("case_id") and farfield.get("case_id") != ctx.case_id:
            return {
                "ok": False,
                "tool": tool_name,
                "error": "farfield case_id mismatch; refuse cross-case metric",
            }
    metric = str(arguments.get("metric") or "realized_gain_dbi")
    if metric == "realized_gain_dbi":
        out = realized_gain_dbi(
            farfield,
            theta_deg=float(arguments.get("theta_deg") or 0.0),
            phi_deg=float(arguments.get("phi_deg") or 0.0),
            case_id=ctx.case_id,
        )
    elif metric == "directivity_dbi":
        out = directivity_dbi(
            farfield,
            theta_deg=float(arguments.get("theta_deg") or 0.0),
            phi_deg=float(arguments.get("phi_deg") or 0.0),
            case_id=ctx.case_id,
        )
    elif metric == "radiation_pattern":
        out = radiation_pattern(
            farfield,
            cut=str(arguments.get("cut") or "E"),
            case_id=ctx.case_id,
        )
    elif metric == "scan_loss":
        out = scan_loss_db(
            farfield_boresight=farfield,
            array_factor_spec=arguments.get("array_factor_spec")
            if isinstance(arguments.get("array_factor_spec"), dict)
            else None,
            case_id=ctx.case_id,
        )
    else:
        return {"ok": False, "tool": tool_name, "error": f"unsupported farfield metric {metric}"}
    return {"ok": bool(out.get("ok")), "tool": tool_name, "metric_result": out}


def _exec_compare_experiment_report(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.experiments.compare import build_target_spec, compare_to_target
    from antenna_agent.experiments.ranking import keep_top_k, selection_index_dry_run
    from antenna_agent.experiments.report import write_experiment_outputs
    from antenna_agent.metrics.indicators import coupling_db, reflection_db
    from antenna_agent.metrics.sparam import load_sparam_dataset

    data = load_sparam_dataset(ctx.workspace, str(arguments["sparam_rel"]))
    metric = str(arguments["metric"])
    freq = float(arguments["frequency"])
    port = str(arguments.get("port") or data["port_order"][0])
    if metric == "reflection_db":
        mres = reflection_db(data, port=port, frequency=freq)
    elif metric == "coupling_db":
        mres = coupling_db(
            data,
            port_i=port,
            port_j=str(data["port_order"][min(1, len(data["port_order"]) - 1)]),
            frequency=freq,
        )
    else:
        return {"ok": False, "tool": tool_name, "error": f"report metric {metric} unsupported"}
    target = build_target_spec(
        case_id=ctx.case_id,
        metric=metric,
        frequency=freq,
        port=port,
        reference_impedance_ohm=float(data["reference_impedance_ohm"]),
        target_value_db=arguments.get("target_value_db"),
        tolerance_db=arguments.get("tolerance_db"),
    )
    cand_id = str(arguments.get("candidate_id") or "cand_1")
    cmp_ = compare_to_target(
        target=target,
        candidate_metric={
            **mres,
            "reference_impedance_ohm": data.get("reference_impedance_ohm"),
        },
        candidate_id=cand_id,
        source_mode=data.get("source_mode"),
        run_state="succeeded",
        data_hash=data.get("data_hash"),
        verified=data.get("source_mode") not in {"scripted", "mock"},
    )
    board = cmp_.get("board")
    if board in {None, "ineligible"} and data.get("source_mode") in {
        "scripted",
        "mock",
        "touchstone",
    }:
        board = "synthetic"
    rank_row = {
        **cmp_,
        "metric": metric,
        "board": board,
        "verified": True if data.get("source_mode") == "scripted" else cmp_.get("verified"),
        "rankable": True,
        "eligibility": {
            **(cmp_.get("eligibility") or {}),
            "synthetic_board_eligible": board == "synthetic",
            "eligible": True,
        },
    }
    sel = keep_top_k(
        [rank_row],
        case_id=ctx.case_id,
        metric=metric,
        k=3,
        higher_is_better=False,
        condition_group_id=cmp_.get("condition_group_id"),
        board=board,
    )
    dry = selection_index_dry_run(sel, all_candidate_ids=[cand_id])
    written = write_experiment_outputs(
        ctx.workspace,
        {
            "case_id": ctx.case_id,
            "source_mode": data.get("source_mode"),
            "run_state": "succeeded",
            "data_hash": data.get("data_hash"),
            "spec_hash": data.get("spec_hash"),
            "run_id": data.get("run_id"),
            "target": target,
            "comparison": cmp_,
            "selection": sel,
            "selection_dry_run": dry,
            "doubts": ["Scripted/mock improvements do not prove paper values wrong."],
            "untested": ["HFSS live Analyze", "pattern/gain/scan metrics"],
            "next_checks": ["authorize small live benchmark when environment ready"],
        },
        json_rel=f"reports/development/cases/{ctx.case_id}/w07_experiment.json",
        markdown_rel=f"reports/development/cases/{ctx.case_id}/w07_experiment.md",
    )
    return {
        "ok": bool(written.get("ok")),
        "tool": tool_name,
        "comparison": cmp_,
        "selection": sel,
        "written": written,
        "hfss_solved": False,
    }


def _exec_compare_verified_run(
    ctx: ToolContext, arguments: dict[str, Any], *, tool_name: str
) -> dict[str, Any]:
    from antenna_agent.experiments.verified_results import compare_run_to_target

    out = compare_run_to_target(
        ctx.workspace,
        case_id=ctx.case_id,
        run_id=str(arguments["run_id"]),
        metric=str(arguments.get("metric") or "reflection_db"),
        port=arguments.get("port"),
        frequency=arguments.get("frequency"),
        target_value_db=arguments.get("target_value_db"),
        tolerance_db=arguments.get("tolerance_db"),
        candidate_id=arguments.get("candidate_id"),
        write_report=True,
    )
    return {
        "ok": bool(out.get("ok")),
        "tool": tool_name,
        "resolved": out.get("resolved"),
        "comparison": out.get("comparison"),
        "selection": out.get("selection"),
        "written": out.get("written"),
        "hfss_solved": False,
        "note": "ledger_verified set only by trusted service",
    }


def execute_tool(
    *,
    name: str,
    arguments: dict[str, Any],
    ctx: ToolContext,
    evidence_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute one whitelisted tool. Never swaps another tool's result on error."""
    if name not in ALLOWED_TOOL_NAMES:
        return {
            "ok": False,
            "tool": name,
            "error": f"tool not allowed: {name}",
            "error_type": "illegal_tool",
        }
    # Reject attempts to override trusted case/path.
    for banned in ("case_id", "workspace", "persist_rel", "path", "file"):
        if banned in arguments:
            return {
                "ok": False,
                "tool": name,
                "error": f"argument {banned!r} is not permitted; case identity is program-injected",
                "error_type": "permission",
            }

    try:
        # Schema first — reject bool-as-int, undeclared fields, bad enums.
        arguments = validate_tool_arguments(name, arguments)

        if name in ("search", "keyword_search", "vector_search"):
            if name == "search":
                method = str(arguments.get("method") or "keyword")
            elif name == "keyword_search":
                method = "keyword"
            else:
                method = "vector"
            query = arguments["query"].strip()
            top_k = int(arguments["top_k"]) if "top_k" in arguments else 5
            if method == "vector":
                if not ctx.allow_vector:
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "vector_search disabled in this run",
                        "error_type": "disabled",
                    }
                chunks = _load_case_chunks(ctx)
                if ctx.vector_search_fn is None or ctx.embedder is None or not ctx.collection_name:
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "vector backend not configured for this run",
                        "error_type": "not_configured",
                    }
                hits = ctx.vector_search_fn(
                    workspace=ctx.workspace,
                    persist_rel=ctx.persist_rel,
                    collection_name=ctx.collection_name,
                    case_id=ctx.case_id,
                    query=query,
                    embedder=ctx.embedder,
                    top_k=top_k,
                    allowed_source_hashes={c.source_hash for c in chunks},
                    expected_identity_key=ctx.expected_identity_key,
                )
            elif method == "hybrid":
                from antenna_agent.rag.hybrid import HybridSearchError, hybrid_search

                chunks = _load_case_chunks(ctx)
                try:
                    hits = hybrid_search(
                        chunks,
                        query,
                        workspace=ctx.workspace,
                        case_id=ctx.case_id,
                        top_k=top_k,
                        persist_rel=ctx.persist_rel or "indexes/chroma",
                        allowed_source_hashes={c.source_hash for c in chunks},
                    )
                except HybridSearchError as exc:
                    return {
                        "ok": False,
                        "tool": name,
                        "error": str(exc),
                        "error_type": exc.error_type,
                        "method": "hybrid",
                    }
            else:
                chunks = _load_case_chunks(ctx)
                hits = keyword_search(
                    chunks,
                    query,
                    case_id=ctx.case_id,
                    top_k=top_k,
                    allowed_source_hashes={c.source_hash for c in chunks},
                )
            blocks = build_context_blocks(hits)
            return {
                "ok": True,
                "tool": name,
                "query": query,
                "method": method,
                "hits": [h.to_dict() for h in hits],
                "context_blocks": blocks,
                "new_evidence_ids": [b["evidence_id"] for b in blocks],
            }

        if name == "finish_answer":
            from antenna_agent.agent.finish_revalidate import revalidate_finish_payload

            answer = arguments["answer"]
            citations = arguments["citations"]
            status = str(arguments.get("answer_status") or "answered")
            checked = revalidate_finish_payload(
                {
                    "finished": True,
                    "answer": answer,
                    "answer_status": status,
                    "citations": citations,
                    "citation_ok": True,
                },
                ctx=ctx,
                evidence_blocks=list(evidence_blocks or []),
            )
            if checked.get("answer_status") in {"needs_evidence", "citation_rejected"}:
                return {
                    "ok": True,
                    "tool": name,
                    "finished": True,
                    "answer": None,
                    "answer_status": checked.get("answer_status"),
                    "citations": [],
                    "rejected_citations": checked.get("rejected_citations") or [],
                    "errors": checked.get("errors") or [],
                    "citation_ok": False,
                    "revalidate": checked.get("revalidate"),
                    "validity_rechecked": True,
                }
            accepted = list(checked.get("citations") or [])
            if answer not in (None, "") and not accepted:
                return {
                    "ok": True,
                    "tool": name,
                    "finished": True,
                    "answer": None,
                    "answer_status": "needs_evidence",
                    "citations": [],
                    "citation_ok": False,
                    "errors": ["non-empty answer without valid citations"],
                    "revalidate": checked.get("revalidate"),
                    "validity_rechecked": True,
                }
            return {
                "ok": True,
                "tool": name,
                "finished": True,
                "answer": answer,
                "answer_status": status,
                "citations": accepted,
                "citation_ok": True,
                "revalidate": checked.get("revalidate")
                or {"ok": True, "skipped": "no_cited_kb"},
                "validity_rechecked": True,
            }

        if name == "finish_needs_evidence":
            return {
                "ok": True,
                "tool": name,
                "finished": True,
                "answer": None,
                "answer_status": "needs_evidence",
                "citations": [],
                "reason": arguments["reason"],
                "citation_ok": True,
            }

        if name == "read_case":
            kind = str(arguments["kind"])
            if kind == "sources":
                return _exec_list_case_sources(ctx, arguments, tool_name=name)
            if kind == "parameter_evidence":
                return _exec_read_parameter_evidence(ctx, arguments, tool_name=name)
            if kind == "hfss_readonly":
                return _exec_read_hfss_readonly(ctx, arguments, tool_name=name)
            if kind == "geometry_mapping":
                return _exec_read_geometry_mapping(ctx, arguments, tool_name=name)
            if kind == "modeling_spec":
                return _exec_read_modeling_spec(ctx, arguments, tool_name=name)
            return {
                "ok": False,
                "tool": name,
                "error": f"unsupported read_case kind {kind!r}",
                "error_type": "invalid",
            }

        if name == "list_case_sources":  # DEPRECATED(tool-merge): keep for resume of pre-0.11 threads
            return _exec_list_case_sources(ctx, arguments, tool_name=name)

        if name == "read_parameter_evidence_report":  # DEPRECATED(tool-merge)
            return _exec_read_parameter_evidence(ctx, arguments, tool_name=name)

        if name == "read_hfss_readonly_report":  # DEPRECATED(tool-merge)
            return _exec_read_hfss_readonly(ctx, arguments, tool_name=name)

        if name == "propose_modeling_plan":  # DEPRECATED(tool-merge)
            return _exec_propose_modeling_plan(ctx, arguments, tool_name=name)

        if name == "submit_structured_proposal":
            from antenna_agent.pipeline.proposal import extract_structured_proposal

            raw = {
                "case_id": ctx.case_id,
                "variants": list(arguments.get("variants") or []),
                "modeling_plan": arguments.get("modeling_plan"),
                "notes": list(arguments.get("notes") or []),
                "target_metric": arguments.get("target_metric"),
                "selected_variant_id": arguments.get("selected_variant_id"),
                "refuse_authorize_solve": arguments.get(
                    "refuse_authorize_solve", True
                ),
            }
            # Drop None modeling_plan so empty-object validation can apply cleanly.
            if raw.get("modeling_plan") is None:
                raw.pop("modeling_plan", None)
            validated = extract_structured_proposal(
                case_id=ctx.case_id,
                cfg={"structured_proposal": raw},
            )
            if not validated.get("ok"):
                return {
                    "ok": False,
                    "tool": name,
                    "error": validated.get("error")
                    or validated.get("reason")
                    or "proposal validation failed",
                    "errors": validated.get("errors") or [],
                    "hfss_solved": False,
                    "solve_authorized": False,
                }
            return {
                "ok": True,
                "tool": name,
                "proposal": validated,
                "structured_proposal": validated,
                "proposal_hash": validated.get("proposal_hash"),
                "n_variants": len(validated.get("variants") or []),
                "hfss_solved": False,
                "solve_authorized": False,
                "note": "proposal accepted into agent state; Analyze still gated",
            }

        if name == "read_geometry_mapping_report":  # DEPRECATED(tool-merge)
            return _exec_read_geometry_mapping(ctx, arguments, tool_name=name)

        if name == "validate":
            kind = str(arguments["kind"])
            if kind == "dipole_plan":
                return _exec_validate_dipole_modeling_plan(ctx, arguments, tool_name=name)
            if kind == "run_bundle":
                return _exec_validate_run_bundle(ctx, arguments, tool_name=name)
            return {
                "ok": False,
                "tool": name,
                "error": f"unsupported validate kind {kind!r}",
                "error_type": "invalid",
            }

        if name == "validate_dipole_modeling_plan":  # DEPRECATED(tool-merge)
            return _exec_validate_dipole_modeling_plan(ctx, arguments, tool_name=name)

        if name == "validate_run_bundle":  # DEPRECATED(tool-merge)
            return _exec_validate_run_bundle(ctx, arguments, tool_name=name)

        if name == "dry_run_modeling_build":
            from pathlib import Path as _Path

            from antenna_agent.modeling.builder import (
                ScriptedBuildBackend,
                execute_modeling_plan,
            )
            from antenna_agent.modeling.dipole import (
                build_center_fed_dipole_plan,
                load_dipole_config,
            )

            rel = str(
                arguments.get("config_rel")
                or "config/examples/cases/EngineeringDemo/dipole_plan.json"
            )
            path = resolve_under_workspace(ctx.workspace, rel)
            if not path.is_file():
                pkg = _Path(__file__).resolve().parents[3] / rel
                path = pkg if pkg.is_file() else path
            if not path.is_file():
                return {
                    "ok": False,
                    "tool": name,
                    "error": f"dipole config missing: {rel}",
                    "error_type": "missing",
                }
            if ctx.case_id not in {"EngineeringDemo", "demo", "case_alpha"}:
                # Program-scoped: unknown real-paper cases get unsupported, not silent build.
                if ctx.case_id == "C01":
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "C01 is mapping-only in W04; refuse EngineeringDemo build path",
                        "error_type": "unsupported",
                        "hfss_solved": False,
                    }
            plan = build_center_fed_dipole_plan(load_dipole_config(path))
            output_rel = str(
                arguments.get("output_rel")
                or f"hfss_work/{ctx.case_id}/dry_run_placeholder.aedt"
            )
            result = execute_modeling_plan(
                plan,
                backend=ScriptedBuildBackend(),
                workspace=ctx.workspace,
                output_rel=output_rel,
                dry_run=True,
                expected_config_hash=plan.get("config_hash"),
            )
            return {
                "ok": bool(result.get("ok")),
                "tool": name,
                "result": result,
                "geometry_created": False,
                "hfss_solved": False,
            }

        if name == "suggest_evidence_plan":
            if str(arguments.get("mode") or "suggestion") == "plan":
                return _exec_propose_modeling_plan(ctx, arguments, tool_name=name)

            from antenna_agent.modeling.evidence_plan import (
                offline_precheck_plan,
                suggest_evidence_plan,
            )

            # Path arguments never authorize demo defaults; only trusted case
            # EngineeringDemo may use its own config without model-granted merge.
            report = suggest_evidence_plan(
                workspace=ctx.workspace,
                case_id=ctx.case_id,
                task=str(arguments["task"]),
                evidence_report_rel=arguments.get("evidence_report_rel"),
                geometry_map_rel=arguments.get("geometry_map_rel"),
                dipole_config_rel=arguments.get("dipole_config_rel"),
                knowledge_blocks=[
                    # Session blocks are historical context only unless marked.
                    b
                    for b in (evidence_blocks or [])
                    if isinstance(b.get("evidence_id"), str)
                    and str(b["evidence_id"]).startswith("kb|")
                ],
                knowledge_snapshot=ctx.knowledge_snapshot,
                allow_engineering_demo_defaults=False,
            )
            precheck = None
            if report.get("candidate_plan"):
                precheck = offline_precheck_plan(
                    report["candidate_plan"],
                    workspace=ctx.workspace,
                    dependency_snapshot=report.get("dependency_snapshot"),
                    # Do not trust session evidence_blocks as live current.
                    live_knowledge_blocks=None,
                    knowledge_allow_shared=bool(ctx.knowledge_allow_shared),
                    knowledge_allowed_libraries=list(ctx.knowledge_allowed_libraries),
                    knowledge_snapshot=ctx.knowledge_snapshot,
                    resolve_live=True,
                )
            return {
                "ok": True,
                "tool": name,
                "report": report,
                "offline_precheck": precheck,
                "hfss_file_created": False,
                "hfss_solved": False,
                "new_evidence_ids": [],
            }

        if name == "route_knowledge":
            from antenna_agent.knowledge.policy import (
                KnowledgeAccessPolicy,
                refuse_model_auth_args,
                source_visible_under_policy,
            )
            from antenna_agent.knowledge.route import route_query

            refuse_model_auth_args(arguments)
            question = str(arguments.get("question") or "").strip()
            if not question:
                return {
                    "ok": False,
                    "tool": name,
                    "error": "question required",
                    "error_type": "invalid",
                }
            mode_arg = str(arguments.get("mode") or "route").strip().lower()
            if mode_arg == "web":
                from antenna_agent.knowledge.web_search import web_search

                web_res = web_search(
                    question,
                    allow_web_search=bool(ctx.allow_web_search),
                    provider=str(arguments.get("provider") or "auto"),
                    max_results=int(arguments.get("top_k") or 5),
                    transport=ctx.web_search_transport,
                )
                return {
                    "ok": bool(web_res.get("ok")),
                    "tool": name,
                    "mode": "web",
                    "error": web_res.get("error"),
                    "error_type": web_res.get("error_type"),
                    "result": web_res,
                    "context_blocks": web_res.get("context_blocks") or [],
                    "new_evidence_ids": web_res.get("new_evidence_ids") or [],
                    "hits": web_res.get("hits") or [],
                }
            # Explicit role filter is allowed for tests; natural routing omits it.
            roles = [str(arguments["role"])] if arguments.get("role") else None
            # Model cannot override software version to widen matches via args when
            # task context already pinned a version; args only fill if context empty.
            aedt = ctx.knowledge_aedt_version
            if ctx.knowledge_snapshot is None and aedt is None:
                aedt = arguments.get("aedt_version")
            pyaedt = ctx.knowledge_pyaedt_version
            policy = KnowledgeAccessPolicy(
                case_id=ctx.case_id,
                allow_shared=bool(ctx.knowledge_allow_shared),
                allowed_libraries=frozenset(ctx.knowledge_allowed_libraries),
                allowed_private_sources=frozenset(ctx.knowledge_allowed_private_sources),
                aedt_version=aedt,
                pyaedt_version=pyaedt,
            )
            # Invalidate if checkpoint snapshot libraries/private/version/case changed.
            if ctx.knowledge_snapshot:
                from antenna_agent.knowledge.policy import policy_snapshot, snapshots_compatible

                if not snapshots_compatible(ctx.knowledge_snapshot, policy_snapshot(policy, ctx.workspace)):
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "knowledge authorization snapshot revoked or changed; re-retrieve",
                        "error_type": "stale_authorization",
                        "context_blocks": [],
                        "new_evidence_ids": [],
                    }
            if mode_arg == "catalog":
                from antenna_agent.knowledge.catalog_db import search_catalog
                from antenna_agent.knowledge.registry import get_source

                cat = search_catalog(
                    ctx.workspace,
                    question,
                    knowledge_role=str(arguments["role"]) if arguments.get("role") else None,
                    aedt_version=aedt,
                    pyaedt_version=pyaedt,
                    topics=arguments.get("topics"),
                    year_min=arguments.get("year_min"),
                    year_max=arguments.get("year_max"),
                    material_name=arguments.get("material_name"),
                    freq_ghz=arguments.get("freq_ghz"),
                    top_k=int(arguments.get("top_k") or 5),
                )
                if not cat.get("ok"):
                    return {
                        "ok": False,
                        "tool": name,
                        "mode": "catalog",
                        "error": cat.get("error") or "catalog_query_failed",
                        "result": cat,
                        "context_blocks": [],
                        "new_evidence_ids": [],
                        "hits": [],
                    }
                # Enforce trusted visibility policy on every returned catalog hit.
                visible_hits: list[dict[str, Any]] = []
                blocks: list[dict[str, Any]] = []
                eids: list[str] = []
                for h in cat.get("hits") or []:
                    src = get_source(ctx.workspace, str(h.get("source_id") or ""))
                    if not src or not source_visible_under_policy(policy, src, ctx.workspace):
                        continue
                    eid = f"kb|{h['source_id']}|{h.get('revision_id') or ''}|{h['chunk_id']}"
                    row = {**h, "evidence_id": eid, "paper_explicit": False}
                    visible_hits.append(row)
                    eids.append(eid)
                    blocks.append(
                        {
                            "evidence_id": eid,
                            "case_id": src.get("case_id"),
                            "doc_id": h["source_id"],
                            "source_id": h["source_id"],
                            "revision_id": h.get("revision_id"),
                            "chunk_id": h["chunk_id"],
                            "page": int(h.get("page") or 1),
                            "section": h.get("heading"),
                            "knowledge_role": h.get("knowledge_role"),
                            "evidence_kind": h.get("evidence_kind"),
                            "paper_explicit": False,
                            "text": str(h.get("text") or ""),
                        }
                    )
                return {
                    "ok": True,
                    "tool": name,
                    "mode": "catalog",
                    "result": {**cat, "hits": visible_hits},
                    "context_blocks": blocks,
                    "new_evidence_ids": eids,
                    "hits": visible_hits,
                    "materials": cat.get("materials") or [],
                }
            result = route_query(
                ctx.workspace,
                question,
                policy=policy,
                roles=roles,
                embedder=ctx.knowledge_embedder or ctx.embedder,
            )
            return {
                "ok": True,
                "tool": name,
                "result": result,
                "context_blocks": result.get("context_blocks") or [],
                "new_evidence_ids": result.get("new_evidence_ids") or [],
                "hits": result.get("hits") or [],
                "ranking": result.get("ranking"),
            }

        if name == "run_whitelisted_formula":
            from antenna_agent.knowledge.formulas import run_formula

            formula_id = str(arguments.get("formula_id") or "")
            kwargs: dict[str, Any] = {}
            if arguments.get("frequency") is not None:
                kwargs["frequency"] = float(arguments["frequency"])
                kwargs["frequency_unit"] = str(arguments.get("frequency_unit") or "GHz")
                kwargs["length_unit"] = str(arguments.get("length_unit") or "mm")
            if formula_id == "half_wave_dipole_length" and arguments.get("velocity_factor") is not None:
                kwargs["velocity_factor"] = float(arguments["velocity_factor"])
            if formula_id == "microstrip_patch_estimate":
                if arguments.get("er") is not None:
                    kwargs["er"] = float(arguments["er"])
                if arguments.get("substrate_height_mm") is not None:
                    kwargs["substrate_height_mm"] = float(arguments["substrate_height_mm"])
            if formula_id == "array_grating_lobe_max_spacing" and arguments.get("max_scan_deg") is not None:
                kwargs["max_scan_deg"] = float(arguments["max_scan_deg"])
            result = run_formula(formula_id, **kwargs)
            return {
                "ok": bool(result.get("ok")),
                "tool": name,
                "result": result,
                "paper_explicit": False,
            }

        if name == "prepare":
            pk = str(arguments["kind"])
            if pk == "solve_spec":
                return _exec_prepare_solve_spec(ctx, arguments, tool_name=name)
            if pk == "run_bundle":
                return _exec_prepare_run_bundle(ctx, arguments, tool_name=name)
            if pk == "experiment_plan":
                exp_args = dict(arguments)
                exp_args["kind"] = str(arguments.get("experiment_kind") or "demo")
                return _exec_prepare_experiment_plan(ctx, exp_args, tool_name=name)
            return {
                "ok": False,
                "tool": name,
                "error": f"unsupported prepare kind {pk!r}",
                "error_type": "invalid",
            }

        if name == "prepare_solve_spec":  # DEPRECATED(tool-merge)
            return _exec_prepare_solve_spec(ctx, arguments, tool_name=name)

        if name == "query_solve_run":
            from antenna_agent.solve.executor import query_solve_run

            out = query_solve_run(
                ctx.workspace,
                case_id=ctx.case_id,
                run_id=str(arguments["run_id"]),
            )
            return {"ok": bool(out.get("ok")), "tool": name, **out}

        if name == "export_solve_data":
            from antenna_agent.solve.executor import export_solve_data

            out = export_solve_data(
                ctx.workspace,
                case_id=ctx.case_id,
                run_id=str(arguments["run_id"]),
            )
            return {
                "ok": bool(out.get("ok")),
                "tool": name,
                "export_rel": out.get("export_rel"),
                "data_hash": out.get("data_hash"),
                "hfss_solved": False,
                **{k: v for k, v in out.items() if k not in {"sparam"}},
            }

        if name == "compute_metrics":
            domain = str(arguments["kind"])
            branch_args = {k: v for k, v in arguments.items() if k != "kind"}
            if domain == "sparam":
                return _exec_compute_sparam_metrics(ctx, branch_args, tool_name=name)
            return _exec_compute_farfield_metrics(ctx, branch_args, tool_name=name)

        if name == "compute_sparam_metrics":  # DEPRECATED(tool-merge)
            return _exec_compute_sparam_metrics(ctx, arguments, tool_name=name)

        if name == "compute_farfield_metrics":  # DEPRECATED(tool-merge)
            return _exec_compute_farfield_metrics(ctx, arguments, tool_name=name)

        if name == "compare":
            ck = str(arguments["kind"])
            branch_args = {k: v for k, v in arguments.items() if k != "kind"}
            if ck == "experiment":
                return _exec_compare_experiment_report(ctx, branch_args, tool_name=name)
            if ck == "verified":
                return _exec_compare_verified_run(ctx, branch_args, tool_name=name)
            return {
                "ok": False,
                "tool": name,
                "error": f"unsupported compare kind {ck!r}",
                "error_type": "invalid",
            }

        if name == "compare_experiment_report":  # DEPRECATED(tool-merge)
            return _exec_compare_experiment_report(ctx, arguments, tool_name=name)

        if name == "compare_verified_run":  # DEPRECATED(tool-merge)
            return _exec_compare_verified_run(ctx, arguments, tool_name=name)

        if name == "prepare_run_bundle":  # DEPRECATED(tool-merge)
            return _exec_prepare_run_bundle(ctx, arguments, tool_name=name)

        if name == "inspect_run":
            from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html

            view = inspect_run(
                ctx.workspace,
                case_id=ctx.case_id,
                run_id=str(arguments["run_id"]),
                write_chart=bool(arguments.get("write_html")),
            )
            html_rel = None
            if arguments.get("write_html") and view.get("ok"):
                html_rel = write_inspect_html(ctx.workspace, view).get("rel")
            return {
                "ok": bool(view.get("ok")),
                "tool": name,
                "view": view,
                "html_rel": html_rel,
                "readonly": True,
                "hfss_solved": False,
            }

        if name == "prepare_experiment_plan":  # DEPRECATED(tool-merge)
            return _exec_prepare_experiment_plan(ctx, arguments, tool_name=name)

        return {
            "ok": False,
            "tool": name,
            "error": f"unhandled tool {name}",
            "error_type": "internal",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "tool": name,
            "error": f"{type(exc).__name__}: {exc}",
            "error_type": "execution",
        }


def action_idempotency_key(
    name: str,
    arguments: dict[str, Any],
    *,
    case_id: str | None = None,
    retrieval_identity: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "name": name,
            "arguments": arguments,
            "case_id": case_id,
            "retrieval_identity": retrieval_identity,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return payload
