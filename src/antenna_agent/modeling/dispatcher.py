"""Compile declarative antenna blueprints into modeling plans."""

from __future__ import annotations

from typing import Any

from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan
from antenna_agent.modeling.preflight import preflight_check_modeling_plan
from antenna_agent.modeling.universal_recipe import ANTENNA_RECIPE_SCHEMA, compile_antenna_recipe


def _needs_evidence(spec: dict[str, Any]) -> dict[str, Any]:
    plan = build_modeling_plan(
        case_id=str(spec.get("case_id") or "unspecified"),
        design_name=spec.get("design_name"),
        missing=[
            "Per-paper Python modeling scripts and builders are disabled. "
            f"Supply a declarative {ANTENNA_RECIPE_SCHEMA} blueprint."
        ],
    )
    plan.update(
        status="needs_evidence", paper_exact=False, paper_explicit=False,
        solve_authorized=False, reproduction_complete=False,
    )
    return attach_plan_digest(plan)


def build_plan_from_spec(
    spec_or_recipe: dict[str, Any], *, mode: str = "1x1", allow_engineering_defaults: bool = False,
    run_preflight: bool = True, **kwargs,
) -> dict[str, Any]:
    """Compile a direct or nested recipe.

    The legacy mode and engineering-default arguments are accepted for compatibility.
    Geometry, array dimensions and assumptions come from the blueprint.
    """
    if not isinstance(spec_or_recipe, dict):
        return _needs_evidence({})
    spec = spec_or_recipe
    recipe = spec
    if spec.get("schema_version") != ANTENNA_RECIPE_SCHEMA:
        nested = spec.get("antenna_recipe")
        if not isinstance(nested, dict) or nested.get("schema_version") != ANTENNA_RECIPE_SCHEMA:
            return _needs_evidence(spec)
        metadata = {key: spec[key] for key in ("case_id", "design_name") if key in spec}
        recipe = {**metadata, **nested}

    if kwargs.get("design_name"):
        recipe = {**recipe, "design_name": kwargs["design_name"]}
    plan = compile_antenna_recipe(recipe)
    if run_preflight and plan["status"] == "executable":
        plan["preflight"] = preflight_check_modeling_plan(plan)
    return plan
