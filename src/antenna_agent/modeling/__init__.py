"""Modeling plan drafts and constrained builders."""

from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
from antenna_agent.modeling.evidence_plan import (
    offline_precheck_plan,
    suggest_evidence_plan,
)
from antenna_agent.modeling.families import describe_families
from antenna_agent.modeling.patch import build_microstrip_probe_patch_plan
from antenna_agent.modeling.plan import build_modeling_plan, validate_modeling_plan
from antenna_agent.modeling.unit_approx import (
    build_me_dipole_unit_approx_plan,
    build_open_waveguide_unit_approx_plan,
    build_stacked_patch_unit_approx_plan,
)

from antenna_agent.modeling.dispatcher import build_plan_from_spec
from antenna_agent.modeling.preflight import preflight_check_modeling_plan
from antenna_agent.modeling.universal_recipe import ANTENNA_RECIPE_SCHEMA, compile_antenna_recipe
from antenna_agent.modeling.universal_geometry import (
    evaluate_exponential_taper, exponential_taper_coefficients, hfss_exponential_taper_expression,
)
from antenna_agent.modeling.universal_presets import (
    axial_helix_recipe, cylindrical_dra_recipe, dual_pol_me_dipole_stackup_recipe,
    oewg_metallic_array_recipe, parabolic_reflector_recipe,
    periodic_unitcell_floquet_recipe, planar_multilayer_array_recipe, pyramidal_horn_recipe,
    vivaldi_tapered_slot_recipe,
)

__all__ = [
    "ANTENNA_RECIPE_SCHEMA",
    "axial_helix_recipe",
    "build_plan_from_spec",
    "compile_antenna_recipe",
    "cylindrical_dra_recipe",
    "dual_pol_me_dipole_stackup_recipe",
    "evaluate_exponential_taper",
    "exponential_taper_coefficients",
    "hfss_exponential_taper_expression",
    "oewg_metallic_array_recipe",
    "parabolic_reflector_recipe",
    "periodic_unitcell_floquet_recipe",
    "planar_multilayer_array_recipe",
    "preflight_check_modeling_plan",
    "pyramidal_horn_recipe",
    "vivaldi_tapered_slot_recipe",
    "ScriptedBuildBackend",
    "build_center_fed_dipole_plan",
    "build_me_dipole_unit_approx_plan",
    "build_microstrip_probe_patch_plan",
    "build_modeling_plan",
    "build_open_waveguide_unit_approx_plan",
    "build_stacked_patch_unit_approx_plan",
    "describe_families",
    "execute_modeling_plan",
    "load_dipole_config",
    "offline_precheck_plan",
    "suggest_evidence_plan",
    "validate_modeling_plan",
]
