"""Core offline knowledge packs (zero-copyright-risk, workspace-installable).

Pack files live inside the package so any workspace can install them through
the normal registry/publish gates. ``install_core_knowledge_packs`` is purely
additive: it never alters ``bootstrap.seed_minimal_pack`` behavior or counts.
"""

from __future__ import annotations

import importlib.resources as resources
import json
import re
from pathlib import Path
from typing import Any

from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.knowledge.policy import load_workspace_shared_policy
from antenna_agent.knowledge.registry import get_source, register_source
from antenna_agent.paths import PathSafetyError, resolve_under_workspace

PACKS_DEST_REL = "config/examples/knowledge/packs"
POLICY_REL = "config/knowledge/shared_libraries.json"

# Declarative pack inventory. ``file`` is resolved relative to this package
# via importlib.resources; ``source_id``/``library_id`` follow the registry
# naming rules (lowercase, no whitespace/path separators).
CORE_PACKS: list[dict[str, Any]] = [
    {
        "pack_id": "pyaedt_1_8_api",
        "file": "pyaedt_1_8_api.md",
        "source_id": "pyaedt.1_8.api_reference",
        "scope": "shared",
        "library_id": "shared_pyaedt_1_8",
        "knowledge_role": "api_reference",
        "title": "PyAEDT 1.8.0 local introspected API reference",
        "version": "pyaedt-1.8.0-introspect-v1",
        "access": "public_sample",
        "pyaedt_version": "1.8.0",
        "aedt_version": "2026.1",
        "license": "generated from local pyaedt 1.8.0 install (Apache-2.0 docstrings)",
        "license_verified": True,
        "topics": ["pyaedt", "api", "hfss", "modeler", "sweep", "post"],
        "source_url": "https://aedt.docs.pyansys.com/",
        "notes": (
            "Introspected from the local .venv ansys.aedt.core 1.8.0 install; "
            "signatures/docstrings pinned to pyaedt_version=1.8.0."
        ),
    },
    {
        "pack_id": "hfss_2026_1_playbooks",
        "file": "hfss_2026_1_playbooks.md",
        "source_id": "hfss.2026_1.local_playbooks",
        "scope": "shared",
        "library_id": "shared_hfss_2026_1",
        "knowledge_role": "validated_experience",
        "title": "HFSS 2026.1 + PyAEDT 1.8.0 verified local playbooks",
        "version": "local-verified-v1",
        "access": "public_sample",
        "aedt_version": "2026.1",
        "pyaedt_version": "1.8.0",
        "license": "project-authored playbook cards",
        "license_verified": True,
        "topics": ["hfss", "playbook", "grpc", "wave_port", "floquet", "sweep", "via"],
        "notes": "Local live-verified troubleshooting cards; local_verified evidence only.",
    },
    {
        "pack_id": "rf_substrates",
        "file": "rf_substrates.json",
        "source_id": "materials.rf_substrates",
        "scope": "shared",
        "library_id": "shared_materials",
        "knowledge_role": "material_datasheet",
        "title": "RF substrate datasheet table (Rogers/Taconic/Isola/LCP/Glass/FR4)",
        "version": "datasheet-compile-v1",
        "access": "public_sample",
        "license": "public vendor datasheet values, compiled",
        "license_verified": True,
        "topics": ["material", "substrate", "permittivity", "loss_tangent", "rogers", "tgv"],
        "source_url": "https://www.rogerscorp.com/",
        "notes": (
            "Nominal public datasheet values at the stated reference frequency; "
            "engineering estimates, never target-paper facts."
        ),
    },
    {
        "pack_id": "antenna_theory_formulas",
        "file": "antenna_theory_formulas.md",
        "source_id": "theory.antenna_design_cards",
        "scope": "shared",
        "library_id": "shared_theory",
        "knowledge_role": "theory",
        "title": "Antenna design formula and physical sanity-check cards",
        "version": "textbook-cards-v1",
        "access": "public_sample",
        "license": "project-authored textbook-level formula cards",
        "license_verified": True,
        "topics": ["theory", "formula", "patch", "array", "coax", "me_dipole", "chu"],
        "notes": (
            "Balanis/Elliott/Mailloux/Pozar textbook fundamentals; "
            "theory_estimate only, never paper_explicit."
        ),
    },
    {
        "pack_id": "hfss_2026_1_manual_core",
        "file": "hfss_2026_1_manual_core.md",
        "source_id": "hfss.2026_1.technical_manual_core",
        "scope": "shared",
        "library_id": "shared_hfss_2026_1",
        "knowledge_role": "solver_manual",
        "title": "ANSYS HFSS 2026.1 Technical Manual Core Digest (Antennas & EM)",
        "version": "hfss-2026.1-manual-core-v1",
        "access": "public_sample",
        "aedt_version": "2026.1",
        "license": "project-authored technical manual digest",
        "license_verified": True,
        "topics": [
            "hfss",
            "manual",
            "boundaries",
            "excitations",
            "wave_port",
            "lumped_port",
            "floquet",
            "meshing",
            "sweep",
            "phased_array",
            "far_field",
        ],
        "notes": (
            "Curated core technical manual chapters for HFSS 2026.1 antenna "
            "modeling; software_instruction evidence only."
        ),
    },
    {
        "pack_id": "pyaedt_1_8_manual_workflows",
        "file": "pyaedt_1_8_manual_workflows.md",
        "source_id": "pyaedt.1_8.technical_manual_workflows",
        "scope": "shared",
        "library_id": "shared_pyaedt_1_8",
        "knowledge_role": "solver_manual",
        "title": "PyAEDT 1.8.0 Technical Manual & HFSS Workflow Guide",
        "version": "pyaedt-1.8.0-workflows-v1",
        "access": "public_sample",
        "pyaedt_version": "1.8.0",
        "aedt_version": "2026.1",
        "license": "project-authored workflow guide aligned to Apache-2.0 pyaedt 1.8.0",
        "license_verified": True,
        "topics": [
            "pyaedt",
            "manual",
            "workflow",
            "modeler",
            "materials",
            "ports",
            "sweep",
            "postprocessing",
            "far_field",
        ],
        "source_url": "https://aedt.docs.pyansys.com/",
        "notes": (
            "End-to-end PyAEDT 1.8.0 HFSS automation workflows verified against "
            "the local .venv ansys.aedt.core 1.8.0 install."
        ),
    },
    {
        "pack_id": "p01_golden_benchmark",
        "file": "p01_golden_benchmark.json",
        "source_id": "benchmarks.p01_me_dipole_si",
        "scope": "shared",
        "library_id": "shared_benchmarks",
        "knowledge_role": "validated_experience",
        "title": "P01 Dual-Polarized SI-ME Dipole AEDT 2026.1 Golden Benchmark",
        "version": "p01-golden-v1",
        "access": "public_sample",
        "aedt_version": "2026.1",
        "pyaedt_version": "1.8.0",
        "license": "project-authored local simulation benchmark record",
        "license_verified": True,
        "topics": ["benchmark", "me_dipole", "dual_polarized", "mmwave", "ka_band"],
        "notes": "Verified local AEDT 2026.1 reproduction benchmark card; local_verified evidence.",
    },
]


def _bundled_pack_bytes(file_name: str) -> bytes:
    base = resources.files("antenna_agent.knowledge.packs")
    target = base.joinpath(file_name)
    return target.read_bytes()


def list_core_packs() -> list[dict[str, Any]]:
    """Return the declarative pack inventory (no workspace access)."""
    return [dict(spec) for spec in CORE_PACKS]


def _bundled_default_libraries() -> list[str]:
    try:
        raw = resources.files("antenna_agent.knowledge").joinpath("data/shared_libraries.json")
        data = json.loads(raw.read_bytes().decode("utf-8"))
        return [str(x).lower() for x in data.get("allowed_shared_libraries") or []]
    except (FileNotFoundError, ValueError, OSError, TypeError):
        return []


def _ensure_workspace_libraries(workspace: Path, libraries: set[str]) -> list[str]:
    """Merge required libraries into the workspace shared-policy whitelist."""
    merged: list[str] = []
    try:
        path = resolve_under_workspace(workspace, POLICY_REL)
    except PathSafetyError:
        return merged
    existing: list[str] = []
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            existing = [str(x).lower() for x in data.get("allowed_shared_libraries") or []]
        except (ValueError, OSError):
            existing = []
    if not existing:
        # Never narrow an existing workspace policy; only seed from the
        # effective/bundled defaults when no policy file exists yet.
        existing = sorted(load_workspace_shared_policy(workspace)) or _bundled_default_libraries()
    wanted = sorted(set(existing) | {lib.lower() for lib in libraries})
    if not path.is_file() or wanted != sorted(set(existing)):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "allowed_shared_libraries": wanted,
            "note": "Program-granted whitelist only. Models cannot enlarge this list.",
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        merged = sorted(set(wanted) - set(existing))
    return merged


def install_core_knowledge_packs(
    workspace: Path,
    *,
    pack_ids: list[str] | None = None,
    ingest: bool = True,
    activate: bool = True,
    init_trust_and_approve: bool = False,
) -> dict[str, Any]:
    """Install + register + ingest all (or selected) core packs into a workspace.

    Idempotent: already-registered sources are reused, unchanged content is
    reported as ``content_unchanged`` by the normal ingest path.
    """
    approval_hook = None
    if init_trust_and_approve:
        from antenna_agent.security.approval import ensure_approval_trust, issue_approval

        trust = ensure_approval_trust(workspace)
        if not trust.get("ok"):
            return {"ok": False, "error": "trust_initialization_failed", "trust": trust}

        def approval_hook(op: str, **kwargs: Any) -> dict[str, Any]:
            return issue_approval(
                op,
                workspace=kwargs["workspace"],
                target=kwargs["target"],
                target_hash=kwargs.get("target_hash"),
                content_hash=kwargs.get("content_hash"),
                reason="Explicit CLI operator initialization of bundled core knowledge packs",
                issued_by="operator_cli",
            )

    specs = [
        spec for spec in CORE_PACKS if pack_ids is None or spec["pack_id"] in set(pack_ids)
    ]
    if not specs:
        return {"ok": False, "error": "no_matching_packs", "requested": pack_ids}
    added_libraries = _ensure_workspace_libraries(
        workspace, {str(spec["library_id"]) for spec in specs}
    )
    whitelist = load_workspace_shared_policy(workspace)
    copied: list[str] = []
    registered: list[str] = []
    ingested: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    dest_root = resolve_under_workspace(workspace, PACKS_DEST_REL)
    dest_root.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        library_id = str(spec["library_id"]).lower()
        if library_id not in whitelist:
            errors.append(
                {
                    "pack_id": spec["pack_id"],
                    "error": f"library not on workspace whitelist: {library_id}",
                }
            )
            continue
        dest = dest_root / str(spec["file"])
        rel = f"{PACKS_DEST_REL}/{spec['file']}"
        if not dest.is_file():
            dest.write_bytes(_bundled_pack_bytes(str(spec["file"])))
            copied.append(rel)
        payload = {key: value for key, value in spec.items() if key not in {"pack_id", "file"}}
        payload["path_rel"] = rel
        existing = get_source(workspace, str(spec["source_id"]))
        if existing is None:
            try:
                register_source(workspace, payload, approval_hook=approval_hook)
                registered.append(str(spec["source_id"]))
            except (PathSafetyError, ValueError) as exc:
                errors.append({"pack_id": spec["pack_id"], "error": f"{type(exc).__name__}: {exc}"})
                continue
        if ingest:
            result = ingest_source(
                workspace,
                str(spec["source_id"]),
                activate=activate,
                approval_hook=approval_hook,
            )
            ingested.append(result)
            if not result.get("ok"):
                errors.append(
                    {
                        "pack_id": spec["pack_id"],
                        "error": result.get("reason") or "ingest_failed",
                    }
                )
    return {
        "ok": not errors,
        "copied": copied,
        "registered": registered,
        "ingested": ingested,
        "added_libraries": added_libraries,
        "errors": errors,
    }


def _normalize_material_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def load_substrate_table() -> dict[str, Any]:
    """Load the bundled rf_substrates.json pack (workspace-independent)."""
    raw = _bundled_pack_bytes("rf_substrates.json")
    return json.loads(raw.decode("utf-8"))


def lookup_substrate_material(
    name: str,
    *,
    freq_ghz: float | None = None,
) -> dict[str, Any] | None:
    """Exact/alias lookup of an RF substrate by name (case/punctuation-insensitive).

    Returns the material card (with nominal er / tan_delta at the reference
    frequency, plus the nearest frequency point when ``freq_ghz`` is given),
    or ``None`` when unknown. Values are public-datasheet estimates
    (``theory_estimate``), never target-paper facts.
    """
    if not name or not str(name).strip():
        return None
    needle = _normalize_material_key(name)
    if not needle:
        return None
    table = load_substrate_table()
    materials = table.get("materials") or []
    for entry in materials:
        keys = {_normalize_material_key(entry.get("name") or "")}
        keys.update(_normalize_material_key(a) for a in (entry.get("aliases") or []))
        keys.discard("")
        if needle not in keys:
            continue
        result = dict(entry)
        result["evidence_kind"] = "theory_estimate"
        result["paper_explicit"] = False
        points = entry.get("frequency_points")
        if freq_ghz is not None and isinstance(points, list) and points:
            nearest = min(
                (p for p in points if isinstance(p, dict) and p.get("freq_ghz") is not None),
                key=lambda p: abs(float(p["freq_ghz"]) - float(freq_ghz)),
                default=None,
            )
            if nearest:
                result["requested_freq_ghz"] = float(freq_ghz)
                result["nearest_frequency_point"] = dict(nearest)
                result["freq_match"] = "nearest"
        return result
    return None
