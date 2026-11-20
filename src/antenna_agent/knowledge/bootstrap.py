"""Seed the minimal shared knowledge pack into a workspace registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.knowledge.manage import ingest_source
from antenna_agent.knowledge.policy import load_workspace_shared_policy
from antenna_agent.knowledge.registry import (
    get_source,
    register_source,
    with_registry_lock,
    load_registry,
    save_registry,
)
from antenna_agent.knowledge.resources import materialize_bundled_tree
from antenna_agent.paths import resolve_under_workspace

SEED_SOURCES: list[dict[str, Any]] = [
    {
        "source_id": "theory.free_space_wavelength",
        "scope": "shared",
        "library_id": "shared_theory",
        "knowledge_role": "theory",
        "title": "Free-space wavelength formula (synthetic)",
        "version": "w05-synthetic-1",
        "path_rel": "config/examples/knowledge/shared/theory_free_space_wavelength.json",
        "access": "public_sample",
    },
    {
        "source_id": "hfss.2026_1.ports",
        "scope": "shared",
        "library_id": "shared_hfss_2026_1",
        "knowledge_role": "solver_manual",
        "title": "HFSS 2026.1 ports/boundaries sample",
        "version": "2026.1-sample",
        "path_rel": "config/examples/knowledge/shared/hfss_2026_1_ports.md",
        "access": "public_sample",
        "aedt_version": "2026.1",
    },
    {
        "source_id": "pyaedt.modeler.api",
        "scope": "shared",
        "library_id": "shared_pyaedt",
        "knowledge_role": "api_reference",
        "title": "PyAEDT modeler/port API sample",
        "version": "local-pin-sample",
        "path_rel": "config/examples/knowledge/shared/pyaedt_modeler_api.md",
        "access": "public_sample",
        "aedt_version": "2026.1",
        "pyaedt_version": "local",
    },
    {
        "source_id": "example.dipole.meta",
        "scope": "shared",
        "library_id": "shared_examples",
        "knowledge_role": "modeling_example",
        "title": "Official dipole example metadata",
        "version": "docs-dev-dipole",
        "path_rel": "config/examples/knowledge/shared/dipole_example_meta.json",
        "access": "public_sample",
        "aedt_version": "2026.1",
    },
    {
        "source_id": "textbook.elliott.pending",
        "scope": "shared",
        "library_id": "shared_theory",
        "knowledge_role": "theory",
        "title": "Elliott Antenna Theory (pending full text)",
        "version": "bibliography",
        "path_rel": "config/examples/knowledge/shared/textbook_pending.json",
        "access": "pending",
        "status": "pending",
        "pending_reason": "Full text not available in workspace; bibliography only",
    },
    {
        "source_id": "official.pyaedt.lumped_port",
        "scope": "shared",
        "library_id": "shared_pyaedt",
        "knowledge_role": "api_reference",
        "title": "Official PyAEDT lumped_port API HTML",
        "version": "pyaedt-docs-1.9.0",
        "path_rel": "config/examples/knowledge/shared/official/pyaedt_lumped_port.html",
        "access": "public_sample",
        # Declared in HTML meta docsearch:version — not a claim about local lock.
        "pyaedt_version": "1.9.0",
        "notes": (
            "Public docs HTML; pyaedt_version=1.9.0 from docsearch:version meta. "
            "Does not prove compatibility with a different local pin."
        ),
        "source_url": (
            "https://aedt.docs.pyansys.com/version/stable/API/_autosummary/"
            "ansys.aedt.core.hfss.Hfss.lumped_port.html"
        ),
    },
    {
        "source_id": "official.hfss.getting_started",
        "scope": "shared",
        "library_id": "shared_hfss_2026_1",
        "knowledge_role": "solver_manual",
        "title": "Official HFSS Getting Started Guides (public HTML TOC)",
        "version": "2026.1-public-toc",
        "path_rel": "config/examples/knowledge/shared/official/ansys_hfss_getting_started.html",
        "access": "public_sample",
        "aedt_version": "2026.1",
        "notes": (
            "Public Ansys Help Getting Started directory page. "
            "TOC/overview only — not direct support for lumped-port procedure steps."
        ),
        "source_url": (
            "https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v261/en/"
            "Subsystems/HFSS/Content/GettingStarted/HFSSGettingStartedGuides.htm"
        ),
    },
    {
        "source_id": "official.pyaedt.dipole_example",
        "scope": "shared",
        "library_id": "shared_examples",
        "knowledge_role": "modeling_example",
        "title": "Official PyAEDT dipole example HTML excerpt",
        "version": "examples-dev-page",
        "path_rel": "config/examples/knowledge/shared/official/pyaedt_dipole_example_excerpt.html",
        "access": "public_sample",
        "notes": (
            "Excerpt of public examples.dev page; channel is examples-dev, "
            "not a local solver lock proof."
        ),
        "source_url": (
            "https://examples.aedt.docs.pyansys.com/version/dev/examples/"
            "high_frequency/antenna/dipole.html"
        ),
    },
]

EXTENDED_REFERENCE_SOURCES: list[dict[str, Any]] = [
    {
        "source_id": "theory.microstrip_patch.sample",
        "scope": "shared",
        "library_id": "shared_theory",
        "knowledge_role": "theory",
        "title": "Microstrip patch formula card (synthetic sample)",
        "version": "w05-ext-1",
        "path_rel": "config/examples/knowledge/shared/theory_microstrip_patch.json",
        "access": "public_sample",
    },
    {
        "source_id": "hfss.2026_1.setup_boundaries.sample",
        "scope": "shared",
        "library_id": "shared_hfss_2026_1",
        "knowledge_role": "solver_manual",
        "title": "HFSS setup/boundary quick card (synthetic)",
        "version": "2026.1-ext",
        "path_rel": "config/examples/knowledge/shared/hfss_2026_1_setup_boundaries.md",
        "access": "public_sample",
        "aedt_version": "2026.1",
    },
    {
        "source_id": "pyaedt.whitelist_ops.sample",
        "scope": "shared",
        "library_id": "shared_pyaedt",
        "knowledge_role": "api_reference",
        "title": "PyAEDT whitelist modeling ops card",
        "version": "local-ext",
        "path_rel": "config/examples/knowledge/shared/pyaedt_whitelist_modeling_ops.md",
        "access": "public_sample",
    },
    {
        "source_id": "ieee.antenna_terms.sample",
        "scope": "shared",
        "library_id": "shared_theory",
        "knowledge_role": "theory",
        "title": "IEEE Std 145 antenna terms quick reference (synthetic)",
        "version": "ieee145-ext",
        "path_rel": "config/examples/knowledge/shared/ieee_antenna_terms_reference.md",
        "access": "public_sample",
    },
    {
        "source_id": "experience.card.template",
        "scope": "shared",
        "library_id": "shared_examples",
        "knowledge_role": "validated_experience",
        "title": "Validated experience card template",
        "version": "template-v1",
        "path_rel": "config/examples/knowledge/shared/experience_card_template.json",
        "access": "public_sample",
        "status": "pending",
        "pending_reason": "Template only — not for retrieval until filled in",
    },
]


def ensure_example_files(workspace: Path) -> list[str]:
    dest_root = resolve_under_workspace(workspace, "config/examples/knowledge")
    dest_root.mkdir(parents=True, exist_ok=True)
    # Also place policy file under config/knowledge for preferred lookup.
    policy_dir = resolve_under_workspace(workspace, "config/knowledge")
    policy_dir.mkdir(parents=True, exist_ok=True)
    copied = materialize_bundled_tree(dest_root)
    # Mirror whitelist into preferred policy path.
    src_whitelist = dest_root / "shared_libraries.json"
    dest_whitelist = policy_dir / "shared_libraries.json"
    if src_whitelist.is_file() and not dest_whitelist.exists():
        dest_whitelist.write_bytes(src_whitelist.read_bytes())
        copied.append("config/knowledge/shared_libraries.json")
    return copied


def seed_minimal_pack(
    workspace: Path,
    *,
    ingest: bool = True,
    include_extended: bool = False,
) -> dict[str, Any]:
    copied = ensure_example_files(workspace)
    with with_registry_lock(workspace):
        reg = load_registry(workspace)
        reg["allowed_shared_libraries_mirror"] = sorted(load_workspace_shared_policy(workspace))
        save_registry(workspace, reg)

    registered = []
    ingested = []
    pending = []
    specs = list(SEED_SOURCES)
    if include_extended:
        specs = [*specs, *EXTENDED_REFERENCE_SOURCES]
    for spec in specs:
        existing = get_source(workspace, spec["source_id"])
        if existing is None:
            row = register_source(workspace, spec)
            registered.append(row["source_id"])
        else:
            row = existing
        if row.get("status") == "pending" or spec.get("status") == "pending":
            pending.append(row["source_id"])
            continue
        if ingest:
            result = ingest_source(workspace, row["source_id"], activate=True)
            ingested.append(result)
    return {
        "ok": True,
        "copied_bundled": copied,
        "registered": registered,
        "ingested": ingested,
        "pending": pending,
        "workspace_shared_policy": sorted(load_workspace_shared_policy(workspace)),
    }
