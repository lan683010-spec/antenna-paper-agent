"""Knowledge source roles, states, and evidence kinds."""

from __future__ import annotations

from typing import Any

KNOWLEDGE_ROLES = frozenset(
    {
        "target_paper",
        "supplement",
        "theory",
        "solver_manual",
        "api_reference",
        "modeling_example",
        "validated_experience",
        "material_datasheet",
        "literature_advance",
    }
)

SOURCE_STATES = frozenset(
    {
        "registered",
        "extracted",
        "indexed",
        "active",
        "stale",
        "disabled",
        "archived",
        "pending",
    }
)

EVIDENCE_KINDS = frozenset(
    {
        "target_fact",
        "theory_estimate",
        "software_instruction",
        "example_hint",
        "local_verified",
        "frontier_reference",
        "web_search_external",
    }
)

ROLE_TO_EVIDENCE = {
    "target_paper": "target_fact",
    "supplement": "target_fact",
    "theory": "theory_estimate",
    "solver_manual": "software_instruction",
    "api_reference": "software_instruction",
    "modeling_example": "example_hint",
    "validated_experience": "local_verified",
    "material_datasheet": "theory_estimate",
    "literature_advance": "frontier_reference",
}

# Roles whose retrieval identity is bound to a solver/PyAEDT version. Version
# filters (aedt_version / pyaedt_version) apply only to these; software-
# independent roles (theory, material_datasheet, literature_advance,
# target_paper, supplement) must never be rejected by a version filter.
SOFTWARE_BOUND_ROLES = frozenset(
    {
        "solver_manual",
        "api_reference",
        "modeling_example",
        "validated_experience",
    }
)

# Optional compliance/domain metadata carried on sources and manifests.
# Display/catalog metadata only — never part of retrieval semantic identity.
SOURCE_METADATA_FIELDS = (
    "license",
    "license_verified",
    "doi",
    "year",
    "topics",
    "source_url",
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"registered", "archived"}),
    "registered": frozenset({"extracted", "indexed", "disabled", "archived", "pending"}),
    "extracted": frozenset({"indexed", "stale", "disabled", "archived"}),
    "indexed": frozenset({"active", "stale", "disabled", "archived"}),
    "active": frozenset({"stale", "disabled", "archived", "indexed"}),
    "stale": frozenset({"indexed", "active", "disabled", "archived"}),
    "disabled": frozenset({"active", "archived", "indexed"}),
    "archived": frozenset(),
}


def normalize_source_id(source_id: str) -> str:
    text = str(source_id).strip()
    if not text:
        raise ValueError("source_id must be non-empty")
    # Collision-resistant identity: reject whitespace / path separators / case folds via lower+exact.
    if any(ch in text for ch in "\\/\0\n\r\t "):
        raise ValueError(f"source_id contains unsupported characters: {source_id!r}")
    if text != text.lower():
        raise ValueError(f"source_id must be lowercase: {source_id!r}")
    return text


def validate_role(role: str) -> str:
    if role not in KNOWLEDGE_ROLES:
        raise ValueError(f"unknown knowledge_role: {role}")
    return role


def validate_state(state: str) -> str:
    if state not in SOURCE_STATES:
        raise ValueError(f"unknown source state: {state}")
    return state


def can_transition(old: str, new: str) -> bool:
    return new in ALLOWED_TRANSITIONS.get(old, frozenset())


def empty_source(
    *,
    source_id: str,
    scope: str,
    knowledge_role: str,
    title: str,
    version: str,
    case_id: str | None = None,
    library_id: str | None = None,
    path_rel: str | None = None,
    source_hash: str | None = None,
    access: str = "public_sample",
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    status: str = "registered",
    notes: str | None = None,
    pending_reason: str | None = None,
    license: str | None = None,
    license_verified: bool | None = None,
    doi: str | None = None,
    year: int | None = None,
    topics: list[str] | None = None,
    source_url: str | None = None,
) -> dict[str, Any]:
    source_id = normalize_source_id(source_id)
    role = validate_role(knowledge_role)
    state = validate_state(status)
    if scope not in {"case", "shared"}:
        raise ValueError("scope must be case or shared")
    if scope == "case" and not case_id:
        raise ValueError("case scope requires case_id")
    if scope == "shared" and not library_id:
        raise ValueError("shared scope requires library_id")
    return {
        "source_id": source_id,
        "doc_id": source_id,
        "scope": scope,
        "case_id": case_id,
        "library_id": library_id,
        "knowledge_role": role,
        "title": title,
        "version": version,
        "path_rel": path_rel,
        "source_hash": source_hash,
        "access": access,
        "aedt_version": aedt_version,
        "pyaedt_version": pyaedt_version,
        "status": state,
        "retrievable": False,
        "chunk_count": 0,
        "index_identity": None,
        "history": [],
        "notes": notes,
        "pending_reason": pending_reason,
        "license": license,
        "license_verified": license_verified,
        "doi": doi,
        "year": year,
        "topics": list(topics) if topics else None,
        "source_url": source_url,
        "formula_verified": False,
        "runtime_verified": False,
        "source_verified": False,
    }
