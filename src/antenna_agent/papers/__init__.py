"""Case paper source registry and parameter evidence reports."""

from antenna_agent.papers.modeling_spec import (
    MODELING_SPEC_SCHEMA,
    ALLOWED_PROVENANCES,
    merge_text_and_vision_specs,
    normalize_length_mm,
    validate_modeling_spec,
)
from antenna_agent.papers.vision_extract import (
    OpenAICompatibleVisionClient,
    crop_region,
    extract_paper_modeling_spec,
    find_candidate_spec_pages,
    render_pdf_pages,
)

from antenna_agent.papers.evidence import (
    build_parameter_evidence_table,
    known_c01_doubt_issues,
    parse_page_evidence_id,
    verify_page_span_localization,
)
from antenna_agent.papers.registry import (
    CaseSourceRecord,
    import_registered_source,
    load_case_source_manifest,
    register_case_source,
    require_registered_source,
    save_case_source_manifest,
)
from antenna_agent.papers.literature_card import (
    LITERATURE_CARD_SCHEMA,
    build_literature_card,
    evaluate_license_gate,
    normalize_license_token,
    render_literature_card_markdown,
    validate_literature_card,
)
from antenna_agent.papers.report import (
    validate_parameter_evidence_report,
    write_parameter_evidence_reports,
)

__all__ = [
    "LITERATURE_CARD_SCHEMA",
    "build_literature_card",
    "evaluate_license_gate",
    "normalize_license_token",
    "render_literature_card_markdown",
    "validate_literature_card",
    "MODELING_SPEC_SCHEMA",
    "ALLOWED_PROVENANCES",
    "merge_text_and_vision_specs",
    "normalize_length_mm",
    "validate_modeling_spec",
    "OpenAICompatibleVisionClient",
    "crop_region",
    "extract_paper_modeling_spec",
    "find_candidate_spec_pages",
    "render_pdf_pages",
    "CaseSourceRecord",
    "build_parameter_evidence_table",
    "known_c01_doubt_issues",
    "import_registered_source",
    "load_case_source_manifest",
    "parse_page_evidence_id",
    "register_case_source",
    "require_registered_source",
    "save_case_source_manifest",
    "validate_parameter_evidence_report",
    "verify_page_span_localization",
    "write_parameter_evidence_reports",
]
