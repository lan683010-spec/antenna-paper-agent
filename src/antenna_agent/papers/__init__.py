"""Case paper source registry and parameter evidence reports."""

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
from antenna_agent.papers.report import (
    validate_parameter_evidence_report,
    write_parameter_evidence_reports,
)

__all__ = [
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
