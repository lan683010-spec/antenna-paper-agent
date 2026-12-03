"""Part 1 acceptance tests: evidence auto-discovery, mixed-unit vision CLI, KB pack init."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    TOOL_SCHEMAS,
    ToolContext,
    execute_tool,
)
from antenna_agent.cli import build_parser, _cmd_kb, _cmd_vision_extract
from antenna_agent.knowledge.catalog_db import search_catalog
from antenna_agent.modeling.families import ADVANCED_BUILDER_OPERATIONS, BUILDER_OPERATIONS
from antenna_agent.papers.evidence import (
    build_parameter_evidence_table,
    discover_candidate_symbols,
)
from antenna_agent.papers.vision_extract import (
    OpenAICompatibleVisionClient,
    compare_table_extractions,
    extract_paper_modeling_spec,
)
from antenna_agent.security.approval import get_approval_mode


def _minimal_png_bytes() -> bytes:
    """Create a valid 1x1 RGB PNG byte sequence without extra dependencies."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\xff\xff")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _minimal_pdf_bytes(text: str = "Table I Antenna Dimensions") -> bytes:
    """Create a valid single-page PDF readable by pypdf."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(out)


# ---------------------------------------------------------------------------
# Deliverable 1: evidence.py auto-discovery, electrical units, vision handoff
# ---------------------------------------------------------------------------


def test_evidence_c01_default_backward_compatible():
    pages = [{"page": 1, "text": "Fig. 2 shows d1 = 0.25 mm and lp = 1.6 mm.", "doc_id": "d1", "source_hash": "a" * 64}]
    table = build_parameter_evidence_table(pages, case_id="C01")
    symbols = {row["symbol"] for row in table["rows"]}
    assert symbols == {"d1", "d2", "Xf", "dp", "dv", "hs", "hf", "lg", "lp"}
    assert table["extraction_diagnostics"]["symbol_mode"] == "c01_default"


def test_evidence_non_c01_auto_discovers_symbols_and_electrical_units():
    pages = [
        {
            "page": 2,
            "doc_id": "p04_pdf",
            "source_hash": "b" * 64,
            "text": (
                "Fig. 1 and Table I list dimensions: Lground = 1.8 mm, W1 = 0.4 mm, "
                "R1 = 10 kohm, R2 = 10000 Ω, R3 = 60 Ω, C1 = 2.2 pF, L_ser = 4.7 nH. "
                "Also R1 = 10000 ohm in Section II. Fig. 2 = 2025 is ignored."
            ),
        }
    ]
    discovered = discover_candidate_symbols(pages)
    assert {"Lground", "W1", "R1", "R2", "R3", "C1", "L_ser"}.issubset(set(discovered))
    assert "Fig" not in discovered
    assert "is" not in discovered

    table = build_parameter_evidence_table(pages, case_id="P04_Test")
    by_sym = {row["symbol"]: row for row in table["rows"]}
    # Must NOT inject C01's 9 symbols (Xf, d1, d2, etc.)
    assert "Xf" not in by_sym and "d1" not in by_sym
    assert by_sym["Lground"]["status"] == "paper_explicit"
    assert float(by_sym["Lground"]["value"]) == 1.8 and by_sym["Lground"]["unit"] == "mm"
    # 10 kohm == 10000 ohm should collapse to a single non-conflicting candidate!
    assert by_sym["R1"]["status"] == "paper_explicit"
    assert len(by_sym["R1"]["candidates"]) == 1
    assert by_sym["R3"]["status"] == "paper_explicit" and by_sym["R3"]["unit"] in {"ohm", "Ω"}
    assert by_sym["C1"]["status"] == "paper_explicit" and str(by_sym["C1"]["unit"]).lower() == "pf"
    assert by_sym["L_ser"]["status"] == "paper_explicit" and str(by_sym["L_ser"]["unit"]).lower() == "nh"
    diag = table["extraction_diagnostics"]
    assert diag["symbol_mode"] == "auto_discovered"
    assert diag["bound_ratio"] == 1.0
    assert diag["vision_recommended"] is False


def test_evidence_non_c01_empty_discovery_returns_empty_rows_and_recommends_vision():
    pages = [
        {
            "page": 3,
            "doc_id": "p10_pdf",
            "source_hash": "c" * 64,
            "text": "TABLE I OPTIMIZED DIMENSIONS OF ELEMENT (UNIT: um). See Fig. 4.",
            "has_images": True,
        }
    ]
    table = build_parameter_evidence_table(pages, case_id="P10_Test")
    assert table["rows"] == []
    diag = table["extraction_diagnostics"]
    assert diag["symbol_mode"] == "auto_discovered"
    assert diag["symbol_discovery"] == "auto_empty"
    assert diag["total_symbols"] == 0
    assert diag["table_or_image_hint"] is True
    assert diag["vision_recommended"] is True
    # Sparse auto-discovery (<4 symbols) on a Table I paper must also recommend Vision (e.g. P04)
    sparse_pages = [
        {
            "page": 2,
            "doc_id": "p04_sparse",
            "source_hash": "d" * 64,
            "text": "Table I lists all antenna dimensions. Substrate thickness h = 1.0 mm.",
        }
    ]
    sparse_table = build_parameter_evidence_table(sparse_pages, case_id="P04_Sparse")
    assert sparse_table["extraction_diagnostics"]["bound_count"] == 1
    assert sparse_table["extraction_diagnostics"]["vision_recommended"] is True


# ---------------------------------------------------------------------------
# Deliverable 2: vision_extract mixed-unit comparison, conflicts, CLI -> read_case
# ---------------------------------------------------------------------------


def test_compare_table_extractions_mixed_physical_dimensions():
    pass1 = {
        "parameters": {
            "L1": {"value": 150.0, "unit": "um"},
            "W1": {"value": 0.4, "unit": "mm"},
        },
        "raw_vision_tables": [
            {
                "table_id": "Table I",
                "page": 2,
                "rows": [
                    {"symbol": "L1", "value": 150, "unit": "µm", "source_ref": "p2"},
                    {"symbol": "W1", "value": 0.4, "unit": "mm", "source_ref": "p2"},
                    {"symbol": "R1", "value": 10, "unit": "kΩ", "source_ref": "p2"},
                    {"symbol": "R3", "value": 60, "unit": "Ω", "source_ref": "p2"},
                    {"symbol": "C1", "value": 1.5, "unit": "pF", "source_ref": "p2"},
                    {"symbol": "L_choke", "value": 0.002, "unit": "uH", "source_ref": "p2"},
                    {"symbol": "f0", "value": 92.5, "unit": "GHz", "source_ref": "p2"},
                    {"symbol": "bad_dim", "value": 1.0, "unit": "mm", "source_ref": "p2"},
                ],
            }
        ],
    }
    pass2 = {
        "raw_vision_tables": [
            {
                "table_id": "Table I",
                "page": 2,
                "rows": [
                    {"symbol": "L1", "value": 0.15, "unit": "mm", "source_ref": "p2"},
                    {"symbol": "W1", "value": 0.4, "unit": "mm", "source_ref": "p2"},
                    {"symbol": "R1", "value": 10000, "unit": "ohm", "source_ref": "p2"},
                    {"symbol": "R3", "value": 50, "unit": "ohm", "source_ref": "p2"},
                    {"symbol": "C1", "value": 0.0015, "unit": "nF", "source_ref": "p2"},
                    {"symbol": "L_choke", "value": 2.0, "unit": "nH", "source_ref": "p2"},
                    {"symbol": "f0", "value": 92500, "unit": "MHz", "source_ref": "p2"},
                    {"symbol": "bad_dim", "value": 1.0, "unit": "ohm", "source_ref": "p2"},
                ],
            }
        ]
    }
    report = compare_table_extractions(pass1, pass2)
    by_sym = {row["symbol"]: row for row in report["rows"]}
    assert by_sym["L1"]["status"] == "agree"
    assert by_sym["W1"]["status"] == "agree"
    assert by_sym["R1"]["status"] == "agree"
    assert by_sym["C1"]["status"] == "agree"
    assert by_sym["L_choke"]["status"] == "agree"
    assert by_sym["f0"]["status"] == "agree"
    assert by_sym["R3"]["status"] == "disagreement"
    assert by_sym["bad_dim"]["status"] == "disagreement"
    assert report["all_agree"] is False


def test_vision_extract_cli_persists_modeling_spec_and_conflict_and_read_case_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "papers" / "sample.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(_minimal_pdf_bytes("Table I dimensions W4=0.10 mm and R1=10 kohm"))

    crop_json_path = tmp_path / "crops.json"
    crop_json_path.write_text(json.dumps({"table1": [1, [0.0, 0.0, 1.0, 1.0]]}), encoding="utf-8")

    # Stub PDF rendering & cropping to avoid requiring pypdfium2/PIL in unit test
    def _fake_render(src: Path, pages: list[int], out_dir: str | Path, *, dpi: int = 300) -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for p in pages:
            fp = out / f"page_{p}_{dpi}dpi.png"
            fp.write_bytes(_minimal_png_bytes())
            paths.append(fp)
        return paths

    def _fake_crop(img: Path, box: tuple[float, float, float, float], *, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(_minimal_png_bytes())
        return output_path

    pass1_payload = {
        "schema_version": "paper_modeling_spec_v1",
        "case_id": "P99_VisionCLI",
        "source_pdf": str(pdf_path),
        "source_sha256": "0" * 64,
        "extractor": {
            "backend": "openai_compatible_vision",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "pages_rendered": [1],
            "dpi": 300,
        },
        "antenna_type": "Test patch with resistor",
        "frequency_band_ghz": {"f_min": 24.0, "f_max": 46.0, "f0": 35.0, "provenance": "paper_explicit", "source_ref": "p1"},
        "target_metrics": {
            "element_s11_band_ghz": [24.0, 46.0],
            "element_s11_threshold_db": -10.0,
            "element_isolation_db": None,
            "element_gain_dbi": None,
            "array_size": "1x1",
            "array_active_s11_band_ghz": None,
            "array_scan_range_deg": None,
        },
        "stackup": [
            {
                "layer_id": "sub1",
                "order_bottom_to_top": 1,
                "material": "FR-4",
                "permittivity": 4.4,
                "loss_tangent": 0.02,
                "thickness_mm": 1.0,
                "role": "substrate",
                "provenance": "paper_explicit",
                "source_ref": "p1",
            }
        ],
        "parameters": {
            "W4": {"value": 0.10, "unit": "mm", "description": "slot width", "provenance": "paper_explicit", "source_ref": "Table I"},
        },
        "topology_notes": {
            "radiator": "patch",
            "feed": "probe",
            "vias": "none",
            "blindness_mitigation": "none",
            "coordinate_conventions": "Z up",
        },
        "unknowns": [],
        "raw_vision_tables": [
            {
                "table_id": "Table I",
                "page": 1,
                "rows": [
                    {"symbol": "W4", "value": 0.10, "unit": "mm", "source_ref": "Table I row 1"},
                    {"symbol": "W4", "value": 0.20, "unit": "mm", "source_ref": "Table I row 2"},
                    {"symbol": "R1", "value": 10, "unit": "kohm", "source_ref": "Table I row 3"},
                ],
            }
        ],
    }
    pass2_payload = {
        "raw_vision_tables": [
            {
                "table_id": "Table I",
                "page": 1,
                "rows": [
                    {"symbol": "W4", "value": 0.10, "unit": "mm", "source_ref": "Table I"},
                    {"symbol": "R1", "value": 10000, "unit": "ohm", "source_ref": "Table I"},
                ],
            }
        ],
        "geometry_mapping": {
            "W4": {"description": "slot width", "source_ref": "Fig. 1", "geometry_provenance": "paper_explicit", "uncertainty": "none"}
        },
        "stackup_bottom_to_top": ["sub1"],
        "unknowns": [],
    }
    responses = [pass1_payload, pass2_payload]

    def _fake_complete_json(self: OpenAICompatibleVisionClient, prompt: str, image_paths: list[Any], *, validate_spec: bool = False) -> dict:
        return responses.pop(0)

    monkeypatch.setattr("antenna_agent.papers.vision_extract.render_pdf_pages", _fake_render)
    monkeypatch.setattr("antenna_agent.papers.vision_extract.crop_region", _fake_crop)
    monkeypatch.setattr(OpenAICompatibleVisionClient, "complete_json", _fake_complete_json)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-dummy-key-do-not-leak")

    parser = build_parser()
    args = parser.parse_args(
        [
            "vision-extract",
            "--workspace",
            str(tmp_path),
            "--case-id",
            "P99_VisionCLI",
            "--source",
            "papers/sample.pdf",
            "--pages",
            "1",
            "--crop-json",
            "crops.json",
        ]
    )
    report, code = _cmd_vision_extract(args, tmp_path)
    assert code == 0, report
    assert report["ok"] is True
    assert report["spec_rel"] == "reports/development/cases/P99_VisionCLI/modeling_spec.json"
    assert report["hfss_solved"] is False
    assert "test-only-dummy-key" not in json.dumps(report)

    spec_file = tmp_path / report["spec_rel"]
    assert spec_file.is_file()
    spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
    assert any(
        u.get("kind") == "duplicate_symbol_conflict" and u.get("symbol") == "W4"
        for u in spec_data["unknowns"]
    )

    # Verify Stage 3 Agent tool `read_case(kind="modeling_spec")` reads it seamlessly!
    ctx = ToolContext(workspace=tmp_path, case_id="P99_VisionCLI")
    read_res = execute_tool(
        ctx=ctx, name="read_case", arguments={"kind": "modeling_spec"}, evidence_blocks={}
    )
    assert read_res["ok"] is True, read_res
    assert read_res["modeling_spec"]["case_id"] == "P99_VisionCLI"
    assert read_res["report_rel"] == report["spec_rel"]


# ---------------------------------------------------------------------------
# Deliverable 3: clean-workspace `kb install-packs` approval UX + audit ledger
# ---------------------------------------------------------------------------


def test_kb_install_packs_fails_closed_without_flag_and_succeeds_with_signed_init(tmp_path: Path):
    ws = tmp_path / "fresh_kb_ws"
    ws.mkdir()
    assert get_approval_mode(ws) != "off"

    parser = build_parser()
    # 1) Without --init-trust-and-approve: MUST fail closed (Level 3 preserved) with remediation hint
    args_denied = parser.parse_args(
        ["kb", "install-packs", "--workspace", str(ws), "--pack-id", "rf_substrates"]
    )
    rep_denied, code_denied = _cmd_kb(args_denied, ws)
    assert code_denied == 1
    assert rep_denied["ok"] is False
    assert rep_denied["error_type"] == "approval_untrusted"
    assert "--init-trust-and-approve" in rep_denied["remediation"]

    # 2) With --init-trust-and-approve: initializes trust, signs & consumes real approvals, installs & indexes!
    args_ok = parser.parse_args(
        [
            "kb",
            "install-packs",
            "--workspace",
            str(ws),
            "--pack-id",
            "rf_substrates",
            "--init-trust-and-approve",
        ]
    )
    rep_ok, code_ok = _cmd_kb(args_ok, ws)
    assert code_ok == 0, rep_ok
    assert rep_ok["ok"] is True
    assert rep_ok["install"]["ok"] is True
    assert rep_ok["catalog"]["ok"] is True
    # Security mode must NOT be downgraded to off!
    assert get_approval_mode(ws) != "off"
    # Signed approval audit ledger MUST record issued/consumed events
    ledger_path = ws / "reports" / "development" / "approvals" / "ledger.jsonl"
    assert ledger_path.is_file()
    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = {e.get("event") for e in events}
    assert "issued" in event_types and "consumed" in event_types
    # Catalog query must work immediately
    hit = search_catalog(ws, "RO4350B", top_k=3)
    assert hit["ok"] is True and len(hit["hits"]) >= 1


def test_part1_preserves_frozen_contracts():
    assert len(BUILDER_OPERATIONS) == 6
    assert len(ADVANCED_BUILDER_OPERATIONS) == 13
    assert len(TOOL_SCHEMAS) == 16
    assert len(ALLOWED_TOOL_NAMES) == 32
