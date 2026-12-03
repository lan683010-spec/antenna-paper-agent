"""Offline acceptance of the vision contract and real PDF/image I/O.

Live provider calls are deliberately excluded. Use injected HTTP doubles, and
write all test artifacts under the explicitly authorized P01 render directory.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import pytest

from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
from antenna_agent.papers.modeling_spec import (
    MODELING_SPEC_SCHEMA, REQUIRED_METRICS, merge_text_and_vision_specs, normalize_length_mm,
    validate_modeling_spec,
)
from antenna_agent.papers.vision_extract import (
    OpenAICompatibleVisionClient, VisionExtractionError, compare_table_extractions,
    crop_region, extract_paper_modeling_spec, find_candidate_spec_pages,
    load_api_key, redact_secrets, render_pdf_pages,
)


@pytest.fixture
def tmp_path(request):
    """Allow a strictly scoped PNG output directory for shared-worktree runs."""
    configured = os.environ.get("ANTENNA_VISION_TEST_OUTPUT_DIR")
    if configured:
        path = Path(configured)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return request.getfixturevalue("tmp_path_factory").mktemp("vision")


@pytest.fixture
def spec():
    return {
        "schema_version": MODELING_SPEC_SCHEMA, "case_id": "offline-case",
        "source_pdf": "paper.pdf", "source_sha256": "a" * 64,
        "extractor": {"backend": "openai_compatible_vision", "provider": "gemini",
                      "model": "test-model", "base_url": "https://example.test/v1",
                      "pages_rendered": [1], "dpi": 300},
        "antenna_type": "arbitrary-test-antenna",
        "frequency_band_ghz": {"f_min": 20, "f_max": 30, "f0": None,
                               "provenance": "paper_explicit", "source_ref": "p1 text"},
        "target_metrics": {**dict.fromkeys(REQUIRED_METRICS), "element_s11_threshold_db": -10},
        "stackup": [{"layer_id": "bottom", "order_bottom_to_top": 1,
                     "material": "paper dielectric", "permittivity": 3.6,
                     "loss_tangent": None, "thickness_mm": 0.4, "role": "substrate",
                     "provenance": "paper_explicit", "source_ref": "p1 Fig. 1"}],
        "parameters": {"a": {"value": 1.2, "unit": "mm", "description": "Patch x extent in Fig. 1",
                             "provenance": "paper_explicit", "source_ref": "p1 Table I"}},
        "topology_notes": dict.fromkeys(["radiator", "feed", "vias", "blindness_mitigation", "coordinate_conventions"], "Unknown"),
        "unknowns": [],
        "raw_vision_tables": [{"table_id": "I", "page": 1,
                               "rows": [{"symbol": "a", "value": 1.2, "unit": "mm", "source_ref": "p1 Table I"}]}],
    }


def response(value, *, finish="stop", raw=False):
    content = value if raw else json.dumps(value)
    body = json.dumps({"choices": [{"finish_reason": finish, "message": {"content": content}}]}).encode()
    return TransportResponse(200, {}, body)


@pytest.mark.parametrize("unit,value,expected", [("mm", 2, 2), ("cm", 2, 20), ("m", 2, 2000),
    ("um", 2, .002), ("µm", 2, .002), ("mil", 2, .0508), ("in", 2, 50.8)])
def test_normalize(unit, value, expected):
    assert normalize_length_mm(value, unit) == pytest.approx(expected)


@pytest.mark.parametrize("value,unit", [(math.nan, "mm"), (math.inf, "mm"), (True, "mm"), ("1", "mm"),
    (1, "inch"), (1, "GHz"), (1e308, "m"), (10**1000, "mm")])
def test_normalize_rejects(value, unit):
    with pytest.raises(ValueError):
        normalize_length_mm(value, unit)


def test_contract_valid_unknowns_are_not_zero(spec):
    result = validate_modeling_spec(spec)
    assert result["ok"] and result["warnings"]
    assert spec["stackup"][0]["loss_tangent"] is None


def test_raw_vision_tables_allow_mixed_units_without_relaxing_parameters(spec):
    spec["raw_vision_tables"][0]["rows"].extend([
        {"symbol": "R1", "value": 10, "unit": "kohm", "source_ref": "p1 Table I"},
        {"symbol": "C1", "value": 2, "unit": "pF", "source_ref": "p1 Table I"},
        {"symbol": "L1", "value": 3, "unit": "nH", "source_ref": "p1 Table I"},
    ])
    assert validate_modeling_spec(spec)["ok"] is True

    spec["parameters"]["R1"] = {
        "value": 10,
        "unit": "kohm",
        "description": "not a geometric length",
        "provenance": "paper_explicit",
        "source_ref": "p1 Table I",
    }
    assert validate_modeling_spec(spec)["ok"] is False


@pytest.mark.parametrize("mutation", [
    lambda s: s.pop("target_metrics"),
    lambda s: s["target_metrics"].pop("array_size"),
    lambda s: s["target_metrics"].update(element_s11_band_ghz="20-30"),
    lambda s: s.update(source_sha256="bad"),
    lambda s: s["parameters"]["a"].update(value=math.nan),
    lambda s: s["target_metrics"].update(gain=math.inf),
    lambda s: s["parameters"]["a"].update(unit="GHz"),
    lambda s: s["parameters"]["a"].update(provenance="verified"),
    lambda s: s["parameters"]["a"].pop("source_ref"),
    lambda s: s["parameters"]["a"].update(description=None),
    lambda s: s["parameters"]["a"].update(value=None),
    lambda s: s["stackup"][0].update(thickness_mm=0),
    lambda s: s["stackup"][0].update(thickness_mm=-1),
    lambda s: s["stackup"][0].update(order_bottom_to_top=2),
    lambda s: s["stackup"][0].update(order_bottom_to_top=True),
    lambda s: s["extractor"].update(dpi=200),
    lambda s: s["extractor"].update(pages_rendered=[0]),
    lambda s: s["frequency_band_ghz"].update(f_min=40),
    lambda s: s["parameters"].update(h1={"value": 0, "unit": "mm", "description": "Layer thickness", "provenance": "derived", "source_ref": "calculation"}),
])
def test_contract_rejects(spec, mutation):
    mutation(spec)
    assert not validate_modeling_spec(spec)["ok"]


def test_merge_preserves_input_conflict_and_unit_equivalence(spec):
    other = copy.deepcopy(spec)
    before = copy.deepcopy(spec)
    other["parameters"]["a"].update(value=.12, unit="cm", source_ref="p1 Fig. 1")
    merged = merge_text_and_vision_specs(spec, other)
    assert not merged["unknowns"]
    assert merged["parameters"]["a"]["observations"][0]["unit"] == "cm"
    other["parameters"]["a"]["value"] = .13
    merged = merge_text_and_vision_specs(spec, other)
    assert merged["parameters"]["a"]["value"] == 1.2
    assert merged["unknowns"][0]["kind"] == "numeric_conflict"
    assert spec == before


def test_merge_compares_layers_and_metric_arrays(spec):
    other = copy.deepcopy(spec)
    other["stackup"][0]["thickness_mm"] = .5
    spec["target_metrics"]["band_ghz"] = [20, 30]
    other["target_metrics"]["band_ghz"] = [22, 30]
    merged = merge_text_and_vision_specs(spec, other)
    assert len(merged["stackup"]) == 1
    assert {x["path"] for x in merged["unknowns"]} == {"stackup.bottom.thickness_mm", "target_metrics.band_ghz"}


def test_cross_case_merge_rejected(spec):
    other = copy.deepcopy(spec)
    other["case_id"] = "other-case"
    with pytest.raises(ValueError, match="case_id"):
        merge_text_and_vision_specs(spec, other)


@pytest.fixture
def png(tmp_path):
    from PIL import Image
    path = tmp_path / "test.png"
    with Image.new("RGB", (100, 200), "white") as im:
        im.save(path)
    return path


def test_payload_and_offline_schema(spec, png):
    transport = ScriptedTransport([response(spec)])
    client = OpenAICompatibleVisionClient(transport=transport, api_key="fake-credential")
    assert client.complete_json("Extract", [png], validate_spec=True) == spec
    call = transport.calls[0]
    payload = json.loads(call["body"])
    assert call["url"].endswith("/v1beta/openai/chat/completions")
    assert call["headers"]["Authorization"] == "<redacted>"
    assert [m["role"] for m in payload["messages"]] == ["user"]
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "fake-credential" not in repr(client)


@pytest.mark.parametrize("raw", ['```json\n{}\n```', '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', '[]', '{} extra'])
def test_strict_json(raw):
    client = OpenAICompatibleVisionClient(transport=ScriptedTransport([response(raw, raw=True)]))
    with pytest.raises(VisionExtractionError, match="strict JSON"):
        client.complete_json("test", [])


def test_truncated_or_invalid_schema_rejected(spec):
    transport = ScriptedTransport([response(spec, finish="length"), response({})])
    client = OpenAICompatibleVisionClient(transport=transport)
    with pytest.raises(VisionExtractionError):
        client.complete_json("test", [])
    with pytest.raises(VisionExtractionError, match="Invalid modeling spec"):
        client.complete_json("test", [], validate_spec=True)


def test_secret_suppression(monkeypatch):
    secret = "fake-secret-do-not-echo"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    transport = ScriptedTransport([RuntimeError(secret), TransportResponse(403, {}, secret.encode())])
    client = OpenAICompatibleVisionClient(transport=transport)
    for _ in range(2):
        with pytest.raises(VisionExtractionError) as caught:
            client.complete_json("test", [])
        assert secret not in str(caught.value)
        assert caught.value.__suppress_context__ or "body suppressed" in str(caught.value)
    assert secret not in redact_secrets(secret)
    assert "sk-1234567890abcdef" not in redact_secrets("key=sk-1234567890abcdef")


def test_saved_key_in_memory(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: '{"keys":{"gemini":"fake-saved-secret"}}')
    assert load_api_key("GEMINI_API_KEY", saved_keys_path="unused") == "fake-saved-secret"
    monkeypatch.setenv("GEMINI_API_KEY", "fake-env-secret")
    assert load_api_key("GEMINI_API_KEY") == "fake-env-secret"


def test_local_provider_without_key(monkeypatch):
    client = OpenAICompatibleVisionClient("openai_compatible", base_url="http://127.0.0.1:11434/v1", model="local-vision", transport=ScriptedTransport([response({"ok": True})]))
    assert client.complete_json("test", []) == {"ok": True}
    assert "Authorization" not in client.transport.calls[0]["headers"]


@pytest.mark.parametrize("url", ["https://secret@example.test", "https://example.test?api_key=secret", "ftp://example.test", ""])
def test_bad_endpoint(url):
    with pytest.raises(ValueError):
        OpenAICompatibleVisionClient("openai_compatible", base_url=url, model="local")


def test_crop_actual_pixels(png):
    from PIL import Image
    cropped = crop_region(png, (.1, .2, .8, .6))
    with Image.open(cropped) as im:
        assert im.size == (70, 80)
    with pytest.raises(ValueError):
        crop_region(png, (0, 0, 1, 1), output_path=png)


@pytest.mark.parametrize("box", [(-.1, 0, 1, 1), (0, 0, 0, 1), (0, math.nan, 1, 1), (0, 0, 2, 1)])
def test_invalid_crop(png, box):
    with pytest.raises(ValueError):
        crop_region(png, box)


def test_verification_union_detects_omission_and_disagreement(spec):
    second = copy.deepcopy(spec)
    second["raw_vision_tables"][0]["rows"][0]["value"] = 1.3
    second["raw_vision_tables"][0]["rows"].append({"symbol": "b", "value": .4, "unit": "mm", "source_ref": "p1 Table I"})
    report = compare_table_extractions(spec, second)
    assert report["row_count"] == 2 and not report["all_agree"]
    assert report["rows"][1]["pass1"] is None


def test_duplicate_symbol_rejected(spec):
    spec["raw_vision_tables"][0]["rows"] *= 2
    with pytest.raises(VisionExtractionError, match="Duplicate"):
        compare_table_extractions(spec, spec)


def test_raw_transcription_strings_and_unreadable_cells(spec):
    second = copy.deepcopy(spec)
    second["raw_vision_tables"][0]["rows"][0]["value"] = "1.2"
    assert compare_table_extractions(spec, second)["all_agree"]
    assert second["raw_vision_tables"][0]["rows"][0]["value"] == "1.2"
    second["raw_vision_tables"][0]["rows"][0]["value"] = None
    assert not compare_table_extractions(spec, second)["all_agree"]


@pytest.fixture
def synthetic_pdf(monkeypatch):
    """Use an in-memory PDF; redirect only its read operations, no PDF writes."""
    import io
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=144, height=144)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 10 Tf 5 100 Td (TABLE I DIMENSIONS Fig. 1 substrate mm) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    raw = buffer.getvalue()
    path = Path("offline-memory.pdf").resolve()
    original_open, original_read = Path.open, Path.read_bytes
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: io.BytesIO(raw) if self.resolve() == path else original_open(self, *a, **kw))
    monkeypatch.setattr(Path, "read_bytes", lambda self: raw if self.resolve() == path else original_read(self))
    import pypdfium2
    original_pdf = pypdfium2.PdfDocument
    monkeypatch.setattr(pypdfium2, "PdfDocument", lambda source, *a, **kw: original_pdf(raw if str(source) == str(path) else source, *a, **kw))
    return path


def test_real_pdf_render_and_candidates(synthetic_pdf, tmp_path):
    from PIL import Image
    assert find_candidate_spec_pages(synthetic_pdf) == [1]
    images = render_pdf_pages(synthetic_pdf, [1], tmp_path, dpi=300)
    with Image.open(images[0]) as im:
        assert im.size == (600, 600)
    with pytest.raises(ValueError):
        render_pdf_pages(synthetic_pdf, [0], tmp_path)
    with pytest.raises(ValueError):
        render_pdf_pages(synthetic_pdf, [2], tmp_path)


def test_complete_offline_two_pass(spec, synthetic_pdf, tmp_path):
    second = {"raw_vision_tables": copy.deepcopy(spec["raw_vision_tables"]),
              "geometry_mapping": {"a": {"description": "Patch x extent", "source_ref": "p1 Fig. 1", "geometry_provenance": "paper_explicit", "uncertainty": ""}},
              "stackup_bottom_to_top": [], "unknowns": []}
    first_transport = ScriptedTransport([response(spec)])
    second_transport = ScriptedTransport([response(second)])
    extracted, report = extract_paper_modeling_spec(synthetic_pdf, case_id="offline-case",
        output_dir=tmp_path, pages=[1], client=OpenAICompatibleVisionClient(transport=first_transport),
        verification_client=OpenAICompatibleVisionClient(model="independent-model", transport=second_transport),
        crop_regions={"table": (1, (0, 0, 1, .5)), "figure": (1, (0, .5, 1, 1))})
    assert validate_modeling_spec(extracted)["ok"]
    assert report["all_agree"] and report["row_count"] == 1
    assert report["pass2_model"] == "independent-model"
    payload = json.loads(second_transport.calls[0]["body"])
    assert '"value": 1.2' not in payload["messages"][0]["content"][0]["text"]
    assert not report["evidence_verified"] and not report["solve_authorized"]
