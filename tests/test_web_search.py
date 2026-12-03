"""Phase 3 tests: policy-gated online web_search, agent tool integration, and hooks."""

from __future__ import annotations

import json

import pytest

from antenna_agent.agent.tools import (
    ALLOWED_TOOL_NAMES,
    TOOL_SCHEMAS,
    ToolContext,
    execute_tool,
)
from antenna_agent.hfss.live_backend import _playbook_hints_for_validation_errors
from antenna_agent.knowledge.catalog_db import rebuild_catalog
from antenna_agent.knowledge.packs import install_core_knowledge_packs
from antenna_agent.knowledge.web_search import web_search
from antenna_agent.modeling import ANTENNA_RECIPE_SCHEMA, compile_antenna_recipe, planar_multilayer_array_recipe


def _mock_web_transport(url: str, headers: dict[str, str], data: bytes | None, timeout: float) -> bytes:
    if "html.duckduckgo.com" in url:
        return (
            b'<html><body>'
            b'<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Faedt.docs.pyansys.com%2Fversion%2F1.8%2F">PyAEDT 1.8 HFSS Docs</a>'
            b'<a class="result__snippet">Official PyAEDT 1.8 documentation for HFSS wave ports and sweeps.</a>'
            b'<a class="result__a" href="https://ieeexplore.ieee.org/document/999999">Wideband ME Dipole Array</a>'
            b'<div class="result__snippet">Millimeter-wave dual-polarized magneto-electric dipole phased array.</div>'
            b"</body></html>"
        )
    if "api.tavily.com" in url:
        return json.dumps(
            {
                "results": [
                    {
                        "title": "Rogers RO4350B Datasheet",
                        "url": "https://www.rogerscorp.com/ro4350b",
                        "content": "Nominal permittivity 3.48 at 10 GHz, design Dk 3.66.",
                    }
                ]
            }
        ).encode("utf-8")
    if "api.search.brave.com" in url:
        return json.dumps(
            {
                "web": {
                    "results": [
                        {
                            "title": "HFSS Floquet Port Guide",
                            "url": "https://ansyshelp.ansys.com/floquet",
                            "description": "Primary and Secondary periodic boundary conditions.",
                        }
                    ]
                }
            }
        ).encode("utf-8")
    if "google.serper.dev" in url:
        return json.dumps(
            {
                "organic": [
                    {
                        "title": "Ka-Band Phased Array Survey",
                        "link": "https://example.org/ka-survey",
                        "snippet": "Wide-angle scanning phased array architectures.",
                    }
                ]
            }
        ).encode("utf-8")
    if "api.openalex.org" in url:
        return json.dumps({"results": []}).encode("utf-8")
    if "export.arxiv.org" in url:
        return (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<feed xmlns="http://www.w3.org/2005/Atom">'
            b"<entry>"
            b"<id>http://arxiv.org/abs/2501.00001v1</id>"
            b"<published>2025-01-10T00:00:00Z</published>"
            b"<title>28 GHz Wideband ME Dipole</title>"
            b"<summary>Compact millimeter-wave dual-polarized element.</summary>"
            b"<author><name>D. Zhang</name></author>"
            b"</entry></feed>"
        )
    if "api.crossref.org" in url:
        return json.dumps({"message": {"items": []}}).encode("utf-8")
    raise AssertionError(f"Unexpected URL: {url}")


def test_web_search_disabled_by_default_makes_zero_network_calls():
    def _boom(*_args, **_kwargs):
        raise AssertionError("network must NEVER be called when allow_web_search=False")

    res = web_search("HFSS wave port", transport=_boom)
    assert res["ok"] is False
    assert res["error_type"] == "disabled"
    assert res["network_executed"] is False
    assert res["hits"] == []


def test_web_search_ddg_and_academic_evidence_contract():
    res = web_search(
        "PyAEDT 1.8 wave port",
        allow_web_search=True,
        provider="ddg",
        max_results=5,
        transport=_mock_web_transport,
    )
    assert res["ok"] is True
    assert res["network_executed"] is True
    assert res["evidence_kind"] == "web_search_external"
    assert res["paper_explicit"] is False
    assert res["hit_count"] == 2
    assert res["hits"][0]["url"] == "https://aedt.docs.pyansys.com/version/1.8/"
    assert res["hits"][0]["evidence_id"].startswith("web:")
    assert res["new_evidence_ids"] == [h["evidence_id"] for h in res["hits"]]
    assert len(res["context_blocks"]) == 2
    assert res["context_blocks"][0]["evidence_kind"] == "web_search_external"

    acad = web_search(
        "28 GHz ME dipole",
        allow_web_search=True,
        provider="academic",
        max_results=5,
        transport=_mock_web_transport,
    )
    assert acad["ok"] is True
    assert acad["hit_count"] == 1
    assert acad["hits"][0]["provider"] == "academic:arxiv"


def test_web_search_keyed_providers_never_leak_api_keys():
    secret = "sk-SUPER-SECRET-KEY-987654"
    for prov, env_key in (
        ("tavily", "TAVILY_API_KEY"),
        ("brave", "BRAVE_API_KEY"),
        ("serper", "SERPER_API_KEY"),
    ):
        res = web_search(
            "RO4350B",
            allow_web_search=True,
            provider=prov,
            transport=_mock_web_transport,
            env={env_key: secret},
        )
        assert res["ok"] is True, (prov, res)
        assert secret not in json.dumps(res)

        missing = web_search(
            "RO4350B",
            allow_web_search=True,
            provider=prov,
            transport=_mock_web_transport,
            env={},
        )
        assert missing["ok"] is False
        assert missing["error_type"] == "not_configured"


def test_agent_tool_web_search_and_catalog_preserve_16_tools(make_workspace):
    assert len(TOOL_SCHEMAS) == 16
    assert len(ALLOWED_TOOL_NAMES) == 32

    ws = make_workspace(name="p3_agent_web", seed_examples=False)
    install_core_knowledge_packs(ws)
    rebuild_catalog(ws)

    # 1. Default ctx has allow_web_search=False -> strictly blocked
    ctx_off = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=("shared_materials", "shared_hfss_2026_1", "shared_pyaedt_1_8"),
    )
    denied = execute_tool(
        name="route_knowledge",
        arguments={"question": "PyAEDT wave port", "mode": "web"},
        ctx=ctx_off,
        evidence_blocks=[],
    )
    assert denied["ok"] is False
    assert denied["error_type"] == "disabled"

    # 2. Authorized ctx runs web search and returns citable web:... context_blocks
    ctx_on = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=("shared_materials", "shared_hfss_2026_1", "shared_pyaedt_1_8"),
        allow_web_search=True,
        web_search_transport=_mock_web_transport,
    )
    web_out = execute_tool(
        name="route_knowledge",
        arguments={"question": "PyAEDT wave port", "mode": "web", "provider": "ddg"},
        ctx=ctx_on,
        evidence_blocks=[],
    )
    assert web_out["ok"] is True
    assert web_out["new_evidence_ids"]
    eid = web_out["new_evidence_ids"][0]
    assert eid.startswith("web:")

    # finish_answer citing the returned web:... block must pass citation verification!
    fin = execute_tool(
        name="finish_answer",
        arguments={
            "answer": "According to the PyAEDT 1.8 docs, wave_port configures modal excitations.",
            "citations": [{"evidence_id": eid}],
        },
        ctx=ctx_on,
        evidence_blocks=web_out["context_blocks"],
    )
    assert fin["ok"] is True
    assert fin["citation_ok"] is True

    # 3. Catalog mode queries SQLite FTS5 + RF substrate datasheet cleanly
    cat_out = execute_tool(
        name="route_knowledge",
        arguments={
            "question": "RO4350B",
            "mode": "catalog",
            "material_name": "RO4350B",
            "freq_ghz": 28.0,
        },
        ctx=ctx_on,
        evidence_blocks=[],
    )
    assert cat_out["ok"] is True
    assert cat_out["materials"]
    assert cat_out["materials"][0]["name"] == "RO4350B"


def test_recipe_material_datasheet_resolution():
    recipe = planar_multilayer_array_recipe()
    assert recipe["schema_version"] == ANTENNA_RECIPE_SCHEMA
    recipe["materials"] = [
        {"name": "RT/duroid 5880", "from_kb": True},
        {"name": "Astra MT77", "from_kb": True},
    ]
    recipe["stackup"]["layers"][0]["material"] = "RT/duroid 5880"
    recipe["stackup"]["layers"][1]["material"] = "Astra MT77"

    plan = compile_antenna_recipe(recipe)
    assert plan["status"] == "executable", plan
    mats = {material["name"]: material for material in plan["materials"]}
    assert mats["RT_duroid_5880"]["permittivity"] == pytest.approx(2.2)
    assert mats["RT_duroid_5880"]["dielectric_loss_tangent"] == pytest.approx(0.0009)
    assert mats["RT_duroid_5880"]["provenance"] == "theory_estimate"
    assert mats["Astra_MT77"]["permittivity"] == pytest.approx(3.0)
    assert mats["Astra_MT77"]["provenance"] == "theory_estimate"


def test_playbook_hints_for_hfss_validation_errors():
    # Playbook hints on HFSS validation errors
    hints = _playbook_hints_for_validation_errors(
        [
            "SDK analyze returned False",
            "[error] Parts Via and Laminate intersect.",
            "[error] Wave port Port1 missing PEC cap inside air region.",
        ]
    )
    assert len(hints) >= 2
    assert any("keep_originals=True" in h["fix"] for h in hints)
    assert any("PEC cap" in h["fix"] or "RenormImp" in h["fix"] for h in hints)


def test_deepseek_client_builtin_web_search_injection():
    from antenna_agent.llm.client import DEEPSEEK_BUILTIN_WEB_TOOLS, DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config

    assert DEEPSEEK_BUILTIN_WEB_TOOLS == [
        {"type": "deepseek_web_search", "name": "deepseek_web_search"},
        {"type": "deepseek_read_url", "name": "deepseek_read_url"},
    ]
    tools_before = json.dumps(TOOL_SCHEMAS, sort_keys=True)
    messages = [{"role": "user", "content": "hi"}]

    cfg = load_deepseek_config()

    # Default (allow_web_search=False): body identical to before, caller list reused.
    client_off = DeepSeekClient(cfg, api_key="sk-test-off")
    body_off = client_off.build_request_body(messages=messages, tools=TOOL_SCHEMAS)
    assert "deepseek_web_search" not in json.dumps(body_off)
    assert "deepseek_read_url" not in json.dumps(body_off)
    assert body_off["tools"] is TOOL_SCHEMAS

    # Enabled on DeepSeek provider: builtin tools appended in a NEW list.
    client_on = DeepSeekClient(cfg, api_key="sk-test-on", allow_web_search=True)
    body_on = client_on.build_request_body(messages=messages, tools=TOOL_SCHEMAS)
    assert body_on["tools"] is not TOOL_SCHEMAS
    assert len(body_on["tools"]) == len(TOOL_SCHEMAS) + 2
    names = [
        t.get("name") or (t.get("function") or {}).get("name") for t in body_on["tools"]
    ]
    assert "deepseek_web_search" in names
    assert "deepseek_read_url" in names
    # Caller tools list (TOOL_SCHEMAS) is NEVER mutated.
    assert len(TOOL_SCHEMAS) == 16
    assert json.dumps(TOOL_SCHEMAS, sort_keys=True) == tools_before

    # Per-call override False beats the client flag.
    body_override = client_on.build_request_body(
        messages=messages, tools=TOOL_SCHEMAS, enable_builtin_web_search=False
    )
    assert body_override["tools"] is TOOL_SCHEMAS
    assert "deepseek_web_search" not in json.dumps(body_override)

    # Per-call override True works even when client flag is off; no tools -> builtin only.
    body_notools = client_off.build_request_body(
        messages=messages, enable_builtin_web_search=True
    )
    assert body_notools["tools"] == DEEPSEEK_BUILTIN_WEB_TOOLS

    # Dedup by name/type: pre-existing builtin entries are not duplicated.
    pre = [{"type": "deepseek_web_search", "name": "deepseek_web_search"}]
    body_dup = client_on.build_request_body(messages=messages, tools=pre)
    assert len(body_dup["tools"]) == 2
    assert len([t for t in body_dup["tools"] if t.get("name") == "deepseek_web_search"]) == 1
    assert len(pre) == 1

    # Gemini backend: NEVER injected even when enabled.
    gemini_cfg = load_deepseek_config(
        overrides={
            "provider": "openai_compatible",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key_env": "GEMINI_API_KEY",
            "model": "models/gemini-2.0-flash",
            "context_window_tokens": 32768,
            "max_output_tokens": 4096,
            "token_safety_margin": 2048,
            "allow_unverified_limits": True,
        }
    )
    client_gem = DeepSeekClient(gemini_cfg, api_key="sk-test-gem", allow_web_search=True)
    body_gem = client_gem.build_request_body(messages=messages, tools=TOOL_SCHEMAS)
    assert "deepseek_web_search" not in json.dumps(body_gem)
    assert "deepseek_read_url" not in json.dumps(body_gem)
    assert len(body_gem["tools"]) == 16
    assert json.dumps(TOOL_SCHEMAS, sort_keys=True) == tools_before


def test_web_search_deepseek_search_provider_contract():
    secret = "sk-deepseek-SEARCH-KEY-31415"
    seen: list[dict] = []

    def _ds_transport(url, headers, data, timeout):
        seen.append({"url": url, "headers": dict(headers), "data": data})
        return json.dumps(
            {
                "results": [
                    {
                        "title": "Wideband ME Dipole Array",
                        "url": "https://example.org/me-dipole",
                        "snippet": "Millimeter-wave dual-pol array.",
                        "rerank_score": 0.91,
                    },
                    {
                        "title": "HFSS Wave Port Guide",
                        "url": "https://example.org/wave-port",
                        "summary": "Modal excitation setup.",
                    },
                ]
            }
        ).encode("utf-8")

    res = web_search(
        "ME dipole",
        allow_web_search=True,
        provider="deepseek_search",
        max_results=5,
        transport=_ds_transport,
        env={"DEEPSEEK_API_KEY": secret},
    )
    assert res["ok"] is True
    assert res["network_executed"] is True
    assert res["providers_used"] == ["deepseek_search"]
    assert res["hit_count"] == 2
    assert seen[0]["url"] == "https://api.deepseek.com/v1/tools/search"
    assert seen[0]["headers"]["Authorization"] == f"Bearer {secret}"
    assert json.loads(seen[0]["data"].decode("utf-8")) == {
        "query": "ME dipole",
        "count": 5,
        "need_content": False,
    }
    assert res["hits"][0]["provider"] == "deepseek_search"
    assert res["hits"][0]["evidence_id"].startswith("web:")
    assert res["hits"][0]["snippet"] == "Millimeter-wave dual-pol array."
    assert res["hits"][0]["rerank_score"] == 0.91
    # snippet falls back to summary/content
    assert res["hits"][1]["snippet"] == "Modal excitation setup."
    assert res["new_evidence_ids"] == [h["evidence_id"] for h in res["hits"]]
    assert len(res["context_blocks"]) == 2
    assert res["context_blocks"][0]["evidence_kind"] == "web_search_external"
    # Key is NEVER echoed in the result.
    assert secret not in json.dumps(res)

    # "data" payload key is also accepted.
    def _ds_data_transport(url, headers, data, timeout):
        return json.dumps(
            {"data": [{"title": "T", "url": "https://x.org", "content": "body text"}]}
        ).encode("utf-8")

    res_data = web_search(
        "q",
        allow_web_search=True,
        provider="deepseek_search",
        max_results=3,
        transport=_ds_data_transport,
        env={"DEEPSEEK_API_KEY": secret},
    )
    assert res_data["ok"] is True
    assert res_data["hit_count"] == 1
    assert res_data["hits"][0]["snippet"] == "body text"

    # Missing DEEPSEEK_API_KEY -> not_configured with zero network.
    def _boom(*_args, **_kwargs):
        raise AssertionError("network must not be called without DEEPSEEK_API_KEY")

    missing = web_search(
        "q",
        allow_web_search=True,
        provider="deepseek_search",
        transport=_boom,
        env={},
    )
    assert missing["ok"] is False
    assert missing["error_type"] == "not_configured"
    assert missing["network_executed"] is False
    assert secret not in json.dumps(missing)

    # auto fallback must NOT activate deepseek_search even when the key is set.
    auto = web_search(
        "PyAEDT wave port",
        allow_web_search=True,
        provider="auto",
        transport=_mock_web_transport,
        env={"DEEPSEEK_API_KEY": secret},
    )
    assert "deepseek_search" not in auto["providers_used"]
    assert set(auto["providers_used"]) <= {"ddg", "academic"}
    assert secret not in json.dumps(auto)

    # Policy gate still wins: allow_web_search=False refuses before any network.
    denied = web_search("q", provider="deepseek_search", env={"DEEPSEEK_API_KEY": secret})
    assert denied["ok"] is False
    assert denied["error_type"] == "disabled"
    assert denied["network_executed"] is False
