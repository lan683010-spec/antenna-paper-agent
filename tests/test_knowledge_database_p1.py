"""Phase 1 external domain knowledge database: roles, routing, catalog, packs."""

from __future__ import annotations

import json

import pytest

from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.catalog_db import (
    build_fts_query,
    catalog_stats,
    rebuild_catalog,
    search_catalog,
)
from antenna_agent.knowledge.packs import (
    install_core_knowledge_packs,
    list_core_packs,
    lookup_substrate_material,
)
from antenna_agent.knowledge.pack_import import import_knowledge_pack
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.registry import get_source
from antenna_agent.knowledge.route import (
    _CN_EXPAND,
    expand_query_terms,
    infer_question_roles,
    route_query,
)


def _install_all(ws):
    seed_minimal_pack(ws, ingest=True)
    result = install_core_knowledge_packs(ws)
    assert result["ok"], result
    return result


def _policy(ws, **kwargs):
    return operator_policy(ws, case_id="EngineeringDemo", allow_shared=True, **kwargs)


def test_glossary_is_bilingual_and_large():
    assert len(_CN_EXPAND) >= 120
    terms = expand_query_terms("过孔介质相交报错怎么修")
    assert "via" in terms and "intersect" in terms
    terms = expand_query_terms("扫描盲点色散方程")
    assert "scan" in terms and "blindness" in terms and "dispersion" in terms
    terms = expand_query_terms("同轴 50 欧姆半径比")
    assert "coaxial" in terms
    terms = expand_query_terms("磁电偶极子 L形探针")
    assert "dipole" in terms and "probe" in terms
    terms = expand_query_terms("玻璃通孔 封装天线")
    assert "tgv" in terms and "aip" in terms


def test_role_inference_new_intents():
    assert "material_datasheet" in infer_question_roles("Rogers 4350B 损耗角正切")
    assert "material_datasheet" in infer_question_roles("RT/duroid 5880 介电常数")
    assert "validated_experience" in infer_question_roles("过孔介质相交报错怎么修")
    assert "validated_experience" in infer_question_roles("grpc 卡死 timeout 经验")
    assert "literature_advance" in infer_question_roles("毫米波相控阵最新研究进展")
    assert "literature_advance" in infer_question_roles("ME dipole state-of-the-art survey")
    assert "api_reference" in infer_question_roles("InsertFrequencySweep 参数")
    # Pre-existing exact inferences must not drift.
    assert infer_question_roles("微带贴片怎么估算") == ["theory"]
    assert infer_question_roles("轴比与增益") == ["theory"]


def test_version_filter_exempts_software_independent_roles(make_workspace):
    ws = make_workspace(name="p1_version_exempt", seed_examples=False)
    _install_all(ws)
    policy = _policy(ws, aedt_version="2026.1", pyaedt_version="1.8.0")
    routed = route_query(
        ws,
        "patch antenna wavelength substrate estimate",
        policy=policy,
        roles=["theory", "material_datasheet", "literature_advance"],
    )
    hit_sources = {h["source_id"] for h in routed["hits"]}
    assert "theory.antenna_design_cards" in hit_sources
    # Version filter must not reject version-less software-independent roles.
    assert routed["stop_reason"] is None

    routed = route_query(
        ws,
        "Rogers 4350B 损耗角正切",
        policy=policy,
        roles=["material_datasheet"],
    )
    assert any(h["source_id"] == "materials.rf_substrates" for h in routed["hits"])

    # Software-bound roles still enforce exact version matching.
    routed = route_query(
        ws,
        "lumped port HFSS manual",
        policy=_policy(ws, aedt_version="2019.1"),
        roles=["solver_manual"],
    )
    assert routed["hits"] == []
    assert routed["stop_reason"] in {"role_or_version_filter_empty", "no_keyword_hit"}

    # Version-pinned validated_experience passes only on exact match.
    routed = route_query(
        ws,
        "subtract keep_originals via intersect fix",
        policy=_policy(ws, aedt_version="2026.1", pyaedt_version="1.8.0"),
        roles=["validated_experience"],
    )
    assert any(h["source_id"] == "hfss.2026_1.local_playbooks" for h in routed["hits"])


@pytest.mark.parametrize(
    "question,expect_source",
    [
        ("过孔介质相交报错怎么修", "hfss.2026_1.local_playbooks"),
        ("Rogers 4350B 损耗角正切", "materials.rf_substrates"),
        ("InsertFrequencySweep 参数", "pyaedt.1_8.api_reference"),
        ("扫描盲点色散方程", "theory.antenna_design_cards"),
        ("同轴 50 欧姆半径比", "theory.antenna_design_cards"),
    ],
)
def test_bilingual_retrieval_across_packs(make_workspace, question, expect_source):
    ws = make_workspace(name="p1_bilingual", seed_examples=False)
    _install_all(ws)
    policy = _policy(ws, aedt_version="2026.1", pyaedt_version="1.8.0")
    routed = route_query(ws, question, policy=policy)
    hit_sources = [h["source_id"] for h in routed["hits"]]
    assert expect_source in hit_sources, (question, hit_sources, routed["reject_notes"][:5])
    assert all(h.get("paper_explicit") is False for h in routed["hits"])


def test_catalog_rebuild_and_structured_filters(make_workspace, write_json):
    ws = make_workspace(name="p1_catalog", seed_examples=False)
    _install_all(ws)
    write_json(ws, "lit_advance.md", "## ME dipole advances\n\nWideband magneto-electric dipole survey card.")
    manifest = {
        "sources": [
            {
                "source_id": "ieee.tap.me_dipole_2024",
                "scope": "shared",
                "library_id": "shared_ieee_advances",
                "knowledge_role": "literature_advance",
                "title": "ME dipole advance card",
                "version": "card-v1",
                "path_rel": "lit_advance.md",
                "access": "public_sample",
                "license": "CC-BY-4.0",
                "license_verified": True,
                "doi": "10.1109/TAP.2024.000001",
                "year": 2024,
                "topics": ["me_dipole", "wideband"],
                "source_url": "https://doi.org/10.1109/TAP.2024.000001",
            }
        ]
    }
    write_json(ws, "pack_ieee.json", manifest)
    imported = import_knowledge_pack(ws, "pack_ieee.json")
    assert imported["ok"], imported
    row = get_source(ws, "ieee.tap.me_dipole_2024")
    assert row["license"] == "CC-BY-4.0"
    assert row["license_verified"] is True
    assert row["doi"] == "10.1109/TAP.2024.000001"
    assert row["year"] == 2024
    assert row["topics"] == ["me_dipole", "wideband"]

    built = rebuild_catalog(ws)
    assert built["ok"] is True
    assert built["source_count"] >= 6
    assert built["chunk_count"] > 0
    stats = catalog_stats(ws)
    assert stats["ok"] is True
    assert stats["chunks_by_role"].get("material_datasheet", 0) >= 1
    assert stats["chunks_by_role"].get("literature_advance", 0) >= 1
    assert stats["materials"] >= 10

    # CN→EN full-text hit across the catalog.
    found = search_catalog(ws, "损耗角正切 rogers")
    assert found["ok"] is True
    assert any(h["source_id"] == "materials.rf_substrates" for h in found["hits"])

    # Structured filters.
    api_hits = search_catalog(ws, "create_frequency_sweep", knowledge_role="api_reference")
    assert api_hits["hits"]
    assert all(h["knowledge_role"] == "api_reference" for h in api_hits["hits"])
    lib_hits = search_catalog(ws, "sweep", library_id="shared_pyaedt_1_8")
    assert lib_hits["hits"]
    assert all(h["library_id"] == "shared_pyaedt_1_8" for h in lib_hits["hits"])
    ver_hits = search_catalog(ws, "wave port", aedt_version="2026.1", pyaedt_version="1.8.0")
    assert ver_hits["hits"]
    assert all(h["aedt_version"] == "2026.1" for h in ver_hits["hits"])
    topic_hits = search_catalog(ws, "dipole", topics=["me_dipole"])
    assert any(h["source_id"] == "ieee.tap.me_dipole_2024" for h in topic_hits["hits"])
    year_hits = search_catalog(ws, "dipole", year_min=2023, year_max=2025)
    assert any(h["source_id"] == "ieee.tap.me_dipole_2024" for h in year_hits["hits"])
    year_miss = search_catalog(ws, "dipole", year_min=2020, year_max=2022)
    assert all(h["source_id"] != "ieee.tap.me_dipole_2024" for h in year_miss["hits"])

    # Material structured lookup with nearest-frequency point.
    mats = search_catalog(ws, "substrate", material_name="RO4350B", freq_ghz=28.0)
    assert mats["ok"] is True
    assert mats["materials"]
    ro = mats["materials"][0]
    assert ro["name"] == "RO4350B"
    assert ro["er"] == pytest.approx(3.48)
    assert ro["freq_match"] == "nearest"

    # Catalog is a rebuildable derived index: deleting it loses nothing.
    from antenna_agent.knowledge.catalog_db import catalog_path

    catalog_path(ws).unlink()
    assert search_catalog(ws, "sweep")["ok"] is False
    assert rebuild_catalog(ws)["ok"] is True
    assert search_catalog(ws, "sweep")["ok"] is True


def test_catalog_fts5_special_characters_safe(make_workspace, write_json):
    ws = make_workspace(name="p1_fts_safe", seed_examples=False)
    write_json(ws, "sparam_notes.md", "## S param notes\n\nReturn loss S(1,1) and dB(S11) plot; C++ API note.")
    manifest = {
        "sources": [
            {
                "source_id": "case.sparam.notes",
                "scope": "case",
                "case_id": "EngineeringDemo",
                "knowledge_role": "theory",
                "title": "S-parameter notes",
                "version": "v1",
                "path_rel": "sparam_notes.md",
                "access": "case_private",
            }
        ]
    }
    write_json(ws, "pack_sparam.json", manifest)
    assert import_knowledge_pack(ws, "pack_sparam.json")["ok"]
    assert rebuild_catalog(ws)["ok"] is True

    for query in ("S(1,1)", "dB(S11)", "C++", "S(1,1) dB(S11) C++"):
        match = build_fts_query(query)
        assert match is None or '"' in match
        result = search_catalog(ws, query)
        assert result["ok"] is True, (query, result)
    hit = search_catalog(ws, "dB(S11)")
    assert any(h["source_id"] == "case.sparam.notes" for h in hit["hits"])
    assert search_catalog(ws, "   ")["ok"] is False
    assert search_catalog(ws, "")["ok"] is False


def test_lookup_substrate_material_exact_and_alias():
    ro = lookup_substrate_material("RO4350B")
    assert ro is not None and ro["name"] == "RO4350B"
    assert ro["er"] == pytest.approx(3.48)
    assert ro["tan_delta"] == pytest.approx(3.7e-3)
    assert ro["evidence_kind"] == "theory_estimate"
    assert ro["paper_explicit"] is False

    for alias in ("Rogers 4350", "ro 4350b", "rogers ro4350b", "4350b"):
        hit = lookup_substrate_material(alias)
        assert hit is not None and hit["name"] == "RO4350B", alias

    ro4450 = lookup_substrate_material("RO4450F")
    assert ro4450 is not None and ro4450["name"] == "RO4450F"
    assert ro4450["er"] == pytest.approx(3.52)

    fr4 = lookup_substrate_material("FR4", freq_ghz=10.0)
    assert fr4 is not None and fr4["name"] == "FR4_epoxy"
    assert fr4["requested_freq_ghz"] == pytest.approx(10.0)
    assert fr4["freq_match"] == "nearest"

    assert lookup_substrate_material("UNOBTAINIUM-9000") is None
    assert lookup_substrate_material("") is None


def test_pack_import_metadata_validation(make_workspace, write_json):
    ws = make_workspace(name="p1_meta_validate", seed_examples=False)
    write_json(ws, "card.md", "## card\n\ncontent")
    base = {
        "source_id": "ieee.awpl.card",
        "scope": "shared",
        "library_id": "shared_ieee_advances",
        "knowledge_role": "literature_advance",
        "title": "card",
        "version": "v1",
        "path_rel": "card.md",
        "access": "public_sample",
    }
    bad_bool = {**base, "license_verified": "yes"}
    write_json(ws, "bad_bool.json", {"sources": [bad_bool]})
    out = import_knowledge_pack(ws, "bad_bool.json")
    assert not out["results"][0]["ok"]
    assert "license_verified" in out["results"][0]["errors"][0]

    bad_year = {**base, "year": 1800}
    write_json(ws, "bad_year.json", {"sources": [bad_year]})
    out = import_knowledge_pack(ws, "bad_year.json")
    assert not out["results"][0]["ok"]
    assert "year" in out["results"][0]["errors"][0]

    bad_topics = {**base, "topics": "me_dipole"}
    write_json(ws, "bad_topics.json", {"sources": [bad_topics]})
    out = import_knowledge_pack(ws, "bad_topics.json")
    assert not out["results"][0]["ok"]
    assert "topics" in out["results"][0]["errors"][0]


def test_install_core_packs_idempotent(make_workspace):
    ws = make_workspace(name="p1_install", seed_examples=False)
    first = install_core_knowledge_packs(ws)
    assert first["ok"] is True
    assert set(first["registered"]) == {spec["source_id"] for spec in list_core_packs()}
    second = install_core_knowledge_packs(ws)
    assert second["ok"] is True
    assert second["registered"] == []
    assert all(item.get("ok") for item in second["ingested"])
    for spec in list_core_packs():
        row = get_source(ws, spec["source_id"])
        assert row is not None
        assert row["status"] == "active"
        assert row["retrievable"] is True
    # Seed behavior/counts are untouched by pack installation.
    seeded = seed_minimal_pack(ws, ingest=True)
    assert seeded["ok"] is True
