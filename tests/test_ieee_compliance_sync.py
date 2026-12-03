"""Phase 2 compliance & IEEE advances sync + private local PDF import tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from antenna_agent.knowledge.catalog_db import rebuild_catalog, search_catalog
from antenna_agent.knowledge.ieee_sync import (
    deduplicate_cards,
    import_private_local_markdown,
    import_private_local_pdf,
    infer_antenna_topics,
    sync_ieee_advances_to_workspace,
)
from antenna_agent.knowledge.packs import install_core_knowledge_packs
from antenna_agent.knowledge.policy import ACCESS_PRIVATE, operator_policy
from antenna_agent.knowledge.registry import get_source
from antenna_agent.knowledge.route import route_query
from antenna_agent.papers.literature_card import (
    build_literature_card,
    evaluate_license_gate,
    validate_literature_card,
)


def _mock_transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
    if "api.crossref.org" in url:
        return json.dumps(
            {
                "message": {
                    "items": [
                        {
                            "DOI": "10.1109/TAP.2025.000111",
                            "title": ["Closed-Access Wideband Phased Array Antenna"],
                            "author": [{"given": "Alice", "family": "Smith"}],
                            "published-print": {"date-parts": [[2025]]},
                            "container-title": ["IEEE Transactions on Antennas and Propagation"],
                            "URL": "https://doi.org/10.1109/TAP.2025.000111",
                            "license": [
                                {"URL": "https://ieeexplore.ieee.org/Xplorehelp/downloads/license-information/IEEE.html"}
                            ],
                            "abstract": "<p>ProprietaryClosedSecretToken that MUST NOT be stored in RAG.</p>",
                        },
                        {
                            "DOI": "10.1109/OJAP.2025.000222",
                            "title": ["Open-Access Dual-Polarized Magneto-Electric Dipole Array"],
                            "author": [{"given": "Bob", "family": "Chen"}],
                            "published-online": {"date-parts": [[2025]]},
                            "container-title": ["IEEE Open Journal of Antennas and Propagation"],
                            "URL": "https://doi.org/10.1109/OJAP.2025.000222",
                            "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
                            "abstract": "<p>Wideband dual-polarized ME dipole achieving 24-38 GHz bandwidth.</p>",
                        },
                    ]
                }
            }
        ).encode("utf-8")
    if "api.openalex.org" in url:
        return json.dumps(
            {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": "https://doi.org/10.1109/OJAP.2025.000222",
                        "display_name": "Open-Access Dual-Polarized Magneto-Electric Dipole Array",
                        "publication_year": 2025,
                        "authorships": [{"author": {"display_name": "Bob Chen"}}],
                        "primary_location": {
                            "license": "cc-by",
                            "landing_page_url": "https://doi.org/10.1109/OJAP.2025.000222",
                            "source": {"display_name": "IEEE OJAP"},
                        },
                        "open_access": {"is_oa": True, "license": "cc-by"},
                        "abstract_inverted_index": {"Wideband": [0], "ME": [1], "dipole": [2]},
                    }
                ]
            }
        ).encode("utf-8")
    if "export.arxiv.org" in url:
        return (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<feed xmlns="http://www.w3.org/2005/Atom">'
            b"<entry>"
            b"<id>http://arxiv.org/abs/2504.18271v1</id>"
            b"<published>2025-04-25T10:00:00Z</published>"
            b"<title>Millimeter-Wave Wide-Angle Scanning Phased Array with Decoupling</title>"
            b"<summary>A 28 GHz wideband phased array with mutual coupling suppression.</summary>"
            b"<author><name>Carol Lin</name></author>"
            b"</entry>"
            b"</feed>"
        )
    raise AssertionError(f"Unexpected URL in offline test: {url}")


def test_license_gate_enforces_three_gates():
    cc = evaluate_license_gate("https://creativecommons.org/licenses/by/4.0/")
    assert cc["license_verified"] is True
    assert cc["gate_status"] == "verified_open"
    assert cc["ingestion_mode"] == "fulltext_rag"

    arxiv = evaluate_license_gate("arXiv-nonexclusive")
    assert arxiv["license_verified"] is True
    assert arxiv["ingestion_mode"] == "fulltext_rag"

    priv = evaluate_license_gate("user_private_local", user_private_local=True)
    assert priv["license_verified"] is True
    assert priv["access"] == ACCESS_PRIVATE
    assert priv["ingestion_mode"] == "private_local_rag"

    closed = evaluate_license_gate("https://ieeexplore.ieee.org/license/IEEE.html")
    assert closed["license_verified"] is False
    assert closed["gate_status"] == "pending_license"
    assert closed["ingestion_mode"] == "metadata_only"

    empty = evaluate_license_gate(None)
    assert empty["license_verified"] is False
    assert empty["ingestion_mode"] == "metadata_only"


def test_unverified_card_strips_abstract_and_validates():
    card = build_literature_card(
        title="Closed IEEE Paper",
        source_provider="crossref",
        doi="10.1109/TAP.2025.999999",
        year=2025,
        license_str="IEEE-proprietary",
        abstract="Secret closed-access text",
    )
    assert card["license_verified"] is False
    assert card["ingestion_mode"] == "metadata_only"
    assert card["abstract"] == ""
    assert card["paper_explicit"] is False
    assert validate_literature_card(card) == []

    # Mutating an unverified card to smuggle abstract must fail validation.
    bad = {**card, "abstract": "leaked"}
    assert validate_literature_card(bad)


def test_sync_ieee_advances_3_gate_isolation(make_workspace):
    ws = make_workspace(name="p2_ieee_sync", seed_examples=False)
    res = sync_ieee_advances_to_workspace(
        ws,
        "magneto-electric dipole phased array",
        providers=["crossref", "openalex", "arxiv"],
        transport=_mock_transport,
    )
    assert res["ok"] is True
    # 4 fetched -> 3 deduped (OJAP duplicate collapsed across Crossref + OpenAlex)
    assert res["fetched_total"] == 4
    assert res["deduped_total"] == 3
    assert res["verified_open_count"] == 2  # OJAP CC-BY + arXiv
    assert res["pending_license_count"] == 1  # Closed IEEE TAP
    assert len(res["ingested_sources"]) == 1

    # Rebuild catalog and confirm ONLY verified open papers appear in RAG/FTS!
    built = rebuild_catalog(ws)
    assert built["ok"] is True
    found_open = search_catalog(ws, "Magneto-Electric Dipole", knowledge_role="literature_advance")
    assert found_open["hits"]
    found_closed = search_catalog(ws, "ProprietaryClosedSecretToken", knowledge_role="literature_advance")
    assert found_closed["hits"] == []
    found_closed_doi = search_catalog(ws, "000111", knowledge_role="literature_advance")
    assert found_closed_doi["hits"] == []

    # Pending metadata queue records the closed paper without its abstract.
    pending_file = ws / res["pending_metadata_rel"]
    pending_data = json.loads(pending_file.read_text(encoding="utf-8"))
    assert pending_data["count"] == 1
    assert pending_data["cards"][0]["doi"] == "10.1109/tap.2025.000111"
    assert pending_data["cards"][0]["abstract"] == ""


def test_private_local_markdown_and_pdf_import_isolation(make_workspace, tmp_path):
    ws = make_workspace(name="p2_private_import", seed_examples=False)
    install_core_knowledge_packs(ws)

    # Create a local private textbook markdown outside workspace (original untouched)
    book_md = tmp_path / "my_textbook.md"
    book_md.write_text(
        "# Private Textbook\n\n## Ch3 Microstrip Cavity Model (p.45)\n\n"
        "[p.45] 矩形微带贴片谐振频率与有效介电常数腔模理论公式推导。\n",
        encoding="utf-8",
    )
    orig_bytes = book_md.read_bytes()

    imp = import_private_local_markdown(
        ws,
        book_md,
        source_id="private.textbook.microstrip_test",
        title="微带天线私有教材测试",
        library_id="shared_theory",
        knowledge_role="theory",
    )
    assert imp["ok"] is True, imp
    assert imp["access"] == ACCESS_PRIVATE
    assert imp["license"] == "user_private_local"
    assert book_md.read_bytes() == orig_bytes

    row = get_source(ws, "private.textbook.microstrip_test")
    assert row is not None and row["access"] == ACCESS_PRIVATE

    # Without explicit private source grant, route_query MUST NOT expose private textbook.
    public_policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    routed_pub = route_query(ws, "腔模理论公式推导", policy=public_policy, roles=["theory"])
    assert all(h["source_id"] != "private.textbook.microstrip_test" for h in routed_pub["hits"])

    # With explicit private source grant, route_query retrieves the private textbook!
    priv_policy = operator_policy(
        ws,
        case_id="EngineeringDemo",
        allow_shared=True,
        allowed_private_sources=frozenset({"private.textbook.microstrip_test"}),
    )
    routed_priv = route_query(ws, "腔模理论公式推导", policy=priv_policy, roles=["theory"])
    assert any(h["source_id"] == "private.textbook.microstrip_test" for h in routed_priv["hits"])

    # Missing PDF returns clean error
    missing_res = import_private_local_pdf(ws, tmp_path / "does_not_exist.pdf")
    assert missing_res["ok"] is False


def test_curated_manual_packs_and_p01_benchmark_installed(make_workspace):
    ws = make_workspace(name="p2_manuals", seed_examples=False)
    installed = install_core_knowledge_packs(ws)
    assert installed["ok"] is True
    for sid in (
        "hfss.2026_1.technical_manual_core",
        "pyaedt.1_8.technical_manual_workflows",
        "benchmarks.p01_me_dipole_si",
    ):
        row = get_source(ws, sid)
        assert row is not None and row["status"] == "active", sid
    built = rebuild_catalog(ws)
    assert built["ok"] is True
    hfss_hit = search_catalog(ws, "Floquet Port", knowledge_role="solver_manual", aedt_version="2026.1")
    assert any(h["source_id"] == "hfss.2026_1.technical_manual_core" for h in hfss_hit["hits"])
    pyaedt_hit = search_catalog(ws, "insert_infinite_sphere", library_id="shared_pyaedt_1_8")
    assert any(h["source_id"] == "pyaedt.1_8.technical_manual_workflows" for h in pyaedt_hit["hits"])
    bench_hit = search_catalog(ws, "P01_dual_pol_me_dipole_si", library_id="shared_benchmarks")
    assert any(h["source_id"] == "benchmarks.p01_me_dipole_si" for h in bench_hit["hits"])


def test_topic_inference_and_deduplication():
    topics = infer_antenna_topics("Dual-polarized mmWave magneto-electric dipole phased array with TGV")
    assert {"me_dipole", "phased_array", "mmwave", "dual_polarized", "aip_tgv"} <= set(topics)
    c1 = build_literature_card(title="Paper A", source_provider="crossref", doi="10.1109/X.1", license_str="closed")
    c2 = build_literature_card(
        title="Paper A",
        source_provider="openalex",
        doi="10.1109/X.1",
        license_str="CC-BY-4.0",
        abstract="Verified open abstract.",
    )
    deduped = deduplicate_cards([c1, c2])
    assert len(deduped) == 1
    assert deduped[0]["license_verified"] is True
