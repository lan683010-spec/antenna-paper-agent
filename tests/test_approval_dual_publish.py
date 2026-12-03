"""60: coordinated dual pointer publish under balanced."""

from __future__ import annotations

import argparse
import hashlib
from unittest.mock import patch

import pytest


class _FakeEmbedder:
    class _Info:
        model_id = "fake/model"
        revision = "abc123deadbeef"
        dimension = 2
        normalize = True
        query_prefix = "query: "
        passage_prefix = "passage: "

    info = _Info()

    def embed_passages(self, texts):
        return [[float(len(t) % 7), 1.0] for t in texts]

    def embed_queries(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _page(*, method="pypdf", sh="a" * 64):
    return dict(
        case_id="C02",
        doc_id="paper",
        source_hash=sh,
        page=1,
        text="antenna body " * 15,
        extraction_method=method,
        gaps=[],
        page_span=[1],
        page_verified=True,
    )


def _first_dual_publish(ws):
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod

    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    args = argparse.Namespace(
        source=["paper.pdf"],
        doc_id=["paper"],
        parser="pypdf",
        case_id="C02",
        chunk_size=400,
        chunk_overlap=80,
        build_vector=True,
        persist_rel="indexes/chroma",
    )

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        return [_page()]

    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        return _cmd_index(args, ws)


def test_dual_publish_preflight_blocks_without_both_approvals(make_workspace):
    pytest.importorskip("chromadb")
    ws = make_workspace(name="dual_preflight", seed_examples=False, approval_mode="off")
    report, code = _first_dual_publish(ws)
    assert code == 0, report

    from antenna_agent.security.approval import set_approval_mode, ensure_approval_trust
    from antenna_agent.rag.documents import current_pointer_relative
    from antenna_agent.rag.index import case_index_pointer_rel
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod
    set_approval_mode(ws, "balanced")
    ensure_approval_trust(ws)

    chunk_rel = current_pointer_relative("C02")
    chunk_path = ws / chunk_rel.replace("/", "\\")
    vec_rel = case_index_pointer_rel("C02", "indexes/chroma")
    vec_path = ws / vec_rel.replace("/", "\\")
    chunk_before = chunk_path.read_text(encoding="utf-8")
    vec_before = vec_path.read_text(encoding="utf-8")

    args = argparse.Namespace(
        source=["paper.pdf"],
        doc_id=["paper"],
        parser="docling",
        case_id="C02",
        chunk_size=400,
        chunk_overlap=80,
        build_vector=True,
        persist_rel="indexes/chroma",
    )

    def fake_load2(workspace, relative_path, *, case_id, doc_id, parser):
        return [_page(method="docling", sh="b" * 64)]

    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load2), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        failed, fail_code = _cmd_index(args, ws)

    assert fail_code == 2
    assert chunk_path.read_text(encoding="utf-8") == chunk_before
    assert vec_path.read_text(encoding="utf-8") == vec_before
    assert "preflight" in (failed.get("errors") or [""])[0]


def test_forged_trust_anchor_rejected_in_balanced(make_workspace, monkeypatch):
    monkeypatch.delenv("ANTENNA_AGENT_APPROVAL_TRUST_ROOT")
    import json

    ws = make_workspace(name="trust_forge", seed_examples=False, approval_mode="balanced")
    anchor = ws / "reports/development/approvals/trust_anchor.json"
    anchor.parent.mkdir(parents=True, exist_ok=True)
    key = anchor.parent / ".signing_key"
    key.write_bytes(b"0" * 32)
    anchor.write_text(
        json.dumps(
            {
                "owner": "antenna_agent.approval",
                "signing_key_sha256": "00" * 32,
                "isolation": "workspace_bootstrap",
                "signature": "dead",
            }
        ),
        encoding="utf-8",
    )
    from antenna_agent.security.approval import require_approval

    out = require_approval(
        "replace_chunk_pointer",
        workspace=ws,
        target="reports/development/chunks/x/current.json",
        content_hash="sha256:00",
    )
    assert out.get("error_type") == "approval_untrusted"