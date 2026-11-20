"""F3 coordinated chunk/vector publish: no mixed active revisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from antenna_agent.rag.documents import PROCESSING_VERSION, ChunkRecord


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


def _page(method="pypdf", text="antenna body", **extra):
    base = dict(
        case_id="C02",
        doc_id="paper",
        source_hash="a" * 64,
        page=1,
        text=text,
        extraction_method=method,
        docling_version="2.150.1" if method == "docling" else None,
        gaps=[],
        page_span=[1],
        page_verified=True,
    )
    base.update(extra)
    return base


def test_f3_chunk_activate_failure_after_vector_stage_keeps_both_old(make_workspace):
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.index import load_case_index_pointer

    ws = make_workspace(name="coord_chunk_fail", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} dual index baseline text " * 8,
                doc_id=doc_id,
                source_hash=("1" if method == "pypdf" else "2") * 64,
            )
        ]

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
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        old, code = _cmd_index(args, ws)
        assert code == 0
        chunk_ptr = ws / old["pointer_rel"]
        chunk_before = chunk_ptr.read_text(encoding="utf-8")
        vec_before = load_case_index_pointer(
            workspace=ws, case_id="C02", persist_rel="indexes/chroma"
        )
        old_vec_collection = vec_before["collection"]
        old_chunk_version = json.loads(chunk_before)["processing_version"]

        args.parser = "docling"
        with patch(
            "antenna_agent.rag.documents.activate_chunk_pointer",
            side_effect=RuntimeError("injected chunk activate failure"),
        ):
            failed, fail_code = _cmd_index(args, ws)

    assert fail_code == 2
    assert failed["status"] == "failed"
    assert failed["pointer_activated"] is False
    assert "unchanged" in failed["errors"][0]
    assert chunk_ptr.read_text(encoding="utf-8") == chunk_before
    vec_after = load_case_index_pointer(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma"
    )
    assert vec_after["collection"] == old_vec_collection
    assert json.loads(chunk_before)["processing_version"] == old_chunk_version


def test_f3_vector_commit_failure_restores_chunk_pointer(make_workspace):
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.index import load_case_index_pointer

    ws = make_workspace(name="coord_vec_commit_fail", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} restore path text " * 8,
                doc_id=doc_id,
                source_hash=("3" if method == "pypdf" else "4") * 64,
            )
        ]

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
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        old, code = _cmd_index(args, ws)
        assert code == 0
        chunk_before = (ws / old["pointer_rel"]).read_text(encoding="utf-8")
        vec_before = load_case_index_pointer(
            workspace=ws, case_id="C02", persist_rel="indexes/chroma"
        )
        args.parser = "docling"
        with patch(
            "antenna_agent.rag.index.commit_staged_index_pointer",
            side_effect=RuntimeError("injected vector commit failure"),
        ):
            failed, fail_code = _cmd_index(args, ws)

    assert fail_code == 2
    assert failed.get("mixed_revision_blocked") is True
    assert (ws / old["pointer_rel"]).read_text(encoding="utf-8") == chunk_before
    vec_after = load_case_index_pointer(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma"
    )
    assert vec_after["collection"] == vec_before["collection"]


def test_f3_successful_dual_switch_same_revision(make_workspace):
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.index import load_case_index_pointer, vector_search
    from antenna_agent.rag.keyword import keyword_search
    from antenna_agent.rag.documents import load_chunks_json

    ws = make_workspace(name="coord_success", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} unique marker {method}_REV for retrieval " * 6,
                doc_id=doc_id,
                source_hash=("5" if method == "pypdf" else "6") * 64,
            )
        ]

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
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        first, code = _cmd_index(args, ws)
        assert code == 0
        args.parser = "docling"
        second, code2 = _cmd_index(args, ws)
        assert code2 == 0

    chunk_ptr = json.loads((ws / second["pointer_rel"]).read_text(encoding="utf-8"))
    assert chunk_ptr["processing_version"] == second["processing_version"]
    assert chunk_ptr["processing_version"] != first["processing_version"]
    vec_ptr = load_case_index_pointer(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma"
    )
    assert second["processing_version"] in vec_ptr["identity_key"]
    chunks = load_chunks_json(ws / chunk_ptr["manifest_rel"])
    kw = keyword_search(chunks, "docling_REV", case_id="C02", top_k=3)
    assert kw and "docling_REV" in kw[0].text
    hits = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=vec_ptr["collection"],
        case_id="C02",
        query="docling_REV",
        embedder=_FakeEmbedder(),
        top_k=3,
        allowed_source_hashes={c.source_hash for c in chunks},
        expected_identity_key=vec_ptr["identity_key"],
    )
    assert hits
    assert all(h.processing_version == second["processing_version"] for h in hits)


def test_post_commit_after_gc_hook_keeps_dual_new_pointers(make_workspace):
    """Pointer switch succeeded; after_commit_before_gc failure must not roll back."""
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index, _cmd_retrieve
    from antenna_agent.paths import PathSafetyError
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.index import (
        PublishHooks,
        commit_staged_index_pointer as real_commit,
        discard_staged_index,
        load_case_index_pointer,
    )
    from antenna_agent.rag.keyword import keyword_search
    from antenna_agent.rag.documents import load_chunks_json
    from antenna_agent.rag.index import vector_search

    ws = make_workspace(name="post_commit_hook", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} post_commit_marker {method}_PC for retrieval " * 6,
                doc_id=doc_id,
                source_hash=("7" if method == "pypdf" else "8") * 64,
            )
        ]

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

    def commit_with_post_hook(*, workspace, staged, hooks=None):
        return real_commit(
            workspace=workspace,
            staged=staged,
            hooks=PublishHooks(
                after_commit_before_gc=lambda: (_ for _ in ()).throw(
                    RuntimeError("injected after_commit_before_gc")
                )
            ),
        )

    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        first, code = _cmd_index(args, ws)
        assert code == 0
        old_collection = load_case_index_pointer(
            workspace=ws, case_id="C02", persist_rel="indexes/chroma"
        )["collection"]
        args.parser = "docling"
        with patch(
            "antenna_agent.rag.index.commit_staged_index_pointer",
            side_effect=commit_with_post_hook,
        ):
            second, code2 = _cmd_index(args, ws)

    assert code2 == 0, second
    assert second["status"] == "ok"
    assert second.get("pointer_activated") is True
    assert second.get("cleanup_warnings") or second["vector_index"].get(
        "cleanup_warnings"
    )
    chunk_ptr = json.loads((ws / second["pointer_rel"]).read_text(encoding="utf-8"))
    assert chunk_ptr["processing_version"] == second["processing_version"]
    vec_ptr = load_case_index_pointer(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma"
    )
    assert vec_ptr["collection"] != old_collection
    assert second["processing_version"] in vec_ptr["identity_key"]
    sidecar = ws / "indexes" / "chroma" / f"{vec_ptr['collection']}.identity.json"
    assert sidecar.is_file()

    # discard must refuse the now-active collection even if committed flag is cleared
    forged = {
        **second["vector_index"],
        "committed": False,
        "collection": vec_ptr["collection"],
        "persist_rel": "indexes/chroma",
        "pointer_payload": {"case_id": "C02"},
    }
    with pytest.raises(PathSafetyError, match="refusing to discard active"):
        discard_staged_index(workspace=ws, staged=forged)

    chunks = load_chunks_json(ws / chunk_ptr["manifest_rel"])
    kw = keyword_search(chunks, "docling_PC", case_id="C02", top_k=3)
    assert kw and "docling_PC" in kw[0].text
    hits = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=vec_ptr["collection"],
        case_id="C02",
        query="docling_PC",
        embedder=_FakeEmbedder(),
        top_k=3,
        allowed_source_hashes={c.source_hash for c in chunks},
        expected_identity_key=vec_ptr["identity_key"],
    )
    assert hits

    ret_args = argparse.Namespace(
        case_id="C02",
        query="docling_PC",
        method="keyword",
        top_k=3,
        chunks_json=None,
        persist_rel="indexes/chroma",
        collection=None,
    )
    ret, ret_code = _cmd_retrieve(ret_args, ws)
    assert ret_code == 0
    assert ret["status"] == "ok"


def test_pre_commit_before_pointer_keeps_old_dual(make_workspace):
    """before_pointer failure: neither chunk nor vector should advance."""
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.index import (
        PublishHooks,
        commit_staged_index_pointer as real_commit,
        load_case_index_pointer,
    )

    ws = make_workspace(name="pre_commit_hook", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} pre_commit text " * 8,
                doc_id=doc_id,
                source_hash=("9" if method == "pypdf" else "a") * 64,
            )
        ]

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

    def commit_with_pre_hook(*, workspace, staged, hooks=None):
        return real_commit(
            workspace=workspace,
            staged=staged,
            hooks=PublishHooks(
                before_pointer=lambda p: (_ for _ in ()).throw(
                    OSError("injected before_pointer")
                )
            ),
        )

    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        old, code = _cmd_index(args, ws)
        assert code == 0
        chunk_before = (ws / old["pointer_rel"]).read_text(encoding="utf-8")
        vec_before = load_case_index_pointer(
            workspace=ws, case_id="C02", persist_rel="indexes/chroma"
        )
        args.parser = "docling"
        with patch(
            "antenna_agent.rag.index.commit_staged_index_pointer",
            side_effect=commit_with_pre_hook,
        ):
            failed, fail_code = _cmd_index(args, ws)

    assert fail_code == 2
    assert failed.get("mixed_revision_blocked") is True
    assert (ws / old["pointer_rel"]).read_text(encoding="utf-8") == chunk_before
    vec_after = load_case_index_pointer(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma"
    )
    assert vec_after["collection"] == vec_before["collection"]


def test_first_publish_vector_fail_revokes_chunk_pointer(make_workspace):
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index, _cmd_retrieve
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.resource_id import chunk_pointer_rel, index_pointer_rel

    ws = make_workspace(name="first_publish_fail", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        return [
            _page(
                "pypdf",
                "first publish body text " * 10,
                doc_id=doc_id,
                source_hash="b" * 64,
            )
        ]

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
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ), patch(
        "antenna_agent.rag.index.commit_staged_index_pointer",
        side_effect=RuntimeError("injected first publish vector commit failure"),
    ):
        failed, fail_code = _cmd_index(args, ws)

    assert fail_code == 2
    assert failed["status"] == "failed"
    assert failed.get("pointer_activated") is False
    assert not (ws / chunk_pointer_rel("C02")).is_file()
    assert not (ws / index_pointer_rel("C02", "indexes/chroma")).is_file()

    ret_args = argparse.Namespace(
        case_id="C02",
        query="first",
        method="vector",
        top_k=3,
        chunks_json=None,
        persist_rel="indexes/chroma",
        collection=None,
    )
    ret, ret_code = _cmd_retrieve(ret_args, ws)
    assert ret_code == 2
    assert ret["status"] == "failed"
    assert "publish consistency blocked" in ret["errors"][0]


def test_mixed_revision_blocks_retrieve(make_workspace):
    pytest.importorskip("chromadb")
    from antenna_agent.cli import _cmd_index, _cmd_retrieve
    from antenna_agent.rag import parsers as parsers_mod
    from antenna_agent.rag.publish_guard import (
        check_publish_consistency,
        write_publish_block,
    )

    ws = make_workspace(name="mixed_read_block", seed_examples=False)
    (ws / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
    (ws / "indexes").mkdir(parents=True, exist_ok=True)

    def fake_load(workspace, relative_path, *, case_id, doc_id, parser):
        method = "pypdf" if parser in {"auto", "pypdf"} else "docling"
        return [
            _page(
                method,
                f"{method} mixed block text " * 8,
                doc_id=doc_id,
                source_hash=("c" if method == "pypdf" else "d") * 64,
            )
        ]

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
    with patch.object(parsers_mod, "load_document_pages", side_effect=fake_load), patch(
        "antenna_agent.rag.embeddings.LocalE5Embedder", _FakeEmbedder
    ):
        first, code = _cmd_index(args, ws)
        assert code == 0
        args.parser = "docling"
        second, code2 = _cmd_index(args, ws)
        assert code2 == 0

    # Forge mixed revisions by rewriting chunk pointer processing_version only.
    chunk_path = ws / second["pointer_rel"]
    meta = json.loads(chunk_path.read_text(encoding="utf-8"))
    meta["processing_version"] = "forged-mixed-version"
    chunk_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    cons = check_publish_consistency(
        workspace=ws, case_id="C02", persist_rel="indexes/chroma", require_vector=True
    )
    assert cons["ok"] is False
    assert cons["reason"] == "mixed_chunk_vector_processing_version"

    ret_args = argparse.Namespace(
        case_id="C02",
        query="mixed",
        method="vector",
        top_k=3,
        chunks_json=None,
        persist_rel="indexes/chroma",
        collection=None,
    )
    ret, ret_code = _cmd_retrieve(ret_args, ws)
    assert ret_code == 2
    assert "publish consistency blocked" in ret["errors"][0]

    write_publish_block(
        workspace=ws,
        case_id="C02",
        reason="chunk_restore_failed_after_partial_publish",
        details={"test": True},
    )
    # Even after restoring matching versions, explicit block must win.
    meta["processing_version"] = second["processing_version"]
    chunk_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    ret2, ret_code2 = _cmd_retrieve(ret_args, ws)
    assert ret_code2 == 2
    assert ret2["publish_consistency"]["reason"] == (
        "chunk_restore_failed_after_partial_publish"
    )
