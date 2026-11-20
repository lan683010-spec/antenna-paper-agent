"""W01-R2 regressions: resource identity, publish transaction, encoding contract."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    ChunkRecord,
    current_pointer_relative,
    write_chunk_manifest_safe,
)
from antenna_agent.rag.embeddings import EmbeddingModelInfo
from antenna_agent.rag.generate import two_step_rag, verify_citations
from antenna_agent.rag.index import (
    IndexIdentity,
    PublishHooks,
    assert_collection_encoding,
    build_or_replace_index,
    case_index_pointer_rel,
    load_case_index_pointer,
    vector_search,
)
from antenna_agent.rag.keyword import RetrievalHit
from antenna_agent.rag.resource_id import case_token, index_pointer_rel, stable_token
from antenna_agent.report_io import replace_owned_pointer_file

REPO = Path(__file__).resolve().parents[1]
PYTHON = str(REPO / ".venv-agent" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


class FakeEmbedder:
    def __init__(
        self,
        *,
        model_id: str = "fake/model",
        revision: str = "abc123deadbeef",
        dimension: int = 2,
        normalize: bool = True,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        vectors=None,
    ) -> None:
        self.info = EmbeddingModelInfo(
            model_id=model_id,
            revision=revision,
            dimension=dimension,
            license_note="test",
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            normalize=normalize,
        )
        self._vectors = vectors if vectors is not None else [[0.9, 0.1]]

    def embed_passages(self, texts):
        if callable(self._vectors):
            return self._vectors(texts)
        if len(self._vectors) == 1 and len(texts) > 1:
            return [list(self._vectors[0]) for _ in texts]
        return [list(v) for v in self._vectors]

    def embed_queries(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _chunk(case_id: str, text: str = "length_demo 1.20", source_hash: str = "h1") -> ChunkRecord:
    eid = f"{case_id}|d|{source_hash}|p1|c0|{PROCESSING_VERSION}|cs400|co80"
    return ChunkRecord(
        case_id=case_id,
        doc_id="d",
        source_hash=source_hash,
        page=1,
        section=None,
        figure_id=None,
        chunk_id=eid,
        evidence_id=eid,
        text=text,
        extraction_method="plaintext",
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )


def _identity(case_id: str, *, source_hashes=("h1",), **kwargs) -> IndexIdentity:
    base = dict(
        case_id=case_id,
        source_hashes=tuple(source_hashes),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id="fake/model",
        embedding_revision="abc123deadbeef",
        embedding_dimension=2,
        processing_version=PROCESSING_VERSION,
    )
    base.update(kwargs)
    return IndexIdentity(**base)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stable_tokens_distinguish_sanitized_collisions() -> None:
    a = case_token("case-a")
    b = case_token("case.a")
    c = case_token("case_a")
    assert len({a, b, c}) == 3
    long_a = "x" * 40 + "_alpha"
    long_b = "x" * 40 + "_beta"
    assert stable_token(long_a) != stable_token(long_b)
    assert index_pointer_rel("case-a", "indexes/chroma") != index_pointer_rel(
        "case.a", "indexes/chroma"
    )
    assert index_pointer_rel("case_a", "indexes/chroma") != index_pointer_rel(
        "case_a", "indexes/other"
    )


def test_r2_01_case_pointer_collision_matrix(make_workspace) -> None:
    pytest.importorskip("chromadb")
    ws = make_workspace(name="r2_collision", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    embedder = FakeEmbedder()
    built = {}
    for case_id in ("case-a", "case.a", "case_a"):
        built[case_id] = build_or_replace_index(
            workspace=ws,
            persist_rel="indexes/chroma",
            identity=_identity(case_id),
            chunks=[_chunk(case_id, text=f"payload for {case_id}")],
            embedder=embedder,
        )
    # Distinct pointers
    paths = {case_id: Path(built[case_id]["pointer_path"]) for case_id in built}
    assert len(set(p.resolve() for p in paths.values())) == 3
    for case_id, info in built.items():
        hits = vector_search(
            workspace=ws,
            persist_rel="indexes/chroma",
            collection_name=info["collection"],
            case_id=case_id,
            query="payload",
            embedder=embedder,
            top_k=1,
            allowed_source_hashes={"h1"},
            expected_identity_key=info["identity"],
        )
        assert hits and case_id in hits[0].text

    # Long identical 40-char prefix
    prefix = "p" * 40
    for suffix in ("AAA", "BBB"):
        cid = prefix + suffix
        build_or_replace_index(
            workspace=ws,
            persist_rel="indexes/chroma",
            identity=_identity(cid),
            chunks=[_chunk(cid, text=f"long {suffix}")],
            embedder=embedder,
        )
    assert case_index_pointer_rel(prefix + "AAA") != case_index_pointer_rel(prefix + "BBB")

    # Different persist_rel same case keep separate pointers/collections
    b1 = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma_a",
        identity=_identity("case_shared"),
        chunks=[_chunk("case_shared", text="store-a")],
        embedder=embedder,
    )
    b2 = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma_b",
        identity=_identity("case_shared"),
        chunks=[_chunk("case_shared", text="store-b")],
        embedder=embedder,
    )
    assert Path(b1["pointer_path"]).resolve() != Path(b2["pointer_path"]).resolve()
    assert b1["collection"] != b2["collection"]
    ha = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma_a",
        collection_name=b1["collection"],
        case_id="case_shared",
        query="store",
        embedder=embedder,
        top_k=1,
        allowed_source_hashes={"h1"},
        expected_identity_key=b1["identity"],
    )
    hb = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma_b",
        collection_name=b2["collection"],
        case_id="case_shared",
        query="store",
        embedder=embedder,
        top_k=1,
        allowed_source_hashes={"h1"},
        expected_identity_key=b2["identity"],
    )
    assert "store-a" in ha[0].text and "store-b" in hb[0].text


def test_pointer_same_owner_different_case_refused(make_workspace) -> None:
    ws = make_workspace(name="r2_owner", seed_examples=False)
    path = ws / "reports" / "development" / "chunks" / "demo" / "current.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "owner": "antenna_agent.chunk_manifest_pointer",
                "case_id": "case_alpha",
                "manifest_rel": "x",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PathSafetyError, match="mismatched case_id"):
        replace_owned_pointer_file(
            path,
            {
                "owner": "antenna_agent.chunk_manifest_pointer",
                "case_id": "case_beta",
                "manifest_rel": "y",
            },
            owner_key="antenna_agent.chunk_manifest_pointer",
            expect_identity={"case_id": "case_beta"},
        )


def test_legacy_pointer_without_case_id_refused(make_workspace) -> None:
    ws = make_workspace(name="r2_legacy", seed_examples=False)
    path = ws / "ptr.json"
    path.write_text(
        json.dumps({"owner": "antenna_agent.index_pointer", "collection": "x"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PathSafetyError, match="legacy|lacking identity"):
        replace_owned_pointer_file(
            path,
            {
                "owner": "antenna_agent.index_pointer",
                "case_id": "case_alpha",
                "persist_rel": "indexes/chroma",
                "collection": "y",
            },
            owner_key="antenna_agent.index_pointer",
            expect_identity={"case_id": "case_alpha", "persist_rel": "indexes/chroma"},
        )


def test_tmp_pointer_sibling_not_deleted(make_workspace) -> None:
    ws = make_workspace(name="r2_tmp", seed_examples=False)
    path = ws / "current.json"
    foreign_tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    foreign_tmp.write_text("FOREIGN\n", encoding="utf-8")
    replace_owned_pointer_file(
        path,
        {"owner": "antenna_agent.index_pointer", "case_id": "c", "persist_rel": "indexes/chroma"},
        owner_key="antenna_agent.index_pointer",
    )
    assert foreign_tmp.read_text(encoding="utf-8") == "FOREIGN\n"
    assert path.is_file()


def test_r2_02_failure_matrix_preserves_or_warns(make_workspace) -> None:
    pytest.importorskip("chromadb")
    ws = make_workspace(name="r2_txn", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    embedder = FakeEmbedder()
    first = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_alpha"),
        chunks=[_chunk("case_alpha")],
        embedder=embedder,
    )
    pointer = Path(first["pointer_path"])
    before_hash = _sha(pointer)
    old_coll = first["collection"]

    def boom():
        raise RuntimeError("injected")

    # Pre-commit failures keep old pointer/collection.
    for hooks in (
        PublishHooks(after_embed=boom),
        PublishHooks(after_add=boom),
        PublishHooks(after_validate=boom),
        PublishHooks(before_sidecar=lambda p: (_ for _ in ()).throw(OSError("sidecar"))),
        PublishHooks(before_pointer=lambda p: (_ for _ in ()).throw(OSError("pointer"))),
    ):
        with pytest.raises((RuntimeError, OSError)):
            build_or_replace_index(
                workspace=ws,
                persist_rel="indexes/chroma",
                identity=_identity("case_alpha"),
                chunks=[_chunk("case_alpha")],
                embedder=FakeEmbedder(vectors=[[0.5, 0.5]]),
                hooks=hooks,
            )
        assert _sha(pointer) == before_hash
        hits = vector_search(
            workspace=ws,
            persist_rel="indexes/chroma",
            collection_name=old_coll,
            case_id="case_alpha",
            query="length",
            embedder=embedder,
            top_k=1,
            allowed_source_hashes={"h1"},
            expected_identity_key=first["identity"],
        )
        assert hits

    # Post-commit GC failure => committed success + warning.
    def fail_gc(client, name):
        raise RuntimeError("gc injected")

    second = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_alpha"),
        chunks=[_chunk("case_alpha", text="updated length_demo")],
        embedder=FakeEmbedder(vectors=[[0.2, 0.8]]),
        hooks=PublishHooks(gc_delete=fail_gc),
    )
    assert second["committed"] is True
    assert second["cleanup_warnings"]
    assert _sha(Path(second["pointer_path"])) != before_hash
    hits_new = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=second["collection"],
        case_id="case_alpha",
        query="updated",
        embedder=FakeEmbedder(vectors=[[0.2, 0.8]]),
        top_k=1,
        allowed_source_hashes={"h1"},
        expected_identity_key=second["identity"],
    )
    assert hits_new


def test_staging_validation_rejects_empty_subset(make_workspace) -> None:
    pytest.importorskip("chromadb")
    from antenna_agent.rag import index as index_mod

    ws = make_workspace(name="r2_empty", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)

    class EmptyProbeCollection:
        def count(self):
            return 1

        def get(self, ids, include):
            return {"ids": [], "metadatas": []}

    with pytest.raises(RuntimeError, match="id set mismatch"):
        index_mod._validate_staging_exact(EmptyProbeCollection(), [_chunk("case_alpha")])


def test_r2_03_encoding_mismatch_matrix(make_workspace) -> None:
    pytest.importorskip("chromadb")
    ws = make_workspace(name="r2_enc", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    good = FakeEmbedder()
    built = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_alpha"),
        chunks=[_chunk("case_alpha")],
        embedder=good,
    )
    mismatches = [
        FakeEmbedder(model_id="other/model"),
        FakeEmbedder(revision="ffffffffffff"),
        FakeEmbedder(normalize=False),
        FakeEmbedder(query_prefix="Q: "),
        FakeEmbedder(passage_prefix="P: "),
    ]
    for bad in mismatches:
        with pytest.raises(ValueError, match="mismatch"):
            vector_search(
                workspace=ws,
                persist_rel="indexes/chroma",
                collection_name=built["collection"],
                case_id="case_alpha",
                query="length",
                embedder=bad,
                top_k=1,
                allowed_source_hashes={"h1"},
                expected_identity_key=built["identity"],
            )
    with pytest.raises(ValueError, match="identity_key"):
        vector_search(
            workspace=ws,
            persist_rel="indexes/chroma",
            collection_name=built["collection"],
            case_id="case_alpha",
            query="length",
            embedder=good,
            top_k=1,
            allowed_source_hashes={"h1"},
            expected_identity_key="not-the-key",
        )


def test_legacy_collection_missing_encoding_refused() -> None:
    meta = {
        "case_id": "case_alpha",
        "embedding_model_id": "fake/model",
        "embedding_revision": "abc123deadbeef",
        "embedding_dimension": "2",
        # missing normalize/query_prefix/passage_prefix
    }
    with pytest.raises(ValueError, match="missing encoding field"):
        assert_collection_encoding(meta, FakeEmbedder(), case_id="case_alpha")


def test_gc_skips_foreign_collection_named_in_pointer(make_workspace) -> None:
    pytest.importorskip("chromadb")
    ws = make_workspace(name="r2_gc", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    embedder = FakeEmbedder()
    victim = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_beta"),
        chunks=[_chunk("case_beta", text="beta keep")],
        embedder=embedder,
    )
    # Build alpha, then poison its pointer previous by rewriting? Better: build alpha twice
    # while injecting previous_collection pointing at beta — covered by ownership check in GC.
    first = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_alpha"),
        chunks=[_chunk("case_alpha", text="alpha v1")],
        embedder=embedder,
    )
    # Manually point previous collection field by rewriting pointer then rebuilding.
    ptr = Path(first["pointer_path"])
    data = json.loads(ptr.read_text(encoding="utf-8"))
    data["collection"] = victim["collection"]
    ptr.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    # Next publish should skip deleting beta collection (case_id mismatch in metadata).
    build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=_identity("case_alpha"),
        chunks=[_chunk("case_alpha", text="alpha v2")],
        embedder=FakeEmbedder(vectors=[[0.1, 0.9]]),
    )
    hits = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=victim["collection"],
        case_id="case_beta",
        query="beta",
        embedder=embedder,
        top_k=1,
        allowed_source_hashes={"h1"},
        expected_identity_key=victim["identity"],
    )
    assert hits and "beta keep" in hits[0].text


def test_subprocess_reopen_after_success_and_failed_update(make_workspace) -> None:
    pytest.importorskip("chromadb")
    ws = make_workspace(name="r2_reopen", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    script = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.rag.documents import PROCESSING_VERSION, ChunkRecord
        from antenna_agent.rag.embeddings import EmbeddingModelInfo
        from antenna_agent.rag.index import IndexIdentity, PublishHooks, build_or_replace_index, load_case_index_pointer

        ws = Path({str(ws)!r})
        class FakeEmbedder:
            def __init__(self, vectors=None):
                self.info = EmbeddingModelInfo(
                    model_id="fake/model", revision="abc123deadbeef", dimension=2,
                    license_note="t", query_prefix="query: ", passage_prefix="passage: ",
                    normalize=True,
                )
                self._vectors = vectors or [[0.9, 0.1]]
            def embed_passages(self, texts):
                return [list(self._vectors[0]) for _ in texts]
            def embed_queries(self, texts):
                return [[1.0, 0.0] for _ in texts]

        def chunk(text="v1"):
            eid = "case_alpha|d|h1|p1|c0|" + PROCESSING_VERSION + "|cs400|co80"
            return ChunkRecord(
                case_id="case_alpha", doc_id="d", source_hash="h1", page=1,
                section=None, figure_id=None, chunk_id=eid, evidence_id=eid, text=text,
                extraction_method="plaintext", processing_version=PROCESSING_VERSION,
                chunk_size_chars=400, chunk_overlap_chars=80,
            )
        identity = IndexIdentity(
            case_id="case_alpha", source_hashes=("h1",), chunk_size_chars=400,
            chunk_overlap_chars=80, embedding_model_id="fake/model",
            embedding_revision="abc123deadbeef", embedding_dimension=2,
            processing_version=PROCESSING_VERSION,
        )
        first = build_or_replace_index(
            workspace=ws, persist_rel="indexes/chroma", identity=identity,
            chunks=[chunk("keep-me")], embedder=FakeEmbedder(),
        )
        try:
            build_or_replace_index(
                workspace=ws, persist_rel="indexes/chroma", identity=identity,
                chunks=[chunk("new")], embedder=FakeEmbedder(vectors=[[0.2, 0.8]]),
                hooks=PublishHooks(after_embed=lambda: (_ for _ in ()).throw(RuntimeError("fail"))),
            )
        except RuntimeError:
            pass
        ptr = load_case_index_pointer(workspace=ws, case_id="case_alpha", persist_rel="indexes/chroma")
        print(json.dumps({{"collection": ptr["collection"], "expected": first["collection"]}}))
        """
    )
    proc = subprocess.run(
        [PYTHON, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["collection"] == payload["expected"]

    reopen = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.rag.index import load_case_index_pointer
        import chromadb
        from chromadb.config import Settings
        from antenna_agent.paths import resolve_under_workspace
        ws = Path({str(ws)!r})
        ptr = load_case_index_pointer(workspace=ws, case_id="case_alpha", persist_rel="indexes/chroma")
        client = chromadb.PersistentClient(
            path=str(resolve_under_workspace(ws, "indexes/chroma")),
            settings=Settings(anonymized_telemetry=False),
        )
        coll = client.get_collection(ptr["collection"])
        print(json.dumps({{"ok": True, "count": coll.count(), "collection": ptr["collection"]}}))
        """
    )
    proc2 = subprocess.run(
        [PYTHON, "-c", reopen], cwd=str(REPO), env=env, capture_output=True, text=True
    )
    assert proc2.returncode == 0, proc2.stderr
    assert json.loads(proc2.stdout.strip().splitlines()[-1])["ok"] is True


def test_single_writer_lock_refuses_second(make_workspace) -> None:
    from antenna_agent.rag.resource_id import index_lock_rel
    from antenna_agent.report_io import ExclusiveFileLock
    from antenna_agent.paths import resolve_under_workspace

    ws = make_workspace(name="r2_lock", seed_examples=False)
    lock = resolve_under_workspace(ws, index_lock_rel("case_alpha", "indexes/chroma"))
    with ExclusiveFileLock(lock):
        with pytest.raises(PathSafetyError, match="another writer"):
            ExclusiveFileLock(lock).acquire()


def test_no_answer_without_fixture_keywords() -> None:
    """Contract paths that do not rely on MockGenerator string markers."""

    class EmptyEvidenceGen:
        def generate(self, *, question, context_blocks):
            return {
                "answer": None,
                "answer_status": "needs_evidence",
                "citations": [],
                "generator": "empty_evidence",
                "model_api_executed": False,
            }

    class WrongCaseCiteGen:
        def generate(self, *, question, context_blocks):
            return {
                "answer": "stolen",
                "answer_status": "answered",
                "citations": [
                    {
                        "evidence_id": context_blocks[0]["evidence_id"],
                        "case_id": "other_case",
                        "page": context_blocks[0]["page"],
                    }
                ],
                "generator": "wrong_case",
                "model_api_executed": False,
            }

    hit = RetrievalHit(
        chunk_id="e1",
        case_id="case_alpha",
        doc_id="d",
        page=1,
        source_hash="h",
        score=1.0,
        matched_terms=(),
        text="something unrelated",
        evidence_id="e1",
        processing_version=PROCESSING_VERSION,
    )
    r1 = two_step_rag(
        question="What is the unknown dielectric constant of material Z?",
        hits=[hit],
        generator=EmptyEvidenceGen(),
    )
    assert r1["answer"] is None
    assert r1["answer_status"] in {"needs_evidence", "abstained"}

    r2 = two_step_rag(
        question="report a value",
        hits=[hit],
        generator=WrongCaseCiteGen(),
    )
    assert r2["answer"] is None
    assert r2["answer_status"] == "citation_rejected"
    assert r2["citation_ok"] is False

    forged = verify_citations(
        [{"evidence_id": "e1", "case_id": "other_case", "page": 1}],
        [
            {
                "evidence_id": "e1",
                "chunk_id": "e1",
                "case_id": "case_alpha",
                "doc_id": "d",
                "page": 1,
                "source_hash": "h",
                "processing_version": PROCESSING_VERSION,
                "text": "x",
            }
        ],
    )
    assert forged["ok"] is False


def test_chunk_pointer_paths_distinct_for_lookalike_cases(make_workspace) -> None:
    ws = make_workspace(name="r2_chunks", seed_examples=False)
    assert current_pointer_relative("case-a") != current_pointer_relative("case.a")
    for case_id in ("case-a", "case.a"):
        text = ws / f"{case_id}.txt"
        text.write_text(f"hello {case_id}\n", encoding="utf-8")
        from antenna_agent.rag.documents import chunk_pages, load_text_pages

        # write as workspace-relative by placing under config
        rel = f"config/{case_id}.txt"
        dest = ws / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text.read_text(encoding="utf-8"), encoding="utf-8")
        pages = load_text_pages(ws, rel, case_id=case_id, doc_id="d")
        chunks = chunk_pages(pages)
        write_chunk_manifest_safe(
            workspace=ws,
            chunks=chunks,
            registered_inputs=[dest],
            case_id=case_id,
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    assert Path(ws, current_pointer_relative("case-a")).is_file()
    assert Path(ws, current_pointer_relative("case.a")).is_file()
