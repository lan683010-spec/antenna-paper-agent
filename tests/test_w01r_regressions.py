"""W01-R regressions for Codex probes WR01–WR05 and related isolation fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from antenna_agent.cli import main as cli_main
from antenna_agent.paths import PathSafetyError
from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    current_pointer_relative,
    load_text_pages,
    make_evidence_id,
    write_chunk_manifest_safe,
)
from antenna_agent.rag.generate import MockGenerator, two_step_rag, verify_citations
from antenna_agent.rag.keyword import RetrievalHit, keyword_search

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "config" / "examples" / "cases"
PYTHON = str(REPO / ".venv-agent" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


def _seed_alpha(ws: Path) -> Path:
    dest = ws / "config" / "examples" / "cases" / "case_alpha"
    dest.mkdir(parents=True, exist_ok=True)
    src = CASES / "case_alpha" / "paper_en.txt"
    target = dest / "paper_en.txt"
    target.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def test_wr01_index_docs_refuses_source_overwrite(make_workspace, capsys) -> None:
    ws = make_workspace(name="wr01", seed_examples=False)
    (ws / "reports" / "development").mkdir(parents=True, exist_ok=True)
    # Fake "source" planted where old code wrote chunks_latest.json.
    planted = ws / "reports" / "development" / "chunks_latest.json"
    original = "ORIGINAL_SOURCE_MUST_SURVIVE\nlength_demo is 1.20 mm\n"
    planted.write_text(original, encoding="utf-8")

    code = cli_main(
        [
            "index-docs",
            "--workspace",
            str(ws),
            "--case-id",
            "case_alpha",
            "--source",
            "reports/development/chunks_latest.json",
            "--doc-id",
            "planted",
        ]
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    # Either fails safely or writes elsewhere — never clobber the registered source.
    assert planted.read_text(encoding="utf-8") == original
    if code == 0:
        assert Path(report["chunks_path"]).resolve() != planted.resolve()
        assert "chunks/" in report.get("chunks_rel", "").replace("\\", "/")
    else:
        assert report.get("status") in {"failed", "invalid"}


def test_wr02_page_forgery_rejected() -> None:
    blocks = [
        {
            "evidence_id": "case_alpha|d|habc|p1|c0|v|cs400|co80",
            "chunk_id": "case_alpha|d|habc|p1|c0|v|cs400|co80",
            "page": 1,
            "case_id": "case_alpha",
            "doc_id": "d",
            "source_hash": "abc",
            "processing_version": PROCESSING_VERSION,
            "text": "length_demo is 1.20 mm",
            "score": 1.0,
        }
    ]
    forged = verify_citations(
        [{"evidence_id": blocks[0]["evidence_id"], "page": 999}],
        blocks,
    )
    assert forged["ok"] is False
    assert any("page" in r for r in forged["reasons"])

    accepted = verify_citations(
        [{"evidence_id": blocks[0]["evidence_id"], "page": 1}],
        blocks,
    )
    assert accepted["ok"] is True
    assert accepted["accepted"][0]["page"] == 1


def test_wr02_two_step_rejects_forged_and_empty_cite_answer() -> None:
    hit = RetrievalHit(
        chunk_id="eid1",
        case_id="case_alpha",
        doc_id="d",
        page=1,
        source_hash="h",
        score=1.0,
        matched_terms=("length",),
        text="length_demo is 1.20 mm",
        evidence_id="eid1",
        processing_version=PROCESSING_VERSION,
    )

    class ForgeGen:
        def generate(self, *, question, context_blocks):
            return {
                "answer": "1.20 mm on page 999",
                "answer_status": "answered",
                "citations": [{"evidence_id": "eid1", "page": 999}],
                "generator": "forge",
                "model_api_executed": False,
            }

    class EmptyCiteGen:
        def generate(self, *, question, context_blocks):
            return {
                "answer": "1.20 mm with no citations",
                "answer_status": "answered",
                "citations": [],
                "generator": "empty",
                "model_api_executed": False,
            }

    bad = two_step_rag(question="length?", hits=[hit], generator=ForgeGen())
    assert bad["answer_status"] == "citation_rejected"
    assert bad["answer"] is None
    assert bad["citation_ok"] is False

    empty = two_step_rag(question="length?", hits=[hit], generator=EmptyCiteGen())
    assert empty["answer_status"] == "needs_evidence"
    assert empty["answer"] is None


def test_wr03_evidence_id_includes_source_hash_and_split() -> None:
    a = make_evidence_id(
        case_id="case_alpha",
        doc_id="doc",
        source_hash="aaa" + "0" * 61,
        page=1,
        offset=0,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    b = make_evidence_id(
        case_id="case_alpha",
        doc_id="doc",
        source_hash="bbb" + "0" * 61,
        page=1,
        offset=0,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    assert a != b
    c = make_evidence_id(
        case_id="case_alpha",
        doc_id="doc",
        source_hash="aaa" + "0" * 61,
        page=1,
        offset=0,
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=200,
        chunk_overlap_chars=40,
    )
    assert a != c


def test_two_cases_separate_manifests(make_workspace) -> None:
    ws = make_workspace(name="cases_iso", seed_examples=False)
    alpha = _seed_alpha(ws)
    beta_dir = ws / "config" / "examples" / "cases" / "case_beta"
    beta_dir.mkdir(parents=True, exist_ok=True)
    beta = beta_dir / "paper_en.txt"
    beta.write_text("length_demo is 0.85 mm\n", encoding="utf-8")

    for case_id, rel, doc_id in [
        ("case_alpha", "config/examples/cases/case_alpha/paper_en.txt", "alpha_en"),
        ("case_beta", "config/examples/cases/case_beta/paper_en.txt", "beta_en"),
    ]:
        pages = load_text_pages(ws, rel, case_id=case_id, doc_id=doc_id)
        chunks = chunk_pages(pages)
        write_chunk_manifest_safe(
            workspace=ws,
            chunks=chunks,
            registered_inputs=[ws / rel],
            case_id=case_id,
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    ptr_a = ws / current_pointer_relative("case_alpha")
    ptr_b = ws / current_pointer_relative("case_beta")
    assert ptr_a.is_file() and ptr_b.is_file()
    assert ptr_a.resolve() != ptr_b.resolve()
    assert json.loads(ptr_a.read_text(encoding="utf-8"))["case_id"] == "case_alpha"
    assert json.loads(ptr_b.read_text(encoding="utf-8"))["case_id"] == "case_beta"
    assert alpha.read_text(encoding="utf-8")
    assert beta.read_text(encoding="utf-8")


def test_duplicate_doc_id_conflict_raises(make_workspace) -> None:
    ws = make_workspace(name="dup_doc", seed_examples=False)
    d = ws / "config" / "examples" / "cases" / "case_alpha"
    d.mkdir(parents=True, exist_ok=True)
    a = d / "a.txt"
    b = d / "b.txt"
    a.write_text("AAA length_demo 1.20\n", encoding="utf-8")
    b.write_text("BBB length_demo 9.99\n", encoding="utf-8")
    pages = load_text_pages(
        ws, "config/examples/cases/case_alpha/a.txt", case_id="case_alpha", doc_id="same"
    ) + load_text_pages(
        ws, "config/examples/cases/case_alpha/b.txt", case_id="case_alpha", doc_id="same"
    )
    with pytest.raises(ValueError, match="conflicting source hashes"):
        chunk_pages(pages)


def test_preexisting_output_preserved(make_workspace) -> None:
    ws = make_workspace(name="preexist", seed_examples=False)
    _seed_alpha(ws)
    foreign = ws / current_pointer_relative("case_alpha")
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_text('{"note":"not owned"}\n', encoding="utf-8")
    pages = load_text_pages(
        ws,
        "config/examples/cases/case_alpha/paper_en.txt",
        case_id="case_alpha",
        doc_id="alpha_en",
    )
    chunks = chunk_pages(pages)
    with pytest.raises(PathSafetyError, match="foreign pointer|legacy chunk pointer|not owned|guessing ownership"):
        write_chunk_manifest_safe(
            workspace=ws,
            chunks=chunks,
            registered_inputs=[
                ws / "config" / "examples" / "cases" / "case_alpha" / "paper_en.txt"
            ],
            case_id="case_alpha",
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
    assert json.loads(foreign.read_text(encoding="utf-8")) == {"note": "not owned"}


def test_eval_unique_dir_preserves_parent_cases(make_workspace, tmp_path: Path) -> None:
    parent = make_workspace(name="eval_parent", seed_examples=False)
    sentinel = parent / "config" / "examples" / "cases" / "KEEP_ME.txt"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("do not delete\n", encoding="utf-8")
    script = REPO / "scripts" / "w01_eval_retrieval.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [
            PYTHON,
            str(script),
            "--workspace",
            str(parent),
            "--repo-cases",
            str(CASES),
            "--skip-vector",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert sentinel.read_text(encoding="utf-8") == "do not delete\n"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(payload["eval_root"]).is_dir()
    assert Path(payload["eval_root"]).parent == parent


def test_wr04_version_prefilter_with_fake_chroma(make_workspace) -> None:
    """Synthetic 2-d Chroma probe: current hash must survive top_k=1 with prefilter."""
    chromadb = pytest.importorskip("chromadb")
    from chromadb.config import Settings

    ws = make_workspace(name="wr04", seed_examples=False)
    persist = ws / "indexes" / "chroma"
    persist.mkdir(parents=True)
    client = chromadb.PersistentClient(
        path=str(persist), settings=Settings(anonymized_telemetry=False)
    )
    coll = client.create_collection(
        name="wr04_probe",
        metadata={
            "case_id": "case_alpha",
            "embedding_model_id": "fake",
            "embedding_revision": "deadbeef",
            "embedding_dimension": "2",
            "processing_version": PROCESSING_VERSION,
            "identity_key": "probe",
        },
    )
    # 5 old (near query) + 1 current (farther). Query vector ~ [1,0].
    ids = []
    embeddings = []
    metadatas = []
    docs = []
    for i in range(5):
        eid = f"old-{i}"
        ids.append(eid)
        embeddings.append([0.99 - i * 0.01, 0.01])
        metadatas.append(
            {
                "case_id": "case_alpha",
                "doc_id": "d",
                "page": 1,
                "source_hash": "OLDHASH",
                "evidence_id": eid,
                "processing_version": "old-v",
            }
        )
        docs.append(f"old version text {i}")
    ids.append("current-0")
    embeddings.append([0.2, 0.8])  # farther from [1,0]
    metadatas.append(
        {
            "case_id": "case_alpha",
            "doc_id": "d",
            "page": 1,
            "source_hash": "CURRENTHASH",
            "evidence_id": "current-0",
            "processing_version": PROCESSING_VERSION,
        }
    )
    docs.append("current version length_demo 1.20")
    coll.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=docs)

    # Without prefilter top_k=1 returns old; with $and source_hash filter returns current.
    bare = coll.query(
        query_embeddings=[[1.0, 0.0]],
        n_results=1,
        where={"case_id": "case_alpha"},
        include=["metadatas"],
    )
    assert bare["ids"][0][0].startswith("old-")

    filtered = coll.query(
        query_embeddings=[[1.0, 0.0]],
        n_results=1,
        where={"$and": [{"case_id": "case_alpha"}, {"source_hash": "CURRENTHASH"}]},
        include=["metadatas"],
    )
    assert filtered["ids"][0][0] == "current-0"

    # vector_search path uses the same where builder.
    from antenna_agent.rag.index import _where_for_query

    where = _where_for_query(
        case_id="case_alpha", allowed_source_hashes={"CURRENTHASH"}
    )
    via = coll.query(
        query_embeddings=[[1.0, 0.0]],
        n_results=1,
        where=where,
        include=["metadatas"],
    )
    assert via["ids"][0][0] == "current-0"


def test_wr05_embed_failure_keeps_previous(make_workspace) -> None:
    chromadb = pytest.importorskip("chromadb")
    from antenna_agent.rag.documents import ChunkRecord
    from antenna_agent.rag.embeddings import EmbeddingModelInfo
    from antenna_agent.rag.index import IndexIdentity, build_or_replace_index, vector_search

    ws = make_workspace(name="wr05", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)

    class FakeEmbedder:
        info = EmbeddingModelInfo(
            model_id="fake/model",
            revision="abc123deadbeef",
            dimension=2,
            license_note="test",
            query_prefix="query: ",
            passage_prefix="passage: ",
            normalize=True,
        )

        def __init__(self, vectors):
            self._vectors = vectors
            self.calls = 0

        def embed_passages(self, texts):
            self.calls += 1
            if callable(self._vectors):
                return self._vectors(texts)
            return self._vectors

        def embed_queries(self, texts):
            return [[1.0, 0.0] for _ in texts]

    chunk = ChunkRecord(
        case_id="case_alpha",
        doc_id="d",
        source_hash="h1",
        page=1,
        section=None,
        figure_id=None,
        chunk_id="eid-keep",
        evidence_id="eid-keep",
        text="keep me length_demo 1.20",
        extraction_method="plaintext",
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    identity = IndexIdentity(
        case_id="case_alpha",
        source_hashes=("h1",),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id="fake/model",
        embedding_revision="abc123deadbeef",
        embedding_dimension=2,
        processing_version=PROCESSING_VERSION,
    )
    good = FakeEmbedder([[0.9, 0.1]])
    built = build_or_replace_index(
        workspace=ws,
        persist_rel="indexes/chroma",
        identity=identity,
        chunks=[chunk],
        embedder=good,
    )
    first_collection = built["collection"]

    def boom(_texts):
        raise RuntimeError("injected embedding failure")

    with pytest.raises(RuntimeError, match="injected embedding failure"):
        build_or_replace_index(
            workspace=ws,
            persist_rel="indexes/chroma",
            identity=identity,
            chunks=[chunk],
            embedder=FakeEmbedder(boom),
        )

    # Previous published collection still queryable.
    hits = vector_search(
        workspace=ws,
        persist_rel="indexes/chroma",
        collection_name=first_collection,
        case_id="case_alpha",
        query="length_demo",
        embedder=good,
        top_k=1,
        allowed_source_hashes={"h1"},
    )
    assert hits and hits[0].evidence_id == "eid-keep"


def test_subprocess_reopen_index_pointer(make_workspace) -> None:
    """Actual new process must locate last successful collection via pointer."""
    pytest.importorskip("chromadb")
    ws = make_workspace(name="reopen", seed_examples=False)
    (ws / "indexes").mkdir(parents=True)
    script = textwrap.dedent(
        f"""
        import json, sys
        from pathlib import Path
        from antenna_agent.rag.documents import ChunkRecord, PROCESSING_VERSION
        from antenna_agent.rag.embeddings import EmbeddingModelInfo
        from antenna_agent.rag.index import IndexIdentity, build_or_replace_index, case_index_pointer_rel
        from antenna_agent.paths import resolve_under_workspace

        ws = Path({str(ws)!r})
        class FakeEmbedder:
            info = EmbeddingModelInfo(
                model_id="fake/model",
                revision="abc123deadbeef",
                dimension=2,
                license_note="test",
                query_prefix="query: ",
                passage_prefix="passage: ",
                normalize=True,
            )
            def embed_passages(self, texts):
                return [[0.5, 0.5] for _ in texts]
            def embed_queries(self, texts):
                return [[0.5, 0.5] for _ in texts]

        chunk = ChunkRecord(
            case_id="case_alpha", doc_id="d", source_hash="h1", page=1,
            section=None, figure_id=None, chunk_id="eid1", evidence_id="eid1",
            text="hello", extraction_method="plaintext",
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400, chunk_overlap_chars=80,
        )
        identity = IndexIdentity(
            case_id="case_alpha", source_hashes=("h1",),
            chunk_size_chars=400, chunk_overlap_chars=80,
            embedding_model_id="fake/model", embedding_revision="abc123deadbeef",
            embedding_dimension=2, processing_version=PROCESSING_VERSION,
        )
        built = build_or_replace_index(
            workspace=ws, persist_rel="indexes/chroma", identity=identity,
            chunks=[chunk], embedder=FakeEmbedder(),
        )
        print(json.dumps(built))
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    build_proc = subprocess.run(
        [PYTHON, "-c", script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr
    built = json.loads(build_proc.stdout.strip().splitlines()[-1])

    reopen = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from antenna_agent.rag.index import case_index_pointer_rel
        from antenna_agent.paths import resolve_under_workspace
        import chromadb
        from chromadb.config import Settings

        ws = Path({str(ws)!r})
        pointer = resolve_under_workspace(ws, case_index_pointer_rel("case_alpha"))
        meta = json.loads(pointer.read_text(encoding="utf-8"))
        assert meta["collection"] == {built["collection"]!r}
        client = chromadb.PersistentClient(
            path=str(resolve_under_workspace(ws, "indexes/chroma")),
            settings=Settings(anonymized_telemetry=False),
        )
        coll = client.get_collection(meta["collection"])
        assert coll.count() == 1
        print(json.dumps({{"ok": True, "collection": meta["collection"], "count": coll.count()}}))
        """
    )
    reopen_proc = subprocess.run(
        [PYTHON, "-c", reopen],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reopen_proc.returncode == 0, reopen_proc.stderr
    assert json.loads(reopen_proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_identity_mismatch_refuses_before_delete(make_workspace) -> None:
    from antenna_agent.rag.documents import ChunkRecord
    from antenna_agent.rag.embeddings import EmbeddingModelInfo
    from antenna_agent.rag.index import IndexIdentity, assert_chunks_match_identity

    chunk = ChunkRecord(
        case_id="case_alpha",
        doc_id="d",
        source_hash="h1",
        page=1,
        section=None,
        figure_id=None,
        chunk_id="e",
        evidence_id="e",
        text="x",
        extraction_method="plaintext",
        processing_version=PROCESSING_VERSION,
        chunk_size_chars=400,
        chunk_overlap_chars=80,
    )
    identity = IndexIdentity(
        case_id="case_alpha",
        source_hashes=("OTHER",),
        chunk_size_chars=400,
        chunk_overlap_chars=80,
        embedding_model_id="fake",
        embedding_revision="rev",
        embedding_dimension=2,
        processing_version=PROCESSING_VERSION,
    )
    with pytest.raises(ValueError, match="source_hash"):
        assert_chunks_match_identity(identity, [chunk])


def test_mock_no_answer_abstains(make_workspace) -> None:
    ws = make_workspace(name="abstain", seed_examples=False)
    _seed_alpha(ws)
    chunks = chunk_pages(
        load_text_pages(
            ws,
            "config/examples/cases/case_alpha/paper_en.txt",
            case_id="case_alpha",
            doc_id="alpha_en",
        )
    )
    hits = keyword_search(chunks, "epsilon_r value", case_id="case_alpha", top_k=3)
    # Even if keyword returns something, mock should abstain for epsilon_r question.
    result = two_step_rag(
        question="epsilon_r value in case_alpha",
        hits=hits,
        generator=MockGenerator(),
    )
    assert result["answer"] is None
    assert result["answer_status"] == "abstained"
    assert result["model_api_executed"] is False
