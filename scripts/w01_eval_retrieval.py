#!/usr/bin/env python3
"""Compare keyword vs vector retrieval on the synthetic development question set.

Writes only into a newly created unique subdirectory under --workspace.
Never recursively deletes user-supplied case trees.
"""

from __future__ import annotations

import argparse
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from antenna_agent.rag.documents import (
    PROCESSING_VERSION,
    chunk_pages,
    load_pdf_pages,
    load_text_pages,
)
from antenna_agent.rag.eval import (
    abstention_metrics,
    citation_location_accuracy,
    conflict_preserved,
    context_char_size,
    recall_at_k,
    timed_search,
)
from antenna_agent.rag.generate import MockGenerator, two_step_rag
from antenna_agent.rag.index import IndexIdentity, build_or_replace_index, vector_search
from antenna_agent.rag.keyword import keyword_search


def _resolve_gold(chunks, hint):
    if hint is None:
        return None
    if hint == []:
        return []
    out = []
    for item in hint:
        if item.startswith("contains:"):
            needle = item.split(":", 1)[1]
            out.extend([c.chunk_id for c in chunks if needle in c.text])
        else:
            out.append(item)
    return sorted(set(out))


def _copy_cases_into(eval_root: Path, repo_cases: Path) -> Path:
    dest = eval_root / "cases"
    if dest.exists():
        raise FileExistsError(f"eval cases destination already exists: {dest}")
    shutil.copytree(repo_cases, dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace",
        required=True,
        help="Parent workspace; a unique eval_* child is created for all writes",
    )
    parser.add_argument("--repo-cases", required=True, help="Path to config/examples/cases")
    parser.add_argument(
        "--report",
        default=None,
        help="Optional absolute/relative report path (defaults inside eval dir)",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--skip-vector", action="store_true")
    parser.add_argument("--with-mock-answers", action="store_true")
    args = parser.parse_args()

    parent = Path(args.workspace)
    parent.mkdir(parents=True, exist_ok=True)
    # Preserve any pre-existing sibling content under parent.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eval_root = parent / f"eval_{stamp}_{uuid.uuid4().hex[:8]}"
    eval_root.mkdir(parents=False, exist_ok=False)
    (eval_root / "indexes").mkdir()
    (eval_root / "reports").mkdir()

    cases_src = Path(args.repo_cases)
    dest = _copy_cases_into(eval_root, cases_src)
    # Marker file proving eval ownership; pre-existing parent files untouched.
    (eval_root / "EVAL_OWNED.json").write_text(
        json.dumps(
            {
                "owner": "antenna_agent.w01_eval",
                "created_utc": stamp,
                "source_cases": str(cases_src.resolve()),
                "processing_version": PROCESSING_VERSION,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    questions = json.loads((dest / "eval_questions.json").read_text(encoding="utf-8"))
    # Work relative to eval_root as workspace so paths stay sandboxed.
    ws = eval_root
    # Rewrite case paths under config/examples/cases for loader API consistency.
    mirrored = ws / "config" / "examples" / "cases"
    mirrored.parent.mkdir(parents=True, exist_ok=True)
    if mirrored.exists():
        raise FileExistsError(mirrored)
    shutil.copytree(dest, mirrored)

    alpha = chunk_pages(
        load_text_pages(
            ws, "config/examples/cases/case_alpha/paper_en.txt", case_id="case_alpha", doc_id="alpha_en"
        )
        + load_text_pages(
            ws, "config/examples/cases/case_alpha/paper_zh.txt", case_id="case_alpha", doc_id="alpha_zh"
        )
        + load_pdf_pages(
            ws,
            "config/examples/cases/case_alpha/synthetic_alpha.pdf",
            case_id="case_alpha",
            doc_id="alpha_pdf",
        )
    )
    beta = chunk_pages(
        load_text_pages(
            ws, "config/examples/cases/case_beta/paper_en.txt", case_id="case_beta", doc_id="beta_en"
        )
    )
    all_chunks = alpha + beta

    vector_meta = None
    embedder = None
    collections = {}
    if not args.skip_vector:
        from antenna_agent.rag.embeddings import LocalE5Embedder

        embedder = LocalE5Embedder(cache_folder=args.model_cache)
        for case_id, chunks in [("case_alpha", alpha), ("case_beta", beta)]:
            identity = IndexIdentity(
                case_id=case_id,
                source_hashes=tuple(sorted({c.source_hash for c in chunks})),
                chunk_size_chars=400,
                chunk_overlap_chars=80,
                embedding_model_id=embedder.info.model_id,
                embedding_revision=embedder.info.revision,
                embedding_dimension=embedder.info.dimension,
                processing_version=PROCESSING_VERSION,
            )
            built = build_or_replace_index(
                workspace=ws,
                persist_rel="indexes/chroma",
                identity=identity,
                chunks=chunks,
                embedder=embedder,
            )
            collections[case_id] = built["collection"]
        vector_meta = {
            "model_id": embedder.info.model_id,
            "revision": embedder.info.revision,
            "dimension": embedder.info.dimension,
            "collections": collections,
        }

    rows = []
    for item in questions:
        case_id = item["case_id"]
        scoped = [c for c in all_chunks if c.case_id == case_id]
        gold_hint = item.get("relevant_chunk_ids_hint")
        annotation_missing = False
        if "relevant_chunk_ids_hint" not in item:
            annotation_missing = True
            gold = None
        else:
            gold = _resolve_gold(scoped, gold_hint)
        qtext = item["question"]
        kw_hits, kw_ms = timed_search(
            lambda q=qtext, cid=case_id: keyword_search(
                all_chunks, q, case_id=cid, top_k=5
            )
        )
        row = {
            "id": item["id"],
            "case_id": case_id,
            "type": item["type"],
            "question": item["question"],
            "processing_version": PROCESSING_VERSION,
            "gold_chunk_ids": gold,
            "annotation_missing": annotation_missing,
            "keyword": {
                "hits": [h.to_dict() for h in kw_hits],
                "elapsed_ms": kw_ms,
                "context_chars": context_char_size(kw_hits),
                "recall": recall_at_k(kw_hits, gold, k=5),
            },
        }
        if embedder is not None:
            coll = collections[case_id]
            allowed = {c.source_hash for c in scoped}
            vec_hits, vec_ms = timed_search(
                lambda q=qtext, cid=case_id, c=coll, ah=allowed: vector_search(
                    workspace=ws,
                    persist_rel="indexes/chroma",
                    collection_name=c,
                    case_id=cid,
                    query=q,
                    embedder=embedder,
                    top_k=5,
                    allowed_source_hashes=ah,
                )
            )
            row["vector"] = {
                "hits": [h.to_dict() for h in vec_hits],
                "elapsed_ms": vec_ms,
                "context_chars": context_char_size(vec_hits),
                "recall": recall_at_k(vec_hits, gold, k=5),
            }
        if item["type"] == "cross_case_trap":
            banned = "0.85" if case_id == "case_alpha" else "1.20"
            row["keyword"]["cross_case_leak"] = any(banned in h.text for h in kw_hits)
            if "vector" in row:
                row["vector"]["cross_case_leak"] = any(banned in h.text for h in vec_hits)
        if args.with_mock_answers:
            rag = two_step_rag(
                question=qtext, hits=kw_hits, generator=MockGenerator()
            )
            row["mock_answer"] = {
                "answer_status": rag.get("answer_status"),
                "citation_ok": rag.get("citation_ok"),
                "citations": rag.get("citations"),
                "abstention": abstention_metrics(
                    item_type=item["type"],
                    answer_status=str(rag.get("answer_status")),
                    answer=rag.get("answer"),
                ),
                "citation_location": citation_location_accuracy(
                    rag.get("citations") or [], kw_hits
                ),
                "conflict_preserved": conflict_preserved(
                    item_type=item["type"],
                    answer_status=str(rag.get("answer_status")),
                    answer=rag.get("answer"),
                ),
                "note": "mock_extractive contract only; not DeepSeek accuracy",
                "model_api_executed": False,
            }
        rows.append(row)

    report = {
        "eval_set": "w01_dev_12",
        "eval_root": str(eval_root),
        "processing_version": PROCESSING_VERSION,
        "vector_meta": vector_meta,
        "rows": rows,
        "notes": [
            "Recall@k denominator is gold chunk count; no-answer items have null recall.",
            "annotation_missing distinguishes unlabeled items from true no-answer gold.",
            "Similarity score is not physics evidence or confidence.",
            "model_api_executed remains false; mock answers are fixture-script contract checks only.",
            "MockGenerator abstains via fixed question-string markers — not evidence-based no-answer judgment.",
            "Do not report mock abstain rates as real semantic QA quality (unmeasured here).",
            "DeepSeek client is not_implemented / not_executed.",
            "All writes confined to eval_root; parent workspace cases were not deleted.",
        ],
    }
    if args.report:
        out = Path(args.report)
        if not out.is_absolute():
            out = eval_root / "reports" / out.name
    else:
        out = eval_root / "reports" / "w01_eval_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "report": str(out), "eval_root": str(eval_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
