"""Two-step RAG: retrieve → context → generate adapter → citation check."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol  # noqa: I001 — Any used by DeepSeekChatAdapter.transport

from antenna_agent.rag.keyword import RetrievalHit


class Generator(Protocol):
    def generate(self, *, question: str, context_blocks: list[dict[str, Any]]) -> dict[str, Any]:
        ...


@dataclass
class MockGenerator:
    """Deterministic offline generator for **program-contract tests only**.

    Abstention uses fixed question-string markers (fixture script rules), not
    evidence-based no-answer judgment. Scores such as "4/4 abstain" describe this
    scripted contract, not real semantic QA quality.
    """

    label: str = "mock_extractive"

    def generate(self, *, question: str, context_blocks: list[dict[str, Any]]) -> dict[str, Any]:
        q = question.lower()
        no_answer_markers = (
            "unknown_token",
            "epsilon_r",
            "no value",
            "未给出",
            "from case_beta",
            "from case_alpha",
        )
        if not context_blocks:
            return {
                "answer": None,
                "answer_status": "abstained",
                "citations": [],
                "generator": self.label,
                "model_api_executed": False,
            }
        if any(m in q for m in no_answer_markers):
            return {
                "answer": None,
                "answer_status": "abstained",
                "citations": [],
                "generator": self.label,
                "model_api_executed": False,
                "errors": [
                    "mock fixture-script abstain (string marker); "
                    "not evidence-based no-answer judgment"
                ],
            }

        if ("conflict" in q or "冲突" in q) and len(context_blocks) > 1:
            cites = [
                _cite_from_block(context_blocks[0]),
                _cite_from_block(context_blocks[1]),
            ]
            answer = (
                "Conflicting values appear in retrieved evidence. "
                f"A: {context_blocks[0]['text'][:160]} || B: {context_blocks[1]['text'][:160]}"
            )
            return {
                "answer": answer,
                "answer_status": "conflict_reported",
                "citations": cites,
                "generator": self.label,
                "model_api_executed": False,
            }

        chosen = context_blocks[0]
        answer = chosen["text"].strip().splitlines()[0][:300] if chosen["text"].strip() else chosen["text"][:300]
        return {
            "answer": answer,
            "answer_status": "answered",
            "citations": [_cite_from_block(chosen)],
            "generator": self.label,
            "model_api_executed": False,
        }


def _cite_from_block(block: dict[str, Any]) -> dict[str, Any]:
    locator = str(block.get("page_locator_status") or "unknown_legacy")
    raw_page = block.get("page")
    try:
        page_num = int(raw_page) if raw_page is not None else 0
    except (TypeError, ValueError):
        page_num = 0
    span = [int(p) for p in (block.get("page_span") or []) if int(p) > 0]
    precise = locator == "precise" and page_num > 0
    # Identity keeps raw page for matching; citation-facing precise_page is null
    # when the physical location is multi-page, unverified, or legacy-unknown.
    cite = {
        "evidence_id": block["evidence_id"],
        "chunk_id": block["chunk_id"],
        "case_id": block["case_id"],
        "doc_id": block["doc_id"],
        "page": page_num,
        "page_span": span,
        "page_locator_status": locator,
        "precise_page": page_num if precise else None,
        "page_locator_precise": precise,
        "gaps": list(block.get("gaps") or []),
        "source_hash": block.get("source_hash"),
        "processing_version": block.get("processing_version"),
    }
    # Pass through real locators when present; never invent clickable anchors.
    for key in (
        "revision_id",
        "source_id",
        "source_url",
        "source_url_hint",
        "anchor",
        "locator_kind",
        "locator",
        "heading",
        "section",
        "knowledge_role",
        "evidence_kind",
        "aedt_version",
        "pyaedt_version",
        "path_rel",
    ):
        if block.get(key) not in (None, ""):
            cite[key] = block.get(key)
    return cite


@dataclass
class DeepSeekChatAdapter:
    """Two-step RAG adapter over DeepSeekClient (optional live HTTP).

    Default use for `rag-answer --generator deepseek` remains non-executing unless
    an injectable transport or explicit live key+transport is provided. Agentic
    loops should use `antenna_agent.llm.DeepSeekClient` / `agent-run` instead.
    """

    config_path: Path | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    transport: Any | None = None
    execute: bool = False

    def load_config(self) -> dict[str, Any]:
        from antenna_agent.llm.config import load_deepseek_config

        cfg = load_deepseek_config(self.config_path)
        return cfg.public_dict()

    def readiness(self) -> dict[str, Any]:
        from antenna_agent.llm.client import DeepSeekClient
        from antenna_agent.llm.config import load_deepseek_config

        cfg = load_deepseek_config(self.config_path)
        client = DeepSeekClient(cfg, transport=self.transport)
        status = client.readiness()
        status["two_step_execute"] = self.execute
        return status

    def generate(self, *, question: str, context_blocks: list[dict[str, Any]]) -> dict[str, Any]:
        status = self.readiness()
        if not self.execute:
            return {
                "answer": None,
                "answer_status": "not_executed",
                "citations": [],
                "generator": "deepseek_adapter",
                "model_api_executed": False,
                "status": "not_executed",
                "readiness": status,
                "errors": [
                    "DeepSeek two-step adapter did not execute a live call; "
                    "set execute=True with transport/credentials or use agent-run"
                ],
            }
        from antenna_agent.llm.client import DeepSeekClient
        from antenna_agent.llm.config import load_deepseek_config

        cfg = load_deepseek_config(self.config_path)
        client = DeepSeekClient(cfg, transport=self.transport)
        # Minimal single-shot completion for two-step RAG (not the agent tool loop).
        context_txt = "\n\n".join(
            f"[{b.get('evidence_id')}] page={b.get('page')}: {b.get('text')}" for b in context_blocks
        )
        result = client.chat_completions(
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from context. Cite evidence_id values.",
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nContext:\n{context_txt}",
                },
            ]
        )
        content = (result.message or {}).get("content")
        cites = [_cite_from_block(b) for b in context_blocks[:1]] if context_blocks else []
        return {
            "answer": content,
            "answer_status": "answered" if content else "abstained",
            "citations": cites,
            "generator": "deepseek_client",
            "model_api_executed": not result.timed_out,
            "usage": result.usage,
            "usage_unknown": result.usage_unknown,
            "cost_unknown": True,
            "errors": list(result.errors),
            "readiness": status,
        }


def build_context_blocks(hits: list[RetrievalHit]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for hit in hits:
        blocks.append(
            {
                "evidence_id": hit.evidence_id,
                "chunk_id": hit.chunk_id,
                "case_id": hit.case_id,
                "doc_id": hit.doc_id,
                "page": hit.page,
                "page_span": list(hit.page_span),
                "page_locator_status": hit.page_locator_status,
                "gaps": list(hit.gaps),
                "source_hash": hit.source_hash,
                "processing_version": hit.processing_version,
                "score": hit.score,
                "text": hit.text,
            }
        )
    return blocks


def verify_citations(
    citations: list[dict[str, Any]],
    context_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify citation identity fields against retrieved context.

    Final accepted citations are rebuilt from context blocks so models cannot
    forge page/case/doc/version for a known evidence_id.
    """
    by_id = {b["evidence_id"]: b for b in context_blocks}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reasons: list[str] = []

    for cite in citations:
        if not isinstance(cite, dict):
            rejected.append({"raw": cite})
            reasons.append("citation is not an object")
            continue
        eid = cite.get("evidence_id")
        if not isinstance(eid, str) or not eid:
            rejected.append(cite)
            reasons.append("missing evidence_id")
            continue
        block = by_id.get(eid)
        if block is None:
            rejected.append(cite)
            reasons.append(f"unknown evidence_id: {eid}")
            continue
        # Identity consistency only — physical locator precision is reported
        # separately on the rebuilt citation and must not be invented here.
        for field in ("page", "case_id", "doc_id", "chunk_id", "processing_version", "source_hash"):
            if field in cite and cite[field] not in (None, "") and cite[field] != block.get(field):
                rejected.append(cite)
                reasons.append(
                    f"field mismatch for {eid}: {field}={cite[field]!r} "
                    f"context={block.get(field)!r}"
                )
                break
        else:
            accepted.append(_cite_from_block(block))

    return {
        "accepted": accepted,
        "rejected": rejected,
        "reasons": reasons,
        "ok": len(rejected) == 0,
    }


def two_step_rag(
    *,
    question: str,
    hits: list[RetrievalHit],
    generator: Generator | None = None,
) -> dict[str, Any]:
    gen = generator or MockGenerator()
    context_blocks = build_context_blocks(hits)
    raw = gen.generate(question=question, context_blocks=context_blocks)
    citations = list(raw.get("citations") or [])
    verification = verify_citations(citations, context_blocks)
    answer = raw.get("answer")
    answer_status = raw.get("answer_status") or "answered"
    errors = list(raw.get("errors") or [])

    if not verification["ok"]:
        answer = None
        answer_status = "citation_rejected"
        errors.extend(verification.get("reasons") or ["citation verification failed"])
    elif answer not in (None, "") and not verification["accepted"]:
        answer = None
        answer_status = "needs_evidence"
        errors.append("non-empty answer without valid citations is not allowed")
    elif answer in (None, "") and answer_status in {None, "answered"}:
        answer_status = "abstained"

    return {
        "question": question,
        "context_blocks": context_blocks,
        "answer": answer,
        "answer_status": answer_status,
        "citations": verification["accepted"] if verification["ok"] else [],
        "rejected_citations": verification["rejected"],
        "citation_ok": verification["ok"]
        and not (answer not in (None, "") and not verification["accepted"]),
        "generator": raw.get("generator"),
        "model_api_executed": bool(raw.get("model_api_executed")),
        "errors": errors,
        "validation_scope": "retrieval_context_only",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
    }
