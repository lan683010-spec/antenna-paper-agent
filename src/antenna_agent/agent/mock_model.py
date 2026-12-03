"""Scripted model adapter for Agentic RAG path tests (not real model reasoning)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScriptedModelAdapter:
    """Returns predetermined assistant messages / tool_calls.

    Scores from this adapter measure graph contracts only — never real model quality.
    """

    script: list[dict[str, Any]] = field(default_factory=list)
    cursor: int = 0
    label: str = "scripted_mock_model"

    def next_message(self, *, state: dict[str, Any]) -> dict[str, Any]:
        if self.cursor >= len(self.script):
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_auto_stop_{self.cursor}",
                        "type": "function",
                        "function": {
                            "name": "finish_needs_evidence",
                            "arguments": json.dumps(
                                {"reason": "script exhausted"}, ensure_ascii=False
                            ),
                        },
                    }
                ],
            }
        item = self.script[self.cursor]
        self.cursor += 1
        # Allow tiny state-based branches without claiming autonomy.
        if callable(item):
            item = item(state)
        return dict(item)


def default_two_search_script(*, final_evidence_id: str | None = None) -> list[dict[str, Any]]:
    """Two different retrievals then finish (contract path)."""

    def finish(state: dict[str, Any]) -> dict[str, Any]:
        blocks = state.get("evidence_blocks") or []
        eid = final_evidence_id or (blocks[0]["evidence_id"] if blocks else "missing")
        cite = {"evidence_id": eid}
        if blocks:
            cite["page"] = blocks[0]["page"]
            cite["case_id"] = blocks[0]["case_id"]
            cite["doc_id"] = blocks[0]["doc_id"]
        answer = blocks[0]["text"].splitlines()[0][:200] if blocks else ""
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_finish",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": answer or "no text",
                                "citations": [cite],
                                "answer_status": "answered",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }

    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_kw_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "length_demo", "top_k": 3}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_kw_2",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "port count prototype", "top_k": 3},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        finish,
    ]


def conflict_interrupt_script() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_conflict_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "length_demo conflict 0.85 0.90", "top_k": 5},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }
    ]


def no_answer_script() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_na_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "nonexistent_quantity_zeta", "top_k": 3},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_na_finish",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps(
                            {"reason": "no supporting chunks"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
    ]


def structured_proposal_script(
    *,
    case_id: str,
    variants: list[dict[str, Any]],
    notes: list[str] | None = None,
    final_evidence_id: str | None = None,
) -> list[dict[str, Any]]:
    """Contract script: submit_structured_proposal then finish_answer."""

    def finish(state: dict[str, Any]) -> dict[str, Any]:
        blocks = state.get("evidence_blocks") or []
        eid = final_evidence_id or (blocks[0]["evidence_id"] if blocks else "missing")
        cite = {"evidence_id": eid}
        if blocks:
            cite["page"] = blocks[0].get("page")
            cite["case_id"] = blocks[0].get("case_id")
            cite["doc_id"] = blocks[0].get("doc_id")
        proposal = state.get("structured_proposal") or {
            "case_id": case_id,
            "variants": variants,
        }
        answer = json.dumps(
            {"proposal": proposal, "note": "scripted proposal path"},
            ensure_ascii=False,
        )
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_finish_prop",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": answer,
                                "citations": [cite] if eid != "missing" else [],
                                "answer_status": "answered" if eid != "missing" else "needs_evidence",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }

    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_submit_prop",
                    "type": "function",
                    "function": {
                        "name": "submit_structured_proposal",
                        "arguments": json.dumps(
                            {
                                "variants": variants,
                                "notes": list(notes or ["scripted structured proposal"]),
                                "refuse_authorize_solve": True,
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_kw_prop",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "arm_length feed_gap dipole", "top_k": 3},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        finish,
    ]


def illegal_tool_script() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {
                        "name": "run_shell",
                        "arguments": json.dumps({"cmd": "echo hi"}, ensure_ascii=False),
                    },
                }
            ],
        }
    ]


def cross_case_arg_script() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_xcase",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "keyword", "query": "length_demo", "case_id": "other_case"},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }
    ]


def vector_then_finish_script(*, query: str = "length_demo") -> list[dict[str, Any]]:
    """Contract script: one real vector_search then finish_needs_evidence."""
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_vec_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"method": "vector", "query": query, "top_k": 3}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_vec_finish",
                    "type": "function",
                    "function": {
                        "name": "finish_needs_evidence",
                        "arguments": json.dumps(
                            {"reason": "vector path proven"}, ensure_ascii=False
                        ),
                    },
                }
            ],
        },
    ]
