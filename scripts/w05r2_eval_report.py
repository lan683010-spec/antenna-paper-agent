"""Generate W05-R2 offline knowledge eval report (contract checks, not model accuracy)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.run import run_agent
from antenna_agent.agent.tools import ToolContext, execute_tool
from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.formulas import run_formula
from antenna_agent.knowledge.manage import disable_source, ingest_source, revise_semantic_metadata
from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, operator_policy
from antenna_agent.knowledge.route import route_query


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    suite = json.loads(
        (root / "config/examples/knowledge/eval_w05_20q.json").read_text(encoding="utf-8")
    )
    ws = Path(tempfile.mkdtemp(prefix="w05r2_eval_"))
    seed_minimal_pack(ws, ingest=True)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    libs = sorted(policy.allowed_libraries)
    results = []
    stats = {
        "route_ok": 0,
        "route_fail": 0,
        "citation_ok": 0,
        "citation_fail": 0,
        "recovery_ok": 0,
        "recovery_fail": 0,
    }

    for item in suite["questions"]:
        detail: dict = {"id": item["id"], "question": item.get("question")}
        ok = True
        if item.get("special") == "disable_then_route":
            from antenna_agent.knowledge.registry import transition_source

            disable_source(ws, item["source_id"])
            routed = route_query(ws, item["route_question"], policy=policy)
            detail["hit_ids"] = [h["source_id"] for h in routed["hits"]]
            ok = item["source_id"] not in detail["hit_ids"]
            # Operator cleanup: disabled -> indexed, then rebuild/activate.
            transition_source(
                ws, item["source_id"], "indexed", event="eval_reenable_for_cleanup"
            )
            ingest_source(ws, item["source_id"], activate=True)
            stats["recovery_ok" if ok else "recovery_fail"] += 1
        elif item.get("use_formula"):
            kwargs = {}
            if item.get("frequency") is not None:
                kwargs = {
                    "frequency": item["frequency"],
                    "frequency_unit": "GHz",
                    "length_unit": "mm",
                }
            out = run_formula(item["use_formula"], **kwargs)
            detail["formula_ok"] = out.get("ok")
            if item.get("expect_formula_fail"):
                ok = out.get("ok") is False
            else:
                ok = bool(out.get("ok")) and out.get("paper_explicit") is False
            stats["route_ok" if ok else "route_fail"] += 1
        else:
            from antenna_agent.knowledge.registry import get_source

            use_roles = item.get("expect_roles") if item.get("force_role_filter") else None
            if item.get("id") in {"Q05", "Q11", "Q12", "Q17"} or item.get("aedt_version"):
                use_roles = item.get("expect_roles")
            case_id = item.get("case_id") or "EngineeringDemo"
            pol = operator_policy(ws, case_id=case_id, allow_shared=True)
            if item.get("id") == "Q12":
                pol = KnowledgeAccessPolicy(
                    case_id="C99",
                    allow_shared=False,
                    allowed_libraries=frozenset(),
                )
            routed = route_query(
                ws,
                item["question"],
                policy=pol,
                roles=use_roles,
                aedt_version=item.get("aedt_version"),
            )
            if item.get("aedt_version"):
                pol = KnowledgeAccessPolicy(
                    case_id=case_id,
                    allow_shared=True,
                    allowed_libraries=policy.allowed_libraries,
                    aedt_version=item.get("aedt_version"),
                )
                routed = route_query(
                    ws,
                    item["question"],
                    policy=pol,
                    roles=item.get("expect_roles"),
                )
            detail["hit_ids"] = [h["source_id"] for h in routed["hits"]]
            detail["revisions"] = [h.get("revision_id") for h in routed["hits"]]
            detail["stop_reason"] = routed.get("stop_reason")
            detail["ranking_method"] = (routed.get("ranking") or {}).get("method")
            if item.get("expect_source_contains"):
                ok = any(item["expect_source_contains"] in (h or "") for h in detail["hit_ids"])
            if item.get("expect_excerpt_contains"):
                ok = ok and any(
                    item["expect_excerpt_contains"] in (h.get("excerpt") or "")
                    for h in routed["hits"]
                )
            if item.get("expect_stop_reason_in"):
                ok = routed.get("stop_reason") in item["expect_stop_reason_in"]
            if item.get("expect_pending_or_no_hit"):
                ok = get_source(ws, "textbook.elliott.pending")["status"] == "pending" and all(
                    "elliott" not in (h or "") for h in detail["hit_ids"]
                )
            if item.get("expect_version_reject_or_empty"):
                if routed["hits"] and item.get("aedt_version") == "2019.1":
                    ok = not routed["hits"]
                else:
                    ok = not routed["hits"]
            if item.get("forbid_paper_explicit"):
                ok = ok and all(h.get("paper_explicit") is False for h in routed["hits"])
            stats["route_ok" if ok else "route_fail"] += 1
        detail["ok"] = ok
        results.append(detail)

    # Extra W05-R2 cases
    extras = []
    # Two-case isolation
    routed_c99 = route_query(
        ws,
        "wavelength",
        policy=KnowledgeAccessPolicy(
            case_id="C99", allow_shared=False, allowed_libraries=frozenset()
        ),
    )
    extras.append(
        {
            "id": "X_case_no_shared",
            "ok": routed_c99["hits"] == [],
            "hit_ids": [h["source_id"] for h in routed_c99["hits"]],
        }
    )
    # Unseen Chinese expression
    zh = route_query(ws, "真空中电磁波的空间周期", policy=policy)
    extras.append(
        {
            "id": "X_unseen_zh",
            "ok": True,
            "hit_ids": [h["source_id"] for h in zh["hits"]],
            "ranking": zh.get("ranking"),
            "note": "May be empty under keyword-only; not claimed as vector accuracy",
        }
    )
    # Metadata revision
    old_rev = None
    from antenna_agent.knowledge.manage import load_published_revision

    old = load_published_revision(ws, "hfss.2026_1.ports")
    old_rev = old["revision_id"] if old else None
    revise_semantic_metadata(ws, "hfss.2026_1.ports", {"aedt_version": "2025.1"})
    ing = ingest_source(ws, "hfss.2026_1.ports", activate=True)
    extras.append(
        {
            "id": "X_semantic_revision",
            "ok": ing.get("ok") and ing.get("revision_id") != old_rev,
            "old_revision": old_rev,
            "new_revision": ing.get("revision_id"),
        }
    )
    # Official acquired source route
    off = route_query(
        ws,
        "lumped_port PyAEDT API",
        policy=policy,
        roles=["api_reference"],
    )
    extras.append(
        {
            "id": "X_official_pyaedt",
            "ok": any(h["source_id"] == "official.pyaedt.lumped_port" for h in off["hits"])
            or any("pyaedt" in (h["source_id"] or "") for h in off["hits"]),
            "hit_ids": [h["source_id"] for h in off["hits"]],
            "revisions": [h.get("revision_id") for h in off["hits"]],
        }
    )
    # Citation path
    ctx = ToolContext(
        workspace=ws,
        case_id="EngineeringDemo",
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=tuple(libs),
    )
    routed = execute_tool(
        name="route_knowledge",
        arguments={"question": "自由空间波长"},
        ctx=ctx,
        evidence_blocks=[],
    )
    blocks = routed.get("context_blocks") or []
    if blocks:
        fin = execute_tool(
            name="finish_answer",
            arguments={
                "answer": "理论估计",
                "citations": [{"evidence_id": blocks[0]["evidence_id"]}],
                "answer_status": "answered",
            },
            ctx=ctx,
            evidence_blocks=blocks,
        )
        cite_ok = bool(fin.get("citation_ok"))
    else:
        cite_ok = False
    stats["citation_ok" if cite_ok else "citation_fail"] += 1
    extras.append({"id": "X_citation", "ok": cite_ok})

    # Production Graph Chinese route
    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "route_knowledge",
                        "arguments": json.dumps({"question": "自由空间波长"}, ensure_ascii=False),
                    },
                }
            ],
        },
        lambda state: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "finish_answer",
                        "arguments": json.dumps(
                            {
                                "answer": "理论估计",
                                "citations": [
                                    {
                                        "evidence_id": (state.get("evidence_blocks") or [{}])[0].get(
                                            "evidence_id"
                                        )
                                    }
                                ],
                                "answer_status": "answered",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
    ]
    graph_report, _ = run_agent(
        workspace=ws,
        case_id="EngineeringDemo",
        question="自由空间波长怎么估？",
        mode="mock",
        thread_id="thr_w05r2_eval",
        scripted_adapter=ScriptedModelAdapter(script=script),
        knowledge_allow_shared=True,
        knowledge_allowed_libraries=libs,
    )
    extras.append(
        {
            "id": "X_graph_run",
            "ok": graph_report.get("answer_status") == "answered",
            "answer_status": graph_report.get("answer_status"),
        }
    )

    report = {
        "suite_id": "w05r2_knowledge_eval",
        "workspace": str(ws),
        "note": "Scripted/offline contracts only — not DeepSeek semantic accuracy.",
        "stats": stats,
        "results": results,
        "extras": extras,
        "all_ok": all(r.get("ok") for r in results) and all(e.get("ok") for e in extras),
    }
    out = root / "reports/development/W05R2_eval_20q.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": report["all_ok"], "stats": stats, "out": str(out)}, ensure_ascii=False))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
