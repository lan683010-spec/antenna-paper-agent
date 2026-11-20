"""keep_top_k selection index (dry-run cleanup only; no physical deletes)."""

from __future__ import annotations

from typing import Any


def keep_top_k(
    candidates: list[dict[str, Any]],
    *,
    case_id: str,
    metric: str,
    k: int = 3,
    higher_is_better: bool = False,
    require_verified: bool = True,
    condition_group_id: str | None = None,
    board: str | None = None,
) -> dict[str, Any]:
    """Select up to k best comparable candidates for one case+metric condition group.

    Failed/unknown/unverified entries are excluded from the real best list.
    Cross-group mixing is refused. Scripted/mock and verified_real boards stay separate.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    group = []
    excluded = []
    for c in candidates:
        if c.get("case_id") != case_id:
            excluded.append({"candidate_id": c.get("candidate_id"), "reason": "case_mismatch"})
            continue
        cand_metric = c.get("metric")
        if cand_metric is None:
            cand_metric = (c.get("candidate_metric") or {}).get("metric")
        if cand_metric != metric:
            excluded.append(
                {"candidate_id": c.get("candidate_id"), "reason": "metric_mismatch"}
            )
            continue
        if condition_group_id is not None:
            if c.get("condition_group_id") != condition_group_id:
                excluded.append(
                    {
                        "candidate_id": c.get("candidate_id"),
                        "reason": "condition_group_mismatch",
                    }
                )
                continue
        cand_board = c.get("board") or (c.get("eligibility") or {}).get("board")
        if board is not None and cand_board != board:
            excluded.append(
                {
                    "candidate_id": c.get("candidate_id"),
                    "reason": f"board_mismatch:{cand_board!r}!={board!r}",
                }
            )
            continue
        # Auto-isolate boards when caller did not pin one: never mix synthetic with real.
        if board is None and cand_board in {"synthetic", "verified_real"}:
            if any(
                (g.get("board") or (g.get("eligibility") or {}).get("board"))
                not in {None, cand_board}
                for g in group
            ):
                excluded.append(
                    {
                        "candidate_id": c.get("candidate_id"),
                        "reason": "cross_board_refused",
                    }
                )
                continue
            if group:
                first_board = group[0].get("board") or (
                    group[0].get("eligibility") or {}
                ).get("board")
                if first_board and cand_board and first_board != cand_board:
                    excluded.append(
                        {
                            "candidate_id": c.get("candidate_id"),
                            "reason": "cross_board_refused",
                        }
                    )
                    continue
        if require_verified:
            elig = c.get("eligibility") or {}
            rankable = c.get("rankable")
            if rankable is False:
                excluded.append(
                    {
                        "candidate_id": c.get("candidate_id"),
                        "reason": "not_rankable",
                    }
                )
                continue
            if cand_board == "verified_real":
                if not (
                    elig.get("real_board_eligible") and elig.get("ledger_verified")
                ):
                    # Declared board without ledger evidence is refused.
                    excluded.append(
                        {
                            "candidate_id": c.get("candidate_id"),
                            "reason": "verified_real_requires_ledger_verified",
                        }
                    )
                    continue
            elif cand_board == "synthetic":
                if not (
                    elig.get("synthetic_board_eligible")
                    or c.get("rankable")
                    or c.get("verified_claim")
                    or c.get("verified")
                ):
                    excluded.append(
                        {
                            "candidate_id": c.get("candidate_id"),
                            "reason": "not_synthetic_board_eligible",
                        }
                    )
                    continue
            elif not (c.get("verified") or c.get("rankable") or c.get("verified_claim")):
                excluded.append(
                    {
                        "candidate_id": c.get("candidate_id"),
                        "reason": "not_verified_or_not_rankable",
                    }
                )
                continue
        if c.get("run_state") in {"failed", "unknown", "cancelled", "cancel_requested"}:
            excluded.append(
                {
                    "candidate_id": c.get("candidate_id"),
                    "reason": f"run_state={c.get('run_state')}",
                }
            )
            continue
        if c.get("candidate_value_db") is None:
            excluded.append(
                {"candidate_id": c.get("candidate_id"), "reason": "missing_value"}
            )
            continue
        if c.get("comparable") is False:
            excluded.append(
                {"candidate_id": c.get("candidate_id"), "reason": "not_comparable"}
            )
            continue
        group.append(c)

    # Isolate boards when not pinned.
    boards_present = {
        (g.get("board") or (g.get("eligibility") or {}).get("board") or "unspecified")
        for g in group
    }
    if board is None and len(boards_present) > 1:
        preferred = "verified_real" if "verified_real" in boards_present else sorted(boards_present)[0]
        kept = []
        for g in group:
            b = g.get("board") or (g.get("eligibility") or {}).get("board") or "unspecified"
            if b == preferred:
                kept.append(g)
            else:
                excluded.append(
                    {
                        "candidate_id": g.get("candidate_id"),
                        "reason": "cross_board_refused",
                    }
                )
        group = kept

    # Default: isolate by condition_group_id — never merge different frequencies/etc.
    def _rank_slice(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        reverse = bool(higher_is_better)
        ranked_local = sorted(
            rows,
            key=lambda x: (float(x["candidate_value_db"]), str(x.get("candidate_id") or "")),
            reverse=reverse,
        )
        return ranked_local

    if condition_group_id is None:
        by_cg: dict[str, list[dict[str, Any]]] = {}
        for g in group:
            cg = str(g.get("condition_group_id") or "missing_condition_group")
            by_cg.setdefault(cg, []).append(g)
        if len(by_cg) > 1:
            grouped = {}
            for cg, rows in by_cg.items():
                ranked_g = _rank_slice(rows)
                top_g = ranked_g[:k]
                grouped[cg] = [
                    {
                        "rank": i + 1,
                        "candidate_id": c.get("candidate_id"),
                        "value_db": c.get("candidate_value_db"),
                        "data_hash": c.get("data_hash"),
                        "source_mode": c.get("source_mode"),
                        "condition_group_id": c.get("condition_group_id"),
                        "board": c.get("board") or (c.get("eligibility") or {}).get("board"),
                    }
                    for i, c in enumerate(top_g)
                ]
            return {
                "ok": True,
                "case_id": case_id,
                "metric": metric,
                "k": k,
                "higher_is_better": higher_is_better,
                "condition_group_id": None,
                "require_condition_group_selection": True,
                "grouped": grouped,
                "selected": [],
                "selected_count": 0,
                "insufficient": True,
                "tie_beyond_k": [],
                "excluded": excluded,
                "note": (
                    "Multiple condition_group_id values present; pass condition_group_id "
                    "to select one group. Cross-frequency/impedance merge refused."
                ),
            }
        if len(by_cg) == 1:
            condition_group_id = next(iter(by_cg.keys()))
            if condition_group_id == "missing_condition_group":
                condition_group_id = None

    ranked = _rank_slice(group)
    top = ranked[:k]
    ties = []
    if len(ranked) > k:
        cutoff = float(top[-1]["candidate_value_db"])
        ties = [c for c in ranked[k:] if float(c["candidate_value_db"]) == cutoff]
    return {
        "ok": True,
        "case_id": case_id,
        "metric": metric,
        "k": k,
        "higher_is_better": higher_is_better,
        "condition_group_id": condition_group_id,
        "board": board
        or (
            (group[0].get("board") if group else None)
            or ((group[0].get("eligibility") or {}).get("board") if group else None)
        ),
        "selected": [
            {
                "rank": i + 1,
                "candidate_id": c.get("candidate_id"),
                "value_db": c.get("candidate_value_db"),
                "data_hash": c.get("data_hash"),
                "source_mode": c.get("source_mode"),
                "condition_group_id": c.get("condition_group_id"),
                "board": c.get("board") or (c.get("eligibility") or {}).get("board"),
                "reason": ("higher_is_better" if higher_is_better else "lower_is_better"),
            }
            for i, c in enumerate(top)
        ],
        "selected_count": len(top),
        "insufficient": len(top) < k,
        "tie_beyond_k": ties,
        "excluded": excluded,
        "note": "Selection index only; no files deleted. Boards and condition groups stay isolated.",
    }


def selection_index_dry_run(
    index: dict[str, Any],
    *,
    all_candidate_ids: list[str],
) -> dict[str, Any]:
    """Report what would be retained vs not selected — never deletes."""
    keep = {s["candidate_id"] for s in index.get("selected") or []}
    not_selected = [c for c in all_candidate_ids if c not in keep]
    return {
        "ok": True,
        "dry_run": True,
        "would_keep": sorted(keep),
        "would_not_select": not_selected,
        "deleted": [],
        "note": "Dry-run only. Original data, reports, and audits retained.",
    }
