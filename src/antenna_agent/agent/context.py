"""Deterministic context compaction; archived messages never become evidence.

默认 mock 模式按字符（200k 软 / 600k 硬）；live + token_budget_enabled 且 meter
可用时按 token（登记窗口 1M，r≥0.40 普通压缩、r≥0.98 紧急压缩）。
request_estimate 是估算，不是账单；只有注入 meter 的测试用例在其注入计量规则下
是精确值，不代表服务端精确 token。两套阈值不做换算，互不替代。
显式配置以当次状态为准；context_report 的缺失数值填 0，不代表实际默认阈值为 0。
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from antenna_agent.hashing import canonical_json, sha256_json

COMPACTED_ROUND_RE = re.compile(r"\[compacted round \d+\]")
COMPACTED_WM_MARKER = "[compacted working memory]"
SLIM_ARRAY_MAX = 3
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_QUERY_REF_RE = re.compile(r"query_ref:[0-9a-f]{64}")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_EVIDENCE_RE = re.compile(r"[\w.@:+|/-]{1,1024}")
_STATUSES = frozenset({
    "ok", "failed", "blocked", "conflict", "abstained", "paper_explicit",
    "needs_evidence", "budget_exhausted", "partial", "answered", "rejected",
})
_TOOL_CORE_FIELDS = frozenset({
    "ok", "status", "error", "errors", "evidence_ids", "new_evidence_ids", "archive_ref",
})


def _json(value):
    return canonical_json(value)


def estimate_chars(messages):
    return len(_json(messages))


def evidence_blocks_hash(blocks):
    return sha256_json(blocks)


@dataclass(frozen=True)
class CompactionLimits:
    soft_limit_chars: int = 200_000
    hard_limit_chars: int = 600_000
    compact_after_rounds: int = 6
    tool_result_max_chars: int = 6_000
    tool_result_head_chars: int = 600
    emergency: bool = False
    keep_recent_tool_groups: int = 1

    def __post_init__(self):
        if any(
            value <= 0
            for key, value in vars(self).items()
            if key not in {"emergency", "keep_recent_tool_groups"}
        ):
            raise ValueError("compaction limits must be positive")
        if self.keep_recent_tool_groups < 0:
            raise ValueError("keep_recent_tool_groups must be non-negative")


@dataclass
class CompactionPlan:
    messages: list[dict[str, Any]]
    strategy: str
    before_chars: int
    after_chars: int
    dropped_evidence_ids: list[str]
    round: int
    archive: dict[str, Any] = field(default_factory=dict)
    summaries: list[dict] = field(default_factory=list)
    emergency_level: str | None = None


def _ids(value):
    found = set()
    if isinstance(value, dict):
        if isinstance(value.get("evidence_id"), str):
            found.add(value["evidence_id"])
        for key in ("evidence_ids", "new_evidence_ids"):
            values = value.get(key)
            if isinstance(values, list):
                found.update(item for item in values if isinstance(item, str))
        for child in value.values():
            found.update(_ids(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_ids(child))
    return found


def _payload(message):
    try:
        return json.loads(message.get("content") or "{}")
    except (ValueError, TypeError):
        return {}


def _summary_text(message):
    text = message.get("content")
    if message.get("role") != "system" or not isinstance(text, str):
        return None
    header, _, body = text.partition("\n")
    if header == COMPACTED_WM_MARKER and body.startswith("archive_ref:"):
        return text if _DIGEST_RE.fullmatch(body.removeprefix("archive_ref:")) else None
    if header == COMPACTED_WM_MARKER or COMPACTED_ROUND_RE.fullmatch(header):
        fields = body.splitlines()
        if len(fields) >= 3 and all(
            line.startswith(prefix)
            for line, prefix in zip(fields, ("queries:", "new_evidence_ids:", "actions:"))
        ):
            return text
    return None


def _summary_ids(text):
    ids = set()
    for line in text.splitlines():
        if line.startswith("new_evidence_ids:"):
            ids.update(
                item.strip() for item in line.partition(":")[2].split(",")
                if item.strip() not in {"", "(none)"}
            )
    return ids


def _message_ids(message):
    text = _summary_text(message)
    return _summary_ids(text) if text is not None else _ids(_payload(message))


def _structured_signals(payload):
    signals = set()
    if not isinstance(payload, dict):
        return signals
    for key in ("plan_hash", "proposal_hash"):
        value = payload.get(key)
        if isinstance(value, str) and _DIGEST_RE.fullmatch(value):
            signals.add(f"{key}={value}")
    for key in ("run_id", "formula_id"):
        value = payload.get(key)
        if isinstance(value, str) and _IDENTIFIER_RE.fullmatch(value):
            signals.add(f"{key}={value}")
    for key in ("conflict_symbols", "missing_symbols"):
        values = payload.get(key)
        if isinstance(values, list):
            signals.update(
                f"{key}={value}" for value in values[:8]
                if isinstance(value, str) and _IDENTIFIER_RE.fullmatch(value)
            )
    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        signals.add(f"errors_count={len(errors)}")
    return signals


def _parse_compacted_summary(text):
    fields = {key: set() for key in ("refs", "eids", "actions", "signals", "archives")}
    fields["eids"] = {
        eid for eid in _summary_ids(text) if _EVIDENCE_RE.fullmatch(eid)
    }
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key == "queries":
            fields["refs"].update(
                item.strip() for item in value.split("|") if _QUERY_REF_RE.fullmatch(item.strip())
            )
        elif key == "actions":
            for item in value.split(","):
                name, _, status = item.strip().partition("=")
                if _IDENTIFIER_RE.fullmatch(name) and status in _STATUSES:
                    fields["actions"].add(f"{name}={status}")
        elif key == "structured_signals":
            for item in value.split(";"):
                field, _, signal = item.strip().partition("=")
                if field == "errors_count" and re.fullmatch(r"[0-9]{1,12}", signal):
                    fields["signals"].add(f"{field}={signal}")
                elif field in {"plan_hash", "proposal_hash", "run_id", "formula_id"}:
                    fields["signals"].update(_structured_signals({field: signal.strip("'\"")}))
                elif field in {"conflict_symbols", "missing_symbols"}:
                    fields["signals"].update(_structured_signals({field: [signal]}))
        elif key == "archive_ref":
            fields["archives"].update(
                part.strip() for part in value.split(",") if _DIGEST_RE.fullmatch(part.strip())
            )
    return fields


def _summary_message(header, fields, *, assistant_note_archived=False):
    text = (
        f"{header}\n"
        f"queries: {' | '.join(sorted(fields['refs'])) or '(none)'}\n"
        f"new_evidence_ids: {', '.join(sorted(fields['eids'])) or '(none)'}\n"
        f"actions: {', '.join(sorted(fields['actions'])) or '(none)'}\n"
        f"structured_signals: {'; '.join(sorted(fields['signals'])) or '(none)'}"
    )
    if fields["archives"]:
        text += "\narchive_ref: " + ", ".join(sorted(fields["archives"]))
    if assistant_note_archived:
        text += "\nassistant_note_archived=true"
    return {"role": "system", "content": text}


def merge_compacted_summaries(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Combine generated summary fields without copying free-form legacy text."""
    entries = [(i, text) for i, msg in enumerate(messages) if (text := _summary_text(msg))]
    if len(entries) < 2:
        return None
    merged = {key: set() for key in ("refs", "eids", "actions", "signals", "archives")}
    for _, text in entries:
        for key, field in _parse_compacted_summary(text).items():
            merged[key].update(field)
    summary = _summary_message(
        COMPACTED_WM_MARKER, merged,
        assistant_note_archived=any("assistant_note_archived=true" in t.splitlines() for _, t in entries),
    )
    return {"indices": [i for i, _ in entries], "summary": summary}


def summarize_round(messages_slice, *, round_index, assistant_note=None, archive_ref=None):
    fields = {key: set() for key in ("refs", "eids", "actions", "signals", "archives")}
    for msg in messages_slice:
        fields["eids"].update(eid for eid in _message_ids(msg) if _EVIDENCE_RE.fullmatch(eid))
        for call in msg.get("tool_calls") or ():
            fn = call.get("function") or {}
            fields["refs"].add("query_ref:" + evidence_blocks_hash(fn.get("arguments", "")))
        if msg.get("role") == "tool":
            payload = _payload(msg)
            result = payload if isinstance(payload, dict) else {}
            status = result.get("status")
            if not isinstance(status, str) or status not in _STATUSES:
                status = "ok" if result.get("ok") is True else "failed"
            name = msg.get("name")
            if not isinstance(name, str) or not _IDENTIFIER_RE.fullmatch(name):
                name = "tool"
            fields["actions"].add(f"{name}={status}")
            fields["signals"].update(_structured_signals(result))
    if archive_ref:
        fields["archives"].add(archive_ref)
    return _summary_message(
        f"[compacted round {round_index}]", fields, assistant_note_archived=bool(assistant_note),
    )


def _archive(plan, value):
    ref = evidence_blocks_hash(value)
    plan.archive[ref] = copy.deepcopy(value)
    return ref


def _tool_groups(messages):
    """Yield (start, end, complete) for contiguous assistant calls and tool replies."""
    for start, message in enumerate(messages):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            continue
        call_ids = [c.get("id") for c in calls]
        end = start + 1
        results = []
        while end < len(messages) and messages[end].get("role") == "tool":
            results.append(messages[end].get("tool_call_id"))
            end += 1
        valid_ids = all(isinstance(cid, str) and cid for cid in call_ids + results)
        complete = valid_ids and (
            len(call_ids) == len(set(call_ids)) == len(results)
            and set(call_ids) == set(results)
        )
        yield start, end, complete


def _pending_indices(messages):
    return {i for start, end, complete in _tool_groups(messages) if not complete for i in range(start, end)}


def _complete_tool_groups(messages):
    return [(start, end) for start, end, complete in _tool_groups(messages) if complete]


def _dedupe_evidence(value, seen, reused):
    if isinstance(value, dict):
        eid = value.get("evidence_id")
        if isinstance(eid, str) and value.get("text"):
            if eid in seen:
                value["text"] = ""
                value["reused"] = True
                reused.add(eid)
            seen.add(eid)
        for child in value.values():
            _dedupe_evidence(child, seen, reused)
    elif isinstance(value, list):
        for child in value:
            _dedupe_evidence(child, seen, reused)


def _slim_tool_results(work, plan, *, limits, preserve_recent=False):
    pending = _pending_indices(work)
    recent = set()
    if preserve_recent and limits.keep_recent_tool_groups:
        for start, end in _complete_tool_groups(work)[-limits.keep_recent_tool_groups:]:
            recent.update(range(start, end))
    seen = set()
    for idx, msg in enumerate(work):
        if msg.get("role") != "tool" or idx in pending:
            continue
        raw = msg.get("content")
        if not isinstance(raw, str) or not raw:
            continue
        data = _payload(msg)
        reused = set()
        _dedupe_evidence(data, seen, reused)
        if idx in recent and len(raw) <= limits.tool_result_max_chars:
            continue
        candidate = data
        strategy = "dedupe"
        original_ids = _ids(data)
        if isinstance(data, dict) and len(raw) > limits.tool_result_max_chars:
            candidate = dict(data)
            for key, value in data.items():
                if key not in _TOOL_CORE_FIELDS and isinstance(value, list) and len(value) > SLIM_ARRAY_MAX:
                    candidate[key] = value[:SLIM_ARRAY_MAX]
        serialized = _json(candidate) if candidate else raw
        if len(serialized) > limits.tool_result_max_chars:
            status = data.get("status") if isinstance(data, dict) else None
            ok = data.get("ok") if isinstance(data, dict) else None
            candidate = {"truncated": True, "evidence_ids": sorted(original_ids)}
            if isinstance(ok, bool):
                candidate["ok"] = ok
            if isinstance(status, str) and status in _STATUSES:
                candidate["status"] = status
            errors = data.get("errors") if isinstance(data, dict) else None
            if isinstance(errors, list) and errors:
                candidate["errors_count"] = len(errors)
            candidate["archive_ref"] = evidence_blocks_hash(raw)
            serialized = _json(candidate)
            strategy = "truncate"
        elif candidate != data:
            candidate["evidence_ids"] = sorted(original_ids)
            candidate["archive_ref"] = evidence_blocks_hash(raw)
            serialized = _json(candidate)
            strategy = "truncate"
        elif not reused:
            continue
        if len(serialized) >= len(raw):
            continue
        _archive(plan, raw)
        plan.dropped_evidence_ids.extend(original_ids if strategy == "truncate" else reused)
        msg["content"] = serialized
        if plan.strategy == "none" or strategy == "truncate":
            plan.strategy = strategy


def _fold_group(work, start, end, *, plan, originals, force=False):
    group = [originals[id(message)][1] for message in work[start:end]]
    ref = evidence_blocks_hash(group)
    lead = group[0]
    summary = summarize_round(
        group, round_index=plan.round, assistant_note=lead.get("content"), archive_ref=ref,
    )
    if not force and estimate_chars([summary]) >= estimate_chars(group):
        return False
    _archive(plan, group)
    if lead.get("content"):
        _archive(plan, lead["content"])
    ids = set().union(*(_message_ids(m) for m in group))
    plan.summaries.append({"round": plan.round, "text": summary["content"], "evidence_ids": sorted(ids)})
    work[start:end] = [summary]
    plan.strategy = "fold"
    plan.dropped_evidence_ids.extend(ids)
    return True


def _merge_compacted_into_work(work, plan):
    merged = merge_compacted_summaries(work)
    if not merged:
        for i, message in enumerate(work):
            text = _summary_text(message)
            if text and not text.startswith(f"{COMPACTED_WM_MARKER}\narchive_ref:"):
                summary = _summary_message(
                    text.splitlines()[0], _parse_compacted_summary(text),
                    assistant_note_archived="assistant_note_archived=true" in text.splitlines(),
                )
                if summary != message:
                    merged = {"indices": [i], "summary": summary}
                break
    if not merged:
        return
    indices = merged["indices"]
    old = [work[i] for i in indices]
    summary = merged["summary"]
    ids = set().union(*(_message_ids(m) for m in old))
    _archive(plan, old)
    plan.dropped_evidence_ids.extend(ids)
    for idx in reversed(indices[1:]):
        del work[idx]
    work[indices[0]] = summary
    plan.summaries.append({"round": plan.round, "text": summary["content"], "evidence_ids": sorted(ids)})
    if plan.strategy == "none":
        plan.strategy = "fold"


def _fold_oldest(work, plan, *, originals, keep, stop, force=False):
    skipped = set()
    _merge_compacted_into_work(work, plan)
    while not stop():
        groups = _complete_tool_groups(work)
        foldable = groups[:-keep] if keep else groups
        group = next(((i, j) for i, j in foldable if id(work[i]) not in skipped), None)
        if group is None:
            break
        start, end = group
        if _fold_group(work, start, end, plan=plan, originals=originals, force=force):
            _merge_compacted_into_work(work, plan)
        else:
            skipped.add(id(work[start]))


def _archive_plain_assistants(work, plan):
    plain = [i for i, msg in enumerate(work) if msg.get("role") == "assistant" and not msg.get("tool_calls")]
    for i in plain[:-1]:
        message = work[i]
        content = message.get("content")
        if not isinstance(content, str) or not content or content.startswith("[archived assistant analysis; ref="):
            continue
        ref = evidence_blocks_hash(content)
        replacement = {"role": "assistant", "content": f"[archived assistant analysis; ref={ref}]"}
        if estimate_chars([replacement]) >= estimate_chars([message]):
            continue
        _archive(plan, message)
        _archive(plan, content)
        plan.dropped_evidence_ids.extend(_message_ids(message))
        work[i] = replacement
        if plan.strategy == "none":
            plan.strategy = "archive_assistant"


def _emergency_l4_skeleton(work, plan, *, measure, target):
    pending = _pending_indices(work)
    cards = {i for i, msg in enumerate(work) if _summary_text(msg)}
    required = pending | {
        i for i, msg in enumerate(work)
        if msg.get("role") in {"system", "developer", "user"} and i not in cards
    }
    tail = len(work) - 1
    optional_tail = tail >= 0 and tail not in required and work[tail].get("role") == "assistant"
    ref = evidence_blocks_hash(work)
    first_card = min(cards | pending, default=len(work))
    stub = {"role": "system", "content": f"{COMPACTED_WM_MARKER}\narchive_ref:{ref}"}

    floor = [msg for i, msg in enumerate(work) if i in required]
    candidates = []
    if optional_tail:
        candidates.append([m for i, m in enumerate(work) if i in required or i in cards or i == tail])
    if cards:
        candidates.append([m for i, m in enumerate(work) if i in required or i in cards])
    # Insert the reference at the old memory position, or after the fixed prompt.
    insert_at = sum(i < first_card for i in required)
    candidates.extend([floor[:insert_at] + [stub] + floor[insert_at:], floor])
    best = work
    best_cost = (measure(work), estimate_chars(work))
    for candidate in candidates:
        cost = (measure(candidate), estimate_chars(candidate))
        if cost[0] <= target or cost < best_cost:
            best, best_cost = candidate, cost
        if cost[0] <= target:
            break
    if best is work or best == work:
        return
    _archive(plan, work)
    kept = {id(m) for m in best}
    for message in work:
        if id(message) not in kept:
            plan.dropped_evidence_ids.extend(_message_ids(message))
    work[:] = best
    plan.strategy = "emergency_l4"


def plan_compaction(messages, *, limits, round_index, measure=None, target=None):
    """Plan in isolation and measure each emergency level in the caller's unit."""
    measure = measure or estimate_chars
    target = limits.soft_limit_chars if target is None else target
    work = copy.deepcopy(messages)
    # Keep both objects reachable so identity keys stay valid after list edits.
    originals = {id(clone): (clone, source) for clone, source in zip(work, messages)}
    before = estimate_chars(work)
    plan = CompactionPlan(work, "none", before, before, [], round_index)
    if (
        not limits.emergency
        and before <= min(target, limits.hard_limit_chars)
        and round_index < limits.compact_after_rounds
    ):
        return plan

    if limits.emergency:
        _fold_oldest(
            work, plan, originals=originals, keep=limits.keep_recent_tool_groups,
            stop=lambda: measure(work) <= target,
        )
        plan.emergency_level = "L1"
        if measure(work) > target:
            _archive_plain_assistants(work, plan)
            _slim_tool_results(work, plan, limits=limits)
            plan.emergency_level = "L2"
        if measure(work) > target:
            _fold_oldest(
                work, plan, originals=originals, keep=0,
                stop=lambda: measure(work) <= target, force=True,
            )
            plan.emergency_level = "L3"
        if measure(work) > target:
            _emergency_l4_skeleton(work, plan, measure=measure, target=target)
            plan.emergency_level = "L4"
    else:
        age_triggered = before <= target and round_index >= limits.compact_after_rounds
        _fold_oldest(
            work, plan, originals=originals, keep=limits.keep_recent_tool_groups,
            stop=lambda: estimate_chars(work) <= target and (not age_triggered or bool(plan.summaries)),
        )
        _slim_tool_results(work, plan, limits=limits, preserve_recent=True)

    if work != messages and (measure(work), estimate_chars(work)) < (measure(messages), before):
        _archive(plan, messages)
    else:
        level = plan.emergency_level
        plan = CompactionPlan(copy.deepcopy(messages), "none", before, before, [], round_index)
        plan.emergency_level = level
    result = plan
    result.dropped_evidence_ids = sorted(set(result.dropped_evidence_ids))
    result.after_chars = estimate_chars(result.messages)
    original_ids = set().union(*(_message_ids(m) for m in messages))
    assert set(result.dropped_evidence_ids) <= original_ids  # I2 provenance
    if result.after_chars > limits.hard_limit_chars:
        result.strategy = "hard_stop"
        _archive(result, messages)
    return result


def apply_compaction(plan):
    patch = {"messages": plan.messages, "context_chars": plan.after_chars}
    if plan.strategy != "none":
        event = {
            "node": "context",
            "strategy": plan.strategy,
            "before_chars": plan.before_chars,
            "after_chars": plan.after_chars,
            "dropped_evidence_ids": plan.dropped_evidence_ids,
            "round": plan.round,
        }
        assert set(event) == {
            "node",
            "strategy",
            "before_chars",
            "after_chars",
            "dropped_evidence_ids",
            "round",
        }  # I3
        patch["trace"] = [event]
        if plan.emergency_level:
            patch["context_report_extra"] = {"emergency_level": plan.emergency_level}
    if plan.strategy == "hard_stop":
        patch.update(
            status="budget_exhausted",
            answer_status="budget_exhausted",
            stop_reason="context_exhausted",
            errors=["hard context limit reached after compaction"],
        )
    return patch


def compact_state(state):
    if not state.get("context_compaction", True):
        return {}
    before_hash = evidence_blocks_hash(state.get("evidence_blocks", []))
    values = {
        name: state.get(name, default)
        for name, default in {
            "soft_limit_chars": 200_000,
            "hard_limit_chars": 600_000,
            "compact_after_rounds": 6,
            "tool_result_max_chars": 6000,
            "tool_result_head_chars": 600,
        }.items()
    }
    values["soft_limit_chars"] = state.get("context_soft_limit_chars", values["soft_limit_chars"])
    values["hard_limit_chars"] = state.get("context_hard_limit_chars", values["hard_limit_chars"])
    ceiling = min(values["hard_limit_chars"], int(state.get("max_context_chars") or values["hard_limit_chars"]))
    ordinary_ratio = float(state.get("context_ordinary_ratio", 0.40))
    emergency_ratio = float(state.get("context_emergency_ratio", 0.98))
    if not 0 < ordinary_ratio < emergency_ratio < 1:
        raise ValueError("context ratios must satisfy 0 < ordinary < emergency < 1")
    values["soft_limit_chars"] = min(values["soft_limit_chars"], max(1, int(ceiling * ordinary_ratio)))
    before_chars = estimate_chars(state.get("messages", []))
    target = max(1, int(ceiling * ordinary_ratio))
    emergency_triggered = (
        before_chars >= ceiling * emergency_ratio or state.get("context_emergency_requested", False)
    )
    if emergency_triggered:
        values["tool_result_max_chars"] = min(values["tool_result_max_chars"], max(64, target // 8))
    elif state.get("context_compact_each_turn", False) and state.get("model_requests", 0):
        values["soft_limit_chars"] = 1
    plan = plan_compaction(
        state.get("messages", []),
        limits=CompactionLimits(
            **values, emergency=emergency_triggered,
            keep_recent_tool_groups=int(state.get("context_keep_recent_tool_groups", 1)),
        ),
        round_index=int(state.get("model_requests", 0)),
    )
    known = {b.get("evidence_id") for b in state.get("evidence_blocks", []) if isinstance(b, dict)}
    if not set(plan.dropped_evidence_ids) <= known:
        return {
            "status": "budget_exhausted",
            "stop_reason": "context_exhausted",
            "errors": ["compaction needs evidence reconciliation"],
            "trace": [
                {
                    "node": "context",
                    "strategy": "hard_stop",
                    "before_chars": plan.before_chars,
                    "after_chars": plan.before_chars,
                    "dropped_evidence_ids": [],
                    "round": plan.round,
                }
            ],
        }
    assert set(plan.dropped_evidence_ids) <= known  # I2 evidence resolution
    patch = apply_compaction(plan)
    for event in patch.get("trace", []):
        event.update(
            tier="emergency" if emergency_triggered else "ordinary",
            purpose="avoid_overflow" if emergency_triggered else "reduce_input",
            budget_unit="characters",
            capacity=ceiling,
        )
    patch.update(
        context_archive={**state.get("context_archive", {}), **plan.archive},
        context_summary=state.get("context_summary", []) + plan.summaries,
        compacted_evidence_ids=sorted(
            set(state.get("compacted_evidence_ids", [])) | set(plan.dropped_evidence_ids)
        ),
        compaction_count=state.get("compaction_count", 0) + int(plan.strategy != "none"),
        context_emergency_requested=False,
    )
    if plan.emergency_level:
        patch.setdefault("context_report_extra", {})["emergency_level"] = plan.emergency_level
    assert evidence_blocks_hash(state.get("evidence_blocks", [])) == before_hash  # I1
    return patch
