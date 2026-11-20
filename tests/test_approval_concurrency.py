"""Concurrent revoke vs consume on one token."""

from __future__ import annotations

import threading

import pytest

from antenna_agent.security.approval import issue_approval, require_approval, revoke_approval


def test_revoke_races_consume_single_terminal_state(make_workspace) -> None:
    ws = make_workspace(name="apr_race", seed_examples=False, approval_mode="balanced")
    target = "indexes/chunks/demo/pointer.json"
    issued = issue_approval("replace_chunk_pointer", workspace=ws, target=target, reason="race", content_hash="sha256:01")
    aid = issued["approval_id"]
    results: list[dict] = []

    def consumer():
        results.append(require_approval("replace_chunk_pointer", workspace=ws, target=target, content_hash="sha256:01"))

    def revoker():
        results.append(revoke_approval(ws, aid))

    t1 = threading.Thread(target=consumer)
    t2 = threading.Thread(target=revoker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    oks = [r.get("ok") for r in results]
    assert oks.count(True) == 1
    types = {r.get("error_type") for r in results if not r.get("ok")}
    assert types <= {"approval_consumed", "approval_required", "approval_busy", None}