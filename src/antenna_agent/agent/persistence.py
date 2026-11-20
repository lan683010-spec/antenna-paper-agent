"""SQLite checkpointer helpers and thread identity records (separate from Chroma)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from antenna_agent.hashing import sha256_json, sha256_text
from antenna_agent.optional_deps import OptionalDependencyError
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.rag.resource_id import stable_token
from antenna_agent.report_io import ExclusiveFileLock, write_new_json_file, replace_owned_pointer_file

THREAD_META_OWNER = "antenna_agent.agent_thread_meta"


def require_sqlite_saver():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "langgraph-checkpoint-sqlite is required for agent persistence. "
            "Install with: pip install 'antenna-agent[workflow]'"
        ) from exc
    return SqliteSaver


def config_summary_hash(summary: dict[str, Any]) -> str:
    return sha256_json(summary)


def normalize_decision_for_digest(decision: Any) -> Any:
    """Normalize a user decision for idempotent comparison (key order independent).

    Strips derived/internal fields the program adds after validation so that
    resubmitting the original confirmation matches.
    """
    if isinstance(decision, str):
        return {"chosen": decision.strip()}
    if not isinstance(decision, dict):
        return decision
    skip = {
        "validated",
        "raw_decision",
        "raw_decision_digest",
        "interrupt_id",
        "conflict_id",
        "evidence_version",
        "error",
    }
    out: dict[str, Any] = {}
    for key in sorted(decision.keys()):
        if key in skip:
            continue
        value = decision[key]
        if isinstance(value, dict):
            out[key] = normalize_decision_for_digest(value)
        elif isinstance(value, str):
            out[key] = value.strip()
        else:
            out[key] = value
    # Canonicalize chosen aliases into one key when present.
    if "chosen" not in out:
        for alias in ("selected_candidate", "value"):
            if alias in out and isinstance(out[alias], str):
                out["chosen"] = out.pop(alias)
                break
    return out


def raw_decision_digest(decision: Any) -> str:
    normalized = normalize_decision_for_digest(decision)
    return sha256_json(normalized, default=str)


def decision_digest(decision: Any) -> str:
    """Backward-compatible alias: digest of normalized original confirmation."""
    if isinstance(decision, dict) and decision.get("raw_decision_digest"):
        return str(decision["raw_decision_digest"])
    if isinstance(decision, dict) and "raw_decision" in decision:
        return raw_decision_digest(decision["raw_decision"])
    return raw_decision_digest(decision)


def decisions_equivalent(stored: Any, incoming: Any) -> bool:
    return decision_digest(stored) == raw_decision_digest(incoming)


def default_checkpoint_rel(thread_id: str) -> str:
    token = stable_token(thread_id, prefix_len=24, hash_len=16)
    return f"reports/development/agent_checkpoints/{token}.sqlite"


def default_thread_meta_rel(thread_id: str) -> str:
    token = stable_token(thread_id, prefix_len=24, hash_len=16)
    return f"reports/development/agent_threads/{token}.json"


def thread_lock_rel(thread_id: str) -> str:
    token = stable_token(thread_id, prefix_len=24, hash_len=16)
    return f"reports/development/agent_threads/{token}.lock"


@dataclass
class ThreadIdentity:
    thread_id: str
    case_id: str
    question: str
    config_hash: str | None
    config_summary: dict[str, Any]
    checkpoint_rel: str
    mode: str
    retrieval_identity: dict[str, Any] = field(default_factory=dict)
    allowed_tools: list[str] = field(default_factory=list)
    model_public: dict[str, Any] = field(default_factory=dict)
    enable_interrupt_on_conflict: bool = True
    allow_vector: bool = False
    deepseek_config_rel: str | None = None
    knowledge_policy: dict[str, Any] = field(default_factory=dict)
    knowledge_revisions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": THREAD_META_OWNER,
            "thread_id": self.thread_id,
            "case_id": self.case_id,
            "question": self.question,
            "question_sha256": sha256_text(self.question),
            "config_hash": self.config_hash,
            "config_summary": self.config_summary,
            "config_rel": (self.config_summary or {}).get("config_rel"),
            "checkpoint_rel": self.checkpoint_rel,
            "mode": self.mode,
            "retrieval_identity": self.retrieval_identity,
            "allowed_tools": list(self.allowed_tools),
            "model_public": self.model_public,
            "enable_interrupt_on_conflict": self.enable_interrupt_on_conflict,
            "allow_vector": self.allow_vector,
            "deepseek_config_rel": self.deepseek_config_rel,
            "knowledge_policy": dict(self.knowledge_policy or {}),
            "knowledge_revisions": dict(self.knowledge_revisions or {}),
        }


def open_sqlite_checkpointer(workspace: Path, checkpoint_rel: str, *, create: bool = True):
    SqliteSaver = require_sqlite_saver()
    path = resolve_under_workspace(workspace, checkpoint_rel)
    if not create and not path.is_file():
        raise FileNotFoundError(f"checkpoint database missing: {checkpoint_rel}")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn), conn, path


def write_thread_meta(workspace: Path, identity: ThreadIdentity) -> Path:
    rel = default_thread_meta_rel(identity.thread_id)
    path = resolve_under_workspace(workspace, rel)
    payload = identity.to_dict()
    if path.exists():
        replace_owned_pointer_file(
            path,
            payload,
            owner_key=THREAD_META_OWNER,
            expect_identity={"thread_id": identity.thread_id, "case_id": identity.case_id},
        )
    else:
        write_new_json_file(path, payload)
    return path


def thread_meta_exists(workspace: Path, thread_id: str) -> bool:
    path = resolve_under_workspace(workspace, default_thread_meta_rel(thread_id))
    return path.is_file()


def load_thread_meta(workspace: Path, thread_id: str) -> dict[str, Any]:
    path = resolve_under_workspace(workspace, default_thread_meta_rel(thread_id))
    if not path.is_file():
        raise FileNotFoundError(f"thread meta missing for {thread_id!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("owner") != THREAD_META_OWNER:
        raise PathSafetyError(f"foreign or invalid thread meta: {path}")
    for key in ("thread_id", "case_id", "checkpoint_rel", "question"):
        if key not in data:
            raise PathSafetyError(f"thread meta missing {key}")
    if data["thread_id"] != thread_id:
        raise PathSafetyError("thread_id mismatch in meta")
    return data


def assert_resume_identity(
    meta: dict[str, Any],
    *,
    case_id: str,
    question: str | None,
    config_hash: str | None,
    mode: str | None = None,
    retrieval_identity: dict[str, Any] | None = None,
    allow_vector: bool | None = None,
    enable_interrupt_on_conflict: bool | None = None,
    model_public: dict[str, Any] | None = None,
    allowed_tools: list[str] | None = None,
) -> None:
    if meta.get("case_id") != case_id:
        raise PathSafetyError(
            f"resume case_id mismatch: stored={meta.get('case_id')!r} requested={case_id!r}"
        )
    if question is not None and meta.get("question") != question:
        raise PathSafetyError(
            "resume question mismatch; create a new thread instead of reusing confirmation"
        )
    stored_hash = meta.get("config_hash")
    if stored_hash:
        if config_hash is None:
            raise PathSafetyError(
                "config_hash could not be recomputed from stored config_rel; "
                "refuse to resume without re-validation"
            )
        if stored_hash != config_hash:
            raise PathSafetyError(
                "config_hash changed since interrupt; confirmation is invalid — "
                "fork a new thread or re-validate rather than silently reusing state"
            )
    elif config_hash is not None:
        raise PathSafetyError(
            "original thread had no trusted config; adding config on resume requires a new thread"
        )
    if mode is not None and meta.get("mode") and mode != meta.get("mode"):
        raise PathSafetyError(
            f"resume mode mismatch: stored={meta.get('mode')!r} requested={mode!r}"
        )
    if allow_vector is not None and "allow_vector" in meta:
        if bool(meta.get("allow_vector")) != bool(allow_vector):
            raise PathSafetyError(
                f"allow_vector mismatch: stored={meta.get('allow_vector')!r} "
                f"requested={allow_vector!r}"
            )
    if enable_interrupt_on_conflict is not None and "enable_interrupt_on_conflict" in meta:
        if bool(meta.get("enable_interrupt_on_conflict")) != bool(enable_interrupt_on_conflict):
            raise PathSafetyError(
                "enable_interrupt_on_conflict mismatch; fork a new thread to change policy"
            )
    if allowed_tools is not None and meta.get("allowed_tools"):
        if sorted(meta.get("allowed_tools") or []) != sorted(allowed_tools):
            raise PathSafetyError("allowed_tools mismatch on resume")
    if model_public is not None and meta.get("model_public"):
        stored_model = meta.get("model_public") or {}
        for key in ("provider", "base_url", "model", "api_key_env", "thinking", "stream"):
            if key in stored_model and stored_model[key] != model_public.get(key):
                raise PathSafetyError(
                    f"model_public mismatch on {key}: "
                    f"stored={stored_model.get(key)!r} requested={model_public.get(key)!r}"
                )
    if retrieval_identity is not None:
        stored_ret = meta.get("retrieval_identity")
        if not isinstance(stored_ret, dict):
            raise PathSafetyError(
                "thread meta missing retrieval_identity; refuse resume on incomplete identity"
            )
        # Full identity — including expected_identity_key. Missing/None is not silent match.
        for key in (
            "chunks_json",
            "persist_rel",
            "collection_name",
            "source_manifest_sha256",
            "expected_identity_key",
        ):
            if key not in stored_ret:
                raise PathSafetyError(
                    f"retrieval identity missing required field {key!r}; refuse resume"
                )
            if stored_ret[key] != retrieval_identity.get(key):
                raise PathSafetyError(
                    f"retrieval identity mismatch on {key}: "
                    f"stored={stored_ret.get(key)!r} requested={retrieval_identity.get(key)!r}"
                )


class ThreadWriteGuard:
    """Serialize writers for one thread_id (refuse concurrent second writer)."""

    def __init__(self, workspace: Path, thread_id: str) -> None:
        self._lock = ExclusiveFileLock(
            resolve_under_workspace(workspace, thread_lock_rel(thread_id))
        )

    def __enter__(self) -> ThreadWriteGuard:
        self._lock.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()
