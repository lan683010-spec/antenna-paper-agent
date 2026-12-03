"""Opt-in stage-level resume for the deterministic research stages.

Why only these stages
--------------------
``paper_evidence``, ``retrieve``, ``agent``, ``modeling`` and
``experiment_plan`` are local and recomputable: their outputs depend only on
files inside the workspace plus the run config, so a fingerprint over those
inputs can prove "the previous result still applies". Engineering execution
(prepare/submit/query/export/delivery) touches external state (HFSS jobs,
native projects) that a local ledger cannot attest, so it is never auto-reused
-- it must be re-authorised and re-run.
"""

from __future__ import annotations

from antenna_agent.hashing import sha256_json
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.hashing import sha256_file
from antenna_agent.report_io import replace_owned_pointer_file

LEDGER_OWNER = "antenna_agent.pipeline_stage_ledger"
SCHEMA_VERSION = 1

# Only these stages may be reused; order is the chain order (execution order).
RESUMABLE_STAGES: tuple[str, ...] = (
    "paper_evidence",
    "retrieve",
    "agent",
    "modeling",
    "experiment_plan",
)

# Documented explicitly so a "resume" run cannot be mistaken for a full rerun.
NON_RESUMABLE_STAGES: tuple[str, ...] = (
    "gates",
    "preflight",
    "prepare",
    "submit",
    "query",
    "export",
    "verified_compare",
    "inspect",
    "delivery",
)

# Config keys that change a stage's output. Anything outside this list is
# assumed not to affect that stage; the chain still guards ordering.
STAGE_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "paper_evidence": ("paper_rel", "symbols", "mode", "parser"),
    "retrieve": ("retrieve_question", "question", "top_k", "mode", "retrieve_method", "chunk_strategy"),
    "agent": (
        "question",
        "run_agent",
        "agent_mode",
        "agent_proposal_variants",
        "agent_proposal_notes",
        "structured_proposal",
        "require_structured_proposal",
        "max_model_requests",
        "max_tool_calls",
        "knowledge_allow_shared",
        "mode",
    ),
    "modeling": (
        "modeling_plan_rel",
        "dipole_config",
        "run_modeling_build",
        "modeling_dry_run",
        "modeling_output_rel",
        "persist_reopen",
        "require_evidence_for_modeling",
        "build_via_bridge",
        "mode",
    ),
    "experiment_plan": (
        "case_id",
        "model",
        "deepseek_model",
        "require_structured_proposal",
        "mode",
    ),
}

# Config values that point at files; their content hash joins the fingerprint.
INPUT_PATH_KEYS: tuple[str, ...] = ("paper_rel", "modeling_plan_rel", "dipole_config")

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_sha256(payload: Any) -> str:
    return sha256_json(payload, ensure_ascii=True, default=str)


def ledger_rel(case_id: str, run_id: str) -> str:
    return f"reports/development/pipeline/{case_id}/{run_id}_stages.json"


def _stage_artifact_paths(result: dict[str, Any]) -> list[str]:
    paths = [result.get(key) for key in ("evidence_rel", "proposal_rel", "experiment_plan", "plan_rel", "output_rel")]
    nested = result.get("result") or {}
    paths.append(nested.get("output_rel"))
    reopen = result.get("reopen_evidence") or nested.get("reopen_evidence") or {}
    if isinstance(reopen, dict):
        paths.append(reopen.get("rel"))
    paths.extend(result.get("artifact_rels") or [])
    return list(dict.fromkeys(path for path in paths if isinstance(path, str) and path))


def _artifact_hashes(workspace: Path, result: dict[str, Any]) -> dict[str, str | None]:
    hashes = {}
    for rel in _stage_artifact_paths(result):
        try:
            hashes[rel] = sha256_file(resolve_under_workspace(workspace, rel))
        except (OSError, PathSafetyError):
            hashes[rel] = None
    return hashes


def _stage_slice(cfg: dict[str, Any], stage: str) -> dict[str, Any]:
    keys = STAGE_CONFIG_KEYS.get(stage, ())
    selected = {key: cfg.get(key) for key in keys}
    if stage == "modeling" and cfg.get("build_via_bridge"):
        for key in (
            "bridge_python", "bridge_backend_mode", "use_live_build", "allow_live_build",
            "aedt_version", "expected_aedt_executable", "aedt_executable", "student_version",
            "non_graphical", "path_alias", "max_wall_time_minutes", "deadline_unix",
        ):
            selected[key] = cfg.get(key)
    return selected


def _resolve_input_file(workspace: Path, raw: str) -> Path | None:
    try:
        path = resolve_under_workspace(workspace, raw)
    except PathSafetyError:
        return None
    if path.is_file():
        return path
    # Config may point at repo-relative example assets (read-only).
    candidate = _REPO_ROOT / raw
    return candidate if candidate.is_file() else None


def input_file_hashes(
    workspace: Path,
    cfg: dict[str, Any],
    *,
    keys: tuple[str, ...] | None = None,
) -> dict[str, str | None]:
    """Hash only the input files this stage actually reads."""
    selected = (
        INPUT_PATH_KEYS if keys is None else tuple(k for k in INPUT_PATH_KEYS if k in keys)
    )
    out: dict[str, str | None] = {}
    for key in selected:
        raw = cfg.get(key)
        if not isinstance(raw, str) or not raw.strip():
            out[key] = None
            continue
        path = _resolve_input_file(workspace, raw)
        out[key] = sha256_file(path) if path is not None else None
    return out


@dataclass
class ResumeLedger:
    """Append/refresh one run's stage ledger; never rewrites stage artifacts."""

    workspace: Path
    case_id: str
    run_id: str
    rel: str
    prev: str
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    reused: list[str] = field(default_factory=list)
    recomputed: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _pending: dict[str, str] = field(default_factory=dict)

    def fingerprint(self, stage: str, cfg: dict[str, Any]) -> str:
        """Hash chain: every stage binds the previous stage's fingerprint."""
        keys = STAGE_CONFIG_KEYS.get(stage, ())
        return json_sha256(
            {
                "prev": self.prev,
                "stage": stage,
                "config": _stage_slice(cfg, stage),
                "files": input_file_hashes(self.workspace, cfg, keys=keys),
            }
        )

    def reuse(self, stage: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
        """Return the recorded stage result when identity still matches."""
        if stage not in RESUMABLE_STAGES:
            raise ValueError(f"stage {stage!r} is not resumable; refusing to plan reuse")
        fp = self.fingerprint(stage, cfg)
        self._pending[stage] = fp
        entry = self.entries.get(stage)
        previous_result = (entry or {}).get("stage_result") or {}
        if stage == "modeling" and previous_result.get("state") == "unknown":
            self.prev = fp
            self.warnings.append("modeling requires reconciliation before another build")
            return {
                **previous_result, "ok": False, "reconciliation_required": True,
                "resume_reason": "previous_modeling_outcome_unknown",
            }
        reason: str | None = None
        if entry is None:
            reason = "not_recorded"
        elif entry.get("ok") is not True:
            reason = "previous_stage_failed"
        elif entry.get("skipped") is True:
            reason = "previous_stage_skipped"
        elif entry.get("fingerprint") != fp:
            reason = "input_fingerprint_changed"
        else:
            current = _artifact_hashes(self.workspace, previous_result)
            if None in current.values():
                reason = "artifact_missing"
            elif "artifact_hashes" in entry and entry["artifact_hashes"] != current:
                reason = "artifact_changed"
        if reason is None:
            self.reused.append(stage)
            self.prev = fp
            result = dict(entry.get("stage_result") or {})
            result["reused"] = True
            result["resume_reason"] = "fingerprint_match"
            result["resume_fingerprint"] = fp[:16]
            return result
        if entry is not None:
            self.recomputed.append(
                {
                    "stage": stage,
                    "reason": reason,
                    "stored": str(entry.get("fingerprint") or "")[:16],
                    "current": fp[:16],
                }
            )
        self.prev = fp
        return None

    def record(self, stage: str, result: dict[str, Any], cfg: dict[str, Any]) -> None:
        fp = self._pending.pop(stage, None) or self.fingerprint(stage, cfg)
        self.entries[stage] = {
            "stage": stage,
            "ok": bool(result.get("ok")) and not bool(result.get("reused")),
            "skipped": bool(result.get("skipped")),
            "fingerprint": fp,
            "finished_at": _now(),
            "stage_result": _json_safe(result),
            "artifact_hashes": _artifact_hashes(self.workspace, result),
        }
        self.prev = fp

    def flush(self) -> dict[str, Any]:
        ordered = [self.entries[name] for name in RESUMABLE_STAGES if name in self.entries]
        payload = {
            "schema_version": SCHEMA_VERSION,
            "owner": LEDGER_OWNER,
            "case_id": self.case_id,
            "run_id": self.run_id,
            "updated_at": _now(),
            "chain_order": list(RESUMABLE_STAGES),
            "non_resumable_stages": list(NON_RESUMABLE_STAGES),
            "stages": ordered,
        }
        path = resolve_under_workspace(self.workspace, self.rel)
        replace_owned_pointer_file(
            path,
            payload,
            owner_key=LEDGER_OWNER,
            expect_identity={"case_id": self.case_id, "run_id": self.run_id},
        )
        return {"ledger_rel": self.rel, "stage_count": len(ordered)}

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ledger_rel": self.rel,
            "reused_stages": list(self.reused),
            "recomputed_stages": list(self.recomputed),
            "non_resumable_stages": list(NON_RESUMABLE_STAGES),
            "warnings": list(self.warnings),
            "note": (
                "reused stages were not re-executed; their artifacts were read from disk "
                "and only reused because the input fingerprint matched"
            ),
        }


def _json_safe(payload: Any) -> Any:
    try:
        return json.loads(json.dumps(payload, default=str))
    except (TypeError, ValueError):
        return {"ok": bool(payload.get("ok")) if isinstance(payload, dict) else False}


def open_resume_ledger(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    cfg: dict[str, Any],
) -> ResumeLedger:
    """Load an existing ledger for this case+run, or start an empty one."""
    rel = ledger_rel(case_id, run_id)
    path = resolve_under_workspace(workspace, rel)
    root = json_sha256(
        {"case_id": case_id, "run_id": run_id, "schema_version": SCHEMA_VERSION, "mode": cfg.get("mode")}
    )
    ledger = ResumeLedger(workspace=workspace, case_id=case_id, run_id=run_id, rel=rel, prev=root)
    if not path.is_file():
        return ledger
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        ledger.warnings.append(f"ledger unreadable ({type(exc).__name__}); recomputing all stages")
        return ledger
    if not isinstance(data, dict):
        ledger.warnings.append("ledger is not an object; recomputing all stages")
        return ledger
    if data.get("owner") != LEDGER_OWNER:
        raise PathSafetyError(f"foreign stage ledger at {path}; refusing to resume")
    if data.get("case_id") != case_id or data.get("run_id") != run_id:
        raise PathSafetyError(
            f"stage ledger identity mismatch at {path}: "
            f"case={data.get('case_id')!r} run={data.get('run_id')!r}"
        )
    for item in data.get("stages") or []:
        if isinstance(item, dict) and isinstance(item.get("stage"), str):
            ledger.entries[item["stage"]] = item
    return ledger
