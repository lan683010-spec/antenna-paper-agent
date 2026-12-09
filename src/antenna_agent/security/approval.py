"""One-time operator approval tokens (no user accounts)."""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import json
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from antenna_agent.hashing import sha256_bytes, sha256_file, sha256_text
from antenna_agent.paths import require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import ExclusiveFileLock, replace_owned_pointer_file, write_new_json_file

APPROVAL_OPS: frozenset[str] = frozenset(
    {
        "replace_index_pointer",
        "replace_chunk_pointer",
        "delete_case_collection",
        "replace_delivery_pack",
        "cleanup_sidecar",
        "create_work_copy",
        "publish_knowledge_vector",
        "mutate_registry",
        "build_live_project",
        "create_setup_and_sweep",
        "submit_live_solve",
        "delete_native_project",
    }
)

OP_LEVEL: dict[str, int] = {
    "replace_index_pointer": 2,
    "replace_chunk_pointer": 2,
    "delete_case_collection": 2,
    "replace_delivery_pack": 2,
    "cleanup_sidecar": 2,
    "create_work_copy": 3,
    "publish_knowledge_vector": 3,
    "mutate_registry": 3,
    "build_live_project": 3,
    "create_setup_and_sweep": 3,
    "submit_live_solve": 4,
    "delete_native_project": 5,
}

_HIGH_RISK = frozenset({
    "create_work_copy", "delete_native_project", "mutate_registry", "build_live_project",
    "create_setup_and_sweep", "submit_live_solve",
})

OPS_REQUIRE_CONTENT_HASH: frozenset[str] = frozenset(
    {
        "create_work_copy",
        "delete_native_project",
        "build_live_project",
        "create_setup_and_sweep",
        "submit_live_solve",
        "publish_knowledge_vector",
        "mutate_registry",
        "replace_index_pointer",
        "replace_chunk_pointer",
    }
)

_TRUST_ROOT_ENV = "ANTENNA_AGENT_APPROVAL_TRUST_ROOT"

_APPROVAL_OWNER = "antenna_agent.approval"
_LEDGER_REL = "reports/development/approvals/ledger.jsonl"
_MODE_REL = "reports/development/approvals/mode.json"
_TRUST_REL = "reports/development/approvals/trust_anchor.json"
_GRANT: contextvars.ContextVar[Any] = contextvars.ContextVar("approval_grant", default=None)


class ApprovalDenied(Exception):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("error") or payload.get("error_type"))
        self.payload = payload


class ApprovalGrant:
    """Explicit in-test waiver; never persisted and not available outside pytest."""

    def __init__(self, pairs: frozenset[tuple[str, str]], *, only_when_mode_off: bool = False) -> None:
        self._pairs = pairs
        self.only_when_mode_off = bool(only_when_mode_off)

    @classmethod
    def for_test(cls, op: str, target: str, *, only_when_mode_off: bool = False) -> ApprovalGrant:
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            raise RuntimeError("test-only factory")
        if op not in APPROVAL_OPS:
            raise ValueError(f"unknown approval op: {op!r}")
        return cls(
            frozenset({(op, normalize_target(target))}),
            only_when_mode_off=only_when_mode_off,
        )

    def allows(self, op: str, target: str) -> bool:
        return (op, normalize_target(target)) in self._pairs


def set_approval_grant(grant: ApprovalGrant | None) -> None:
    _GRANT.set(grant)


def normalize_target(target: str) -> str:
    return require_workspace_relative(target).replace("\\", "/")


def get_approval_mode(workspace: Path) -> str:
    path = resolve_under_workspace(workspace, _MODE_REL)
    if not path.is_file():
        return "balanced"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "balanced"
    mode = str(data.get("mode") or "balanced").strip().lower()
    if mode not in {"off", "balanced", "strict"}:
        return "balanced"
    return mode


def set_approval_mode(workspace: Path, mode: str) -> dict[str, Any]:
    mode = str(mode).strip().lower()
    if mode not in {"off", "balanced", "strict"}:
        return {"ok": False, "error_type": "invalid", "error": f"unknown mode {mode!r}"}
    path = resolve_under_workspace(workspace, _MODE_REL)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "off":
        import warnings

        warnings.warn("approval_mode=off: approval gates that do not require an explicit token are disabled", stacklevel=2)
    payload = {"owner": _APPROVAL_OWNER, "mode": mode, "updated_at": _utc_now()}
    replace_owned_pointer_file(
        path,
        payload,
        owner_key=_APPROVAL_OWNER,
        expect_identity={"owner": _APPROVAL_OWNER} if path.is_file() else None,
    )
    return {"ok": True, "mode": mode, "rel": _MODE_REL}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _approvals_dir(workspace: Path) -> Path:
    root = resolve_under_workspace(workspace, "reports/development/approvals")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _external_trust_dir(workspace: Path) -> Path | None:
    raw = os.environ.get(_TRUST_ROOT_ENV, "").strip()
    if not raw:
        return None
    root = Path(raw).expanduser()
    if not root.is_absolute() or root.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("operator trust directory must be absolute and outside the workspace")
    ws_id = sha256_text(str(workspace.resolve()))[:16]
    ext = root / ws_id
    for part in (ext, *ext.parents):
        if part.is_symlink() or getattr(part, "is_junction", lambda: False)() or (
            part.exists() and not part.is_dir()
        ):
            raise ValueError("invalid operator trust directory")
    if ext.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("operator trust directory overlaps workspace")
    for part in (root, ext):
        if part.exists() and os.name == "posix":
            st = part.stat()
            if st.st_uid != os.geteuid() or st.st_mode & 0o022:
                raise ValueError("unsafe operator trust directory permissions")
    return ext


def _valid_anchor(path: Path, key: Path, isolation: str) -> bool:
    for file in (path, key):
        if file.is_symlink() or not file.is_file() or file.stat().st_nlink != 1:
            return False
        if isolation == "external" and os.name == "posix":
            st = file.stat()
            if st.st_uid != os.geteuid() or st.st_mode & (0o077 if file == key else 0o022):
                return False
    data = json.loads(path.read_text(encoding="utf-8"))
    sig_key = key.read_bytes()
    return (isinstance(data, dict) and data.get("owner") == _APPROVAL_OWNER
            and data.get("isolation") == isolation and len(sig_key) == 32
            and data.get("signing_key_sha256") == sha256_bytes(sig_key)
            and _verify_signature(data, sig_key))


def operator_trust_isolated(workspace: Path) -> bool:
    try:
        ext = _external_trust_dir(workspace)
        return ext is not None and _valid_anchor(ext / "trust_anchor.json", ext / ".signing_key", "external")
    except (ValueError, OSError):
        return False


def trust_established(workspace: Path) -> bool:
    try:
        ext = _external_trust_dir(workspace)
        if ext is not None:
            return _valid_anchor(ext / "trust_anchor.json", ext / ".signing_key", "external")
        path = resolve_under_workspace(workspace, _TRUST_REL)
        return _valid_anchor(path, path.parent / ".signing_key", "workspace_bootstrap")
    except (ValueError, OSError):
        return False


def _trust_paths(workspace: Path) -> tuple[Path, Path]:
    ext = _external_trust_dir(workspace)
    if ext is not None:
        ext.mkdir(mode=0o700 if os.name == "posix" else 0o777, parents=True, exist_ok=True)
        return ext / "trust_anchor.json", ext / ".signing_key"
    anchor = resolve_under_workspace(workspace, _TRUST_REL)
    return anchor, anchor.parent / ".signing_key"


def ensure_approval_trust(workspace: Path) -> dict[str, Any]:
    """Operator-controlled trust anchor; created once via issuance path (O_EXCL)."""
    if trust_established(workspace):
        return {"ok": True, "established": True}
    try:
        path, key_path = _trust_paths(workspace)
        if path.exists() or path.is_symlink() or key_path.is_symlink():
            raise ValueError("trust anchor invalid")
        key = _signing_key(workspace)
        if len(key) != 32 or key_path.stat().st_nlink != 1:
            raise ValueError("invalid operator signing key")
    except (OSError, ValueError) as exc:
        return {"ok": False, "error_type": "approval_untrusted", "error": str(exc)}
    isolation = "external" if _external_trust_dir(workspace) is not None else "workspace_bootstrap"
    body = {
        "schema_version": 1,
        "owner": _APPROVAL_OWNER,
        "signing_key_sha256": sha256_bytes(key),
        "created_at": _utc_now(),
        "isolation": isolation,
        "note": "Operator trust anchor — not writable by agent business APIs",
    }
    body["signature"] = _sign(body, key)
    path, _ = _trust_paths(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(body, indent=2, sort_keys=True) + "\n")
    except FileExistsError:
        if not trust_established(workspace):
            return {"ok": False, "error_type": "approval_untrusted", "error": "trust anchor invalid"}
        return {"ok": True, "established": True}
    _append_ledger(workspace, {"event": "trust_established"})
    return {"ok": True, "established": True, "rel": _TRUST_REL}


def _approval_state_lock(root: Path, approval_id: str) -> ExclusiveFileLock:
    return ExclusiveFileLock(root / f".apr-state-{approval_id}.lock")


def _signing_key(workspace: Path) -> bytes:
    _, key_path = _trust_paths(workspace)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
        return key_path.read_bytes()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    key = secrets.token_bytes(32)
    try:
        fd = os.open(key_path, flags, 0o600)
        os.write(fd, key)
        os.close(fd)
        return key
    except FileExistsError:
        return key_path.read_bytes()


def _canonical_for_sign(body: dict[str, Any]) -> bytes:
    payload = {k: v for k, v in body.items() if k != "signature"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sign(body: dict[str, Any], key: bytes) -> str:
    return hmac.new(key, _canonical_for_sign(body), hashlib.sha256).hexdigest()


def _verify_signature(body: dict[str, Any], key: bytes) -> bool:
    sig = body.get("signature")
    if not isinstance(sig, str):
        return False
    expected = _sign({k: v for k, v in body.items() if k != "signature"}, key)
    return hmac.compare_digest(sig, expected)


def _append_ledger(workspace: Path, event: dict[str, Any]) -> None:
    path = resolve_under_workspace(workspace, _LEDGER_REL)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({**event, "ts": _utc_now()}, ensure_ascii=False, sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def issue_approval(
    op: str,
    *,
    workspace: Path,
    target: str,
    ttl_minutes: int = 10,
    reason: str,
    issued_by: str = "operator",
    target_hash: str | None = None,
    content_hash: str | None = None,
) -> dict[str, Any]:
    if op not in APPROVAL_OPS:
        return {"ok": False, "error_type": "invalid", "error": f"unknown op {op!r}"}
    ttl = max(1, min(int(ttl_minutes), 24 * 60))
    norm_target = normalize_target(target)
    approval_id = f"apr_{uuid.uuid4().hex[:12]}"
    expires = datetime.now(timezone.utc) + timedelta(minutes=ttl)
    body: dict[str, Any] = {
        "schema_version": 1,
        "owner": _APPROVAL_OWNER,
        "approval_id": approval_id,
        "op": op,
        "target": norm_target,
        "target_hash": target_hash,
        "content_hash": content_hash,
        "expires_at": expires.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "single_use": True,
        "issued_by": issued_by,
        "reason": reason,
        "created_at": _utc_now(),
        "consumed_at": None,
        "revoked_at": None,
    }
    trust = ensure_approval_trust(workspace)
    if not trust.get("ok"):
        return trust
    key = _signing_key(workspace)
    body["signature"] = _sign(body, key)
    rel = f"reports/development/approvals/{approval_id}.json"
    path = resolve_under_workspace(workspace, rel)
    write_new_json_file(path, body)
    _append_ledger(workspace, {"event": "issued", "approval_id": approval_id, "op": op, "target": norm_target})
    out: dict[str, Any] = {
        "ok": True,
        "approval_id": approval_id,
        "rel": rel.replace("\\", "/"),
        "path": str(path),
        "expires_at": body["expires_at"],
        "op": op,
        "target": norm_target,
    }
    if op in _HIGH_RISK and _external_trust_dir(workspace) is None:
        out["trust_isolation"] = "workspace_bootstrap"
        out["warning"] = (
            f"High-risk op {op!r} requires isolated operator trust: set "
            f"{_TRUST_ROOT_ENV} to an absolute directory outside the workspace "
            "and re-issue approval before executing."
        )
    return out


def list_approvals(workspace: Path, *, include_consumed: bool = False) -> list[dict[str, Any]]:
    root = _approvals_dir(workspace)
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("apr_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if not include_consumed and data.get("consumed_at"):
            continue
        if data.get("revoked_at"):
            continue
        data = dict(data)
        data.pop("signature", None)
        out.append(data)
    return out


def revoke_approval(workspace: Path, approval_id: str) -> dict[str, Any]:
    if not trust_established(workspace):
        return {"ok": False, "error_type": "approval_untrusted", "error": "trust anchor missing"}
    rel = f"reports/development/approvals/{approval_id}.json"
    path = resolve_under_workspace(workspace, rel)
    root = _approvals_dir(workspace)
    lock = _approval_state_lock(root, approval_id)
    try:
        lock.acquire()
    except Exception as exc:
        return {"ok": False, "error_type": "approval_busy", "error": str(exc)}
    try:
        if not path.is_file():
            return {"ok": False, "error_type": "missing", "error": f"approval not found: {approval_id}"}
        data = json.loads(path.read_text(encoding="utf-8"))
        key = _signing_key(workspace)
        if not _verify_signature(data, key):
            return {"ok": False, "error_type": "approval_required", "error": "invalid signature"}
        if data.get("consumed_at"):
            return {"ok": False, "error_type": "approval_consumed", "error": "already consumed"}
        if data.get("revoked_at"):
            return {"ok": True, "approval_id": approval_id, "already_revoked": True}
        data = dict(data)
        ext = _external_trust_dir(workspace)
        if ext is not None:
            (ext / f"{approval_id}.spent").touch(exist_ok=True)
        data["revoked_at"] = _utc_now()
        data["signature"] = _sign(data, key)
        replace_owned_pointer_file(
            path,
            data,
            owner_key=_APPROVAL_OWNER,
            expect_identity={"owner": _APPROVAL_OWNER, "approval_id": approval_id},
        )
        _append_ledger(workspace, {"event": "revoked", "approval_id": approval_id})
        return {"ok": True, "approval_id": approval_id}
    finally:
        lock.release()


def _level_requires(mode: str, level: int) -> bool:
    if mode == "off":
        return False
    if mode == "strict":
        return level >= 1
    return level >= 2


def require_approval(
    op: str,
    *,
    workspace: Path,
    target: str,
    target_hash: str | None = None,
    content_hash: str | None = None,
    consume: bool = True,
    force_token: bool = False,
) -> dict[str, Any]:
    if op not in APPROVAL_OPS:
        return {"ok": False, "error_type": "invalid", "error": f"unknown op {op!r}"}
    norm_target = normalize_target(target)
    mode = get_approval_mode(workspace)
    level = OP_LEVEL[op]
    grant = _GRANT.get()
    if (
        not force_token
        and isinstance(grant, ApprovalGrant)
        and grant.allows(op, norm_target)
        and (not grant.only_when_mode_off or mode == "off")
    ):
        return {"ok": True, "skipped": "test_grant"}
    force_token = force_token or op in _HIGH_RISK
    if not force_token and mode == "off":
        return {"ok": True, "warning": "approval_mode=off"}
    if not force_token and not _level_requires(mode, level):
        return {"ok": True, "auto": True, "level": level}

    if not trust_established(workspace) or (op in _HIGH_RISK and not operator_trust_isolated(workspace)):
        needs_external = op in _HIGH_RISK and not operator_trust_isolated(workspace)
        hint = (
            f"set {_TRUST_ROOT_ENV} to an absolute directory outside the workspace, "
            f"then run: antenna_agent approve --workspace <ws> --op {op} --target {norm_target} --reason ..."
            if needs_external
            else "run: antenna_agent approve ... (establishes operator trust anchor first)"
        )
        return {
            "ok": False,
            "error_type": "approval_untrusted",
            "op": op,
            "target": norm_target,
            "requires_external_trust_root": needs_external,
            "trust_root_env": _TRUST_ROOT_ENV if needs_external else None,
            "hint": hint,
        }

    key = _signing_key(workspace)
    root = _approvals_dir(workspace)
    lock = ExclusiveFileLock(root / f".consume-{op}-{sha256_text(norm_target)[:16]}.lock")
    try:
        lock.acquire()
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "approval_busy",
            "error": f"approval lock unavailable: {exc}",
        }
    try:
        now = datetime.now(timezone.utc)
        saw_consumed_match = False
        saw_other_target = False
        expired = False
        mismatch = None
        busy = False
        external = _external_trust_dir(workspace)
        for path in sorted(root.glob("apr_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or data.get("op") != op or not _verify_signature(data, key):
                continue
            approval_id = data.get("approval_id")
            if approval_id != path.stem or data.get("owner") != _APPROVAL_OWNER:
                continue
            if data.get("target") != norm_target:
                if not data.get("consumed_at") and not data.get("revoked_at"):
                    saw_other_target = True
                continue
            if data.get("revoked_at"):
                continue
            if data.get("consumed_at") or (external and (external / f"{approval_id}.spent").exists()):
                saw_consumed_match = True
                continue
            try:
                exp = datetime.fromisoformat(data["expires_at"].replace("Z", "+00:00"))
                if exp <= now:
                    expired = True
                    continue
            except (KeyError, AttributeError, TypeError, ValueError):
                continue
            if target_hash != data.get("target_hash"):
                mismatch = "target_hash mismatch"
                continue
            token_content = data.get("content_hash")
            if op in OPS_REQUIRE_CONTENT_HASH and (not content_hash or not token_content):
                continue
            if token_content is not None and token_content != content_hash:
                mismatch = "content_hash mismatch"
                continue
            if consume and approval_id:
                state_lock = _approval_state_lock(root, approval_id)
                try:
                    state_lock.acquire()
                except (OSError, ValueError):
                    busy = True
                    continue
                try:
                    fresh = json.loads(path.read_text(encoding="utf-8"))
                    if fresh.get("consumed_at") or fresh.get("revoked_at"):
                        saw_consumed_match = True
                        continue
                    if fresh != data:
                        continue
                    if external is not None:
                        try:
                            (external / f"{approval_id}.spent").touch(exist_ok=False)
                        except FileExistsError:
                            saw_consumed_match = True
                            continue
                    data = dict(fresh)
                    data["consumed_at"] = _utc_now()
                    data["signature"] = _sign(data, key)
                    replace_owned_pointer_file(
                        path,
                        data,
                        owner_key=_APPROVAL_OWNER,
                        expect_identity={"owner": _APPROVAL_OWNER, "approval_id": approval_id},
                    )
                    _append_ledger(
                        workspace,
                        {
                            "event": "consumed",
                            "approval_id": approval_id,
                            "op": op,
                            "target": norm_target,
                        },
                    )
                finally:
                    state_lock.release()
            return {"ok": True, "approval_id": data.get("approval_id")}
        if busy:
            return {"ok": False, "error_type": "approval_busy", "op": op, "target": norm_target}
        if mismatch:
            return {"ok": False, "error_type": "approval_hash_mismatch", "error": mismatch, "op": op, "target": norm_target}
        if expired:
            return {"ok": False, "error_type": "approval_expired", "op": op, "target": norm_target}
        if saw_consumed_match:
            return {
                "ok": False,
                "error_type": "approval_consumed",
                "op": op,
                "target": norm_target,
                "hint": f"run: antenna_agent approve --workspace <ws> --op {op} --target {norm_target} --reason ...",
            }
        if saw_other_target:
            return {
                "ok": False,
                "error_type": "approval_target_mismatch",
                "op": op,
                "target": norm_target,
                "hint": f"run: antenna_agent approve --workspace <ws> --op {op} --target {norm_target} --reason ...",
            }
        return {
            "ok": False,
            "error_type": "approval_required",
            "op": op,
            "target": norm_target,
            "hint": f"run: antenna_agent approve --workspace <ws> --op {op} --target {norm_target} --reason ...",
        }
    finally:
        lock.release()


def assert_approval(op: str, *, workspace: Path, target: str, **kwargs: Any) -> None:
    from antenna_agent.security.coordinated_publish import coordinated_rollback_active

    if coordinated_rollback_active(op, target):
        return
    out = require_approval(op, workspace=workspace, target=target, **kwargs)
    if not out.get("ok"):
        raise ApprovalDenied(out)