"""Delivery pack helpers — relocatable checklist; never delete history."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack

from antenna_agent.hashing import sha256_file
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from antenna_agent.experiments.ranking import keep_top_k
from antenna_agent.paths import resolve_under_workspace
from antenna_agent.report_io import write_new_json_file, write_new_text_file


def write_top3_index(
    workspace: Path,
    *,
    case_id: str,
    metric: str,
    candidates: list[dict[str, Any]],
    condition_group_id: str | None = None,
    board: str | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """Write a keep-top-k selection index without deleting candidate artifacts."""
    sel = keep_top_k(
        candidates,
        case_id=case_id,
        metric=metric,
        k=k,
        condition_group_id=condition_group_id,
        board=board,
    )
    rel = f"reports/development/delivery/{case_id}/top3_{metric}.json"
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "owner": "antenna_agent.top3_index",
        "case_id": case_id,
        "metric": metric,
        "created_at": time.time(),
        "selection": sel,
        "note": "selection index only; historical artifacts retained",
        "delete_history": False,
    }
    write_new_json_file(path, payload)
    return {"ok": True, "rel": rel.replace("\\", "/"), "selection": sel}


def _ledger_error(workspace: Path | None, data: dict[str, Any], kind: str) -> str | None:
    from antenna_agent.experiments.verified_results import resolve_verified_export
    from antenna_agent.solve.records import load_run_record

    case_id, run_id = data.get("case_id"), data.get("run_id")
    if workspace is None or not case_id or not run_id:
        return None
    try:
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
        if record is None:
            return None
        if record.get("state") != "succeeded" or record.get("mode_executed") not in {"live", "replay"}:
            return f"{kind}_ledger_state_or_mode_mismatch"
        if kind == "sparam":
            resolved = resolve_verified_export(workspace, case_id=case_id, run_id=run_id)
            if not resolved.get("ledger_verified") or resolved["data_hash"] != data["data_hash"]:
                return "sparam_ledger_hash_mismatch"
        elif record.get("farfield_data_hash") != data["data_hash"]:
            return "farfield_ledger_hash_mismatch"
    except (ValueError, OSError, TypeError):
        return f"{kind}_ledger_invalid"
    return None


def _artifact_quality(
    path: Path,
    *,
    kind: str,
    workspace: Path | None = None,
    expected_case_id: str | None = None,
    expected_run_id: str | None = None,
    delivery_type: str = "case_complete",
    require_identity: bool = True,
) -> dict[str, Any]:
    """Semantic usability: identity + validators — not file appearance alone."""
    if not path.is_file():
        return {"present": False, "usable": False, "reason": "missing"}
    size = path.stat().st_size
    if size <= 0:
        return {"present": True, "usable": False, "reason": "empty_file", "bytes": 0}
    digest = sha256_file(path)
    name = path.name.lower()
    complete = delivery_type == "case_complete"

    def _identity_ok(
        data: dict[str, Any],
        *,
        require_case: bool | None = None,
        require_run: bool | None = None,
    ) -> str | None:
        # None = default for delivery_type; explicit False skips mandatory check.
        need_case = (
            require_case
            if require_case is not None
            else bool(require_identity and expected_case_id)
        )
        need_run = (
            require_run
            if require_run is not None
            else bool(complete and require_identity and expected_run_id)
        )
        if need_case:
            if data.get("case_id") is None:
                return "missing_case_id"
            if expected_case_id and data.get("case_id") != expected_case_id:
                return f"foreign_case_id:{data.get('case_id')!r}"
        elif expected_case_id and data.get("case_id") not in (None, expected_case_id):
            return f"foreign_case_id:{data.get('case_id')!r}"
        if need_run:
            if data.get("run_id") is None:
                return "missing_run_id"
            if expected_run_id and data.get("run_id") != expected_run_id:
                return f"foreign_run_id:{data.get('run_id')!r}"
        elif expected_run_id and data.get("run_id") not in (None, expected_run_id):
            return f"foreign_run_id:{data.get('run_id')!r}"
        return None

    if kind == "json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "present": True,
                "usable": False,
                "reason": f"json_unreadable:{exc}",
                "bytes": size,
                "sha256": digest,
            }
        if data in ({}, [], None) or (isinstance(data, dict) and not data):
            return {
                "present": True,
                "usable": False,
                "reason": "empty_json_placeholder",
                "bytes": size,
                "sha256": digest,
            }
        if not isinstance(data, dict):
            return {
                "present": True,
                "usable": False,
                "reason": "json_not_object",
                "bytes": size,
                "sha256": digest,
            }
        is_evidence = "evidence" in name or "parameter_evidence" in name
        is_summary = "summary" in name
        if is_evidence:
            bad_id = _identity_ok(data, require_case=True, require_run=False)
            if bad_id:
                return {
                    "present": True,
                    "usable": False,
                    "reason": bad_id,
                    "bytes": size,
                    "sha256": digest,
                }
            rows = data.get("rows")
            if not isinstance(rows, list):
                return {
                    "present": True,
                    "usable": False,
                    "reason": "evidence_missing_rows",
                    "bytes": size,
                    "sha256": digest,
                }
            if complete and len(rows) == 0:
                return {
                    "present": True,
                    "usable": False,
                    "reason": "evidence_rows_empty",
                    "bytes": size,
                    "sha256": digest,
                }
            if complete and not data.get("source_hash"):
                return {
                    "present": True,
                    "usable": False,
                    "reason": "evidence_missing_source_hash",
                    "bytes": size,
                    "sha256": digest,
                }
            owner = str(data.get("owner") or "")
            if owner and "parameter_evidence" not in owner and "antenna_agent" not in owner:
                return {
                    "present": True,
                    "usable": False,
                    "reason": "evidence_foreign_owner",
                    "bytes": size,
                    "sha256": digest,
                }
        elif is_summary:
            bad_id = _identity_ok(
                data, require_case=True, require_run=bool(complete and expected_run_id)
            )
            if bad_id:
                return {
                    "present": True,
                    "usable": False,
                    "reason": bad_id,
                    "bytes": size,
                    "sha256": digest,
                }
            status = str(data.get("status") or "").lower()
            if status in {"failed", "error", "blocked", "unknown", ""}:
                return {
                    "present": True,
                    "usable": False,
                    "reason": f"summary_status_{status or 'missing'}",
                    "bytes": size,
                    "sha256": digest,
                }
            if data.get("ok") is not True:
                return {
                    "present": True,
                    "usable": False,
                    "reason": "summary_not_ok",
                    "bytes": size,
                    "sha256": digest,
                }
        else:
            bad_id = _identity_ok(data)
            if bad_id:
                return {
                    "present": True,
                    "usable": False,
                    "reason": bad_id,
                    "bytes": size,
                    "sha256": digest,
                }
    if kind == "sparam":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {
                "present": True,
                "usable": False,
                "reason": "sparam_unreadable",
                "bytes": size,
                "sha256": digest,
            }
        if not isinstance(data, dict) or not data.get("s_ri"):
            return {
                "present": True,
                "usable": False,
                "reason": "sparam_missing_s_ri",
                "bytes": size,
                "sha256": digest,
            }
        bad_id = _identity_ok(
            data, require_case=complete, require_run=bool(complete and expected_run_id)
        )
        if bad_id:
            return {
                "present": True,
                "usable": False,
                "reason": bad_id,
                "bytes": size,
                "sha256": digest,
            }
        source_mode = str(data.get("source_mode") or "").lower()
        if complete and source_mode not in {"live", "replay"}:
            return {
                "present": True,
                "usable": False,
                "reason": f"sparam_source_mode_{source_mode or 'missing'}_not_live",
                "bytes": size,
                "sha256": digest,
                "source_mode": source_mode or None,
            }
        if complete:
            owner = str(data.get("owner") or "")
            if owner != "antenna_agent.sparam_export":
                return {
                    "present": True,
                    "usable": False,
                    "reason": "sparam_missing_export_owner",
                    "bytes": size,
                    "sha256": digest,
                }
            if not data.get("data_hash"):
                return {
                    "present": True,
                    "usable": False,
                    "reason": "sparam_missing_data_hash",
                    "bytes": size,
                    "sha256": digest,
                }
            from antenna_agent.solve.executor import canonical_export_body_hash

            reason = None
            if canonical_export_body_hash(data) != data["data_hash"]:
                reason = "sparam_data_hash_mismatch"
            else:
                reason = _ledger_error(workspace, data, kind)
            if reason:
                return {"present": True, "usable": False, "reason": reason, "bytes": size, "sha256": digest}
            # Live string alone insufficient — require export/job attestation.
            if not (
                data.get("external_job_id")
                or data.get("touchstone_path")
                or data.get("spec_hash")
            ):
                return {
                    "present": True,
                    "usable": False,
                    "reason": "sparam_missing_export_attestation",
                    "bytes": size,
                    "sha256": digest,
                }
        try:
            from antenna_agent.metrics.sparam import validate_sparam_dataset

            check = validate_sparam_dataset(data)
            if not check.get("ok"):
                return {
                    "present": True,
                    "usable": False,
                    "reason": "sparam_invalid:"
                    + ",".join(str(e) for e in (check.get("errors") or [])[:3]),
                    "bytes": size,
                    "sha256": digest,
                }
        except Exception as exc:  # noqa: BLE001
            return {
                "present": True,
                "usable": False,
                "reason": f"sparam_validate_error:{type(exc).__name__}",
                "bytes": size,
                "sha256": digest,
            }
    if kind in {"farfield", "svg", "pdf"}:
        reason = _rich_artifact_error(
            path, kind=kind, size=size, complete=complete, identity_error=_identity_ok, workspace=workspace
        )
        quality = {
            "present": True, "usable": reason is None, "bytes": size,
            "sha256": digest, "kind": kind,
        }
        return {**quality, "reason": reason} if reason else quality
    if kind == "aedt":
        if size < 64:
            return {
                "present": True,
                "usable": False,
                "looks_like_project": False,
                "reopen_verified": False,
                "reason": "aedt_too_small",
                "bytes": size,
                "sha256": digest,
            }
        with path.open("rb") as fh:
            head = fh.read(256)
        looks = b"$begin" in head or b"Ansoft" in head
        # Presence/header ≠ reopen proof. usable stays false until reopen evidence binds.
        return {
            "present": True,
            "usable": False,
            "looks_like_project": looks,
            "reopen_verified": False,
            "reason": "aedt_reopen_not_verified",
            "bytes": size,
            "sha256": digest,
        }
    if kind == "html":
        text = path.read_text(encoding="utf-8", errors="replace")
        stripped = text.strip()
        lowered = stripped.lower()
        if not stripped or not any(token in lowered for token in ("<html", "<!doctype", "<body")):
            return {
                "present": True,
                "usable": False,
                "reason": "html_missing_document",
                "bytes": size,
                "sha256": digest,
            }
        body = stripped
        if "<body" in lowered:
            body = stripped[lowered.find("<body") :]
        if len(body) < 20:
            return {
                "present": True,
                "usable": False,
                "reason": "html_body_too_short",
                "bytes": size,
                "sha256": digest,
            }
        if expected_case_id and expected_case_id not in text:
            return {
                "present": True,
                "usable": False,
                "reason": "html_missing_case_id_ref",
                "bytes": size,
                "sha256": digest,
            }
        if complete and expected_run_id and expected_run_id not in text:
            return {
                "present": True,
                "usable": False,
                "reason": "html_missing_run_id_ref",
                "bytes": size,
                "sha256": digest,
            }
        return {"present": True, "usable": True, "bytes": size, "sha256": digest, "kind": "html"}
    if kind == "markdown":
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if len(text) < 20:
            return {
                "present": True,
                "usable": False,
                "reason": "markdown_too_short",
                "bytes": size,
                "sha256": digest,
            }
        if not any("\u4e00" <= ch <= "\u9fff" for ch in text):
            return {
                "present": True,
                "usable": False,
                "reason": "markdown_missing_chinese",
                "bytes": size,
                "sha256": digest,
            }
        if expected_case_id and expected_case_id not in text:
            return {
                "present": True,
                "usable": False,
                "reason": "markdown_missing_case_id_ref",
                "bytes": size,
                "sha256": digest,
            }
        if complete and expected_run_id and expected_run_id not in text:
            # Require report to bind the run (or data identity keywords).
            bound = any(
                token in text
                for token in (
                    "sparam",
                    "sha256",
                    "data_hash",
                    "证据",
                    "求解",
                    "run_id",
                )
            )
            if not bound:
                return {
                    "present": True,
                    "usable": False,
                    "reason": "markdown_unbound_to_run_or_data",
                    "bytes": size,
                    "sha256": digest,
                }
    return {"present": True, "usable": True, "bytes": size, "sha256": digest}


def _rich_artifact_error(
    path: Path,
    *,
    kind: str,
    size: int,
    complete: bool,
    identity_error: Callable[..., str | None],
    workspace: Path | None,
) -> str | None:
    if kind == "svg":
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return "svg_unreadable"
        return None if "<svg" in text and "</svg>" in text else "svg_missing_document"
    if kind == "pdf":
        if size < 64:
            return "pdf_too_small"
        try:
            data = path.read_bytes()
        except OSError:
            return "pdf_unreadable"
        return None if data.startswith(b"%PDF-") and b"%%EOF" in data else "pdf_invalid_signature"

    from antenna_agent.metrics.pattern import (
        FARFIELD_LIVE_SOURCE_MODES,
        FARFIELD_EXPORT_OWNER,
        extract_farfield_payload,
        farfield_data_hash,
        farfield_is_synthetic,
        validate_farfield_dataset,
    )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "farfield_unreadable"
    if not isinstance(data, dict):
        return "farfield_json_not_object"
    data = extract_farfield_payload(data) or data
    bad_id = identity_error(data, require_case=complete, require_run=complete)
    if bad_id:
        return bad_id
    check = validate_farfield_dataset(data)
    if not check["ok"]:
        return "farfield_invalid:" + ",".join(check["errors"])
    claimed = data.get("data_hash")
    if claimed is not None and claimed != farfield_data_hash(data):
        return "farfield_data_hash_mismatch"
    if complete:
        if farfield_is_synthetic(data) or data.get("source_mode") not in FARFIELD_LIVE_SOURCE_MODES:
            return "farfield_source_mode_not_live"
        if data.get("owner") != FARFIELD_EXPORT_OWNER:
            return "farfield_missing_export_owner"
        if not claimed:
            return "farfield_missing_data_hash"
        if not any(data.get(key) for key in ("external_job_id", "spec_hash")):
            return "farfield_missing_export_attestation"
        return _ledger_error(workspace, data, kind)
    return None


def _kind(rel: str) -> str:
    name = rel.lower()
    if name.endswith("_sparam.json"):
        return "sparam"
    if name.endswith("_farfield.json"):
        return "farfield"
    return {
        ".md": "markdown", ".html": "html", ".aedt": "aedt", ".svg": "svg", ".pdf": "pdf",
    }.get(Path(name).suffix, "json")


def default_delivery_rels(case_id: str, run_id: str | None, *, require_farfield: bool = False) -> list[str]:
    rid = run_id or "run"
    rels = [
        f"reports/development/cases/{case_id}/W10_baseline_draft.md",
        f"reports/development/cases/{case_id}/parameter_evidence.json",
        f"reports/development/cases/{case_id}/geometry_mapping.json",
        f"reports/development/pipeline/{case_id}/{rid}_summary.json",
        f"reports/development/inspect/{case_id}/{rid}.html",
        f"reports/development/solve_runs/{case_id}/{rid}_sparam.json",
    ]
    if require_farfield:
        rels.append(f"reports/development/solve_runs/{case_id}/{rid}_farfield.json")
    return rels


def build_delivery_pack(
    workspace: Path,
    *,
    case_id: str,
    run_id: str | None = None,
    include_rels: list[str] | None = None,
    critical_rels: list[str] | None = None,
    work_copy_rel: str | None = None,
    require_critical: bool = True,
    require_native_project: bool = True,
    require_sparam: bool = True,
    require_farfield: bool = False,
    make_relocatable: bool = False,
    delivery_type: str = "case_complete",
) -> dict[str, Any]:
    """Assemble delivery checklist; empty placeholders never yield delivery_complete."""
    checklist: list[dict[str, Any]] = []
    rid = run_id or "run"
    default_rels = default_delivery_rels(case_id, run_id, require_farfield=require_farfield)

    def _q(path: Path, *, kind: str) -> dict[str, Any]:
        return _artifact_quality(
            path,
            kind=kind,
            workspace=workspace,
            expected_case_id=case_id,
            expected_run_id=rid if run_id else None,
            delivery_type=delivery_type,
            require_identity=True,
        )

    for rel in include_rels or default_rels:
        try:
            path = resolve_under_workspace(workspace, rel)
            q = _q(path, kind=_kind(rel))
        except Exception as exc:  # noqa: BLE001
            q = {"present": False, "usable": False, "reason": str(exc)}
            path = None
        checklist.append(
            {
                "rel": rel,
                "kind": _kind(rel),
                "present": bool(q.get("present")),
                "usable": bool(q.get("usable")),
                "bytes": q.get("bytes"),
                "sha256": q.get("sha256"),
                "reason": q.get("reason"),
                "critical": False,
            }
        )

    zh_report = f"reports/development/cases/{case_id}/W10_baseline_draft.md"
    crit = list(
        critical_rels
        or [
            f"reports/development/cases/{case_id}/parameter_evidence.json",
            f"reports/development/pipeline/{case_id}/{rid}_summary.json",
        ]
    )
    if delivery_type == "case_complete" and zh_report not in crit:
        crit.append(zh_report)
    if require_sparam:
        srel = f"reports/development/solve_runs/{case_id}/{rid}_sparam.json"
        if srel not in crit:
            crit.append(srel)
    if require_farfield:
        farfield_rel = f"reports/development/solve_runs/{case_id}/{rid}_farfield.json"
        if farfield_rel not in crit:
            crit.append(farfield_rel)
    for rel in crit:
        found = next((c for c in checklist if c["rel"] == rel), None)
        if found is None:
            try:
                path = resolve_under_workspace(workspace, rel)
                q = _q(path, kind=_kind(rel))
            except Exception as exc:  # noqa: BLE001
                q = {"present": False, "usable": False, "reason": str(exc)}
            found = {
                "rel": rel,
                "present": bool(q.get("present")),
                "usable": bool(q.get("usable")),
                "bytes": q.get("bytes"),
                "sha256": q.get("sha256"),
                "reason": q.get("reason"),
                "critical": True,
            }
            checklist.append(found)
        else:
            found["critical"] = True

    native: dict[str, Any] = {
        "note": "native HFSS work-copy path; looks_like ≠ reopen_verified; originals read-only",
        "present": False,
        "usable": False,
        "looks_like_project": False,
        "reopen_verified": False,
        "rel": work_copy_rel,
    }
    reopen_rel = f"reports/development/cases/{case_id}/project_reopen.json"
    reopen_payload: dict[str, Any] | None = None
    try:
        reopen_path = resolve_under_workspace(workspace, reopen_rel)
        if reopen_path.is_file():
            reopen_raw = json.loads(reopen_path.read_text(encoding="utf-8"))
            if isinstance(reopen_raw, dict):
                reopen_payload = reopen_raw
    except Exception:  # noqa: BLE001
        reopen_payload = None

    if work_copy_rel:
        try:
            wp = resolve_under_workspace(workspace, work_copy_rel)
            q = _q(wp, kind="aedt")
            looks = bool(q.get("looks_like_project"))
            digest = q.get("sha256")
            reopen_ok = False
            reopen_reason = "aedt_reopen_evidence_missing"
            if reopen_payload is not None:
                from antenna_agent.delivery.reopen_evidence import validate_reopen_evidence

                checked = validate_reopen_evidence(
                    reopen_payload,
                    case_id=case_id,
                    run_id=run_id,
                    work_copy_rel=work_copy_rel,
                    work_copy_sha256=str(digest) if digest else None,
                    delivery_type=delivery_type,
                )
                reopen_ok = bool(checked.get("ok"))
                reopen_reason = checked.get("reason")
            usable = bool(
                q.get("present")
                and looks
                and reopen_ok
                and (delivery_type != "case_complete" or digest)
            )
            native.update(
                {
                    "present": bool(q.get("present")),
                    "usable": usable,
                    "looks_like_project": looks,
                    "reopen_verified": reopen_ok,
                    "reopen_rel": reopen_rel if reopen_payload is not None else None,
                    "bytes": q.get("bytes"),
                    "sha256": digest,
                    "reason": None if usable else (reopen_reason or q.get("reason")),
                }
            )
        except Exception as exc:  # noqa: BLE001
            native["error"] = str(exc)

    missing = [c["rel"] for c in checklist if not c["present"]]
    unusable = [c["rel"] for c in checklist if c["present"] and not c.get("usable")]
    missing_critical = [
        c["rel"]
        for c in checklist
        if c.get("critical") and (not c["present"] or not c.get("usable"))
    ]
    if (
        delivery_type == "case_complete"
        and require_native_project
        and work_copy_rel
        and not native.get("usable")
    ):
        # Surface native failure as critical for case_complete.
        missing_critical.append(work_copy_rel)
    native_ok = (not require_native_project) or bool(native.get("usable"))
    pack_ok = (
        delivery_type == "case_complete"
        and (not require_critical or not missing_critical)
        and native_ok
        and not unusable
    )
    if delivery_type == "offline_partial":
        # offline_partial may omit native project; still never claims case_complete.
        checklist_ok = not missing_critical and not any(
            c.get("critical") and not c.get("usable") for c in checklist
        )
        pack_ok = bool(checklist_ok)

    file_hashes = {
        c["rel"]: c.get("sha256")
        for c in checklist
        if c.get("sha256")
    }
    if native.get("sha256") and work_copy_rel:
        file_hashes[work_copy_rel] = native["sha256"]

    pack = {
        "owner": "antenna_agent.delivery_pack",
        "case_id": case_id,
        "run_id": run_id,
        "created_at": time.time(),
        "delivery_type": delivery_type,
        "checklist": checklist,
        "missing": missing,
        "unusable": unusable,
        "missing_critical": missing_critical,
        "native_project": native,
        "file_hashes": file_hashes,
        "ranking_note": "top-3 index only; do not delete history",
        "language": "zh-CN",
        "delivery_complete": bool(pack_ok) if delivery_type == "case_complete" else False,
    }
    if delivery_type == "offline_partial":
        pack["partial"] = True
        pack["delivery_complete"] = False
        # Return ok reflects checklist assembly; complete stays false.

    stamp = int(time.time() * 1000)
    rel = f"reports/development/delivery/{case_id}/delivery_pack_{stamp}.json"
    md_rel = f"reports/development/delivery/{case_id}/delivery_pack_{stamp}.md"
    latest_rel = f"reports/development/delivery/{case_id}/delivery_pack_latest.json"
    jp = resolve_under_workspace(workspace, rel)
    jp.parent.mkdir(parents=True, exist_ok=True)

    relocatable = None
    # Attempt relocatable before finalizing complete flag when requested.
    if make_relocatable and pack_ok:
        relocatable = materialize_relocatable_pack(
            workspace,
            case_id=case_id,
            run_id=run_id,
            rels=[c["rel"] for c in checklist if c.get("usable")]
            + ([work_copy_rel] if work_copy_rel and native.get("usable") else []),
            file_hashes=file_hashes,
        )
        if not relocatable.get("ok"):
            pack["delivery_complete"] = False
            pack["relocatable_error"] = relocatable.get("error")
            pack_ok = False

    # Persist only after relocatable outcome is known so JSON/latest match return.
    write_new_json_file(jp, pack)
    latest_path = resolve_under_workspace(workspace, latest_rel)
    had_latest = latest_path.is_file()
    if had_latest:
        from antenna_agent.security.approval import assert_approval

        digest = sha256_file(latest_path)
        assert_approval(
            "replace_delivery_pack",
            workspace=workspace,
            target=latest_rel.replace("\\", "/"),
            target_hash=f"sha256:{digest}",
        )
    from antenna_agent.report_io import replace_owned_pointer_in

    expect_identity = None
    if had_latest:
        try:
            prev_latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_latest = None
        if isinstance(prev_latest, dict) and prev_latest.get("owner") == "antenna_agent.delivery_pack":
            expect_identity = {"owner": "antenna_agent.delivery_pack"}
    replace_owned_pointer_in(
        workspace,
        latest_rel,
        {
            "owner": "antenna_agent.delivery_pack",
            "latest": rel,
            "pack": pack,
        },
        owner_key="antenna_agent.delivery_pack",
        expect_identity=expect_identity,
    )
    lines = [
        f"# {case_id} 交付清单",
        "",
        f"- run_id: `{run_id}`",
        f"- delivery_type: `{delivery_type}`",
        f"- delivery_complete: `{pack.get('delivery_complete')}`",
        "",
        "## 产物",
        "",
    ]
    for c in checklist:
        mark = "✓" if c.get("usable") else ("·" if c["present"] else "✗")
        crit_mark = " (关键)" if c.get("critical") else ""
        reason = f" — {c.get('reason')}" if c.get("reason") and not c.get("usable") else ""
        lines.append(f"- [{mark}] `{c['rel']}`{crit_mark}{reason}")
    lines.extend(["", "## 缺失/不可用", ""])
    for m in missing + unusable:
        lines.append(f"- {m}")
    if missing_critical:
        lines.extend(["", "## 缺失关键产物（阻止完整交付）", ""])
        for m in missing_critical:
            lines.append(f"- {m}")
    if require_native_project and not native.get("usable"):
        lines.extend(["", "## 原生工程", "", f"- 不可用: {native.get('reason') or native}"])
    if relocatable and not relocatable.get("ok"):
        lines.extend(["", "## 可移植打包", "", f"- 失败: {relocatable.get('error')}"])
    lines.append("")
    write_new_text_file(resolve_under_workspace(workspace, md_rel), "\n".join(lines))

    return {
        "ok": pack_ok,
        "json": rel,
        "markdown": md_rel,
        "pack": pack,
        "relocatable": relocatable,
        "missing_critical": missing_critical,
        "unusable": unusable,
    }


def materialize_relocatable_pack(
    workspace: Path,
    *,
    case_id: str,
    run_id: str | None,
    rels: list[str],
    file_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Copy usable artifacts into a portable folder + zip; verify hashes after unpack."""
    stamp = run_id or "pack"
    dest_rel = f"reports/development/delivery/{case_id}/relocatable_{stamp}"
    zip_rel = f"{dest_rel}.zip"
    verify_rel = f"{dest_rel}_verify"
    try:
        dest, zip_path, verify_root = (
            resolve_under_workspace(workspace, rel) for rel in (dest_rel, zip_rel, verify_rel)
        )
        for rel in (dest_rel, zip_rel, verify_rel):
            if os.path.lexists(workspace / rel):
                raise FileExistsError(f"relocatable path occupied: {rel}")

        sources = {}
        hashes = {}
        for raw in rels:
            src = resolve_under_workspace(workspace, raw)
            rel = Path(raw.replace("\\", "/")).as_posix()
            if (not src.is_file() or Path(rel).parts[0].casefold() == "manifest.json"):
                raise ValueError(f"missing or reserved pack input: {raw}")
            digest = sha256_file(src)
            expected = (file_hashes or {}).get(raw, (file_hashes or {}).get(rel, digest))
            if digest != expected:
                raise ValueError(f"source hash mismatch: {rel}")
            sources[rel] = src
            hashes[rel] = digest

        manifest = {
            "case_id": case_id, "run_id": run_id, "files": list(sources), "file_hashes": hashes,
            "note": "paths relative to pack root; reopen HFSS from copied work_copy if present",
        }
        # Register rollback only after each exclusive creation succeeds.
        with ExitStack() as rollback:
            dest.mkdir(parents=True, exist_ok=False)
            rollback.callback(shutil.rmtree, dest)
            for rel, src in sources.items():
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                if sha256_file(target) != hashes[rel]:
                    raise ValueError(f"hash mismatch after copy: {rel}")
            write_new_json_file(dest / "MANIFEST.json", manifest)
            with zip_path.open("xb") as archive:
                rollback.callback(zip_path.unlink)
                with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for rel in [*sources, "MANIFEST.json"]:
                        zf.write(dest / rel, arcname=rel)
            verify_root.mkdir(exist_ok=False)
            rollback.callback(shutil.rmtree, verify_root)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(verify_root)
            for rel, expected in hashes.items():
                if sha256_file(verify_root / rel) != expected:
                    raise ValueError(f"verify unpack hash mismatch: {rel}")
            rollback.pop_all()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True, "dir": dest_rel, "zip": zip_rel, "verify_dir": verify_rel,
        "files": list(sources), "manifest": manifest,
    }
