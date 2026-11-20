"""Read-only HFSS orchestration: open work copy only; never Analyze/update."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from antenna_agent.hfss.copy_guard import sha256_file, verify_paths_distinct
from antenna_agent.paths import PathSafetyError


class HfssBackend(Protocol):
    def open_project(self, *, work_copy: str, design_name: str, non_graphical: bool) -> dict[str, Any]: ...
    def read_variables(self) -> dict[str, Any]: ...
    def read_ports_and_boundaries(self) -> tuple[dict[str, Any], dict[str, Any]]: ...
    def read_setups(self) -> dict[str, Any]: ...
    def close_owned(self) -> dict[str, Any]: ...
    def has_owned_resources(self) -> bool: ...


def _backend_has_owned(backend: Any) -> bool:
    checker = getattr(backend, "has_owned_resources", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001
            return True  # unknown ownership after checker failure → attempt release path
    # Fallback: treat opened/owned flags as cleanup signals.
    if bool(getattr(backend, "opened", False)):
        return True
    if bool(getattr(backend, "_owned", False)) and getattr(backend, "_desktop", None) is not None:
        return True
    return False


def _empty_report(*, design_name: str, source: str, work_copy: str) -> dict[str, Any]:
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_type": "hfss_readonly_work_copy",
        "requested_design": design_name,
        "source_project": source,
        "work_copy": work_copy,
        "hfss_opened": False,
        "hfss_solved": False,
        "read_executed": False,
        "read_completed": False,
        "ok": False,
        "session": {"status": "not_attempted"},
        "design": {"status": "not_attempted"},
        "variables": {"status": "not_attempted"},
        "ports": {"status": "not_attempted"},
        "boundaries": {"status": "not_attempted"},
        "entities": {"status": "not_read", "note": "entity/material geometry not read in this adapter"},
        "materials": {"status": "not_read"},
        "setups": {"status": "not_attempted"},
        "release": {"status": "not_attempted"},
        "solve_authorized": False,
        "geometry_equivalence_verified": False,
        "note": (
            "Read-only adapter: no Analyze, no parameter/port/setup updates, "
            "no global process kill, no foreign session close. "
            "Successful open ≠ no partial resources; release failure ≠ drop report."
        ),
    }


def _safe_close(backend: Any) -> dict[str, Any]:
    """Always return a structured release record; never let close exceptions escape."""
    try:
        release = backend.close_owned()
        if not isinstance(release, dict):
            return {
                "status": "failed",
                "project_closed": False,
                "closed_owned_session": None,
                "errors": [f"close_owned returned non-dict: {type(release).__name__}"],
            }
        return release
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "project_closed": False,
            "closed_owned_session": None,
            "exception_type": type(exc).__name__,
            "errors": [f"close_owned raised {type(exc).__name__}: {exc}"],
        }


class ReadOnlyHfssAdapter:
    def __init__(self, backend: HfssBackend) -> None:
        self.backend = backend

    def read(
        self,
        *,
        source: Path,
        work_copy: Path,
        design_name: str,
        non_graphical: bool = True,
        expected_source_sha256: str | None = None,
    ) -> dict[str, Any]:
        report = _empty_report(
            design_name=design_name, source=str(source), work_copy=str(work_copy)
        )
        report["non_graphical"] = bool(non_graphical)
        try:
            verify_paths_distinct(source, work_copy)
            if Path(str(work_copy) + ".lock").exists():
                raise PathSafetyError("work copy is locked; refuse open")
            src_hash = sha256_file(source)
            copy_hash = sha256_file(work_copy)
            report["source_sha256"] = src_hash
            report["work_copy_sha256"] = copy_hash
            if src_hash is None or copy_hash is None:
                raise FileNotFoundError("source or work copy missing for hash check")
            if expected_source_sha256 and src_hash.lower() != expected_source_sha256.lower():
                raise PathSafetyError("source sha256 does not match expected inventory hash")
            if src_hash != copy_hash:
                raise PathSafetyError("work copy hash differs from source before open")
        except Exception as exc:  # noqa: BLE001
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
            report["stage"] = "precheck"
            return report

        try:
            session = self.backend.open_project(
                work_copy=str(work_copy),
                design_name=design_name,
                non_graphical=non_graphical,
            )
            report["hfss_opened"] = True
            report["session"] = {
                "status": "connected",
                "owned_by_this_read": bool(session.get("owned_by_this_read")),
                "aedt_version": session.get("aedt_version"),
                "non_graphical": non_graphical,
                "pid": session.get("pid"),
                "stages": session.get("stages"),
            }
            if not session.get("owned_by_this_read", True):
                raise RuntimeError("backend session is not owned by this read; refuse")
            report["design"] = {
                "status": "selected",
                "design_list": session.get("design_list"),
                "actual_design_name": session.get("actual_design_name"),
                "project_file": session.get("project_file"),
            }
            report["variables"] = self.backend.read_variables()
            ports, boundaries = self.backend.read_ports_and_boundaries()
            report["ports"], report["boundaries"] = ports, boundaries
            report["setups"] = self.backend.read_setups()
            # Entities/materials may be unsupported; never invent empty-as-none.
            entities_reader = getattr(self.backend, "read_entities", None)
            materials_reader = getattr(self.backend, "read_materials", None)
            if callable(entities_reader):
                report["entities"] = entities_reader()
            else:
                report["entities"] = {
                    "status": "not_read",
                    "note": "backend does not expose entity geometry reader",
                }
            if callable(materials_reader):
                report["materials"] = materials_reader()
            else:
                report["materials"] = {
                    "status": "not_read",
                    "note": "backend does not expose materials reader",
                }
            report["read_executed"] = True
            report["read_completed"] = all(
                report[k].get("status") in {"read", "empty", "partial"}
                for k in ("variables", "ports", "boundaries", "setups")
            )
            report["ok"] = bool(report["read_completed"])
            if any(report[k].get("status") == "partial" for k in ("variables", "ports", "boundaries", "setups")):
                report["ok"] = False
                report["note_partial"] = "one or more sections read only partially"
        except Exception as exc:  # noqa: BLE001
            report["ok"] = False
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
            # If backend created Desktop/project before failing, record partial open facts.
            stages = getattr(self.backend, "session_stages", None)
            if callable(stages):
                try:
                    report["session"] = {
                        "status": "partial",
                        "stages": stages(),
                        "owned_resources": _backend_has_owned(self.backend),
                    }
                except Exception:  # noqa: BLE001
                    report["session"] = {"status": "partial", "stages": "unknown"}
            if _backend_has_owned(self.backend):
                report["hfss_opened"] = True
                report["partial_open"] = True
        finally:
            # Cleanup is based on owned resources, not only on successful open_project return.
            if _backend_has_owned(self.backend):
                release = _safe_close(self.backend)
                report["release"] = release
                if release.get("status") != "succeeded":
                    report["ok"] = False
            elif report.get("release", {}).get("status") == "not_attempted":
                # Explicit: no owned resources detected.
                report["release"] = {
                    "status": "not_attempted",
                    "reason": "no_owned_resources_detected",
                }
            # Post-read integrity: original and copy must remain unchanged.
            after_src = sha256_file(source)
            after_copy = sha256_file(work_copy)
            report["source_sha256_after"] = after_src
            report["work_copy_sha256_after"] = after_copy
            report["source_unchanged"] = after_src is not None and after_src == report.get(
                "source_sha256"
            )
            report["work_copy_unchanged"] = after_copy is not None and after_copy == report.get(
                "work_copy_sha256"
            )
            if not report["source_unchanged"] or not report["work_copy_unchanged"]:
                report["ok"] = False
                report.setdefault("errors", []).append(
                    "hash changed after read; possible unintended write"
                )
        report["hfss_solved"] = False
        report["solve_authorized"] = False
        report["geometry_equivalence_verified"] = False
        return report


def read_project_readonly(
    *,
    backend: HfssBackend,
    source: Path,
    work_copy: Path,
    design_name: str,
    non_graphical: bool = True,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    return ReadOnlyHfssAdapter(backend).read(
        source=source,
        work_copy=work_copy,
        design_name=design_name,
        non_graphical=non_graphical,
        expected_source_sha256=expected_source_sha256,
    )
