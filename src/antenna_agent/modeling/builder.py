"""Constrained ModelingPlan execution (dry-run and injectable backends)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol

from antenna_agent.modeling.families import BUILDER_OPERATIONS, family_supported
from antenna_agent.modeling.identity import verify_plan_identity
from antenna_agent.modeling.plan import validate_modeling_plan
from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import replace_owned_pointer_file, write_new_bytes, write_new_json_file


class BuildBackend(Protocol):
    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]: ...

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]: ...

    def save(self) -> dict[str, Any]: ...

    def close_owned(self) -> dict[str, Any]: ...

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]: ...

    def has_owned_resources(self) -> bool: ...


def _num_close(a: Any, b: Any, *, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _vec_close(a: Any, b: Any) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return a == b
    keys = set(a) | set(b)
    return all(_num_close(a.get(k), b.get(k)) for k in keys)


def compare_reopen_to_plan(
    plan: dict[str, Any],
    reopen: dict[str, Any],
    extension_checkers: Any = None,
) -> dict[str, Any]:
    """Strict reopen check: names alone / port count alone are insufficient."""
    errors: list[str] = []
    unknowns: list[str] = []
    objects = {str(o.get("plan_id") or o.get("object_name")): o for o in (reopen.get("objects") or [])}
    ports_by_name = {str(p.get("name")): p for p in (reopen.get("ports") or [])}
    boundaries = list(reopen.get("boundaries") or [])

    for ent in plan.get("entities") or []:
        eid = str(ent.get("id"))
        got = objects.get(eid)
        if got is None:
            errors.append(f"missing object {eid}")
            continue
        if ent.get("size") is not None:
            if got.get("size") in (None, "unknown"):
                unknowns.append(f"{eid}.size")
            elif not _vec_close(ent.get("size"), got.get("size")):
                errors.append(f"{eid}.size mismatch")
        if ent.get("origin") is not None:
            if got.get("origin") in (None, "unknown"):
                unknowns.append(f"{eid}.origin")
            elif not _vec_close(ent.get("origin"), got.get("origin")):
                errors.append(f"{eid}.origin mismatch")
        if ent.get("material") not in (None, ""):
            expected_mat = str(ent.get("material")).lower()
            got_mat = got.get("material")
            if got_mat in (None, "unknown"):
                unknowns.append(f"{eid}.material")
            elif str(got_mat).lower() != expected_mat:
                errors.append(f"{eid}.material mismatch")

    for port in plan.get("ports") or []:
        name = str(port.get("name"))
        got = ports_by_name.get(name)
        if got is None:
            errors.append(f"missing port {name}")
            continue
        if str(got.get("entity_ref") or "unknown") == "unknown":
            unknowns.append(f"port:{name}.entity_ref")
        elif str(got.get("entity_ref")) != str(port.get("entity_ref")):
            errors.append(f"port:{name}.entity_ref mismatch")
        if port.get("impedance_ohm") is not None:
            if got.get("impedance_ohm") in (None, "unknown"):
                unknowns.append(f"port:{name}.impedance_ohm")
            elif not _num_close(got.get("impedance_ohm"), port.get("impedance_ohm")):
                errors.append(f"port:{name}.impedance_ohm mismatch")
        if port.get("integration_line") is not None:
            if got.get("integration_line") in (None, "unknown"):
                unknowns.append(f"port:{name}.integration_line")
            elif got.get("integration_line") != port.get("integration_line") and not (
                isinstance(got.get("integration_line"), list)
                and isinstance(port.get("integration_line"), str)
            ):
                # Direction token vs endpoint list: require explicit match or recorded direction.
                if got.get("integration_direction") != port.get("integration_line"):
                    errors.append(f"port:{name}.integration_line mismatch")

    for boundary in plan.get("boundaries") or []:
        bid = str(boundary.get("id") or boundary.get("entity_ref"))
        match = None
        for row in boundaries:
            if str(row.get("id") or "") == bid or str(row.get("entity_ref") or "") == str(
                boundary.get("entity_ref")
            ):
                match = row
                break
            if str(row.get("name") or "") and str(row.get("type") or "") == str(boundary.get("type")):
                # Type-only match is insufficient unless entity_ref also aligns.
                if str(row.get("entity_ref") or "unknown") == str(boundary.get("entity_ref")):
                    match = row
                    break
        if match is None:
            # Accept radiation boundary recorded by entity_ref alone.
            for row in boundaries:
                if str(row.get("entity_ref")) == str(boundary.get("entity_ref")) and str(
                    row.get("type")
                ) == str(boundary.get("type")):
                    match = row
                    break
        if match is None:
            errors.append(f"missing boundary {bid}")

    if extension_checkers:
        for checker in extension_checkers:
            extra = checker(plan, reopen) or []
            errors.extend(str(item) for item in extra)

    ok = not errors and not unknowns
    return {
        "ok": ok,
        "errors": errors,
        "unknowns": unknowns,
        "partial": bool(unknowns) and not errors,
    }


class ScriptedBuildBackend:
    """Offline builder stand-in: writes a sidecar manifest, no AEDT."""

    def __init__(self) -> None:
        self.created_objects: list[dict[str, Any]] = []
        self.ports: list[dict[str, Any]] = []
        self.boundaries: list[dict[str, Any]] = []
        self.project_path: Path | None = None
        self.design_name: str | None = None
        self._owned = False
        self._saved = False

    def has_owned_resources(self) -> bool:
        return self._owned

    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        sidecar = project_path.with_suffix(project_path.suffix + ".build.json")
        for target in (project_path, sidecar):
            if target.exists() or target.is_symlink():
                raise PathSafetyError(f"refusing to overwrite existing project file: {target}")
        write_new_bytes(project_path, b"ANTENNA_AGENT_SCRIPTED_BUILD_PLACEHOLDER\n")
        write_new_json_file(
            sidecar,
            {
                "owner": "antenna_agent.scripted_build",
                "project": str(project_path),
                "design_name": design_name,
                "objects": [],
                "ports": [],
                "boundaries": [],
                "hfss_solved": False,
            },
        )
        self.project_path = project_path
        self.design_name = design_name
        self._owned = True
        return {
            "status": "created",
            "project_path": str(project_path),
            "design_name": design_name,
            "backend": "scripted",
        }

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
        name = op.get("op")
        if name not in BUILDER_OPERATIONS:
            return {"status": "unsupported", "op": name}
        entity_id = op.get("entity_id") or op.get("entity_ref")
        entities = {e["id"]: e for e in plan.get("entities") or [] if e.get("id")}
        ports = {p["name"]: p for p in plan.get("ports") or [] if p.get("name")}
        if name in {"create_box", "create_rectangle", "create_air_region"}:
            ent = entities.get(str(entity_id))
            if not ent:
                return {"status": "failed", "error": f"unknown entity {entity_id}"}
            obj = {
                "plan_id": entity_id,
                "object_name": str(entity_id),
                "type": ent.get("type"),
                "size": ent.get("size"),
                "origin": ent.get("origin"),
                "material": ent.get("material"),
            }
            self.created_objects.append(obj)
            return {"status": "applied", "object": obj}
        if name == "assign_material":
            return {
                "status": "applied",
                "entity_id": entity_id,
                "material": op.get("material"),
            }
        if name == "assign_lumped_port":
            port_name = op.get("port_name")
            plan_port = ports.get(str(port_name)) or {}
            impedance = op.get("impedance_ohm", plan_port.get("impedance_ohm"))
            direction = op.get("integration_line", plan_port.get("integration_line"))
            if impedance is None or direction is None:
                return {
                    "status": "failed",
                    "error": "lumped port requires impedance_ohm and integration_line",
                }
            port = {
                "name": port_name,
                "entity_ref": op.get("entity_ref"),
                "object_name": op.get("entity_ref"),
                "impedance_ohm": impedance,
                "integration_line": direction,
                "integration_direction": direction,
            }
            self.ports.append(port)
            return {"status": "applied", "port": port}
        if name == "assign_radiation_boundary":
            boundary = {
                "id": op.get("boundary_id"),
                "entity_ref": op.get("entity_ref"),
                "type": "Radiation",
            }
            self.boundaries.append(boundary)
            return {"status": "applied", "boundary": boundary}
        return {"status": "unsupported", "op": name}

    def save(self) -> dict[str, Any]:
        if self.project_path is None:
            return {"status": "failed", "error": "no project"}
        sidecar = self.project_path.with_suffix(self.project_path.suffix + ".build.json")
        payload = {
            "owner": "antenna_agent.scripted_build",
            "project": str(self.project_path),
            "design_name": self.design_name,
            "objects": self.created_objects,
            "ports": self.ports,
            "boundaries": self.boundaries,
            "hfss_solved": False,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if sidecar.is_symlink() or not sidecar.is_file():
            raise PathSafetyError(f"expected the original scripted project sidecar: {sidecar}")
        replace_owned_pointer_file(
            sidecar, payload, owner_key="antenna_agent.scripted_build",
            expect_identity={"project": str(self.project_path), "design_name": self.design_name},
        )
        self._saved = True
        return {"status": "saved", "project_path": str(self.project_path), "sidecar": str(sidecar)}

    def close_owned(self) -> dict[str, Any]:
        self._owned = False
        return {"status": "succeeded", "closed_owned_session": True, "errors": []}

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        sidecar = project_path.with_suffix(project_path.suffix + ".build.json")
        if not project_path.is_file() or not sidecar.is_file():
            return {
                "status": "failed",
                "error": "project or sidecar missing on reopen",
                "reopened": False,
            }
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return {
            "status": "reopened",
            "reopened": True,
            "ok": True,
            "design_name": data.get("design_name") or design_name,
            "objects": data.get("objects") or [],
            "ports": data.get("ports") or [],
            "boundaries": data.get("boundaries") or [],
            "hfss_solved": False,
            "backend": "scripted",
            "errors": [],
        }


def _safe_close(backend: Any) -> dict[str, Any]:
    try:
        return backend.close_owned()
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "errors": [f"{type(exc).__name__}: {exc}"],
        }


def resolve_build_target(workspace: Path, output_rel: str) -> Path:
    """Accept only a fresh .aedt file inside the configured workspace."""
    relative = require_workspace_relative(output_rel)
    windows_path = PureWindowsPath(relative)
    if any(
        part.rstrip(" .") != part
        or any(ch in part for ch in ':<>"|?*\0')
        or PureWindowsPath(part).is_reserved()
        for part in windows_path.parts
    ):
        raise PathSafetyError(f"invalid project path: {output_rel}")
    target = resolve_under_workspace(workspace, relative)
    if target.suffix.lower() != ".aedt":
        raise PathSafetyError("output must be .aedt")
    requested = workspace / relative
    if requested.is_symlink() or target.exists():
        raise PathSafetyError(f"refusing to overwrite existing project: {target}")
    return target


def _persist_build_reopen(
    report, *, backend, workspace, plan, run_id, output_rel, aedt_version, persist_reopen,
):
    if not (persist_reopen and report.get("reopened") and plan.get("case_id") and run_id):
        return
    from antenna_agent.delivery.reopen_evidence import persist_reopen_evidence

    reopen = report["reopen"]
    comparison = report.get("reopen_comparison") or {}
    backend_label = str(
        reopen.get("backend") or getattr(backend, "backend_name", None) or type(backend).__name__
    )
    report["reopen_evidence"] = persist_reopen_evidence(
        workspace,
        case_id=str(plan["case_id"]),
        run_id=str(run_id),
        work_copy_rel=output_rel,
        tool_result={**reopen, "ok": bool(report["ok"]), "errors": list(comparison.get("errors") or [])},
        source_tool="execute_modeling_plan",
        backend=backend_label,
        aedt_version=aedt_version,
        evidence_kind="scripted_reopen" if "scripted" in backend_label.lower() else "tool_reopen",
    )


def execute_modeling_plan(
    plan: dict[str, Any],
    *,
    backend: BuildBackend,
    workspace: Path,
    output_rel: str,
    dry_run: bool = False,
    expected_config_hash: str | None = None,
    expected_plan_hash: str | None = None,
    run_id: str | None = None,
    aedt_version: str | None = None,
    persist_reopen: bool = True,
) -> dict[str, Any]:
    """Validate then optionally build. Never solves. Never overwrites existing outputs."""
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "case_id": plan.get("case_id"),
        "run_id": run_id,
        "family_id": plan.get("family_id"),
        "structure_valid": False,
        "information_complete": False,
        "supported_by_builder": False,
        "geometry_created": False,
        "saved": False,
        "operations": [],
        "reopened": False,
        "hfss_solved": False,
        "ok": False,
        "object_map": [],
        "port_map": [],
        "release": {"status": "not_attempted"},
    }
    family = plan.get("family_id")
    if family and not family_supported(str(family)):
        report["error"] = {"type": "unsupported_family", "message": str(family)}
        report["unsupported"] = True
        return report

    identity = verify_plan_identity(
        plan,
        expected_config_hash=expected_config_hash,
        expected_plan_hash=expected_plan_hash,
    )
    report["plan_identity"] = identity
    if not identity["ok"]:
        report["error"] = {
            "type": "plan_identity_mismatch",
            "message": "plan content digest failed; refuse execution",
            "errors": identity["errors"],
        }
        return report
    if plan.get("paper_explicit") is True and plan.get("source_kind") == "engineering_demo_config":
        report["error"] = {
            "type": "false_paper_claim",
            "message": "engineering demo must not claim paper_explicit",
        }
        return report

    validation = validate_modeling_plan(plan)
    ops = list(plan.get("operations") or [])
    unsupported = [op.get("op") for op in ops if op.get("op") not in BUILDER_OPERATIONS]
    validation["supported_by_builder"] = not unsupported and bool(ops)
    validation["unsupported_operations"] = unsupported
    validation["executable"] = bool(
        validation.get("structure_valid")
        and validation.get("information_complete")
        and validation.get("supported_by_builder")
    )
    if (
        plan.get("partial_structure")
        and plan.get("acknowledge_partial_patch") is True
        and validation.get("structure_valid")
        and validation.get("supported_by_builder")
    ):
        # Partial patch may execute builder ops while reproduction_complete stays false.
        validation["executable"] = True
        validation["partial_ok"] = True
        validation["reproduction_complete"] = False
    if validation.get("extensions_pending"):
        validation["executable"] = False
        validation["extensions_not_executed"] = list(validation.get("extensions_pending") or [])
    report["validation"] = validation
    report["structure_valid"] = bool(validation.get("structure_valid"))
    report["information_complete"] = bool(validation.get("information_complete"))
    report["supported_by_builder"] = bool(validation.get("supported_by_builder"))
    report["reproduction_complete"] = bool(plan.get("reproduction_complete") is True)
    report["partial_structure"] = bool(plan.get("partial_structure"))
    if not validation.get("executable"):
        report["error"] = {
            "type": "plan_not_executable",
            "message": "structure/info/builder gates failed",
            "errors": validation.get("errors"),
            "warnings": validation.get("warnings"),
            "unsupported_operations": unsupported,
        }
        return report

    if dry_run:
        report["ok"] = True
        report["note"] = "dry-run only; no geometry created"
        return report

    design_name = str(plan.get("design_name") or "Design1")
    try:
        out_path = resolve_build_target(workspace, output_rel)
        if getattr(backend, "executes_plan_at_once", False):
            report.update(backend.execute_plan(plan=plan, project_path=out_path, design_name=design_name))
            report["output_rel"] = output_rel.replace("\\", "/")
            report["hfss_solved"] = False
            _persist_build_reopen(
                report, backend=backend, workspace=workspace, plan=plan, run_id=run_id,
                output_rel=report["output_rel"], aedt_version=aedt_version, persist_reopen=persist_reopen,
            )
            return report
        created = backend.create_project(project_path=out_path, design_name=design_name)
        report["project"] = created
        if created.get("status") not in {"created", "ok"}:
            report["ok"] = False
            report["partial"] = True
            report["error"] = {
                "type": "create_failed",
                "message": str(created.get("error") or created.get("status")),
                "result": created,
            }
            if created.get("state") == "unknown":
                report["state"] = "unknown"
            report["hfss_solved"] = False
            report["output_rel"] = output_rel.replace("\\", "/")
            return report
        object_map: list[dict[str, Any]] = []
        port_map: list[dict[str, Any]] = []
        for index, op in enumerate(ops):
            try:
                outcome = backend.apply_operation(op, plan)
            except Exception as exc:  # noqa: BLE001 — keep the failing operation and successful prefix
                outcome = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            result = {
                **outcome, "index": index, "op": op.get("op"),
                "action_id": f"op-{index}-{op.get('op')}",
            }
            report["operations"].append(result)
            if result.get("status") not in {"applied", "succeeded"}:
                report["error"] = {"type": "operation_failed", "op": op, "result": result}
                report["failed_op"] = op.get("op")
                report["failed_op_index"] = index
                report["partial"] = True
                report["object_map"] = object_map
                report["port_map"] = port_map
                break
            if "object" in result:
                object_map.append(result["object"])
            if "port" in result:
                port_map.append(result["port"])
        else:
            report["geometry_created"] = True
            report["object_map"] = object_map
            report["port_map"] = port_map
            save_result = backend.save()
            report["save"] = save_result
            report["saved"] = save_result.get("status") == "saved"
            if not report["saved"]:
                report["partial"] = True
                report["error"] = {"type": "save_failed", "message": str(save_result)}
            else:
                report["release_after_save"] = _safe_close(backend)
                if report["release_after_save"].get("status") != "succeeded":
                    report["ok"] = False
                    report["partial"] = True
                    report["error"] = {
                        "type": "release_after_save_failed",
                        "message": "create-session release failed; refuse reopen",
                        "release": report["release_after_save"],
                    }
                else:
                    reopen = backend.reopen_and_enumerate(
                        project_path=out_path, design_name=design_name
                    )
                    report["reopen"] = reopen
                    report["reopened"] = bool(reopen.get("reopened"))
                    if reopen.get("release") and reopen["release"].get("status") != "succeeded":
                        report["ok"] = False
                        report["error"] = {
                            "type": "reopen_release_failed",
                            "message": "reopen session release failed",
                            "release": reopen.get("release"),
                        }
                    else:
                        comparison = compare_reopen_to_plan(plan, reopen)
                        report["reopen_comparison"] = comparison
                        report["object_map"] = reopen.get("objects") or object_map
                        report["port_map"] = reopen.get("ports") or port_map
                        report["missing_objects_on_reopen"] = [
                            e for e in comparison.get("errors") or [] if e.startswith("missing object")
                        ]
                        if comparison.get("unknowns"):
                            report["partial"] = True
                        report["ok"] = (
                            report["geometry_created"]
                            and report["saved"]
                            and report["reopened"]
                            and bool(comparison.get("ok"))
                        )
                        if not report["ok"] and "error" not in report:
                            report["error"] = {
                                "type": "reopen_mismatch",
                                "message": "reopened geometry/ports/boundaries do not match plan",
                                "comparison": comparison,
                            }
                        _persist_build_reopen(
                            report, backend=backend, workspace=workspace, plan=plan, run_id=run_id,
                            output_rel=output_rel.replace("\\", "/"), aedt_version=aedt_version,
                            persist_reopen=persist_reopen,
                        )
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["partial"] = True
    finally:
        if getattr(backend, "has_owned_resources", lambda: False)():
            report["release"] = _safe_close(backend)
            if report["release"].get("status") != "succeeded":
                report["ok"] = False
                if "error" not in report:
                    report["error"] = {
                        "type": "release_failed",
                        "message": "owned session release failed",
                        "release": report["release"],
                    }
    report["created_objects"] = list(getattr(backend, "created_objects", ()) or ())
    report["hfss_solved"] = False
    report["output_rel"] = output_rel.replace("\\", "/")
    return report
