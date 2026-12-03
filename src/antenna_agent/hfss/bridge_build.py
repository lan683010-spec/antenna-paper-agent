"""Main-process build backend that sends one ModelingPlan across the HFSS bridge.

The worker reuses LiveBuildBackend / ScriptedBuildBackend. This class only
caches that single response and replays it to ``execute_modeling_plan``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace


class BridgeBuildBackend:
    """One ``build_project`` round-trip, then local reads of the cached result."""

    executes_plan_at_once = True
    backend_name = "bridge"

    def __init__(
        self,
        *,
        bridge_python: str | Path,
        workspace: Path,
        plan: dict[str, Any],
        project_rel: str,
        design_name: str | None = None,
        backend_mode: str = "scripted",
        aedt_version: str | None = None,
        expected_executable: str | None = None,
        student_version: bool = False,
        non_graphical: bool = True,
        path_alias: dict[str, Any] | None = None,
        bridge_runner: Any = None,
        timeout_seconds: float | None = None,
        deadline_unix: float | None = None,
        skip_preflight: bool = False,
        enforce_approval: bool = False,
    ) -> None:
        self.bridge_python = Path(bridge_python)
        self.workspace = Path(workspace).resolve()
        self.plan = plan
        self.project_rel = project_rel
        self.design_name = design_name or str(plan.get("design_name") or "")
        self.backend_mode = backend_mode
        self.aedt_version = aedt_version
        self.expected_executable = expected_executable
        self.student_version = student_version
        self.non_graphical = non_graphical
        self.path_alias = path_alias
        self.bridge_runner = bridge_runner
        self.timeout_seconds = timeout_seconds
        self.deadline_unix = deadline_unix
        self.skip_preflight = skip_preflight
        self.enforce_approval = backend_mode == "live" or enforce_approval
        self._bridge: dict[str, Any] | None = None
        self._result: dict[str, Any] = {}
        self._operations: list[dict[str, Any]] = []
        self._cursor = 0
        self.created_objects: list[dict[str, Any]] = []

    def _run_once(self) -> dict[str, Any]:
        if self._bridge is not None:
            return self._bridge
        payload = {
            "workspace": str(self.workspace),
            "plan": self.plan,
            "project_rel": self.project_rel,
            "design_name": self.design_name,
            "backend_mode": self.backend_mode,
            "aedt_version": self.aedt_version,
            "expected_executable": self.expected_executable,
            "student_version": self.student_version,
            "non_graphical": self.non_graphical,
            "path_alias": self.path_alias,
            "deadline_unix": self.deadline_unix,
            "skip_preflight": self.skip_preflight,
            "enforce_approval": self.enforce_approval,
        }
        if self.enforce_approval:
            payload["content_hash"] = self.plan.get("plan_hash")
        if self.bridge_runner is not None:
            bridge = self.bridge_runner(operation="build_project", payload=payload)
        else:
            from antenna_agent.hfss.bridge import run_bridge

            kwargs: dict[str, Any] = {
                "bridge_python": self.bridge_python,
                "operation": "build_project",
                "payload": payload,
            }
            if self.timeout_seconds is not None:
                kwargs["timeout_seconds"] = self.timeout_seconds
            bridge = run_bridge(**kwargs)
        self._bridge = bridge
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else {}
        self._result = result
        self._operations = list(result.get("operations") or [])
        self.created_objects = list(result.get("created_objects") or [])
        return bridge

    def execute_plan(
        self, *, plan: dict[str, Any], project_path: Path, design_name: str,
    ) -> dict[str, Any]:
        """Return the worker's actual build report, without replaying the geometry."""
        if (
            plan != self.plan
            or resolve_under_workspace(self.workspace, self.project_rel) != project_path
            or design_name != (self.design_name or "Design1")
        ):
            raise PathSafetyError("bridge project, plan or design differs from the validated build")
        self.design_name = design_name
        bridge = self._run_once()
        result = self._result
        details = {
            "bridge_status": bridge.get("status"),
            "pid": result.get("pid") or bridge.get("pid"),
            "worker_pid": result.get("worker_pid") or bridge.get("worker_pid"),
            "aedt_pid": result.get("aedt_pid") or bridge.get("aedt_pid"),
            "retried": False,
            "aedt_release": bridge.get("aedt_release") or {"status": "unknown"},
        }
        if bridge.get("status") == "timeout" or bridge.get("state") == "unknown":
            return {
                **details, "ok": False, "state": "unknown", "partial": True,
                "error": {"type": "bridge_outcome_unknown", "message": "bridge build requires reconciliation"},
            }
        if bridge.get("contract_ok") is not True:
            return {
                **details, "ok": False, "partial": True,
                "error": {
                    "type": "bridge_contract_failed",
                    "message": bridge.get("error") or "build worker returned an invalid result",
                    "errors": bridge.get("contract_errors") or bridge.get("missing_fields") or [],
                },
            }
        # Reject mismatched reports even when they are valid protocol objects.
        operations = result["operations"]
        expected_ops = self.plan.get("operations") or []
        prefix_matches = len(operations) <= len(expected_ops) and all(
            row.get("index") == i and row.get("op") == expected_ops[i].get("op")
            for i, row in enumerate(operations)
        )
        if not prefix_matches or (
            bridge.get("status") == "ok"
            and (result.get("project_path") != str(project_path) or len(operations) != len(expected_ops))
        ):
            return {
                **details, "ok": False, "state": "unknown", "partial": True,
                "error": {"type": "bridge_contract_failed", "message": "worker report does not match the requested project or operation sequence"},
            }
        report = {**result["build_report"], **details}
        report["ok"] = bridge.get("status") == "ok" and bridge.get("business_ok") is True
        for key in ("error_type", "approval", "hint"):
            if key in result:
                report[key] = result[key]
        if result.get("failed_op") is not None:
            report["failed_op"] = result["failed_op"]
            report["failed_op_index"] = result.get("failed_op_index")
        if not report["ok"] and not report.get("error"):
            report["error"] = {
                "type": "path_refused" if bridge.get("status") == "refused" else "bridge_build_failed",
                "message": result.get("error") or "build_project failed",
            }
        return report

    def create_project(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        report = self.execute_plan(plan=self.plan, project_path=project_path, design_name=design_name)
        if report.get("project"):
            return dict(report["project"])
        return {
            "status": "failed", "state": report.get("state"), "pid": report.get("pid"),
            "error": (report.get("error") or {}).get("message"),
        }

    def apply_operation(self, op: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
        if plan == self.plan and self._cursor < len(self._operations):
            expected = (self.plan.get("operations") or [])[self._cursor]
            if op == expected:
                row = dict(self._operations[self._cursor])
                self._cursor += 1
                return row
        return {"status": "failed", "op": op.get("op"), "error": "no matching cached bridge operation"}

    def save(self) -> dict[str, Any]:
        return dict((self._result.get("build_report") or {}).get("save") or {"status": "failed"})

    def close_owned(self) -> dict[str, Any]:
        report = self._result.get("build_report") or {}
        return dict(report.get("release_after_save") or report.get("release") or {"status": "unknown"})

    def has_owned_resources(self) -> bool:
        # Only the worker owns a desktop. The main process never closes it.
        return False

    def reopen_and_enumerate(self, *, project_path: Path, design_name: str) -> dict[str, Any]:
        if (
            resolve_under_workspace(self.workspace, self.project_rel) != project_path
            or self.design_name != design_name
        ):
            raise PathSafetyError("reopen request differs from the bridge build target")
        return dict(
            (self._result.get("build_report") or {}).get("reopen")
            or {"status": "failed", "reopened": False, "errors": ["no worker reopen evidence"]}
        )
