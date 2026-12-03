"""Live HFSS solve adapter — bridge-wired; Analyze gated by program policy."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Callable

from antenna_agent.solve.policy import SolvePolicy, authorize_live_submit, default_batch_policy

BridgeRunner = Callable[..., dict[str, Any]]


class LiveSolveAdapter:
    """Controlled live path with prepare/validate/submit/query/export/cancel.

    Readonly precheck does **not** require ``solve_authorized``. Analyze remains
    independently gated by program policy + spec flag.
    """

    ALLOW_LIVE_EXECUTE_ENV = "ANTENNA_AGENT_ALLOW_LIVE_SOLVE"  # documented; insufficient alone

    def __init__(
        self,
        *,
        bridge_python: str | Path | None = None,
        hfss_config: dict[str, Any] | str | Path | None = None,
        expected_executable: str | Path | None = None,
        path_alias: dict[str, str] | None = None,
        bridge_runner: BridgeRunner | None = None,
        policy: SolvePolicy | dict[str, Any] | None = None,
        workspace: Path | None = None,
    ) -> None:
        if isinstance(hfss_config, (Path, str)):
            from antenna_agent.hfss.config import load_hfss_config

            hfss_config = load_hfss_config(Path(hfss_config))
        config = hfss_config or {}
        self.expected_executable = expected_executable or config.get("expected_executable")
        self.path_alias = path_alias if path_alias is not None else config.get("path_alias")
        bridge_python = bridge_python or config.get("bridge_python")
        self.bridge_python = Path(bridge_python) if bridge_python else None
        self.bridge_runner = bridge_runner
        self.policy = (
            policy
            if isinstance(policy, SolvePolicy)
            else (SolvePolicy(**policy) if policy else default_batch_policy())
        )
        self.workspace = workspace
        self.analyze_calls = 0
        self.bridge_calls: list[str] = []

    def _session_fields(self, spec, *, expected_executable=None):
        config = spec.get("hfss_config") or {}
        if isinstance(config, (str, Path)):
            from antenna_agent.hfss.config import load_hfss_config

            config = load_hfss_config(Path(config))
        return {
            **({"workspace": str(self.workspace)} if self.workspace else {}),
            "expected_executable": str(expected_executable or self.expected_executable
                                       or spec.get("expected_executable") or config.get("expected_executable") or ""),
            "path_alias": self.path_alias if self.path_alias is not None else spec.get("path_alias", config.get("path_alias")),
        }

    def _budgeted_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Both the worker and transport honor the tighter policy/request limit."""
        out = dict(payload)
        for name in ("max_wall_time_minutes", "deadline_unix"):
            policy_value = getattr(self.policy, name)
            request_value = payload.get(name)
            valid = []
            for value in (policy_value, request_value):
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(number) and (name == "deadline_unix" or number > 0):
                    valid.append(number)
            if valid:
                out[name] = min(valid)
            elif policy_value is not None:
                out[name] = policy_value
        return out

    def _bridge_timeout_seconds(
        self,
        operation: str | dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> float:
        from antenna_agent.hfss.bridge import bridge_timeout_seconds

        if isinstance(operation, dict) and payload is None:
            payload, operation = operation, None
        budget = self._budgeted_payload(payload or {})
        return bridge_timeout_seconds(
            str(operation or budget.get("operation") or ""),
            max_wall_time_minutes=budget.get("max_wall_time_minutes"),
            deadline_unix=budget.get("deadline_unix"),
        )

    def _run_bridge(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.bridge_calls.append(operation)
        payload = self._budgeted_payload(payload)
        timeout = self._bridge_timeout_seconds(operation, payload)
        kwargs = {"operation": operation, "payload": payload, "timeout_seconds": timeout}
        if self.bridge_runner is not None:
            try:
                inspect.signature(self.bridge_runner).bind(**kwargs)
            except (TypeError, ValueError):
                # Decide compatibility before invoking the runner, including for side-effecting calls.
                kwargs.pop("timeout_seconds")
            result = self.bridge_runner(**kwargs)
        elif self.bridge_python is None:
            result = {
                "status": "failed",
                "error": "bridge_python not configured",
                "hfss_solved": False,
                "solve_authorized": False,
            }
        else:
            from antenna_agent.hfss.bridge import run_bridge

            result = run_bridge(bridge_python=self.bridge_python, **kwargs)
        if result.get("contract_ok") is False and result.get("status") != "timeout":
            return {**result, "status": "failed", "result": {"ok": False, "state": "unknown",
                    "errors": result.get("contract_errors") or ["invalid bridge response"]},
                    "timeout_seconds": timeout}
        return {**result, "timeout_seconds": timeout}

    def validate_schema(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Field/path schema for readonly or submit — never claims model_verified."""
        errors: list[str] = []
        if spec.get("mode") != "live":
            errors.append(f"LiveSolveAdapter requires mode=live, got {spec.get('mode')!r}")
        if not spec.get("design_name"):
            errors.append("design_name required; will not create default design")
        if not spec.get("setup_name"):
            errors.append("setup_name required; will not create default setup")
        if not spec.get("work_copy_rel"):
            errors.append("work_copy_rel required for live solve")
        if not spec.get("aedt_version"):
            errors.append("aedt_version required for live solve")
        return {
            "ok": not errors,
            "errors": errors,
            "schema_ok": not errors,
            "paths_ok": None,
            "model_verified": False,
            "setup_verified": False,
            "analyze_authorized": False,
            "layer": "schema_only",
            "note": "schema_ok is not project readiness",
        }

    def validate_ready(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Submit readiness: schema + Analyze authorization flags (not readonly)."""
        base = self.validate_schema(spec)
        errors = list(base.get("errors") or [])
        if not spec.get("solve_authorized"):
            errors.append("live solve_authorized is false; refuse Analyze")
        if not self.policy.allow_live_analyze and not self.policy.allow_readonly_precheck:
            errors.append("policy denies both readonly precheck and live analyze")
        return {
            "ok": not errors,
            "errors": errors,
            "schema_ok": base.get("schema_ok"),
            "model_verified": False,
            "setup_verified": False,
            "analyze_authorized": bool(
                spec.get("solve_authorized") and self.policy.allow_live_analyze
            ),
            "policy": self.policy.to_dict(),
            "analyze_permitted": False,
            "layer": "submit_gate",
        }

    def validate_solve_ready(
        self,
        spec: dict[str, Any],
        *,
        source: str | None = None,
        expected_executable: str | None = None,
        run_bridge_precheck: bool = True,
    ) -> dict[str, Any]:
        """Readonly precheck — does **not** require solve_authorized. Never Analyze."""
        schema = self.validate_schema(spec)
        out: dict[str, Any] = {
            "ok": False,
            "errors": list(schema.get("errors") or []),
            "precheck": None,
            "analyze_called": False,
            "hfss_solved": False,
            "schema_ok": schema.get("schema_ok"),
            "paths_ok": False,
            "model_verified": False,
            "setup_verified": False,
            "analyze_authorized": False,
            "layer": "readonly_precheck",
            "policy": self.policy.to_dict(),
        }
        if schema.get("errors"):
            out["layer"] = "schema_only"
            return out
        if not self.policy.allow_readonly_precheck:
            out["errors"].append("policy.allow_readonly_precheck is false")
            return out
        if not run_bridge_precheck:
            out["ok"] = False
            out["note"] = (
                "schema_ok only; bridge precheck skipped — not project readiness"
            )
            out["layer"] = "schema_only"
            return out

        work = spec.get("work_copy_rel")
        if self.workspace is not None and work:
            from antenna_agent.paths import resolve_under_workspace

            work_path = resolve_under_workspace(self.workspace, str(work))
        else:
            work_path = Path(str(work)) if work else None
        paths_ok = bool(work_path and work_path.is_file())
        out["paths_ok"] = paths_ok
        if not paths_ok:
            out["errors"].append(f"work_copy missing or not a file: {work}")
            return out

        payload = {
            "source": source or str(work_path),
            "work_copy": str(work_path),
            "design_name": spec.get("design_name"),
            "aedt_version": spec.get("aedt_version"),
            **self._session_fields(spec, expected_executable=expected_executable),
            "setup_name": spec.get("setup_name"),
            "sweep_name": spec.get("sweep_name"),
            "non_graphical": True,
            "solve_authorized": False,
        }
        try:
            from antenna_agent.hfss.bridge import ALLOWED_OPS

            op = (
                "validate_solve_ready"
                if "validate_solve_ready" in ALLOWED_OPS
                else "read_readonly"
            )
        except Exception:  # noqa: BLE001
            op = "read_readonly"
        bridge = self._run_bridge(op, payload)
        out["precheck"] = bridge
        out["analyze_called"] = False
        out["hfss_solved"] = bool(bridge.get("hfss_solved"))
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else bridge
        out["model_verified"] = bool(result.get("model_verified"))
        out["setup_verified"] = bool(result.get("setup_verified"))
        # business_ok alone from path-schema worker is insufficient.
        if (
            bridge.get("status") == "ok"
            and out["model_verified"]
            and out["setup_verified"]
            and not bridge.get("hfss_solved")
        ):
            out["ok"] = True
        else:
            err = (
                result.get("error")
                or bridge.get("error")
                or bridge.get("stderr_redacted")
                or f"bridge status={bridge.get('status')!r} "
                f"model_verified={out['model_verified']} setup_verified={out['setup_verified']}"
            )
            out["errors"].append(str(err))
            out["blocked_reasons"] = list(out["errors"])
        return out

    def submit(
        self,
        spec: dict[str, Any],
        *,
        action_id: str,
        run_bundle: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ready = self.validate_ready(spec)
        if not ready["ok"]:
            return {
                "ok": False,
                "state": "failed",
                "errors": ready["errors"],
                "solve_authorized": False,
                "analyze_called": False,
            }
        auth = authorize_live_submit(
            spec=spec, policy=self.policy, run_bundle=run_bundle
        )
        if not auth["ok"]:
            return {
                "ok": False,
                "state": "failed",
                "errors": auth["errors"],
                "solve_authorized": False,
                "analyze_called": False,
                "policy": auth["policy"],
                "action_id": action_id,
            }
        # Program policy + spec authorized → call bridge. Default policy keeps this off.
        self.analyze_calls += 1
        work_abs = None
        approval_identity = {}
        if self.workspace is not None and spec.get("work_copy_rel"):
            from antenna_agent.hfss.request_identity import solve_content_hash
            from antenna_agent.paths import resolve_under_workspace

            work = resolve_under_workspace(self.workspace, str(spec["work_copy_rel"]))
            work_abs = str(work)
            approval_identity = {
                "workspace": str(self.workspace), "target_rel": spec["work_copy_rel"],
                "content_hash": (
                    solve_content_hash(work, spec["design_name"], spec["setup_name"])
                    if work.is_file() else None
                ),
            }
        bridge = self._run_bridge(
            "submit_analyze",
            {
                **self._session_fields(spec),
                **approval_identity,
                "action_id": action_id,
                "design_name": spec.get("design_name"),
                "setup_name": spec.get("setup_name"),
                "aedt_version": spec.get("aedt_version"),
                "work_copy_rel": spec.get("work_copy_rel"),
                "work_copy": work_abs,
                "work_copy_sha256": spec.get("work_copy_sha256"),
                "solve_authorized": True,
                "policy_allow_live_analyze": True,
                "max_solve_attempts": self.policy.max_solve_attempts,
                "run_budget_remaining": getattr(self.policy, "run_budget_remaining", None)
                or spec.get("run_budget_remaining"),
                "max_wall_time_minutes": spec.get("max_wall_time_minutes"),
                "max_cores": getattr(self.policy, "max_cores", None) or spec.get("max_cores"),
                "deadline_unix": spec.get("deadline_unix"),
                # cumulative comes from trusted job ledger in worker — payload is a hint only
                "cumulative_analyze_count": spec.get("cumulative_analyze_count"),
                "execute_analyze": bool(spec.get("execute_analyze", True)),
                "non_graphical": bool(spec.get("non_graphical", True)),
                "frequencies_ghz": spec.get("frequencies_ghz"),
                "port_order": spec.get("port_order"),
            },
        )
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else bridge
        analyze_called = bool(result.get("analyze_called") or bridge.get("analyze_called"))
        state = str(result.get("state") or bridge.get("state") or "failed")
        if bridge.get("status") == "timeout":
            # Bridge hit policy deadline — do not assume success; retain unknown for reconcile.
            state = "unknown"
            analyze_called = True
        ok = bool(result.get("ok") or bridge.get("status") == "ok") and state in {
            "running",
            "succeeded",
        }
        return {
            "ok": ok,
            "state": state if ok or state == "unknown" else "failed",
            "errors": list(
                filter(
                    None,
                    [
                        result.get("error"),
                        bridge.get("error"),
                        *(result.get("errors") or []),
                        "bridge_timeout" if bridge.get("status") == "timeout" else None,
                    ],
                )
            ),
            "solve_authorized": True,
            "analyze_called": analyze_called,
            "analyze_permitted": True,
            "action_id": action_id,
            "external_job_id": result.get("external_job_id") or bridge.get("external_job_id"),
            "hfss_solved": bool(result.get("hfss_solved") or bridge.get("hfss_solved")),
            "policy": auth["policy"],
            "bridge": bridge,
            "bridge_timeout_seconds": bridge["timeout_seconds"],
        }

    def poll(self, spec: dict[str, Any], *, external_job_id: str | None) -> dict[str, Any]:
        if not external_job_id:
            return {
                "ok": False,
                "state": "unknown",
                "errors": ["missing external_job_id; reconcile required"],
                "external_job_id": external_job_id,
            }
        work_abs = None
        if self.workspace is not None and spec.get("work_copy_rel"):
            from antenna_agent.paths import resolve_under_workspace

            work_abs = str(resolve_under_workspace(self.workspace, str(spec["work_copy_rel"])))
        elif spec.get("work_copy"):
            work_abs = str(spec.get("work_copy"))
        bridge = self._run_bridge(
            "query_solve_status",
            {
                "max_wall_time_minutes": spec.get("max_wall_time_minutes"),
                "deadline_unix": spec.get("deadline_unix"),
                "external_job_id": external_job_id,
                "design_name": spec.get("design_name"),
                "setup_name": spec.get("setup_name"),
                "aedt_version": spec.get("aedt_version"),
                "work_copy_rel": spec.get("work_copy_rel"),
                "work_copy": work_abs,
                **self._session_fields(spec),
            },
        )
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else bridge
        state = str(result.get("state") or bridge.get("state") or "unknown")
        return {
            "ok": state == "succeeded",
            "state": state,
            "errors": list(
                filter(None, [result.get("error"), bridge.get("error"), *(result.get("errors") or [])])
            ),
            "external_job_id": external_job_id,
            "convergence": result.get("convergence"),
            "bridge": bridge,
            "analyze_called": bool(result.get("analyze_called")),
            "hfss_solved": bool(result.get("hfss_solved")),
        }

    def export_sparams(self, spec: dict[str, Any]) -> dict[str, Any]:
        if not self.policy.allow_live_export:
            return {
                "ok": False,
                "errors": ["live export denied by policy.allow_live_export"],
                "source_mode": "live",
            }
        work_abs = None
        if self.workspace is not None and spec.get("work_copy_rel"):
            from antenna_agent.paths import resolve_under_workspace

            work_abs = str(resolve_under_workspace(self.workspace, str(spec["work_copy_rel"])))
        elif spec.get("work_copy"):
            work_abs = str(spec.get("work_copy"))
        job_id = spec.get("external_job_id")
        bridge = self._run_bridge(
            "export_sparams",
            {
                "max_wall_time_minutes": spec.get("max_wall_time_minutes"),
                "deadline_unix": spec.get("deadline_unix"),
                "design_name": spec.get("design_name"),
                "setup_name": spec.get("setup_name"),
                "aedt_version": spec.get("aedt_version"),
                "work_copy_rel": spec.get("work_copy_rel"),
                "work_copy": work_abs,
                "port_order": spec.get("port_order"),
                "frequencies_ghz": spec.get("frequencies_ghz"),
                "reference_impedance_ohm": spec.get("reference_impedance_ohm"),
                "sweep_name": spec.get("sweep_name") or "LastAdaptive",
                **self._session_fields(spec),
                "policy_allow_live_export": True,
                "external_job_id": job_id,
            },
        )
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else bridge
        if not (result.get("ok") or bridge.get("status") == "ok"):
            return {
                "ok": False,
                "errors": list(
                    filter(
                        None,
                        [result.get("error"), bridge.get("error"), *(result.get("errors") or [])],
                    )
                )
                or ["live export failed"],
                "source_mode": "live",
                "bridge": bridge,
            }
        payload = dict(result)
        payload.setdefault("source_mode", "live")
        payload.setdefault("ok", True)
        return payload

    def cancel(self, *, external_job_id: str | None) -> dict[str, Any]:
        if not external_job_id:
            return {
                "ok": True,
                "cancel_requested": True,
                "actually_cancelled": False,
                "errors": ["no owned live process to cancel"],
                "external_job_id": external_job_id,
            }
        bridge = self._run_bridge(
            "cancel_solve_owned",
            {"external_job_id": external_job_id, "owned_only": True},
        )
        result = bridge.get("result") if isinstance(bridge.get("result"), dict) else bridge
        actually = bool(result.get("actually_cancelled"))
        return {
            "ok": True,
            "cancel_requested": True,
            "actually_cancelled": actually,
            "errors": list(
                filter(
                    None,
                    [
                        None
                        if actually
                        else "owned cancel requested; actual cancellation not confirmed",
                        result.get("error"),
                        bridge.get("error"),
                    ],
                )
            ),
            "external_job_id": external_job_id,
            "bridge": bridge,
        }
