"""Local readonly inspect-run / inspect-case HTML (never triggers solve)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file
from antenna_agent.solve.records import load_run_record, run_record_rel


def _event_log(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Action-oriented events (not just created/updated snapshots)."""
    events: list[dict[str, Any]] = []
    events.append({"event": "prepared", "at": record.get("created_at"), "state": "prepared"})
    attempts = int(record.get("submit_attempts") or 0)
    for i in range(attempts):
        events.append(
            {
                "event": "submit_attempt",
                "attempt": i + 1,
                "note": "counted toward budget including failed",
            }
        )
    side = record.get("side_effects") or {}
    if side.get("submit_boundary_crossed"):
        events.append({"event": "submit_boundary_crossed", "detail": True})
    if side.get("analyze_submitted"):
        events.append({"event": "analyze_submitted", "external_job_id": side.get("external_job_id")})
    if side.get("export_written"):
        events.append(
            {
                "event": "export_written",
                "export_rel": record.get("export_rel"),
                "data_hash": record.get("data_hash"),
            }
        )
    if record.get("cancel_requested"):
        events.append(
            {
                "event": "cancel_requested",
                "actually_cancelled": record.get("actually_cancelled"),
            }
        )
    if record.get("state") == "unknown":
        events.append(
            {
                "event": "unknown_side_effect",
                "status_detail": record.get("status_detail"),
                "note": "reconcile before retry",
            }
        )
    events.append(
        {
            "event": "current_state",
            "at": record.get("updated_at"),
            "state": record.get("state"),
        }
    )
    return events


def inspect_run(
    workspace: Path,
    *,
    case_id: str,
    run_id: str,
    write_chart: bool = False,
) -> dict[str, Any]:
    """Load trusted run ledger + export index for one run (readonly)."""
    try:
        record = load_run_record(workspace, case_id=case_id, run_id=run_id)
    except PathSafetyError as exc:
        return {
            "ok": False,
            "error": f"run record refused: {exc}",
            "case_id": case_id,
            "run_id": run_id,
        }
    if record is None:
        return {
            "ok": False,
            "error": f"run record missing: {run_record_rel(case_id, run_id)}",
            "case_id": case_id,
            "run_id": run_id,
        }
    export_meta: dict[str, Any] | None = None
    export_error = None
    export_data: dict[str, Any] | None = None
    metrics_table: list[dict[str, Any]] = []
    chart_info = None
    export_rel = record.get("export_rel")
    if export_rel:
        try:
            path = resolve_under_workspace(workspace, str(export_rel))
            if not path.is_file():
                export_error = f"export missing: {export_rel}"
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                from antenna_agent.solve.executor import canonical_export_body_hash

                recomputed = canonical_export_body_hash(data)
                claimed = data.get("data_hash")
                export_data = data
                export_meta = {
                    "export_rel": str(export_rel).replace("\\", "/"),
                    "claimed_data_hash": claimed,
                    "recomputed_data_hash": recomputed,
                    "hash_ok": claimed == recomputed,
                    "n_ports": data.get("n_ports"),
                    "frequencies": data.get("frequencies"),
                    "port_order": data.get("port_order"),
                    "source_mode": data.get("source_mode"),
                    "solve_completed": data.get("solve_completed"),
                }
                if claimed != recomputed:
                    export_error = "export data_hash tampered (claimed != recomputed)"
                elif data.get("port_order") and data.get("frequencies"):
                    from antenna_agent.metrics.indicators import reflection_db

                    port0 = data["port_order"][0]
                    for f in data["frequencies"]:
                        try:
                            m = reflection_db(data, port=port0, frequency=float(f))
                            metrics_table.append(
                                {
                                    "metric": "reflection_db",
                                    "port": port0,
                                    "frequency": f,
                                    "value_db": m.get("value_db"),
                                    "ok": m.get("ok"),
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            metrics_table.append(
                                {
                                    "metric": "reflection_db",
                                    "port": port0,
                                    "frequency": f,
                                    "error": str(exc),
                                    "ok": False,
                                }
                            )
                    if write_chart and not export_error:
                        from antenna_agent.solve.charts import write_reflection_chart

                        chart_info = write_reflection_chart(
                            workspace,
                            data,
                            port=port0,
                            rel=f"reports/development/inspect/{case_id}/{run_id}_s11.svg",
                        )
        except Exception as exc:  # noqa: BLE001
            export_error = f"export read failed: {type(exc).__name__}: {exc}"
    blocked = []
    if export_error:
        blocked.append(export_error)
    if record.get("state") in {"failed", "unknown", "cancelled"}:
        blocked.append(f"run state={record.get('state')}")
    return {
        "ok": True,
        "case_id": case_id,
        "run_id": run_id,
        "state": record.get("state"),
        "submit_attempts": record.get("submit_attempts"),
        "action_id": record.get("action_id"),
        "spec_hash": record.get("spec_hash"),
        "data_hash": record.get("data_hash"),
        "side_effects": record.get("side_effects"),
        "errors": record.get("errors"),
        "convergence": record.get("convergence"),
        "mode_executed": record.get("mode_executed"),
        "cancel_requested": record.get("cancel_requested"),
        "actually_cancelled": record.get("actually_cancelled"),
        "events": _event_log(record),
        "timeline": _event_log(record),  # alias; events are action log
        "export": export_meta,
        "export_error": export_error,
        "metrics_table": metrics_table,
        "chart": chart_info,
        "blocked": blocked,
        "readonly": True,
        "note": "inspect-run is readonly; HTML must not trigger solve/cancel/delete",
        "has_export_data": export_data is not None,
    }


def inspect_case(workspace: Path, *, case_id: str) -> dict[str, Any]:
    """List owned run records under one case (isolated)."""
    root = resolve_under_workspace(workspace, f"reports/development/solve_runs/{case_id}")
    runs: list[dict[str, Any]] = []
    errors: list[str] = []
    if not root.is_dir():
        return {
            "ok": True,
            "case_id": case_id,
            "runs": [],
            "errors": [f"no solve_runs directory for case {case_id}"],
            "readonly": True,
        }
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".lock"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("owner") != "antenna_agent.solve_run_record":
                errors.append(f"foreign record skipped: {path.name}")
                continue
            if data.get("case_id") != case_id:
                errors.append(f"case mismatch skipped: {path.name}")
                continue
            runs.append(
                {
                    "run_id": data.get("run_id"),
                    "state": data.get("state"),
                    "submit_attempts": data.get("submit_attempts"),
                    "spec_hash": data.get("spec_hash"),
                    "data_hash": data.get("data_hash"),
                    "mode_executed": data.get("mode_executed"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
    return {
        "ok": True,
        "case_id": case_id,
        "runs": runs,
        "errors": errors,
        "readonly": True,
    }


def render_inspect_html(
    payload: dict[str, Any],
    *,
    selection: dict[str, Any] | None = None,
    experiment_plan: dict[str, Any] | None = None,
    preflight: dict[str, Any] | None = None,
) -> str:
    """Offline HTML with tables/events/charts — no action controls."""
    title = f"inspect {payload.get('case_id')}/{payload.get('run_id') or 'case'}"
    warn = ""
    if payload.get("export_error"):
        warn += f"<p class='err'>export: {html.escape(str(payload['export_error']))}</p>"
    if not payload.get("ok"):
        warn += f"<p class='err'>{html.escape(str(payload.get('error')))}</p>"
    for b in payload.get("blocked") or []:
        warn += f"<p class='err'>blocked: {html.escape(str(b))}</p>"
    export = payload.get("export") or {}
    synthetic = ""
    if export.get("source_mode") in {"scripted", "mock", "touchstone"}:
        synthetic = (
            "<p class='syn'>SYNTHETIC / SCRIPTED / IMPORT — not a live HFSS pass</p>"
        )

    events_rows = "".join(
        f"<tr><td>{html.escape(str(e.get('event')))}</td>"
        f"<td><code>{html.escape(json.dumps(e, ensure_ascii=False))}</code></td></tr>"
        for e in (payload.get("events") or [])
    )
    metrics_rows = "".join(
        f"<tr><td>{html.escape(str(r.get('metric')))}</td>"
        f"<td>{html.escape(str(r.get('port')))}</td>"
        f"<td>{html.escape(str(r.get('frequency')))}</td>"
        f"<td>{html.escape(str(r.get('value_db')))}</td>"
        f"<td>{html.escape(str(r.get('ok')))}</td></tr>"
        for r in (payload.get("metrics_table") or [])
    )
    if not metrics_rows:
        metrics_rows = "<tr><td colspan='5'>no metrics (missing/bad export)</td></tr>"

    sel_html = ""
    if selection:
        if selection.get("require_condition_group_selection"):
            sel_html = (
                "<h2>Ranking</h2><p class='err'>Multiple condition groups — "
                "selection required; not merged.</p>"
                f"<pre class='fold'>{html.escape(json.dumps(selection.get('grouped'), ensure_ascii=False, indent=2))}</pre>"
            )
        else:
            rows = "".join(
                f"<tr><td>{s.get('rank')}</td><td>{html.escape(str(s.get('candidate_id')))}</td>"
                f"<td>{html.escape(str(s.get('value_db')))}</td>"
                f"<td>{html.escape(str(s.get('condition_group_id')))}</td></tr>"
                for s in (selection.get("selected") or [])
            )
            sel_html = (
                f"<h2>Top-k (group {html.escape(str(selection.get('condition_group_id')))})</h2>"
                f"<table><tr><th>rank</th><th>id</th><th>dB</th><th>group</th></tr>{rows}</table>"
            )

    plan_html = ""
    if experiment_plan:
        vars_ = experiment_plan.get("variants") or []
        plan_html = (
            f"<h2>ExperimentPlan</h2><p>proposed={len(vars_)}, "
            f"executed=0, authorize_solve=false</p>"
            f"<details><summary>plan JSON</summary>"
            f"<pre class='fold'>{html.escape(json.dumps(experiment_plan, ensure_ascii=False, indent=2))}</pre>"
            f"</details>"
        )

    pre_html = ""
    if preflight:
        pre_html = (
            "<h2>RunBundle preflight</h2>"
            f"<ul>"
            f"<li>schema_valid={preflight.get('schema_valid')}</li>"
            f"<li>model_verified={preflight.get('model_verified')}</li>"
            f"<li>setup_verified={preflight.get('setup_verified')}</li>"
            f"<li>ready={preflight.get('ready')}</li>"
            f"<li>analyze_authorized={preflight.get('analyze_authorized')}</li>"
            f"</ul>"
        )

    chart = payload.get("chart") or {}
    chart_html = ""
    if chart.get("svg_rel"):
        chart_html = (
            f"<h2>Chart</h2><p>SVG: <code>{html.escape(chart['svg_rel'])}</code> "
            f"data: <code>{html.escape(str(chart.get('data_rel')))}</code></p>"
            f"<object type='image/svg+xml' data='{html.escape(Path(chart['svg_rel']).name)}' "
            f"width='640' height='360'>SVG</object>"
        )

    raw = html.escape(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
body {{ font-family: Georgia, 'Times New Roman', serif; margin: 1.5rem; background: #f4f6f8; color: #222; }}
h1 {{ font-size: 1.35rem; }}
h2 {{ font-size: 1.1rem; margin-top: 1.4rem; }}
.err {{ color: #a40000; }}
.syn {{ color: #8a5a00; font-weight: bold; }}
table {{ border-collapse: collapse; background: #fff; }}
td, th {{ border: 1px solid #ccc; padding: 0.35rem 0.6rem; font-size: 0.9rem; }}
.note {{ color: #555; }}
.fold {{ background: #fff; border: 1px solid #ddd; padding: 0.75rem; overflow: auto; max-height: 24rem; }}
code {{ font-family: Consolas, monospace; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="note">Readonly local view. No solve / cancel / delete controls.</p>
{synthetic}
{warn}
<p><b>state</b>={html.escape(str(payload.get('state')))}
 · attempts={html.escape(str(payload.get('submit_attempts')))}
 · spec={html.escape(str(payload.get('spec_hash')))}</p>
{pre_html}
<h2>Events</h2>
<table><tr><th>event</th><th>detail</th></tr>{events_rows}</table>
<h2>Metrics</h2>
<table><tr><th>metric</th><th>port</th><th>f</th><th>dB</th><th>ok</th></tr>{metrics_rows}</table>
{chart_html}
{sel_html}
{plan_html}
<details><summary>Raw JSON</summary><pre class="fold">{raw}</pre></details>
</body>
</html>
"""


def write_inspect_html(
    workspace: Path,
    payload: dict[str, Any],
    *,
    rel: str | None = None,
    selection: dict[str, Any] | None = None,
    experiment_plan: dict[str, Any] | None = None,
    preflight: dict[str, Any] | None = None,
) -> dict[str, Any]:
    case_id = str(payload.get("case_id") or "unknown")
    run_id = payload.get("run_id") or "case"
    out_rel = rel or f"reports/development/inspect/{case_id}/{run_id}.html"
    path = resolve_under_workspace(workspace, out_rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ensure chart exists when export present.
    if payload.get("has_export_data") and not payload.get("chart"):
        refreshed = inspect_run(
            workspace,
            case_id=case_id,
            run_id=str(run_id),
            write_chart=True,
        )
        payload = {**payload, **{k: refreshed.get(k) for k in ("chart", "metrics_table")}}
    text = render_inspect_html(
        payload,
        selection=selection,
        experiment_plan=experiment_plan,
        preflight=preflight,
    )
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return {"ok": True, "reused": True, "rel": out_rel.replace("\\", "/")}
        raise PathSafetyError(f"inspect html occupied with different content: {out_rel}")
    path.write_text(text, encoding="utf-8")
    meta_rel = out_rel.replace(".html", ".json")
    meta_path = resolve_under_workspace(workspace, meta_rel)
    if not meta_path.exists():
        write_new_json_file(meta_path, payload)
    return {
        "ok": True,
        "reused": False,
        "rel": out_rel.replace("\\", "/"),
        "meta_rel": meta_rel.replace("\\", "/"),
        "chart": payload.get("chart"),
    }
