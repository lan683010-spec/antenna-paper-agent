"""Offline metrics, conformance, and delivery command handlers."""

from __future__ import annotations

import argparse
import json
import math
from itertools import permutations
from pathlib import Path
from typing import Any, Callable

from antenna_agent.paths import require_workspace_relative, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file
from antenna_agent.security.approval import ApprovalDenied

PART5_COMMANDS = frozenset({"metrics-eval", "eval-run", "deliver-pack"})
DEFAULT_EVAL_DIR = "reports/development/eval/latest_run"
OFFLINE = {"hfss_executed": False, "model_api_executed": False}


def add_part5_commands(sub, add_ws: Callable[[argparse.ArgumentParser], None]) -> None:
    metrics = sub.add_parser("metrics-eval", help="Evaluate exported antenna metrics and write SVG charts")
    add_ws(metrics)
    metrics.add_argument("--case-id", required=True)
    metrics.add_argument("--sparam-rel")
    metrics.add_argument("--touchstone-rel")
    metrics.add_argument("--farfield-rel")
    metrics.add_argument("--port")
    metrics.add_argument("--threshold-db", type=float, default=-10.0)
    metrics.add_argument("--charts-dir-rel")
    metrics.add_argument("--output-rel")

    evaluation = sub.add_parser("eval-run", help="Run the offline automated evaluation suite")
    add_ws(evaluation)
    evaluation.add_argument("--cases-dir", help="Historical cases directory (default: cases)")
    evaluation.add_argument("--kb-workspace")
    evaluation.add_argument("--out-dir", help=f"Full evaluation output directory (default: {DEFAULT_EVAL_DIR})")
    evaluation.add_argument("--conformance-only", action="store_true")

    delivery = sub.add_parser("deliver-pack", help="Assemble a delivery checklist and optional PDF and ZIP")
    add_ws(delivery)
    delivery.add_argument("--case-id", required=True)
    delivery.add_argument("--run-id")
    delivery.add_argument("--delivery-type", choices=("case_complete", "offline_partial"), default="offline_partial")
    delivery.add_argument("--work-copy-rel")
    delivery.add_argument("--include-rel", action="append")
    for flag in ("require-farfield", "no-require-native-project", "no-require-sparam", "make-relocatable"):
        delivery.add_argument(f"--{flag}", action="store_true")
    delivery.add_argument("--pdf-markdown-rel")


def _json_metrics(value: Any) -> Any:
    """Represent unbounded dB values as null for interoperable JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_json_metrics(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_metrics(item) for key, item in value.items()}
    return value


def _sparam_summary(
    data: dict[str, Any], *, port: str | None, threshold_db: float
) -> dict[str, Any]:
    from antenna_agent.metrics.indicators import (
        _db, bandwidth_from_curve, coupling_sample, reflection_sample,
        resonance_from_curve, vswr_from_reflection,
    )
    from antenna_agent.metrics.sparam import validate_sparam_dataset

    check = validate_sparam_dataset(data)
    if not check["ok"]:
        raise ValueError("; ".join(check["errors"]))
    ports = data["port_order"]
    selected = [ports.index(port)] if port is not None else list(range(len(ports)))
    diagonals = {i: [] for i in selected}
    pairs = [(i, j) for i, j in permutations(range(len(ports)), 2)
             if port is None or port in (ports[i], ports[j])]
    curves = {pair: [] for pair in pairs}
    worst = {}
    for fi, matrix in enumerate(data["s_ri"]):
        for i in selected:
            diagonals[i].append(complex(*map(float, matrix[i][i])))
        for i, j in pairs:
            sample = complex(*map(float, matrix[i][j]))
            value = _db(abs(sample))
            curves[i, j].append(value)
            if (i, j) not in worst or value > worst[i, j]["value_db"]:
                worst[i, j] = coupling_sample(data, i, j, fi, sample)

    per_port = {}
    for i, samples in diagonals.items():
        resonance = resonance_from_curve(data, i, samples)
        fi = resonance["sample_index"]
        reflected = reflection_sample(data, i, fi, samples[fi])
        per_port[ports[i]] = {
            "reflection_db": reflected,
            "bandwidth_intervals_db": bandwidth_from_curve(data, i, threshold_db, [_db(abs(s)) for s in samples]),
            "vswr_at_frequency": vswr_from_reflection(reflected),
            "resonance_summary": resonance,
        }
    coupling = [
        {**worst[pair], "max_coupling_db": worst[pair]["value_db"], "samples_db": curves[pair]}
        for pair in pairs
    ]
    return _json_metrics({
        "source_mode": data.get("source_mode"),
        "frequency_unit": data.get("frequency_unit"),
        "frequencies": data["frequencies"],
        "n_ports": check["n_ports"],
        "port_order": ports,
        "ports": per_port,
        "coupling_db": coupling,
        "nonfinite_db": "null represents an unbounded dB value",
    })


def _metrics_eval(args: argparse.Namespace, workspace: Path) -> dict[str, Any]:
    from antenna_agent.metrics.pattern import (
        extract_farfield_payload,
        farfield_data_hash,
        summarize_farfield_metrics,
        validate_farfield_dataset,
    )
    from antenna_agent.metrics.touchstone import import_touchstone_ri
    from antenna_agent.solve.charts import write_coupling_chart, write_farfield_chart, write_reflection_chart

    if not any((args.sparam_rel, args.touchstone_rel, args.farfield_rel)):
        raise ValueError("provide at least one of --sparam-rel, --touchstone-rel, or --farfield-rel")
    if args.sparam_rel and args.touchstone_rel:
        raise ValueError("choose one S-parameter source: --sparam-rel or --touchstone-rel")
    if not math.isfinite(args.threshold_db):
        raise ValueError("--threshold-db must be finite")
    report: dict[str, Any] = {"case_id": args.case_id, "ok": True, "charts": [], **OFFLINE}
    charts_dir = None
    if args.charts_dir_rel is not None:
        charts_dir = resolve_under_workspace(workspace, args.charts_dir_rel).relative_to(workspace)
    out = None
    if args.output_rel is not None:
        out = resolve_under_workspace(workspace, args.output_rel)
        if out.suffix.lower() != ".json" or out.exists():
            raise ValueError("--output-rel must point to a new .json file")
        report["output_rel"] = out.relative_to(workspace).as_posix()

    chart_requests = []

    def add_chart(writer, dataset: dict[str, Any], name: str, **options: Any) -> None:
        if charts_dir is not None:
            chart_requests.append((writer, dataset, (charts_dir / name).as_posix(), options))

    sparam_rel = args.sparam_rel or args.touchstone_rel
    if sparam_rel:
        input_path = resolve_under_workspace(workspace, sparam_rel)
        text = input_path.read_text(encoding="utf-8-sig")
        if args.touchstone_rel:
            suffix = input_path.suffix.lower()
            port_count = suffix[2:-1] if suffix.startswith(".s") and suffix.endswith("p") else ""
            n_ports = int(port_count) if port_count.isascii() and port_count.isdigit() else None
            data = import_touchstone_ri(text, n_ports=n_ports)
        else:
            data = json.loads(text)
        if isinstance(data, dict) and data.get("case_id") not in (None, args.case_id):
            raise ValueError("S-parameter case_id mismatch")
        summary = _sparam_summary(data, port=args.port, threshold_db=args.threshold_db)
        report["sparam"] = summary
        order = data["port_order"]
        for selected in summary["ports"]:
            index = order.index(selected) + 1
            name = f"s{index}{index}.svg" if index < 10 else f"s{index}_{index}.svg"
            add_chart(write_reflection_chart, data, name, port=selected, threshold_db=args.threshold_db)
        for row in summary["coupling_db"]:
            port_i, port_j = row["port_i"], row["port_j"]
            i, j = order.index(port_i) + 1, order.index(port_j) + 1
            name = f"s{i}{j}.svg" if max(i, j) < 10 else f"s{i}_{j}.svg"
            add_chart(write_coupling_chart, data, name, port_i=port_i, port_j=port_j,
                      threshold_db=args.threshold_db)

    if args.farfield_rel:
        raw = json.loads(resolve_under_workspace(workspace, args.farfield_rel).read_text(encoding="utf-8-sig"))
        farfield = extract_farfield_payload(raw)
        check = validate_farfield_dataset(farfield)
        if not check["ok"]:
            raise ValueError("; ".join(check["errors"]))
        if "data_hash" in farfield and farfield["data_hash"] != farfield_data_hash(farfield):
            raise ValueError("farfield data_hash mismatch")
        summary = summarize_farfield_metrics(farfield, case_id=args.case_id)
        if not summary["ok"]:
            raise ValueError("; ".join(summary["errors"]))
        report["farfield"] = summary
        if check["n_cuts"]:
            add_chart(write_farfield_chart, farfield, "farfield.svg")

    for writer, dataset, chart_rel, options in chart_requests:
        if out is not None:
            chart_data_rel = chart_rel.removesuffix(".svg") + "_data.json"
            if out == resolve_under_workspace(workspace, chart_data_rel):
                raise ValueError("--output-rel conflicts with chart companion data")
        chart = writer(workspace, dataset, rel=chart_rel, **options)
        if not chart["ok"]:
            raise ValueError(f"chart refused: {chart_rel}: {chart.get('errors')}")
        report["charts"].append(chart)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_new_json_file(out, report)
    return report


def _eval_run(args: argparse.Namespace, workspace: Path) -> dict[str, Any]:
    from antenna_agent.eval.harness import run_full_automated_eval, run_universal_conformance_audit

    if args.conformance_only:
        report = {**run_universal_conformance_audit(), **OFFLINE}
        if args.out_dir is not None:
            path = resolve_under_workspace(workspace, f"{require_workspace_relative(args.out_dir)}/universal_conformance.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_new_json_file(path, report)
        return report

    out_dir = resolve_under_workspace(workspace, args.out_dir or DEFAULT_EVAL_DIR)
    cases_dir = resolve_under_workspace(workspace, args.cases_dir or "cases")
    kb_workspace = resolve_under_workspace(workspace, args.kb_workspace) if args.kb_workspace is not None else workspace
    return {
        **run_full_automated_eval(
            cases_dir=cases_dir, kb_workspace=kb_workspace, out_dir=out_dir,
            optional_history=args.cases_dir is None,
        ),
        **OFFLINE,
    }


def _deliver_pack(args: argparse.Namespace, workspace: Path) -> dict[str, Any]:
    from antenna_agent.delivery.pack import build_delivery_pack, default_delivery_rels
    from antenna_agent.delivery.pdf_report import write_markdown_pdf_pack

    for label, value in (("case-id", args.case_id), ("run-id", args.run_id)):
        if value is not None and (
            not value.strip() or value in {".", ".."} or any(char in value for char in "/\\:")
        ):
            raise ValueError(f"--{label} must be one path component")
    includes = list(args.include_rel) if args.include_rel else None
    for rel in [*(includes or []), args.work_copy_rel, args.pdf_markdown_rel]:
        if rel is not None:
            resolve_under_workspace(workspace, rel)
    # Check the destination before writing the optional PDF.
    resolve_under_workspace(workspace, f"reports/development/delivery/{args.case_id}")
    pdf = None
    if args.pdf_markdown_rel:
        pdf = write_markdown_pdf_pack(workspace, case_id=args.case_id, markdown_rel=args.pdf_markdown_rel)
        if not pdf["ok"]:
            return {"ok": False, "case_id": args.case_id, "delivery_complete": False,
                    "error": pdf.get("error"), "pdf": pdf}
        includes = includes or default_delivery_rels(args.case_id, args.run_id)
        if pdf["pdf"] not in includes:
            includes.append(pdf["pdf"])
    result = build_delivery_pack(
        workspace,
        case_id=args.case_id,
        run_id=args.run_id,
        delivery_type=args.delivery_type,
        work_copy_rel=args.work_copy_rel,
        include_rels=includes,
        require_farfield=args.require_farfield,
        require_native_project=not args.no_require_native_project,
        require_sparam=not args.no_require_sparam,
        make_relocatable=args.make_relocatable,
    )
    result["delivery_complete"] = result["pack"]["delivery_complete"]
    if pdf is not None:
        result["pdf"] = pdf
    return result


def run_part5_command(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    handlers = {"metrics-eval": _metrics_eval, "eval-run": _eval_run, "deliver-pack": _deliver_pack}
    try:
        report = handlers[args.command](args, workspace)
    except (OSError, ValueError, TypeError, OverflowError, ApprovalDenied) as exc:
        report = {"ok": False, "error": str(exc)}
        if args.command == "deliver-pack":
            report["delivery_complete"] = False
    return {**report, **OFFLINE}, 0 if report["ok"] else 1
