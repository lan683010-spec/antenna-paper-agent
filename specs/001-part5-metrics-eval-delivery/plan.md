# Implementation Plan: Part 5 — Far-Field Metrics, Visualization, Automated Conformance Evaluation & Delivery CLI

**Branch**: `001-part5-metrics-eval-delivery` | **Date**: 2026-11-28 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `specs/001-part5-metrics-eval-delivery/spec.md`

## Summary

Close the Part 4 → Part 5 engineering loop by unifying `antenna_agent.farfield_v1` consumption across pattern metrics (`metrics/pattern.py`), verified experiment comparison (`experiments/verified_results.py`), deterministic offline SVG visualization (`solve/charts.py`, `solve/inspect_view.py`), semantic delivery packaging (`delivery/pack.py`), first-class CLI entrypoints (`cli.py`: `metrics-eval`, `eval-run`, `deliver-pack`), and offline architectural conformance evaluation (`eval/harness.py` Module 5).

## Technical Context

**Language/Version**: Python 3.11+ (`G:\agent应用\项目\.venv-agent\Scripts\python.exe`)
**Primary Dependencies**: Python stdlib (`json`, `math`, `hashlib`, `zipfile`, `argparse`, `pathlib`), optional `reportlab` (installed in `.venv-agent` for CJK PDF), `pytest`
**Storage**: Workspace-scoped JSON / Markdown / SVG / HTML / PDF / ZIP artifacts under `reports/development/` (validated via `resolve_under_workspace`)
**Testing**: `pytest` offline (`PYTHONPATH=src`, `ANTENNA_AGENT_MODEL_CACHE=.cache/hf_models`, `HF_HUB_OFFLINE=1`)
**Target Platform**: Windows (UTF-8 JSON I/O, forward-slash relative paths in manifests)
**Project Type**: Python CLI + library package (`src/antenna_agent/`)
**Performance Goals**: Offline `metrics-eval`, SVG rendering, and Module 5 conformance checks finish in < 3 seconds total
**Constraints**: Zero live AEDT launches, zero network calls, zero per-paper scripts, zero mutations to frozen tool/operation/approval registries
**Scale/Scope**: 7 existing source modules + 1 new focused CLI/service helper module (`part5_cli.py` or `metrics/summary.py` if keeping `cli.py` lean) + 1 comprehensive Part 5 test suite (`tests/test_part5_metrics_eval_delivery.py`)

## Constitution Check

*GATE: Evaluated against `.specify/memory/constitution.md` v1.0.0 before implementation.*

- **Principle I (Universal Declarative Modeling)**: PASS — No per-paper scripts or family registrations added; Module 5 actively audits and enforces this invariant.
- **Principle II (Evidence-First & Fail-Closed Honesty)**: PASS — Missing/null far-field values return `ok=False, value=None` (never `0.0`); synthetic exports are permanently watermarked and excluded from `verified_real` and `case_complete`.
- **Principle III (Isolated Solver Bridge & Cryptographic Approval Gates)**: PASS — Zero changes to bridge execution boundaries; `deliver-pack` preserves `replace_delivery_pack` approval enforcement when overwriting `delivery_pack_latest.json`.
- **Principle IV (Offline-First Testability & Frozen Contracts)**: PASS — Does NOT modify `BUILDER_OPERATIONS(6)`, `ADVANCED_BUILDER_OPERATIONS(13)`, `UNIVERSAL_CAD_OPERATIONS(19)`, `TOOL_SCHEMAS(16)`, `ALLOWED_TOOL_NAMES(32)`, or `ALLOWED_OPS`.
- **Principle V (Spec-Driven & Persistent File-Based Workflow)**: PASS — Governed by `specs/001-part5-metrics-eval-delivery/` and tracked in `.planning/2026-11-28-antenna-agent-architecture-upgrade/`.

## Project Structure

### Documentation (this feature)

```text
specs/001-part5-metrics-eval-delivery/
├── spec.md
├── plan.md
├── data-model.md
├── quickstart.md
├── tasks.md
├── checklists/
│   └── requirements.md
└── contracts/
    └── cli-and-schemas.md
```

### Source Code (repository root: `G:\agent应用\项目`)

```text
src/antenna_agent/
├── metrics/
│   ├── pattern.py             # Add validate_farfield_dataset, farfield_v1 normalization, efficiency & summary helpers
│   └── sparam.py              # Unchanged contract (referenced by metrics-eval)
├── experiments/
│   └── verified_results.py    # Extend compare_run_to_target & resolve_verified_farfield for farfield_v1 metrics
├── solve/
│   ├── charts.py              # Add axis ticks, -10 dB guide, coupling_curve_points/write_coupling_chart, farfield_pattern_curves/write_farfield_chart
│   └── inspect_view.py        # Surface coupling metrics & optional farfield metrics/SVG chart in readonly inspect HTML
├── delivery/
│   ├── pack.py                # Add farfield/svg/pdf artifact validation & optional require_farfield flag
│   └── pdf_report.py          # Keep reportlab CJK engine; minor metadata/consistency check if needed
├── eval/
│   └── harness.py             # Add Module 5 (run_universal_conformance_audit) + Chinese report section
└── cli.py                     # Wire metrics-eval, eval-run, deliver-pack subcommands; update pdf-pack help text

tests/
└── test_part5_metrics_eval_delivery.py  # Comprehensive offline tests covering US1–US5 and edge cases
```

## Architecture & Design Decisions

1. **Dual-Format Adapter in `metrics/pattern.py`**:
   - Introduce `validate_farfield_dataset(data)` mirroring `validate_sparam_dataset(data)` with strict finite-number, `principal_cuts` alignment, and `source_mode` checks.
   - Normalize `antenna_agent.farfield_v1` internally so `realized_gain_dbi`, `directivity_dbi`, `radiation_pattern`, `axial_ratio_db`, and `scan_loss_db` seamlessly accept BOTH `farfield_v1` and legacy `{samples: [...]}` dicts.
   - Add `radiation_efficiency_value`, `total_efficiency_value`, and `summarize_farfield_metrics` so callers can inspect all radiation KPIs in one call without ever filling missing fields with `0.0`.

2. **Verified Far-Field Comparison in `experiments/verified_results.py`**:
   - Add `resolve_verified_farfield(workspace, *, case_id, run_id, farfield_rel=None)` checking `farfield_rel` (from `RunRecord` or default `reports/development/solve_runs/{case_id}/{run_id}_farfield.json`), validating via `validate_farfield_dataset`, and verifying `data_hash` + `source_mode` + `synthetic` flags.
   - Extend `compare_run_to_target` to support `realized_gain_dbi`, `directivity_dbi`, `axial_ratio_db`, `radiation_efficiency`, and `total_efficiency` (setting `higher_is_better=True` for gain/directivity/efficiencies and `False` for `axial_ratio_db`/`reflection_db`/`coupling_db`).

3. **Zero-Dependency Deterministic SVG Charts in `solve/charts.py`**:
   - Keep zero runtime dependency on matplotlib for SVG generation so charts remain bit-for-bit deterministic and instant offline.
   - Enhance `render_svg_polyline` with clean numeric X/Y min/max axis labels and optional horizontal threshold line (`threshold_y=-10.0` for S-parameters), keeping existing `<svg>`, `<title>`, `<polyline>`, and `SYNTHETIC` tags intact for backward compatibility.
   - Add `coupling_curve_points` + `write_coupling_chart` (`|S(i,j)| dB`) and `farfield_cut_curves` + `render_multi_curve_svg` + `write_farfield_chart` (overlaying E/H-plane `principal_cuts` with distinct strokes, legend, and peak marker).

4. **Far-Field & Rich Artifact Semantics in `delivery/pack.py`**:
   - Extend `_artifact_quality` and `_kind(rel)` for `farfield` (`_farfield.json`), `svg` (`.svg`), and `pdf` (`.pdf`):
     - `farfield`: validates via `validate_farfield_dataset`, checks identity (`case_id`/`run_id`), and when `delivery_type == "case_complete"` requires non-synthetic live `source_mode`, `antenna_agent` owner or `format == "antenna_agent.farfield_v1"`, and hash/job attestation (`data_hash` + `external_job_id`/`sphere_name`/`spec_hash`).
     - `svg`: requires non-empty `<svg` root and `</svg>` closing tag.
     - `pdf`: requires `%PDF-` header and `%%EOF` trailer and minimum length > 64 bytes.
   - Add `require_farfield: bool = False` parameter to `build_delivery_pack` (default `False` so all existing callers remain unaffected; when `True`, marks `reports/development/solve_runs/{case_id}/{rid}_farfield.json` critical).

5. **CLI Wiring (`cli.py`)**:
   - Keep `cli.py` clean by placing shared Part 5 CLI orchestration helpers in a small dedicated module or existing service modules and registering 3 subparsers (`metrics-eval`, `eval-run`, `deliver-pack`) in `cli.py`.
   - Never touch `TOOL_SCHEMAS` or `ALLOWED_TOOL_NAMES`.

6. **Automated Conformance Module 5 (`eval/harness.py`)**:
   - Add `run_universal_conformance_audit(repo_root: Path | None = None)` running completely offline:
     1. Zero per-paper modeling scripts/families check (matching `test_no_paper_specific_modeling_scripts_or_families_allowed`).
     2. Frozen contract counts (`6/13/19`, `16/32`, `PLANNED_EXTENSION_OPS` / `"analyze"` excluded from `ALLOWED_OPS`).
     3. All 9 universal presets (`UNIVERSAL_PRESETS`) compile via `compile_universal_preset` and pass `preflight_check_modeling_plan`.
     4. Approval gate bindings (`build_live_project`, `create_setup_and_sweep`, `submit_live_solve` in `APPROVAL_OPS` and `OPS_REQUIRE_CONTENT_HASH`).
     5. `farfield_v1` round-trip check (`synthetic_farfield` → `validate_farfield_dataset` → `summarize_farfield_metrics` → `render_multi_curve_svg` → `delivery/pack.py` rejects synthetic for `case_complete` and accepts for `offline_partial`).
   - Integrate into `run_full_automated_eval` under `summary["modules"]["universal_conformance"]`, write `universal_conformance.json`, and render Module 5 in `_format_report`.

## Complexity Tracking

No Constitution violations. All design choices reuse existing workspace safety, hashing, and approval primitives.
