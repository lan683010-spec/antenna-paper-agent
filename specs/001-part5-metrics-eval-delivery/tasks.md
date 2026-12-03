# Tasks: Part 5 — Far-Field Metrics, Visualization, Automated Conformance Evaluation & Delivery CLI

**Input**: Design documents from `specs/001-part5-metrics-eval-delivery/`
**Prerequisites**: `plan.md`, `spec.md`, `data-model.md`, `contracts/cli-and-schemas.md`, `.specify/memory/constitution.md`

## Phase 1: Setup & Contract Baseline

- [x] T001 Verify Part 5 baseline tests pass offline before edits (`tests/test_w07_solve_metrics.py`, `tests/test_w07_experiments.py`, `tests/test_w09_plan_preflight_charts.py`, `tests/test_batch75_metrics_delivery.py`, `tests/test_agent_eval_suite.py`, `tests/test_knowledge_eval_bench.py` — `49 passed, 0 failed`)

## Phase 2: Foundational — `FarfieldDatasetV1` Validator & Normalizer

- [x] T002 Implement `validate_farfield_dataset` enforcing `data-model.md` `FarfieldDatasetV1.format`, `FarfieldDatasetV1.frequency_ghz`, `FarfieldDatasetV1.peak_realized_gain_dbi`, `FarfieldDatasetV1.min_axial_ratio_db`, `FarfieldDatasetV1.radiation_efficiency`, `FarfieldDatasetV1.total_efficiency`, `FarfieldDatasetV1.source_mode`, `FarfieldDatasetV1.synthetic`, and `PrincipalCut.phi_deg`/`PrincipalCut.theta_deg`/`PrincipalCut.realized_gain_dbi` constraints in `src/antenna_agent/metrics/pattern.py`

**Checkpoint**: `validate_farfield_dataset` is ready as the shared contract for metrics, comparison, charts, delivery, and eval harness.

---

## Phase 3: User Story 1 — Unified Far-Field Metrics & Verified Comparison (Priority: P1)

**Goal**: Consuming `antenna_agent.farfield_v1` seamlessly in pattern metrics and verified experiment comparison without breaking legacy `{samples: [...]}` callers or fabricating missing values.

**Independent Test**: Feed valid/partial/invalid `farfield_v1` and legacy `samples` payloads to `metrics.pattern` and `experiments.verified_results` offline.

- [x] T003 [US1] Extend `realized_gain_dbi`, `directivity_dbi`, `radiation_pattern`, `axial_ratio_db`, and `scan_loss_db` to normalize and consume `FarfieldDatasetV1` (`data-model.md` `FarfieldDatasetV1.principal_cuts`, `FarfieldDatasetV1.peak_realized_gain_dbi`, `FarfieldDatasetV1.peak_directivity_dbi`, `FarfieldDatasetV1.min_axial_ratio_db`) while preserving legacy `{samples: [...]}` compatibility and fail-closed `None` behavior in `src/antenna_agent/metrics/pattern.py`
- [x] T004 [US1] Add `summarize_farfield_metrics` (extracting gain, directivity, axial ratio, `FarfieldDatasetV1.radiation_efficiency`, `FarfieldDatasetV1.total_efficiency`, beam peak angles, available cuts, and explicit `missing_quantities`) in `src/antenna_agent/metrics/pattern.py`
- [x] T005 [US1] Add `resolve_verified_farfield` and extend `compare_run_to_target` to support `realized_gain_dbi`, `directivity_dbi`, `axial_ratio_db`, `radiation_efficiency`, and `total_efficiency` with strict `verified_real` vs `synthetic` board separation (enforcing `FarfieldDatasetV1.synthetic` and `FarfieldDatasetV1.source_mode` from `data-model.md`) in `src/antenna_agent/experiments/verified_results.py`

**Checkpoint**: US1 independently testable and complete.

---

## Phase 4: User Story 2 — Multi-Port Coupling & Far-Field Pattern Visualization (Priority: P2)

**Goal**: Deterministic offline SVG charts for `|S(i,i)|`, `|S(i,j)|`, and far-field E/H-plane cuts with axis ticks, `-10 dB` threshold line, and read-only inspect HTML integration.

**Independent Test**: Generate SVG + `_data.json` for 2-port S-parameters and `farfield_v1` cuts, then render read-only `inspect_run` HTML.

- [x] T006 [P] [US2] Enhance `render_svg_polyline` with numeric X/Y min-max ticks and optional `threshold_y` guide, and add `coupling_curve_points`, `write_coupling_chart`, `farfield_cut_curves`, `render_multi_curve_svg`, and `write_farfield_chart` conforming to `data-model.md` `ChartArtifact.svg`, `ChartArtifact.data`, `ChartArtifact.source_mode`, and `ChartArtifact.chart_kind` in `src/antenna_agent/solve/charts.py`
- [x] T007 [US2] Extend `inspect_run` and `render_inspect_html` to compute multi-port coupling rows, detect companion `_farfield.json` exports, generate coupling/far-field SVG charts when `write_chart=True`, and display far-field summary & charts in read-only HTML (zero action buttons) in `src/antenna_agent/solve/inspect_view.py`

**Checkpoint**: US2 independently testable and complete.

---

## Phase 5: User Story 3 — Far-Field & Rich Artifact Aware Delivery Packaging (Priority: P3)

**Goal**: Semantic quality validation for `farfield`, `svg`, and `pdf` artifacts in delivery packs, with live attestation enforcement for `case_complete` and backward-compatible `require_farfield=False`.

**Independent Test**: Run `build_delivery_pack` with valid/synthetic/tampered `_farfield.json`, `.svg`, and `.pdf` artifacts under both `offline_partial` and `case_complete` modes.

- [x] T008 [US3] Extend `_artifact_quality`, `_kind`, and `build_delivery_pack` (`require_farfield: bool = False`) to validate `DeliveryArtifactEntry` kinds `farfield`, `svg`, and `pdf` per `data-model.md` (rejecting synthetic/non-live far-field in `case_complete`, enforcing identity and `data_hash`, and preserving `replace_delivery_pack` approval gating) in `src/antenna_agent/delivery/pack.py`

**Checkpoint**: US3 independently testable and complete.

---

## Phase 6: User Story 4 — First-Class Part 5 CLI Entrypoints (Priority: P4)

**Goal**: Expose `metrics-eval`, `eval-run`, and `deliver-pack` CLI commands with workspace-safe path handling and accurate `pdf-pack` help text.

**Independent Test**: Execute each subcommand against a temporary workspace via `main(...)` / subprocess and verify structured JSON outputs and generated files.

- [x] T009 [P] [US4] Implement Part 5 CLI command registration & handlers (`metrics-eval`, `eval-run`, `deliver-pack`) matching `contracts/cli-and-schemas.md` in a clean helper module `src/antenna_agent/part5_cli.py`
- [x] T010 [US4] Wire Part 5 CLI subcommands into `build_parser()` and `main()` and update the stale `pdf-pack` help string without altering `TOOL_SCHEMAS` or `ALLOWED_TOOL_NAMES` in `src/antenna_agent/cli.py`

**Checkpoint**: US4 independently testable and complete.

---

## Phase 7: User Story 5 — Universal Modeling, Bridge & Delivery Conformance Module (Priority: P5)

**Goal**: Add Module 5 (`universal_conformance`) to the automated offline eval harness and Chinese report.

**Independent Test**: Execute `run_universal_conformance_audit` and `run_full_automated_eval` offline and inspect `universal_conformance.json`, `eval_summary.json`, and `automated_eval_analysis_report.md`.

- [x] T011 [US5] Implement `run_universal_conformance_audit` returning `UniversalConformanceAuditResult` (`data-model.md` `UniversalConformanceAuditResult.ok`, `n_checks`, `n_passed`, `checks`, `presets_checked`) and integrate it as Module 5 in `run_full_automated_eval` and `_format_report` in `src/antenna_agent/eval/harness.py`

**Checkpoint**: US5 independently testable and complete.

---

## Phase 8: Verification, Tests & Polish

- [x] T012 Create comprehensive offline test suite covering US1–US5 and edge cases (NaN/Inf, missing values refused without 0-fill, synthetic vs live farfield delivery gating, multi-port & farfield SVG charts, inspect HTML readonly invariant, CLI `metrics-eval`/`eval-run`/`deliver-pack`, and Module 5 conformance) in `tests/test_part5_metrics_eval_delivery.py`
- [x] T013 Run Part 5 targeted + cross-suite regression (`156 passed, 0 failed`) and full repository offline pytest (`876 passed, 2 skipped, 0 failed`), verify frozen contracts (`6/13/19`, `16/32`, zero per-paper scripts/families), and execute `specs/001-part5-metrics-eval-delivery/quickstart.md` checks (`eval-run --conformance-only`: `5/5` checks passed)
