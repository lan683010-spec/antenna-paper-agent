# Feature Specification: Part 5 — Far-Field Metrics, Visualization, Automated Conformance Evaluation & Delivery CLI

**Feature Branch**: `001-part5-metrics-eval-delivery`

**Created**: 2026-11-28

**Status**: Implemented & Verified (`876 passed, 2 skipped, 0 failed`)

**Input**: Audit and upgrade Part 5 (Metrics, Automated Evaluation & Delivery) of `antenna_agent` so that Part 4's far-field exports (`antenna_agent.farfield_v1`), multi-port S-parameter metrics, SVG visualizations, offline conformance evaluation, and relocatable/PDF delivery packaging work end-to-end with zero per-paper hardcoding.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Unified Far-Field Metrics & Verified Comparison (Priority: P1)

As an antenna engineer reviewing simulation exports, I want the metrics and comparison subsystems to validate and consume standardized far-field radiation exports (`antenna_agent.farfield_v1`) alongside S-parameter exports (`antenna_agent.sparam_v1`), so that peak realized gain, directivity, axial ratio, radiation/total efficiency, and E/H-plane cuts are evaluated consistently without fabricating missing values.

**Why this priority**: Part 4 now exports `antenna_agent.farfield_v1`, but Part 5's pattern metrics and verified comparison currently reject that schema. Closing this schema gap unlocks the entire Part 4 → Part 5 chain.

**Independent Test**: Can be fully tested offline by feeding both a `farfield_v1` payload (with partial/missing quantities and principal cuts) and a legacy `samples` payload through the validation, metric extraction, and target comparison flows, verifying exact values for present fields and explicit refusal (never `0.0`) for missing fields.

**Acceptance Scenarios**:

1. **Given** a valid `antenna_agent.farfield_v1` export containing `peak_realized_gain_dbi`, `min_axial_ratio_db`, `radiation_efficiency`, and `principal_cuts`, **When** the engineer evaluates radiation metrics or runs verified target comparison, **Then** the system extracts exact gain, axial ratio, efficiency, and E/H-plane cut curves while preserving provenance (`source_mode`, `synthetic`, `frequency_ghz`).
2. **Given** a `farfield_v1` export where `min_axial_ratio_db` or `radiation_efficiency` is `null` or missing, **When** that metric is requested, **Then** the system refuses with a clear error message and returns `value=None` (never filling `0.0`).
3. **Given** a legacy `{samples: [...]}` far-field dictionary from existing workflows, **When** radiation metrics are evaluated, **Then** all existing legacy callers continue passing with identical behavior.

---

### User Story 2 - Multi-Port Coupling & Far-Field Pattern Visualization (Priority: P2)

As an antenna engineer inspecting a solve run, I want deterministic offline SVG plots for multi-port coupling/isolation (`|S(i,j)| dB`) and far-field principal-plane radiation patterns (`E-plane` / `H-plane` realized gain vs angle), along with readable axis ticks and threshold reference lines (`-10 dB`), surfaced automatically in the read-only inspect view.

**Why this priority**: Real array and dual-polarized antennas require checking isolation (`S21`, `S12`) and radiation patterns—not just single-port `S11`. Offline SVG charts need zero external GUI or plotting server.

**Independent Test**: Can be tested independently with synthetic 2-port S-parameters and `farfield_v1` principal cuts, verifying generated SVG validity, synthetic watermark preservation, threshold lines, companion JSON curve data, and read-only HTML embedding.

**Acceptance Scenarios**:

1. **Given** a valid 2-port or N-port S-parameter dataset, **When** coupling/isolation chart generation runs, **Then** the system writes deterministic SVG and companion JSON data for requested port pairs with axis min/max ticks, `-10 dB` reference guide, and a visible `SYNTHETIC` badge when `source_mode` is non-live.
2. **Given** a valid `farfield_v1` export with `principal_cuts` (e.g., `phi=0` and `phi=90`), **When** radiation pattern chart generation runs, **Then** the system renders a multi-cut SVG chart showing realized gain (dBi) vs `theta` (deg) with legend and peak annotation.
3. **Given** a solve run that has both S-parameter and far-field exports on disk, **When** the read-only inspect view renders HTML, **Then** it displays reflection metrics, multi-port coupling metrics, far-field summary metrics, and links/embeds all generated SVG charts while remaining strictly read-only.

---

### User Story 3 - Far-Field & Rich Artifact Aware Delivery Packaging (Priority: P3)

As a delivery reviewer packaging a completed design case, I want the delivery packager to validate far-field exports, SVG charts, and CJK PDF reports semantically—distinguishing live attested exports from synthetic ones—and bundle them into hash-verified relocatable archives without ever deleting history.

**Why this priority**: Delivery packs are the final handoff contract. Without semantic validation for far-field exports, charts, and PDFs, incomplete or synthetic radiation claims could slip into a `case_complete` bundle.

**Independent Test**: Can be tested independently by assembling both `offline_partial` and `case_complete` delivery packs with valid, tampered, and synthetic far-field/SVG/PDF files and checking checklist usability, `delivery_complete` gating, and ZIP unpack SHA-256 verification.

**Acceptance Scenarios**:

1. **Given** a `case_complete` delivery request with `require_farfield=True` and a synthetic/scripted `farfield_v1` file, **When** the delivery pack is built, **Then** the far-field artifact is marked unusable (`farfield_source_mode_not_live`) and `delivery_complete` remains `False`.
2. **Given** a `case_complete` delivery request with a live attested `farfield_v1` file, valid SVG charts, and a valid PDF report alongside verified S-parameters and reopened `.aedt` work copy, **When** the delivery pack is built with relocatable packaging enabled, **Then** all artifacts pass semantic validation, appear in `MANIFEST.json`, and pass post-unpack SHA-256 verification.

---

### User Story 4 - First-Class Part 5 CLI Entrypoints (Priority: P4)

As an engineer or automation script operating from the terminal, I want dedicated offline CLI subcommands (`metrics-eval`, `eval-run`, and `deliver-pack`) so I can compute S-parameter/far-field metrics & charts, run the full automated evaluation harness, and build relocatable/PDF delivery packs without writing custom Python glue scripts.

**Why this priority**: Parts 1–4 now expose clean CLI commands (`vision-extract`, `modeling-plan`, `hfss-build`, `hfss-solve`, `hfss-export`), whereas Part 5's core capabilities (`metrics`, `eval`, `delivery`) are still mostly library-only.

**Independent Test**: Can be tested independently by invoking each CLI subcommand via subprocess/argparse against a temporary workspace and verifying JSON stdout outputs, exit codes, and written files.

**Acceptance Scenarios**:

1. **Given** a workspace containing an S-parameter JSON (or Touchstone `.s1p`/`.s2p`) and/or a `farfield_v1` JSON, **When** the user runs `metrics-eval`, **Then** the command outputs a structured JSON summary of bandwidth, reflection, coupling, and far-field metrics, and optionally writes SVG charts.
2. **Given** a workspace with cases and KB directories, **When** the user runs `eval-run`, **Then** the command runs the full offline automated evaluation suite (including universal modeling & bridge conformance) and writes `eval_summary.json` and the Chinese Markdown report.
3. **Given** a case directory with artifacts, **When** the user runs `deliver-pack` (with optional `--make-relocatable` and `--pdf-markdown-rel`), **Then** the command builds the delivery pack manifest, optionally renders a CJK PDF report, and returns the exact `delivery_complete` status.

---

### User Story 5 - Universal Modeling, Bridge & Delivery Conformance Module in Eval Harness (Priority: P5)

As a maintainer safeguarding architectural invariants across upgrades, I want the automated evaluation harness to include a dedicated offline conformance module (Module 5) that checks zero per-paper scripts/families, universal preset compilation & 3D preflight, approval-token contract bindings, and `farfield_v1` → metrics → chart → delivery round-trip consistency.

**Why this priority**: Modules 1–4 of the eval harness predate Parts 3 and 4; adding Module 5 ensures regressions in universal modeling, approval gates, or far-field delivery are caught automatically in one offline eval report.

**Independent Test**: Can be tested independently by invoking Module 5 and `run_full_automated_eval` offline and verifying all conformance checks pass and appear in both `eval_summary.json` and `automated_eval_analysis_report.md`.

**Acceptance Scenarios**:

1. **Given** the repository in its current state, **When** Module 5 of the automated eval harness executes offline, **Then** it verifies all 9 universal presets compile & pass 3D preflight, zero per-paper modeling scripts/families exist, frozen contract counts hold, and `farfield_v1` round-trips cleanly through metrics, charts, and delivery validation.
2. **Given** `run_full_automated_eval` completes, **When** the generated Chinese Markdown report is inspected, **Then** it includes a dedicated Module 5 section summarizing conformance check pass/fail counts alongside Modules 1–4.

---

### Edge Cases

- What happens when `farfield_v1` contains `NaN`, `Infinity`, empty `principal_cuts`, mismatched `theta_deg`/`realized_gain_dbi` array lengths, or missing `format`? Validation MUST fail closed with descriptive errors.
- What happens when `metrics-eval` receives a Touchstone 2.x or DB-format file? It MUST refuse explicitly without guessing, propagating the existing Touchstone 1.x RI/MA contract error.
- What happens when a `farfield_v1` export has `synthetic=True` or `source_mode="scripted"` while `delivery_type="case_complete"`? Delivery MUST refuse marking it usable for `case_complete` while still allowing `offline_partial`.
- What happens when `deliver-pack` attempts to overwrite an existing `delivery_pack_latest.json`? It MUST preserve the existing `replace_delivery_pack` approval gate and never bypass security checks.
- What happens when `eval-run` runs in an environment with no historical `P01..P10` case directories? Module 1 MUST honestly report `cases_found=0` without crashing, while Modules 2–5 still execute cleanly offline.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST validate `antenna_agent.farfield_v1` datasets via a dedicated validator (`validate_farfield_dataset`) checking format tag, finite numeric fields, non-empty directional metrics or cuts, matching `theta_deg`/`realized_gain_dbi` lengths, and allowed `source_mode` values.
- **FR-002**: Pattern metric functions (`realized_gain_dbi`, `directivity_dbi`, `radiation_pattern`, `axial_ratio_db`, `scan_loss_db`) MUST support both `antenna_agent.farfield_v1` exports and legacy `{samples: [...]}` payloads while refusing missing quantities (never fabricating `0.0`).
- **FR-003**: System MUST provide far-field efficiency extraction (`radiation_efficiency_metric` / `total_efficiency_metric` or unified `summarize_farfield_metrics`) that reports `radiation_efficiency`, `total_efficiency`, `peak_realized_gain_dbi`, `peak_gain_dbi`, `peak_directivity_dbi`, `min_axial_ratio_db`, and beam peak angles from `farfield_v1`, refusing absent values honestly.
- **FR-004**: Verified experiment comparison (`compare_run_to_target`) MUST support far-field metrics (`realized_gain_dbi`, `axial_ratio_db`, `radiation_efficiency`, `total_efficiency`) in addition to `reflection_db` and `coupling_db`, enforcing identical ledger/hash/source_mode separation between `verified_real` and `synthetic` boards.
- **FR-005**: Charting subsystem (`solve/charts.py`) MUST generate deterministic offline SVG charts (and companion JSON curve data) for: (a) reflection `|S(i,i)| dB`, (b) multi-port coupling/isolation `|S(i,j)| dB`, and (c) far-field principal-plane radiation patterns (`principal_cuts`, multi-cut overlay with legend), including axis tick labels, optional `-10 dB` reference line for S-parameters, and `SYNTHETIC` banners for non-live data.
- **FR-006**: Read-only inspect view (`solve/inspect_view.py`) MUST surface multi-port coupling metrics and optional far-field summary/pattern SVG charts when companion artifacts exist, without adding any write/solve/delete controls.
- **FR-007**: Delivery packager (`delivery/pack.py`) MUST support semantic quality validation for `farfield` (`_farfield.json`), `svg` (`.svg`), and `pdf` (`.pdf`) artifact kinds, enforcing live attestation and non-synthetic checks for `farfield` when `delivery_type="case_complete"`, and supporting an optional `require_farfield: bool = False` gate (default `False` for full backward compatibility).
- **FR-008**: CLI (`cli.py`) MUST expose `metrics-eval`, `eval-run`, and `deliver-pack` subcommands with workspace-safe path resolution, structured JSON stdout output, and accurate help text (updating stale `pdf-pack` CJK warning to reflect embedded reportlab CJK support).
- **FR-009**: Automated eval harness (`eval/harness.py`) MUST add Module 5 (`universal_conformance`) verifying offline: zero per-paper modeling scripts/families, frozen contract counts (`6/13/19`, `16/32`), compilation + 3D preflight across all 9 universal presets, approval-op bindings, and `farfield_v1` → metrics → chart → delivery round-trip checks.
- **FR-010**: All Part 5 changes MUST remain 100% offline-testable (no live AEDT launch, no network, no API keys) and MUST preserve every frozen contract in `.specify/memory/constitution.md` Principle IV.

### Key Entities

- **FarfieldDatasetV1**: Normalized radiation export produced by Part 4 (`format="antenna_agent.farfield_v1"`), carrying scalar extrema, beam peak angles, `principal_cuts`, frequency metadata, and provenance (`source_mode`, `synthetic`, `case_id`, `run_id`, `data_hash`).
- **MetricsSummary**: Structured evaluation output combining S-parameter indicators (reflection, coupling, `-10 dB` bandwidth, VSWR, active reflection) and far-field indicators (gain, directivity, axial ratio, efficiencies, principal cuts) with explicit gap tracking.
- **ChartArtifact**: Deterministic SVG file paired with its `_data.json` curve payload and provenance markers (`source_mode`, `boundary`).
- **DeliveryPackManifest**: Versioned checklist, SHA-256 hash table, native reopen verification status, optional relocatable ZIP/unpack verification record, and strict `delivery_complete` boolean.
- **ConformanceAuditReport**: Module 5 offline verification record inside `eval_summary.json` and `automated_eval_analysis_report.md`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of `antenna_agent.farfield_v1` radiation fields (gain, directivity, axial ratio, efficiencies, principal cuts) round-trip cleanly from Part 4 export through Part 5 metrics, SVG charting, verified comparison, and delivery validation with zero fabricated defaults.
- **SC-002**: All 3 new Part 5 CLI subcommands (`metrics-eval`, `eval-run`, `deliver-pack`) execute end-to-end offline on temporary workspaces and return valid JSON with exit code 0 on success and non-zero/structured error on failure.
- **SC-003**: Automated eval harness Module 5 passes 100% of offline architectural conformance checks (all 9 universal presets, zero per-paper scripts/families, frozen contract counts, approval bindings, far-field round-trip).
- **SC-004**: Zero regressions across all 49 existing Part 5 tests and the entire repository offline test suite (`0 failed`).
- **SC-005**: All frozen constitution contracts (`BUILDER_OPERATIONS=6`, `ADVANCED_BUILDER_OPERATIONS=13`, `UNIVERSAL_CAD_OPERATIONS=19`, `TOOL_SCHEMAS=16`, `ALLOWED_TOOL_NAMES=32`, `PLANNED_EXTENSION_OPS` excluded from `ALLOWED_OPS`) remain untouched and verified.

## Assumptions

- Existing legacy callers of `metrics/pattern.py` (`{samples: [...]}`) and `delivery/pack.py` (`build_delivery_pack` without `require_farfield`) must remain 100% backward-compatible.
- `reportlab` is already installed in `.venv-agent`, enabling full TrueType CJK PDF generation on Windows (`simhei.ttf` / `msyh.ttc`); ASCII fallback remains preserved if a host lacks fonts.
- No live HFSS solver execution or network access is required to verify Part 5; all tests run offline under `.venv-agent`.
