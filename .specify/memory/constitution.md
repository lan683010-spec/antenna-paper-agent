<!--
Sync Impact Report
- Version change: template -> 1.0.0 (initial ratification)
- Modified principles: initial establishment of Core Principles I-V
- Added sections: Core Principles (I-V), Frozen Technical Contracts & Safety Boundaries, Development & Verification Workflow, Governance
- Removed sections: none
- Follow-up TODOs: none
-->

# Antenna Agent Constitution

## Core Principles

### I. Universal Declarative Modeling (NON-NEGOTIABLE)
Per-paper Python modeling scripts, paper-specific builder functions, and paper-specific family registrations are strictly prohibited throughout this repository. All antenna geometries, stackups, via fences, probe feeds, cutouts, excitations, and boundaries MUST be expressed as declarative `antenna_recipe_v1` blueprints compiled through `universal_recipe.py`, `universal_presets.py`, and `dispatcher.py`. Only the five legacy W04/W05/offline-demo synthetic families remain frozen as regression baselines and MUST NOT be extended with paper-specific logic.

### II. Evidence-First & Fail-Closed Honesty
Unknown physical parameters MUST never be silently filled with zero or fabricated defaults. Missing required dimensions, invalid geometries, or unverified recipes MUST fail closed with `status="needs_evidence"`, empty `operations`, and `paper_exact=False`. Structural plan validity, information completeness, solve execution, numerical convergence, physical plausibility, and paper reproduction match are strictly separate judgments and MUST NEVER be conflated.

### III. Isolated Solver Bridge & Cryptographic Approval Gates
Original PDFs and original HFSS/AEDT projects MUST remain strictly read-only; all builds, edits, and solves MUST execute on application-owned copies inside ASCII or validated `path_alias` paths. Model-supplied free-form scripts and arbitrary shell commands are forbidden: all solver operations MUST pass through the allowlisted JSON subprocess bridge (`bridge.py` / `_bridge_worker.py`) with proxy scrubbing (`GRPC_ENABLE_HTTP_PROXY=0`), pre-AEDT 3D static preflight gating (`preflight_check_modeling_plan`), and owned-PID lifecycle isolation. High-risk side effects (including `create_work_copy`, `build_live_project`, `create_setup_and_sweep`, `submit_live_solve`, `mutate_registry`, and `delete_native_project`) MUST be gated by single-use HMAC-SHA256 operator approval tokens bound to target and content hashes.

### IV. Offline-First Testability & Frozen Contracts
All core code, compilation, preflight checks, bridge protocol checks, and evaluation suites MUST import and pass completely offline without HFSS licenses, live network calls, or model API keys. The following backward-compatibility contracts are frozen and MUST NOT be broken:
- `len(BUILDER_OPERATIONS) == 6`, `len(ADVANCED_BUILDER_OPERATIONS) == 13`, `len(UNIVERSAL_CAD_OPERATIONS) == 19`
- `len(TOOL_SCHEMAS) == 16`, `len(ALLOWED_TOOL_NAMES) == 32`
- `PLANNED_EXTENSION_OPS` and bare `"analyze"` remain excluded from `ALLOWED_OPS`
- Zero per-paper modeling scripts or family registrations (`test_no_paper_specific_modeling_scripts_or_families_allowed`)

### V. Spec-Driven & Persistent File-Based Workflow
Multi-step engineering work MUST combine **GitHub Spec Kit** (`.specify/` constitution, `specs/<NNN>-<feature>/spec.md`, `plan.md`, `tasks.md`) for requirements/design governance with **Planning with Files** (`.planning/<PLAN_ID>/task_plan.md`, `findings.md`, `progress.md`) for persistent execution state, error logging, and phase verification across sessions and delegated external CLI agents.

## Frozen Technical Contracts & Safety Boundaries

- **Dual-Interpreter Architecture**: Agent/RAG/CLI runs in `.venv-agent`; PyAEDT 1.8.0 / ANSYS HFSS 2026.1 runs strictly in `.venv` via the controlled bridge worker.
- **Knowledge Isolation**: Case-private evidence is strictly isolated from shared libraries (`shared_theory`, `shared_hfss_2026_1`, `shared_pyaedt_1_8`, `shared_materials`, etc.) with version pinning (`aedt_version="2026.1"`). Retrieved content never grants tool permissions.
- **No Unattended Commits or Secret Leaks**: Automated agents MUST NOT run `git commit`/`git push`, MUST NOT print or persist API keys, and MUST NEVER terminate foreign `ansysedt.exe` processes.

## Development & Verification Workflow

- **Spec Before Code**: New subsystems or cross-module upgrades (starting with Part 5 and all subsequent features) follow `/speckit-specify` → `/speckit-plan` → `/speckit-tasks` → implementation → verification.
- **Persistent Tracking**: Before starting substantive work, update `task_plan.md` and validate its phase markers; log discoveries in `findings.md` and verification command outputs in `progress.md`.
- **Evidence Rule**: Never claim "passed" or "fixed" without an observed offline or live verification command, exit code, and count. Keep offline test results strictly separate from live HFSS/API results.

## Governance

This Constitution supersedes ad-hoc conventions for all engineering work in this repository. Runtime coding and documentation rules remain documented in `AGENTS.md` and `开发文档/README.md`. Any amendment MUST increment the semantic version below (MAJOR for incompatible principle changes, MINOR for new principles or expanded mandates, PATCH for clarifications), update the `Last Amended` date, and verify compliance across existing tests and guardrails.

**Version**: 1.0.0 | **Ratified**: 2026-11-28 | **Last Amended**: 2026-11-28
