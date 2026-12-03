# Task Plan: Antenna Agent Architecture Review & 5-Part Upgrade

## Goal
Systematically audit and upgrade all 5 core parts of `antenna_agent` (Input/Vision/KB, Agent Loop, Universal Modeling Engine, HFSS Bridge & Approval, and Metrics/Eval/Delivery) under GitHub Spec Kit governance and persistent Planning-with-Files tracking, with zero per-paper modeling scripts and 100% offline verification.

## Next Step
All 5 architectural upgrade phases are complete and verified offline (`876 passed, 2 skipped, 0 failed`). Ready for optional operator-supervised live HFSS 2026.1 smoke tests or new feature specs via GitHub Spec Kit.

## Current Phase
Complete

## Phases

### Phase 1: Part 1 — Paper Ingestion, Vision Extraction & KB Packaging
- [x] Fix non-C01 symbol auto-discovery, electrical units, and sparse vision recommendation (`evidence.py`)
- [x] Add dimension-grouped vision comparison & `vision-extract` CLI (`vision_extract.py`, `cli.py`)
- [x] Enforce fail-closed `kb install-packs` with `--init-trust-and-approve` and `save_registry` backward compat
- [x] Verify independently (`97 passed` targeted / `139 passed` core, 0 failed)
- **Status:** complete

### Phase 2: Part 2 — Agent Loop Anti-Waste & Tool Profiles
- [x] Add `format_tool_message_for_llm` deduplication/stubbing and `max_search_calls` hard cap (`graph.py`)
- [x] Add `select_tool_schemas("full"|"qa_readonly")` and `--tool-profile` CLI flag while keeping `TOOL_SCHEMAS=16 / ALLOWED_TOOL_NAMES=32` frozen
- [x] Verify independently (`98 passed, 0 failed`)
- **Status:** complete

### Phase 3: Part 3 — Universal HFSS Modeling Framework & Paper-Script Elimination
- [x] Survey local HFSS 2026.1 official antenna library (8 antenna classes) and PyAEDT 1.8.0 `Primitives3D` APIs
- [x] Implement 19 `UNIVERSAL_CAD_OPERATIONS`, `antenna_recipe_v1` compiler, 3D static `preflight.py`, and unified `dispatcher.py`
- [x] Delete all 10 per-paper modeling scripts and 8 per-paper test files; install permanent code, test, and `AGENTS.md` guardrails
- [x] Distill and fuse 6 reusable paper-agnostic engineering capabilities into the universal framework (9 generic HFSS presets)
- [x] Verify independently (`115 passed, 1 skipped, 0 failed`; full repo `793 passed, 2 skipped, 0 failed`)
- **Status:** complete

### Phase 4: Part 4 — HFSS Bridge, Far-Field Export, Preflight Gate, Approval Binding & CLI
- [x] Audit `src/antenna_agent/hfss/` (14 modules) and `src/antenna_agent/security/` (2 modules)
- [x] Verify real PyAEDT 1.8.0 far-field signatures (`insert_infinite_sphere`, `get_solution_data`, `get_antenna_data`)
- [x] Initialize GitHub Spec Kit (`.specify/memory/constitution.md`) and Planning with Files (`.planning/2026-11-28-antenna-agent-architecture-upgrade/`)
- [x] Inspect & audit Codex task `20261127-161626-codex-9a8a4d` (bridge status bug fix, pre-AEDT preflight gate, far-field export, approval hard-binding, `hfss-build`/`hfss-solve`/`hfss-export` CLI)
- [x] Run independent Part 4 + cross-suite regression tests and confirm 0 failures (`170 passed, 1 skipped, 0 failed`)
- **Status:** complete

### Phase 5: Part 5 — Metrics, Automated Evaluation & Delivery (Spec Kit Driven)
- [x] Audit `src/antenna_agent/metrics/`, `src/antenna_agent/eval/`, `src/antenna_agent/experiments/`, `src/antenna_agent/solve/{charts,inspect_view}.py`, `src/antenna_agent/delivery/`, and `cli.py` (`49 passed, 0 failed` baseline)
- [x] Create Spec Kit artifacts (`specs/001-part5-metrics-eval-delivery/{spec.md,checklists/requirements.md,plan.md,data-model.md,contracts/cli-and-schemas.md,quickstart.md,tasks.md}` + `.specify/feature.json`)
- [x] Implement approved Part 5 upgrades (`T002`–`T013`) via Codex CLI (`20261128-022603-codex-d87b40`) and independently verify full repo regression (`876 passed, 2 skipped, 0 failed`)
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Keep `BUILDER_OPERATIONS(6)` and `ADVANCED_BUILDER_OPERATIONS(13)` frozen; add separate `UNIVERSAL_CAD_OPERATIONS(19)` | Prevents breaking existing contract tests while expanding full 8-class HFSS CAD/EM coverage |
| Permanently remove all 10 per-paper Python modeling scripts and fuse reusable capabilities into `antenna_recipe_v1` | Prevents single-paper overfitting; guarantees generalizable declarative modeling across arbitrary antennas |
| Enforce `preflight_check_modeling_plan` inside `_handle_build_project` before launching AEDT | Catches overlapping ports, undrilled dielectric intersections, and invalid AEDT units in ~10ms instead of wasting a 30s AEDT launch |
| Adopt GitHub Spec Kit (`.specify/` with `--script py`) + Planning with Files (`.planning/<PLAN_ID>/`) | Provides both spec-driven governance (`constitution.md` + `specs/`) and persistent disk working memory (`task_plan.md`, `findings.md`, `progress.md`) on Windows |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| `evidence.py` empty-list falsy fallback (`symbols=[]` reverting to C01 symbols) | Changed to `list(merged) if symbols is None else list(symbols)` |
| `builder.py` `_bounds_from_row` failed on 2D sheet `size={'x':1,'y':1}` missing `'z'` | Padded missing axes with `0.0` for dict sizes |
| `knowledge/manage.py` `save_registry(..., approval_hook=None)` broke 2-arg monkeypatch in `test_w05r2_probes.py` | Only pass `approval_hook` kwarg when `approval_hook is not None` |
| Windows PowerShell ExecutionPolicy blocked `.ps1` skill helper scripts | Used Git Bash (`C:\Program Files\Git\bin\sh.exe`) for Planning-with-Files `.sh` scripts and `specify init --script py` for Spec Kit |
