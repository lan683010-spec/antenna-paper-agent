# Feature Specification: Whole-Project Code Audit Remediation (39 Findings)

**Feature Branch**: `002-code-audit-remediation`
**Created**: 2026-12-02
**Status**: Completed & Verified (2026-12-03, `990 passed, 2 skipped, 0 failed`)
**Source Audit**: Read-only Codex audit `20261202-143930-codex-f05ca8` (`final.md`) covering 162 Python files / 60,001 LOC.

## Scope & Prioritized Remediation Batches

### Batch A — P0 Safety/Isolation & Security/Permission Boundaries (13 Findings)
- **P0-01**: Worker-enforced HMAC approval & mandatory 3D preflight for live `build_project`, `create_setup_and_sweep`, and `submit_analyze`; `pipeline/mainline.py:539` passes `enforce_approval=True` for live bridge builds.
- **P0-02**: Route `cli.py` `modeling-build --backend live` and `pipeline/mainline.py` live build through `BridgeBuildBackend` (fail closed if `bridge_python` is missing; never directly instantiate `LiveBuildBackend` in production CLI/pipeline).
- **P0-03**: Work-copy ownership ledger/marker recorded on creation/copy and verified before any write, setup creation, or solve so workspace-resident original `.aedt` projects cannot be mutated.
- **P1-01**: Remove bare `"analyze"` alias from `_bridge_worker.py` `OP_HANDLERS` and enforce shared `ALLOWED_OPS`.
- **P1-02**: Add `create_work_copy` and `delete_native_project` to `OPS_REQUIRE_CONTENT_HASH`, bind copy approval to source hash, and enforce approval consistently for Constitution high-risk ops.
- **P1-03**: Validate external approval trust directory isolation/permissions and harden trust-root verification for live high-risk ops.
- **P1-04**: Recompute knowledge permission snapshot on `agent/run.py` thread resume covering shared libraries, private sources, version pin, and case scope.
- **P1-05**: Enforce active `tool_profile` (e.g. `qa_readonly`) inside `agent/graph.py` tool execution and cached replay while keeping `TOOL_SCHEMAS=16 / ALLOWED_TOOL_NAMES=32` frozen.
- **P1-06**: Stop persisting plaintext API keys to JSON on disk in `ui/settings.py` (use env/in-memory session credentials per Constitution).
- **P1-07**: Enforce HTTPS for non-loopback vision endpoint URLs in `papers/vision_extract.py`.
- **P1-21**: Verify case ownership, storage namespace, staging identity, and sidecar inside the same lock in `rag/index.py` before dropping staged collections.
- **P2-01**: Use canonical JSON with named fields in `hfss/request_identity.py` solve approval hash.
- **P2-02**: Scan all candidate approval tokens before rejecting in `security/approval.py` so stale/mismatched tokens do not block a valid matching token.

### Batch B — Universal Modeling, PyAEDT 1.8.0 Live Backend, Solve & Job Store (13 Findings)
- **P1-08**: Restrict legacy `modeling/patch.py` factory to frozen regression/synthetic demo cases; real cases use `antenna_recipe_v1`.
- **P1-09**: Preserve parametric design variable expressions alongside numeric preflight bounds in `universal_recipe.py` / `live_build.py` so PyAEDT receives parametric expressions when defined.
- **P1-10**: Read `$` project variables via `project_variables` and design variables via `design_variables` in `hfss/live_build.py`.
- **P1-11**: Build unified HFSS session requests carrying `expected_executable` and `path_alias` in `solve/live_adapter.py`.
- **P1-12**: Key and verify `hfss/job_store.py` and `_bridge_worker.py` idempotency records by full request identity (work copy, design, setup, backend, request digest).
- **P1-13**: Remove unconditional recursive `*.semaphore` deletion from normal project open in `hfss/live_backend.py`.
- **P1-14**: Persist process creation time alongside PID and verify identity before force-termination in `hfss/live_backend.py` and `hfss/live_build.py`.
- **P1-15**: Use ledger-recorded `work_copy` (refusing mismatched requests) and guarantee `finally: _close_owned()` in `_bridge_worker.py` `_handle_query_solve`.
- **P1-16**: Check setup property update return values/errors, read back critical setup fields before saving, and stop silently switching sweep types in `hfss/live_backend.py`.
- **P2-06**: Lazily create Touchstone temporary directory only when needed inside validated ASCII workspace and clean it up in `hfss/live_backend.py`.
- **P2-07**: Enforce strict boolean `ok`, `operation`, and `protocol_version` envelope checks in `hfss/bridge.py` and `hfss/protocol.py`.
- **P2-14**: Serialize per-job updates with unique temporary files and fresh `updated_at` timestamps in `hfss/job_store.py`.
- **P3-01**: Remove duplicate `analyze_called=True` diagnostic for `query_solve_status` in `hfss/protocol.py`.

### Batch C — Vision Parsing, Metrics/Delivery Verification, Eval Harness, Resume & CLI (13 Findings)
- **P1-17**: Bind `farfield` export with case/run/job/data_hash and record in `RunRecord`; require ledger hash match for `ledger_verified=True`; enforce strict `owner` & real export attestation in `delivery/pack.py`.
- **P1-18**: Recompute S-parameter canonical body hash and verify against ledger in `delivery/pack.py` for `case_complete` delivery (reusing `resolve_verified_export`).
- **P1-19**: Fix `coupling_db` comparison in `experiments/verified_results.py` to accept/pass ordered `(port_i, port_j)` and build matching `TargetSpec` with `port_i`/`port_j`.
- **P1-20**: Normalize radiation/total efficiency (`0-1` ratio vs `%` with explicit unit) at import/validation boundary; refuse ambiguous unitless `> 1` values during target comparison.
- **P2-03**: Fix reversed argument order `merge_text_and_vision_specs(text_spec, spec)` in `papers/vision_extract.py:577`.
- **P2-04**: Preserve SI prefix case (`MΩ` vs `mΩ`) before unit normalization in `papers/vision_extract.py`.
- **P2-05**: Perform manifest read, `doc_id` merge, and write inside one transaction lock in `papers/registry.py`.
- **P2-08**: Verify nested `result.output_rel` (and required stage artifact paths/digests) before reusing cached stages in `pipeline/resume.py` / `mainline.py`.
- **P2-09**: Pre-validate all sources and destinations in `delivery/pack.py` `materialize_relocatable_pack`, fail closed on missing requested files, and prevent overwriting existing ZIP archives.
- **P2-10**: Distinguish empty/missing/unreadable historical cases in `eval/bad_patterns.py` and surface coverage honestly in `eval/harness.py`.
- **P2-11**: Align `n_ports` and `frequency_unit` requirements across `metrics/sparam.py`, `metrics/indicators.py`, and `metrics/touchstone.py`.
- **P2-12**: Validate S-parameter dataset once in `part5_cli.py` `_sparam_summary` and compute max coupling in a single `O(F * P^2)` pass.
- **P2-13**: Pass `p01_spec_path` from `run_full_automated_eval` through `_run_checker_calibration_module` to `_load_p01_facts`, recording actual source and field fallbacks.

## Non-Negotiable Constraints (`.specify/memory/constitution.md`)
- Preserve frozen counts: `BUILDER_OPERATIONS=6`, `ADVANCED_BUILDER_OPERATIONS=13`, `UNIVERSAL_CAD_OPERATIONS=19`, `TOOL_SCHEMAS=16`, `ALLOWED_TOOL_NAMES=32`, `PLANNED_EXTENSION_OPS` and bare `"analyze"` excluded from `ALLOWED_OPS`.
- Zero per-paper modeling scripts or family registrations.
- 100% offline testability (`0 failed` across full repository `pytest -q tests`), zero live AEDT launches, zero modifications to `G:\agent应用\十篇测试论文\`, zero `git commit`/`push`.
