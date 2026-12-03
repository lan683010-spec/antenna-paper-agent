# Tasks: Whole-Project Code Audit Remediation (39 Findings)

**Input**: `specs/002-code-audit-remediation/spec.md`, `specs/002-code-audit-remediation/plan.md`, `.specify/memory/constitution.md`

## Phase 1: Batch A — P0 Safety/Isolation & Security/Permission Boundaries (13 Findings)
- [x] R001 [BatchA] Fix `P0-01`: worker-enforced approval & mandatory 3D preflight for live `build_project`/`create_setup_and_sweep`/`submit_analyze` in `src/antenna_agent/hfss/_bridge_worker.py`, `src/antenna_agent/hfss/bridge_build.py`, and `src/antenna_agent/pipeline/mainline.py`
- [x] R002 [BatchA] Fix `P0-02`: route `modeling-build --backend live` (`src/antenna_agent/cli.py`) and live mainline build (`src/antenna_agent/pipeline/mainline.py`) through `BridgeBuildBackend` (fail closed without `bridge_python`)
- [x] R003 [BatchA] Fix `P0-03`: record and verify application-owned work-copy ownership before write/setup/solve in `src/antenna_agent/hfss/copy_guard.py`, `src/antenna_agent/hfss/request_identity.py`, `src/antenna_agent/hfss/cli_commands.py`, `src/antenna_agent/hfss/_bridge_worker.py`, and `src/antenna_agent/hfss/live_backend.py`
- [x] R004 [BatchA] Fix `P1-01`: remove bare `"analyze"` alias from `_bridge_worker.py` `OP_HANDLERS` and validate against shared `ALLOWED_OPS`
- [x] R005 [BatchA] Fix `P1-02`, `P1-03`, `P2-01`, `P2-02`: add `create_work_copy` & `delete_native_project` to `OPS_REQUIRE_CONTENT_HASH`, bind copy source hash in `copy_guard.py`, harden trust-dir validation & multi-token scanning in `src/antenna_agent/security/approval.py`, and switch solve hash to canonical JSON in `src/antenna_agent/hfss/request_identity.py`
- [x] R006 [BatchA] Fix `P1-04`, `P1-05`: recompute knowledge permission snapshot on resume in `src/antenna_agent/agent/run.py` / `tools.py`; enforce active `tool_profile` in `src/antenna_agent/agent/graph.py`
- [x] R007 [BatchA] Fix `P1-06`, `P1-07`, `P1-21`: stop plaintext API key persistence in `src/antenna_agent/ui/settings.py`; enforce HTTPS for non-loopback vision URLs in `src/antenna_agent/papers/vision_extract.py`; verify case/namespace/staging ownership under lock before dropping collections in `src/antenna_agent/rag/index.py`
- [x] R008 [BatchA] Add targeted Batch A regression tests in `tests/test_audit_remediation_batch_a.py` and verify Batch A suites pass offline

## Phase 2: Batch B — Universal Modeling, PyAEDT 1.8.0 Live Backend, Solve & Job Store (13 Findings)
- [x] R009 [BatchB] Fix `P1-08`: restrict `src/antenna_agent/modeling/patch.py` to frozen regression/synthetic demo cases in `src/antenna_agent/pipeline/mainline.py`
- [x] R010 [BatchB] Fix `P1-09`, `P1-10`: preserve parametric expressions for PyAEDT CAD creation in `src/antenna_agent/modeling/universal_recipe.py` & `src/antenna_agent/hfss/live_build.py`; check `$` project variables via `project_variables` in `src/antenna_agent/hfss/live_build.py`
- [x] R011 [BatchB] Fix `P1-11`: include `expected_executable` and `path_alias` in `src/antenna_agent/solve/live_adapter.py`
- [x] R012 [BatchB] Fix `P1-12`, `P2-14`: key/verify job idempotency by full request identity and serialize atomic writes with updated `updated_at` in `src/antenna_agent/hfss/job_store.py` & `src/antenna_agent/hfss/_bridge_worker.py`
- [x] R013 [BatchB] Fix `P1-13`, `P1-14`, `P1-15`, `P1-16`, `P2-06`: remove blind `*.semaphore` deletion, verify PID + create_time before terminate, enforce ledger `work_copy` + `finally: _close_owned()` in `_handle_query_solve`, check setup update return values/readback without silent sweep fallback, and lazily create/clean ASCII Touchstone temp dir in `src/antenna_agent/hfss/live_backend.py`, `live_build.py`, `_bridge_worker.py`
- [x] R014 [BatchB] Fix `P2-07`, `P3-01`: enforce strict boolean `ok` + `operation`/`protocol_version` checks in `src/antenna_agent/hfss/bridge.py` & `protocol.py`, and deduplicate `query_solve_status` `analyze_called` diagnostic
- [x] R015 [BatchB] Add targeted Batch B regression tests in `tests/test_audit_remediation_batch_b.py` and verify Batch B suites pass offline

## Phase 3: Batch C — Vision Parsing, Metrics/Delivery Verification, Eval Harness, Resume & CLI (13 Findings)
- [x] R016 [BatchC] Fix `P2-03`, `P2-04`, `P2-05`: fix `merge_text_and_vision_specs(text_spec, spec)` arg order & preserve SI prefix case (`MΩ`/`mΩ`) in `src/antenna_agent/papers/vision_extract.py`; lock read+merge+write in `src/antenna_agent/papers/registry.py`
- [x] R017 [BatchC] Fix `P1-17`, `P1-18`: bind far-field exports with case/run/job/hash, require ledger hash verification for `ledger_verified=True`, and verify S-param & far-field body hash/ledger/owner/attestation in `src/antenna_agent/hfss/cli_commands.py`, `src/antenna_agent/experiments/verified_results.py`, and `src/antenna_agent/delivery/pack.py`
- [x] R018 [BatchC] Fix `P1-19`, `P1-20`, `P2-11`, `P2-12`: fix `coupling_db` ordered `(port_i, port_j)` target comparison in `experiments/verified_results.py`; normalize efficiency ratio vs `%` in `hfss/farfield.py` & `metrics/pattern.py`; align `n_ports`/`frequency_unit` across `metrics/{sparam,indicators,touchstone}.py`; optimize coupling loop in `src/antenna_agent/part5_cli.py`
- [x] R019 [BatchC] Fix `P2-08`, `P2-09`: verify nested `result.output_rel` in `src/antenna_agent/pipeline/resume.py` / `mainline.py`; harden `materialize_relocatable_pack` in `src/antenna_agent/delivery/pack.py`
- [x] R020 [BatchC] Fix `P2-10`, `P2-13`: surface missing/unreadable historical case coverage in `src/antenna_agent/eval/bad_patterns.py` & `eval/harness.py`, and forward `p01_spec_path` into `_load_p01_facts`
- [x] R021 [BatchC] Add targeted Batch C regression tests in `tests/test_audit_remediation_batch_c.py` and verify full repository offline `pytest -q tests` (`0 failed`)
