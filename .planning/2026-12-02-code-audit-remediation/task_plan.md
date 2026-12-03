# Task Plan: Whole-Project Code Audit Remediation (39 Findings)

## Goal
Remediate all 39 verified findings (3 P0, 21 P1, 14 P2, 1 P3) from read-only Codex audit `20261202-143930-codex-f05ca8` via 3 sequential Codex CLI batches under GitHub Spec Kit (`specs/002-code-audit-remediation/`) and Planning-with-Files tracking, with automatic 5-hour retry on Codex quota exhaustion and 100% offline regression verification.

## Next Step
All 39 findings remediated and verified across the full offline repository test suite (`990 passed, 2 skipped, 0 failed`) and `eval-run --conformance-only` (`5/5` checks passed).

## Current Phase
Complete

## Phases

### Phase 1: Batch A — P0 Safety/Isolation & Security/Permission Boundaries (13 Findings)
- [x] Fix `P0-01`, `P0-02`, `P0-03` (mandatory worker approval/preflight, eliminate direct `LiveBuildBackend` bypasses, work-copy ownership ledger/verification)
- [x] Fix `P1-01`, `P1-02`, `P1-03`, `P2-01`, `P2-02` (remove worker `"analyze"` alias, content-hash bindings, trust-root hardening, canonical JSON solve hash, multi-token scan)
- [x] Fix `P1-04`, `P1-05`, `P1-06`, `P1-07`, `P1-21` (resume permission recompute, runtime `tool_profile` enforcement, no plaintext API key persistence, HTTPS vision client, locked RAG staged collection drop)
- [x] Verify Batch A diff and targeted offline tests (`0 failed` across 23 suites)
- **Status:** complete

### Phase 2: Batch B — Universal Modeling, PyAEDT 1.8.0 Live Backend, Solve & Job Store (13 Findings)
- [x] Fix `P1-08`, `P1-09`, `P1-10` (restrict legacy patch factory to frozen demos, parametric CAD expressions, `$` project variable readback)
- [x] Fix `P1-11`, `P1-12`, `P2-14` (`LiveSolveAdapter` executable/path_alias, full-identity job idempotency, atomic serialized job writes)
- [x] Fix `P1-13`, `P1-14`, `P1-15`, `P1-16`, `P2-06`, `P2-07`, `P3-01` (semaphore safety, PID+create_time verification, query_solve ledger path & `finally`, setup readback without silent sweep switch, lazy ASCII Touchstone temp dir, strict protocol checks)
- [x] Verify Batch B diff and targeted offline tests (`246 passed, 0 failed` across 16 suites)
- **Status:** complete

### Phase 3: Batch C — Vision Parsing, Metrics/Delivery Verification, Eval Harness, Resume & CLI (13 Findings)
- [x] Fix `P2-03`, `P2-04`, `P2-05` (reversed merge args, SI prefix case `MΩ`/`mΩ`, locked papers registry)
- [x] Fix `P1-17`, `P1-18`, `P1-19`, `P1-20` (farfield ledger/hash binding, `case_complete` S-param & farfield verification, ordered `coupling_db` ports, efficiency ratio vs `%` normalization)
- [x] Fix `P2-08`, `P2-09`, `P2-10`, `P2-11`, `P2-12`, `P2-13` (nested resume artifact check, atomic relocatable pack, historical eval coverage, S-param required fields, `O(F*P^2)` coupling loop, forward `p01_spec_path`)
- [x] Verify Batch C diff and full repository offline pytest (`990 passed, 2 skipped, 0 failed`)
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Split 39 fixes into 3 cohesive batches (A: Security/P0, B: Modeling/Bridge/PyAEDT, C: Papers/Metrics/Delivery/Eval) | Prevents Codex context bloat/timeouts and enables clean checkpoints if a 5-hour quota cooldown triggers |
| Use native `python -m agentctl wait <task_id>` + `schedule(DurationSeconds=18000)` on quota exhaustion | Consumes 0 polling tokens while waiting and honors the user's 5-hour automatic retry mandate |

Batch B 授权范围为 R009–R015。本轮运行 py_compile，主机执行 pytest。
2026-12-03 Batch C 已开始。R016–R021 由本轮实现并编译，pytest 由主机执行。
