# Implementation Plan: Whole-Project Code Audit Remediation

**Branch**: `002-code-audit-remediation` | **Date**: 2026-12-02 | **Spec**: [spec.md](./spec.md)

## Execution Strategy

Execute remediation in **3 sequential, independently verified Codex CLI batches** (`Batch A` → `Batch B` → `Batch C`), keeping each Codex run focused on cohesive modules so every batch completes cleanly and passes targeted offline `pytest` before moving on.

- **Quota Resilience**: If any Codex invocation fails due to usage/rate/quota limits, persist exact state in `.planning/2026-12-02-code-audit-remediation/progress.md`, schedule a 5-hour (`18000s`) cooldown timer, and automatically resume from the unfinished batch/task.
- **Backward Compatibility**: When tightening live approval/ownership/hash gates (`P0-01`..`P0-03`, `P1-02`, `P1-17`, `P1-18`, `P2-01`), update affected unit tests ONLY where a test intentionally asserted the buggy/old format (e.g., `solve_content_hash` concatenation vs canonical JSON) and preserve legitimate offline/scripted test workflows.
- **Verification**: Antigravity independently audits diffs and runs targeted pytest after each batch, then runs full-repo offline `pytest -q tests` (`0 failed`) after Batch C.
