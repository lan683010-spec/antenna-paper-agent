# Coding conventions (public)

These rules apply to the antenna paper reproduction agent codebase. They replace any requirement to load private skills outside the repository.

## Structure

1. **Core**: cases, evidence, parameters, plans, budgets, reports.
2. **Solver adapters**: HFSS readonly / constrained create-save-reopen exist; Analyze/solve remain unauthorized until a later batch.
3. **Case configuration**: paper sources, targets, assumptions, port maps.

`case_id` must thread through caches, runs, and reports so papers never mix.

## Evidence and errors

- Missing values stay missing or explicitly null; do not substitute `0`.
- Same parameter names in different papers are not automatically the same geometry.
- Structural JSON validity ≠ evidence verification ≠ solve authorization.
- Offline batches keep `evidence_verified=false` and `solve_authorized=false` until later stages prove otherwise.

## Filesystem safety

- Resolve relative paths against the configured data workspace.
- Refuse path escape, input overwrite (including missing registered inputs), and non-exclusive report creation races for ordinary files.
- Symlink/junction escape checks cover components under the workspace; broader concurrent directory-link attacks may remain out of scope unless separately tested.

## Testing

Offline tests must run without API keys and without HFSS. Prefer per-test temporary workspaces created by the test itself.
