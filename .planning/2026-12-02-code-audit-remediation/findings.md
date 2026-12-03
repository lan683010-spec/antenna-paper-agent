# Findings & Decisions

## Source Audit
- Full read-only Codex audit `20261202-143930-codex-f05ca8` (`G:\agent应用\项目\.agent-runs\20261202-143930-codex-f05ca8\final.md`) scanned 162 Python files (60,001 LOC) and confirmed **39 real findings**: 3 P0, 21 P1, 14 P2, 1 P3.
- Spot-checked directly by Antigravity on source: `P0-01` (`pipeline/mainline.py:539`), `P0-02` (`cli.py:3162`, `pipeline/mainline.py:558-582`), `P1-01` (`_bridge_worker.py:1642`), `P1-05` (`agent/graph.py:1045`), `P1-19` (`verified_results.py:232-250`), `P2-03` (`vision_extract.py:577`).

## Governance & Invariants
- Governing spec: `specs/002-code-audit-remediation/{spec.md, plan.md, tasks.md}`
- Constitution: `.specify/memory/constitution.md` v1.0.0
- Frozen counts MUST remain unchanged: `BUILDER_OPERATIONS=6`, `ADVANCED_BUILDER_OPERATIONS=13`, `UNIVERSAL_CAD_OPERATIONS=19`, `TOOL_SCHEMAS=16`, `ALLOWED_TOOL_NAMES=32`, `PLANNED_EXTENSION_OPS` and bare `"analyze"` excluded from `ALLOWED_OPS`.
- Zero per-paper modeling scripts; never touch `G:\agent应用\十篇测试论文\`; never launch live AEDT; never `git commit`/`push`.
