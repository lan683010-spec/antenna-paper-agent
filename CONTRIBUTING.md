# Contributing

This repository is being prepared for publication. License, visibility, and remote hosting are still chosen by the owner.

## What works today

Core offline CLI (declaration / evidence / agent / knowledge):

- `inventory`, `validate-config`
- `index-docs`, `retrieve`, `rag-answer`, `agent-run` / `agent-resume`
- `register-paper`, `paper-evidence`, `hfss-readonly`, `geometry-map`, `modeling-plan`, `modeling-build`
- `kb seed|register|list|show|validate|ingest|rebuild|disable|history|stats|health|route|formula`

Live HFSS uses a separate bridge interpreter; modeling-build does **not** solve. Paid DeepSeek is optional and off by default.

## Development setup

1. Use Python 3.11+.
2. Install editable package + test tools from the declared extra:

```text
python -m pip install -e ".[dev]"
```

   The `dev` extra installs `pytest`. It does not install HFSS/PyAEDT.
3. Provide a data workspace with `--workspace` or `ANTENNA_AGENT_WORKSPACE`. Relative paths resolve against that workspace, not the process cwd.
4. Run source-tree tests: `python -m pytest tests -q`.

For packaging checks, use a **separate** temporary venv, build with `python -m build --wheel --no-isolation`, install the wheel with `--no-index --no-deps`, clear `PYTHONPATH`, and run `scripts/g01p_install_smoke.py`. Do not treat source `PYTHONPATH=src` success as install verification.

Do not commit secrets, local HFSS configs, original papers, solver projects, or wheels under `dist/`.

## Coding conventions

- Prefer pure functions for validation and comparison; confine filesystem and solver I/O to outer layers.
- Never execute free-form Python or shell from papers/model output.
- Preserve raw expressions, units, and provenance labels.
- `approved` / `verified` fields in configs do not authorize solver execution.
- Output files use exclusive create under `WORKSPACE/reports/development` only.

See `docs/coding-conventions.md` for a longer summary suitable for reviewers who do not have local private skills.

## Pull requests

- Default CI is intended to run source pytest and an install-smoke job (no secrets, no HFSS). Local green checks do not prove GitHub Actions already ran.
- Describe what is implemented vs planned.
- Add or update tests for path safety, evidence status, and CLI exit codes when touching those areas.
