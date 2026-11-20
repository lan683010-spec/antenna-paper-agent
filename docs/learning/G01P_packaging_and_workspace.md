# Source tree, wheel install, and data workspace (G01-P)

## Concepts

| Layer | What it is | Common mistake |
| --- | --- | --- |
| Source tree (`src/antenna_agent`) | Editable code under development | Assuming `PYTHONPATH=src` proves packaging is correct |
| Built wheel | Distributable archive with modules + console entry points | Shipping without checking `antenna-agent` console script |
| Installed package (`site-packages`) | What end users import | Accidentally importing the repo `src` via env/cwd |
| Data workspace | Directory for configs/reports selected by `--workspace` / `ANTENNA_AGENT_WORKSPACE` | Writing reports into the package install directory |

## Verified mapping (local G01-P)

1. Build env installs `setuptools` / `wheel` / `build` only.
2. `python -m build --wheel --no-isolation` produces `antenna_agent-0.1.0b2-py3-none-any.whl`.
3. Clean run env installs that wheel with `--no-index --no-deps`.
4. `antenna_agent.__file__` points under the run env `site-packages`.
5. `python -m antenna_agent` and `antenna-agent` both work with an explicit data workspace.

Smoke entrypoint: `scripts/g01p_install_smoke.py` (must not rely on pytest `pythonpath=src`).

## Exercise

1. Temporarily remove `[project.scripts]` from `pyproject.toml` and rebuild the wheel.
2. Install into a fresh venv.
3. Observe: `python -m antenna_agent` may still work if `__main__.py` is packaged, but `antenna-agent` console command disappears.
4. Restore the scripts entry and rebuild.

This shows why source-tree pytest alone cannot catch a missing console entry point.
