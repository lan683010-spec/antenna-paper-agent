# Antenna paper reproduction agent

AI-assisted workflow for reproducing antenna papers with constrained tools, evidence tracking, and HFSS adapters.

The first validation case is a 1×8 mmWave magnetoelectric dipole array (**C01** only). The product is not a fixed eight-port script and does not claim automatic reproduction of arbitrary antennas.

**Suggested public repository name:** `antenna-paper-agent` (owner, visibility, and license are still undecided).

## What works now

| Feature | Status |
| --- | --- |
| `inventory` / `validate-config` offline CLI | Available (declaration-only) |
| `pipeline-run` production mainline | Available (scripted by default; live gated) |
| `offline-demo` one-command full offline entry | Available (assets→RAG→mock agent→solve→partial delivery) |
| `verified-compare` trusted ledger path | Available |
| Wheel build + install-state smoke | Available for offline core |
| `workflow` LangGraph + SQLite resume | Available via optional `[workflow]` / `.venv-agent` |
| Document chunking + keyword/vector RAG | Available via optional `[rag]` |
| DeepSeek tool loop | Wired (`agent-run`); live needs `DEEPSEEK_API_KEY` + budget |
| HFSS readonly / build / gated Analyze | Wired; Analyze default **off** (program policy) |
| Local HTTP API | Optional `[http]` — `python -m antenna_agent.http_api` |
| MCP status/validate tools | `python -m antenna_agent.mcp_server` |
| C02 migration / C03 boundaries | Public arXiv PDF + partial patch factory (SRR still unsupported); `migration_success=false` until full build+solve |

Declaration `valid` does **not** mean geometry was checked, a solve ran, or paper metrics matched. Offline scripted success is **not** a live HFSS pass.

## Production entry

```powershell
python -m antenna_agent pipeline-run --workspace .\my_workspace --config config/examples/pipeline.engineering_demo.json
python -m antenna_agent case-draft --workspace .\my_workspace --case-id C01
python -m antenna_agent live-run-request --workspace .\my_workspace --case-id C01
```

### One-command offline full demo (主体入口)

Runs packaged demo assets through evidence → index/RAG → mock agent tool loop → modeling → scripted solve → Chinese report → `offline_partial` delivery checklist. Does **not** call live DeepSeek or HFSS.

Needs LangGraph + text splitters for the mock agent / chunk path. Prefer `[agent]` in a source tree, or install the minimal set (avoids pulling torch via full `[rag]`):

```powershell
python -m venv .venv-agent
.\.venv-agent\Scripts\python.exe -m pip install -e ".[agent]"
New-Item -ItemType Directory -Force -Path .\my_workspace | Out-Null
.\.venv-agent\Scripts\python.exe -m antenna_agent offline-demo --workspace .\my_workspace
```

Independent wheel install (after `python -m build --wheel`):

```powershell
.\.venv-app\Scripts\python.exe -m pip install .\dist\antenna_agent-0.11.0b9-py3-none-any.whl
.\.venv-app\Scripts\python.exe -m pip install "langgraph>=0.2" "langgraph-checkpoint-sqlite>=2.0" "langchain-core>=0.3" "langchain-text-splitters>=0.3" "pypdf>=5"
.\.venv-app\Scripts\python.exe -m antenna_agent offline-demo --workspace .\my_workspace
```

Demo assets ship inside the package (`antenna_agent/data/demo/`); the command stages them into the data workspace. `pipeline.engineering_demo.json` still skips early stages and is for solve/report rehearsal only.

Live Analyze / paid DeepSeek / GitHub publish are **not** auto-approved. See `reports/development/FINAL_decision_request.json`.

## Requirements

- Python 3.11+
- Offline core runtime dependencies: **none**
- Dev/test optional extra: `pytest` via `pip install -e ".[dev]"`
- Build tools (for packaging): `setuptools`, `wheel`, `build`
- Optional local HFSS stack: see `requirements.lock.txt` on machines that already validated PyAEDT (not claimed portable; not part of the offline core)

## Install from a wheel (verified path)

Commands below were exercised in an independent temporary venv (not the project HFSS `.venv`).

### PowerShell

```powershell
python -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install --upgrade pip
.\.venv-app\Scripts\python.exe -m pip install --no-index --no-deps .\dist\antenna_agent-0.2.0b1-py3-none-any.whl
```

### bash / zsh

```bash
python -m venv .venv-app
.venv-app/bin/python -m pip install --upgrade pip
.venv-app/bin/python -m pip install --no-index --no-deps ./dist/antenna_agent-0.2.0b1-py3-none-any.whl
```

Build a wheel first (separate build env recommended):

```powershell
python -m pip install "setuptools>=68" wheel build
python -m build --wheel --outdir dist --no-isolation
```

### First data workspace

Copy synthetic examples into a data directory you own (ASCII or non-ASCII names are both fine):

```powershell
New-Item -ItemType Directory -Force -Path .\my_workspace\config\examples | Out-Null
Copy-Item .\config\examples\config*.json .\my_workspace\config\examples\
Copy-Item .\config\examples\manifest.example.json .\my_workspace\config\examples\
```

Run (PowerShell):

```powershell
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
.\.venv-app\Scripts\antenna-agent.exe inventory --workspace .\my_workspace
.\.venv-app\Scripts\python.exe -m antenna_agent validate-config --config config/examples/config.example.json --workspace .\my_workspace
```

bash:

```bash
unset PYTHONPATH
.venv-app/bin/antenna-agent inventory --workspace ./my_workspace
.venv-app/bin/python -m antenna_agent validate-config --config config/examples/config.example.json --workspace ./my_workspace
```

Data workspace resolution:

1. `--workspace`
2. environment variable `ANTENNA_AGENT_WORKSPACE`
3. otherwise a structured configuration error (never silently use `site-packages`)

Relative inputs/outputs resolve against the data workspace, independent of the process cwd. Optional `--output` may only create a new file under `WORKSPACE/reports/development` (exclusive create, UTF-8). JSON on stdout is always UTF-8 bytes.

## Optional workflow / RAG environment

Use a separate orchestration venv (do not mix into the HFSS `.venv`):

```powershell
python -m venv .venv-agent
.\.venv-agent\Scripts\python.exe -m pip install -e ".[agent]"
```

Extras: `[workflow]`, `[rag]`, `[dev]`, `[agent]` (combo). Framework imports are lazy; offline core CLI still works without them.

Useful commands:

```powershell
.\.venv-agent\Scripts\python.exe -m antenna_agent workflow --workspace PATH --config config/examples/config.example.json
.\.venv-agent\Scripts\python.exe -m antenna_agent index-docs --workspace PATH --case-id case_alpha --source config/examples/cases/case_alpha/paper_en.txt
.\.venv-agent\Scripts\python.exe -m antenna_agent retrieve --workspace PATH --case-id case_alpha --query "length_demo" --method keyword
.\.venv-agent\Scripts\python.exe -m antenna_agent rag-answer --workspace PATH --case-id case_alpha --query "length_demo" --generator mock
.\.venv-agent\Scripts\python.exe -m antenna_agent demo-w01 --workspace PATH
```

## Source-tree development (not a substitute for install verification)

### PowerShell

```powershell
$env:PYTHONPATH = "src"
python -m antenna_agent inventory --workspace PATH\to\data_workspace
python -m pip install -e ".[dev]"   # installs pytest from the dev extra
python -m pytest tests -q -m "not embedding"
```

### bash

```bash
export PYTHONPATH=src
python -m antenna_agent inventory --workspace /path/to/data_workspace
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

`pytest`’s `pythonpath = ["src"]` is a **source-tree convenience**. Install-state checks must clear `PYTHONPATH` and load the package from `site-packages` (see `scripts/g01p_install_smoke.py`).

## 上下文与预算口径

默认 mock 模式按字符（200k 软 / 600k 硬）；live + token_budget_enabled 且 meter
可用时按 token（登记窗口 1M，r≥0.40 普通压缩、r≥0.98 紧急压缩）。
request_estimate 是估算，不是账单；只有注入 meter 的测试用例在其注入计量规则下
是精确值，不代表服务端精确 token。两套阈值不做换算，互不替代。
显式配置以当次状态为准；context_report 的缺失数值填 0，不代表实际默认阈值为 0。

结果中的 `context_report` 提供模式、次数、最近压缩策略、前后字符数和当次限额。
Token 模式同时设置 `max_context_chars` 时只追加单位差异 warning，不改变执行顺序。

## Configuration examples

- `config/examples/config.example.json` — synthetic 8-port declaration fixture
- `config/examples/config.port1.json` / `config.port2.json` — other port counts
- `config/examples/deepseek.example.json` — **no-secret** DeepSeek client sketch (loader not implemented yet)

## Documentation

- [Product overview](docs/overview.md)
- [Coding conventions](docs/coding-conventions.md)
- [Contributing](CONTRIBUTING.md)
- [Learning index](docs/learning/README.md)
- [Packaging vs workspace](docs/learning/G01P_packaging_and_workspace.md)

Maintainer-only local notes may live under gitignored `开发文档/` and `reports/` on development machines. Public clones should not need those paths.

## Local HFSS environment (optional, machine-specific)

| Item | Local record |
| --- | --- |
| Interpreter | project `.venv` (gitignored) |
| Lock file | `requirements.lock.txt` |
| HFSS config example path | `config/hfss.json` (gitignored; machine local) |
| Checker script | `scripts/check_hfss.py` |

Do not treat lock-file success on one PC as proof for every platform. Do not install packaging tools into that environment for G01-P-style verification.

## Safety defaults

- Original solver projects stay read-only; edits use independent copies (future batches).
- Config flags such as `approved=true` never authorize solves.
- Offline reports keep `evidence_verified=false`, `validation_scope=declarations_only`, `solve_authorized=false`, `hfss_executed=false`.

## CI note

`.github/workflows/ci.yml` includes source tests and an install-smoke job. Local success does **not** mean GitHub Actions has already run on a remote repository.

## Not decided / not in this batch

- Choosing a license or making the repository public
- Creating remotes / pushing
- Uploading real papers or `.aedt` projects
- Installing LangGraph or calling DeepSeek
