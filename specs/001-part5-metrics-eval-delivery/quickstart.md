# Quickstart Validation Guide: Part 5

## Prerequisites

- Environment: `G:\agent应用\项目\.venv-agent\Scripts\python.exe`
- Offline env vars:
  ```powershell
  $env:PYTHONPATH = "G:\agent应用\项目\src"
  $env:ANTENNA_AGENT_MODEL_CACHE = "G:\agent应用\项目\.cache\hf_models"
  $env:HF_HUB_OFFLINE = "1"
  ```

## 1. Run Part 5 Targeted & Regression Suites

```powershell
& "G:\agent应用\项目\.venv-agent\Scripts\python.exe" -m pytest -q `
  "tests\test_part5_metrics_eval_delivery.py" `
  "tests\test_w07_solve_metrics.py" `
  "tests\test_w07_experiments.py" `
  "tests\test_w09_plan_preflight_charts.py" `
  "tests\test_batch75_metrics_delivery.py" `
  "tests\test_agent_eval_suite.py" `
  "tests\test_knowledge_eval_bench.py" `
  "tests\test_part4_hfss_bridge_farfield_and_approval.py" `
  "tests\test_universal_modeling_framework.py"
```

Expected: `0 failed`, zero live AEDT launches, zero network calls.

## 2. CLI Smoke Checks (Offline)

1. **Conformance audit**:
   ```powershell
   & "G:\agent应用\项目\.venv-agent\Scripts\python.exe" -m antenna_agent.cli eval-run --conformance-only
   ```
   Expected: JSON with `"ok": true`, all 9 universal presets verified, zero per-paper scripts/families, frozen counts intact.

2. **Metrics & SVG charts**:
   Run `metrics-eval --workspace <tmp> --case-id DEMO --sparam-rel ... --farfield-rel ... --charts-dir-rel reports/development/inspect/DEMO`
   Expected: JSON with reflection/coupling/bandwidth/farfield summary and written `.svg` + `_data.json` files.

3. **Delivery packaging**:
   Run `deliver-pack --workspace <tmp> --case-id DEMO --run-id r1 --delivery-type offline_partial --make-relocatable`
   Expected: JSON with checklist, hashes, and verified relocatable ZIP archive.

## 3. Full Repository Offline Verification

```powershell
& "G:\agent应用\项目\.venv-agent\Scripts\python.exe" -m pytest -q tests
```

Expected: `0 failed` across the entire repository.
