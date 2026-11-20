# F15：最终主线与接口（简图）

对应剩余开发总任务。讲解素材，不代表已授课或产品验收。

```text
pipeline-run
  ├─ paper_evidence / retrieve / optional agent / modeling
  ├─ experiment_plan (proposed only)
  ├─ gates（真实案例拒绝 Demo 默认）
  ├─ RunBundle → preflight（analyze = gated_by_policy）
  ├─ prepare → submit → query → export
  ├─ compare_run_to_target（ledger_verified 仅服务）
  └─ inspect / delivery pack

HTTP:  /v1/validate-config  /v1/pipeline-run  /v1/runs/{case}/{run}
MCP:   validate_config  get_run_status  pipeline_status_summary
```

| 概念 | 代码 | 运行证据 |
| --- | --- | --- |
| 生产主线 | `pipeline/mainline.py` | `FINAL_*` / pipeline summary |
| 可信比较 | `experiments/verified_results.py` | verified JSON/MD |
| Live 门控 | `solve/policy.py` + `live_adapter.py` | Analyze 默认 false |
| 本地 API | `http_api.py` | optional `[http]` |
| 边界案例 | `config/examples/cases/C03/` | C02 可登记公开 PDF；`migration_success` 仍为 false 直至支持建模+求解 |

典型错误：把 `solve_authorized` 当产品通过；用 EngineeringDemo 默认填 C01/C02；CLI 自填 `ledger_verified`。
