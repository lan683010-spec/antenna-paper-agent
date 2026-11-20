# F14：生产主线入口（简图）

W10 生产入口，不另建演示框架。

```text
pipeline-run / run_production_pipeline(config)
  ├─ 输入/证据登记（缺则中文阻塞，不造零指标）
  ├─ case_doubt_experiment_plan  （proposed only）
  ├─ build_run_bundle → validate_run_bundle
  ├─ prepare_solve_run → submit_solve_run
  ├─ query_solve_run               （unknown 不重发）
  ├─ export_solve_data
  ├─ compare_run_to_target         （ledger_verified 仅服务解析）
  └─ inspect_run → write_inspect_html
```

| 命令 | 作用 |
| --- | --- |
| `pipeline-run` | 统一配置跑通主线（默认 scripted） |
| `verified-compare` | run_id→台账→导出→指标 |
| `live-run-request` | 真实运行请求就绪（本批不执行） |
| `case-draft` | 中文基准草稿 |
| `migration-preflight` | 第二 case 无求解迁移预检 |

C01 只是实例；核心不硬编码端口数/设计名。`allow_live_analyze` 默认 false。
