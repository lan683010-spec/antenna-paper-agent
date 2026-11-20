# F17 — 架构总览与 T/R 对照（讲解用）

## 一条主线

```text
论文登记 → 证据 → RAG/知识分层 → Agent 工具环（提案）
  → ModelingPlan/Build → SolveSpec/Adapter/Worker/Backend
  → 指标/可信比较 → 中文报告 → 交付包
```

入口：`pipeline/mainline.py::run_production_pipeline`；CLI `pipeline-run`；HTTP/MCP 复用同一业务函数。

## 分层

| 层 | 职责 | 代码 |
| --- | --- | --- |
| 案例 | PDF/证据/结构支持/配置 | `cases/<id>/`, `papers/` |
| 共享知识 | 理论/手册/API/示例（非论文事实） | `knowledge/` |
| Agent | 工具白名单、预算、恢复 | `agent/` |
| 建模 | Plan、白名单 builder、LiveBuild | `modeling/`, `hfss/live_build.py` |
| 求解 | Spec、adapter、worker、backend | `solve/`, `hfss/` |
| 交付 | 清单、PDF、relocatable | `delivery/` |

## 与大纲任务的对应（摘要）

详见交接 `FINAL_handoff.md` 中 T00–T09 / R01–R17 表。讲解时强调：离线契约通过 ≠ C01/C02 真实求解验收。

## 练习

1. 从 `pipeline.engineering_demo.json` 跑通 scripted 主线，指出哪一步把 `hfss_solved` 设为 false。  
2. 对 C02 打开 `structure_support.json`，解释为何 `run_modeling_build` 应被拒绝。  
3. 用 `agent_proposal_variants` 配置 mock agent，确认 artifacts 中出现不同 `parameters_hash`。
