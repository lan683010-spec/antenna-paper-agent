# F01：LangGraph 确定性工作流

## 学习范围与前置

- 前置：已理解 B01 的 `validate-config` / `inventory` 与工作区边界。
- 目标：用真实 LangGraph `StateGraph` 组织离线校验流程；理解条件边与手工 if/else 列表的差别。
- 建议时长：概念 20 分钟 + 读代码 30 分钟 + 改练习 40 分钟 + 测试 30 分钟。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| State | `antenna_agent.workflow.state.WorkflowState` |
| 节点 | `workflow.graph.node_validate/inventory/finalize` |
| 条件边 | `route_after_validate`（failed 跳过 inventory） |
| 运行入口 | `workflow.run.run_workflow` / CLI `workflow` |
| 轨迹证据 | `report["trace"]`（来自节点返回，非手写预期列表） |
| 真实图结构 | `demo-w01` 调用 `graph.get_graph().draw_mermaid()`，避免手写 Mermaid 漂移 |

## 运行例子

```powershell
$env:PYTHONPATH='src'
.\.venv-agent\Scripts\python.exe -m antenna_agent workflow --workspace PATH --config config/examples/config.example.json
.\.venv-agent\Scripts\python.exe -m antenna_agent demo-w01 --workspace PATH
```

非法配置轨迹应为 `validate → finalize`；缺证据为 `validate → inventory → finalize` 且退出码 3。

## 框架相对普通函数的职责

业务判断仍在原纯函数中；LangGraph 只负责状态传递、分支与有界步数。本模块是确定性 workflow，不是模型自主 Agent。

## W01-R 补充：输出归属

“路径在工作区内”≠“可以覆盖”。CLI/报告写出使用 `report_io.write_new_*` 与归属指针；演示与评测只写入自己新建的唯一目录。

## 练习

1. 在 `route_after_validate` 增加：当 `needs_evidence` 时也直接 finalize。运行 `tests/test_workflow_f01.py::test_workflow_needs_evidence_still_runs_inventory`，预期失败；再恢复。
2. 运行 `demo-w01`，对比报告中的 `workflow_mermaid` 与手写想象是否一致。

## 与大纲核对

对应开发大纲中“计划/状态机编排”学习增强；**不**表示 HFSS 或 DeepSeek Agent 已完成。用户是否掌握需自行练习后确认。
