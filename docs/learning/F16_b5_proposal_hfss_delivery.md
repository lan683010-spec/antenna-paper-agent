# F16 — 模型提案、HFSS MA 合同与交付一致性（b5）

## 概念

b5 把三条合同补齐：模型/工具提案必须进入公开返回并改变运行输入；Touchstone MA（HFSS SDK 默认）可解析为 RI；交付包拒绝错 case/失败摘要/假工程，且 relocatable 失败后落盘与返回一致。

## 代码入口

| 能力 | 位置 |
| --- | --- |
| 公开结果保留提案 | `agent/run.py::_public_result` |
| 提案工具 | `agent/tools.py::submit_structured_proposal` |
| 提案校验与尺寸叠加 | `pipeline/proposal.py` |
| 主线消费提案参数 | `pipeline/mainline.py`（run overlay + modeling dimensions） |
| Live 建模后端接入 | `pipeline/mainline.py::_stage_modeling` + `hfss/live_build.py` |
| MA→RI | `metrics/touchstone.py` |
| 可注入 SDK | `hfss/live_backend.py`（`injected_hfss`） |
| 预算：核数≠次数 | `hfss/_bridge_worker.py::_budget_ok` |
| 交付完整性 | `delivery/pack.py` |

## 运行证据

```text
python -m pytest tests/test_final_b5_three_groups.py -q
```

期望：提案参数改变 `proposal_run_parameters`；`max_cores` 单独不能过预算；MA 导出可解析；错 case/假 AEDT/缺中文报告不能 `delivery_complete`；relocatable 目录占用后 JSON/latest 均为 incomplete。

## 典型错误

- 只改 `plan_hash`/variants 数量，却不改频率或尺寸输入。
- 把 `max_cores` 当成 Analyze 次数预算。
- 假定 SDK 永远导出 RI（本机锁定路径默认 MA）。
- 交付函数内存改 `delivery_complete=false` 却不重写已落盘 JSON。

## 练习

1. 用同一 `model` 名提交两组不同 `length_mm`/`frequencies_ghz` 提案，断言 artifacts 中 parameters_hash 不同。
2. 写一行 `# GHz S MA R 50` Touchstone，确认导入后 `touchstone_source_format=="MA"` 且复数为 RI。
3. 故意占用 `relocatable_<run>` 目录，核对返回值与 `delivery_pack_latest.json` 一致为未完成。
