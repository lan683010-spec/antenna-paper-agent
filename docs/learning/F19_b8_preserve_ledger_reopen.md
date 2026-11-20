# F19 — 改参保留、账本身份与正式重开证据（b8）

## 目标

理解为何「工厂重算」仍可能毁掉材料/端口，为何 action-ledger 键不能冒充 SDK job id，以及交付为何不能信任手写 `ok/reopened` 布尔。

## 概念 → 代码 → 证据

| 概念 | 代码 | 证据 |
| --- | --- | --- |
| 定向改参 | `pipeline/proposal.py` 恢复 materials/port；`*_mm` 换算 | `test_b8g1_*` copper/CustomPort/75Ω |
| 缺字段拒绝 | 无 Demo 填补 | 缺 air_box → errors |
| store_key ≠ job id | `job_store.save_job` 保留 `external_job_id` | 重放返回 `live-job:…` |
| 唯一 attempt 计数 | `record_kind=analyze_attempt` | 预算2：第二 action 成功、第三拒绝 |
| 发送前预留 | `try_create_job` | 崩溃窗口仍占预算 |
| 桥接/join 截止 | adapter timeout + backend thread join | `state=unknown` 保留 identity |
| 正式 reopen | `delivery/reopen_evidence.py` ← builder | 布尔声明拒；工具产出可验 |

## 练习

1. 非默认材料端口计划只改 `length_mm`，断言材料/阻抗不变。  
2. 两次同 action submit，断言 `external_job_id` 不是 `action-ledger:…`。  
3. 手写仅 ok/reopened 的 reopen JSON，断言 `reopen_verified=false`。  

## 边界

离线替身通过 ≠ 真实 HFSS/DeepSeek 验收。C02 partial ≠ 完整复现。
