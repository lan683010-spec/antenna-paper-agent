# F18 — 几何工厂、预算落地与交付语义（b7）

## 目标

理解 b6 复查指出的三类缺口如何在代码中闭合，以及何为「离线合同通过」与「产品验收」的差别。

## 概念 → 代码 → 证据

| 概念 | 代码 | 证据 |
| --- | --- | --- |
| 提案尺寸经工厂重算 | `pipeline/proposal.py` → `build_center_fed_dipole_plan` | `test_b7g1_proposal_factory_recomputes_contacts`：gap=2 时臂缘 ±1 |
| 未支持参数 | `proposal_parameter_status[key]=unsupported` | 同测 `mystery_dim` |
| 可信预算字段 | `solve/policy.py` SolvePolicy | adapter 传入 worker payload |
| SDK 核数/截止 | `hfss/live_backend.py::analyze_setup` | `test_b7g2_*` cores 入 kwargs；wall→unknown |
| 同 action 不重 Analyze | `_bridge_worker` action ledger | `idempotent_replay=true`，计数不增 |
| 交付身份/来源 | `delivery/pack.py` | junk/scripted 不能 case_complete |
| 像工程 ≠ 重开 | `looks_like_project` / `reopen_verified` | 需 `project_reopen.json`+hash |
| C02 部分贴片 | `modeling/patch.py` | 须 `acknowledge_partial_patch`；`reproduction_complete=false` |

## 练习

1. 对默认偶极子应用 `length_mm=5,gap=2`，手算并断言接触边。  
2. 用注入 `analyze(**kwargs)` 替身确认 `cores` 到达；缩短 wall 得 `unknown`。  
3. 构造 `$begin`+scripted S 参数包，断言 `delivery_complete=false`。  
4. 打开 `cases/C02/structure_support.json`，解释为何 silent dipole 拒绝而 partial patch 仍非迁移成功。

## 边界

- text-parse C01 映射 ≠ live PyAEDT reopen。  
- partial patch ≠ 完整论文复现。  
- 测试通过 ≠ C01/C02 真实求解验收。
