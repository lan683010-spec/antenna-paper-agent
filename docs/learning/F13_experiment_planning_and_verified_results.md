# F13：实验规划与已验证结果

对应 T02/T03/T04/T07/T08 与 R11/R12/R16。在 F12（受控接线/检查）之上，区分 **来源 / 定位 / 数值 / 执行 / 收敛**，以及可比实验与伪真实榜。

## 1. 五层验证不要混谈

| 层 | 含义 | 常见误判 |
| --- | --- | --- |
| 来源 | 台账/导出/只读读回 | 相信调用者 `source_mode='live'` |
| 定位 | 设计/Setup/端口/工作副本身份 | schema/path 通过即“工程就绪” |
| 数值 | 指标数学（Scripted/Touchstone OK） | 数值好看 = 论文复现 |
| 执行 | Analyze/submit 是否真正发生 | 接口存在 = 已求解 |
| 收敛 | `numerically_converged is True` | 缺省/unknown 当通过 |

`verified_real` 榜：**必须** `ledger_verified` + 完成 + 收敛为 True + 导出 hash 核对。缺任一项 → 分析/合成视图，不是真实榜。

## 2. 可比实验

- `ExperimentPlan` / `VariantSpec`：**proposed only**，一次改一个已确认映射参数。
- 冲突证据保留各自来源（C01：`Xf` 的 0.7/1.55 mm；`d2` 缺值保持 unknown，禁止把 Xf 数值挪到 d2）；**禁止**自动选值；性能改进 ≠ 论文错字证明。
- `allowed_ops=[]` 显式空列表不回退授权；`proposed ≠ executable`。
- baseline/bundle/映射/权限变化 → 旧计划失效；规划不授予构建或求解权。

## 3. 伪真实榜反例

- 无台账：`live`+`succeeded`+任意 hash+`verified=true` → **不得** `verified_real`
- CLI/模型/缓存不得自填 `ledger_verified`；须经 `resolve_verified_export` / `compare_run_to_target`
- 同榜跨频率/阻抗/激励：默认返回分组或要求 `condition_group_id`，禁止混排
- 跨 case 台账：拒绝

## 4. 函数链（练习）

```text
run_production_pipeline / pipeline-run
  → build_run_bundle → validate_run_bundle
  → prepare_experiment_plan (proposed only)
  → prepare_solve_run → submit → query → export
  → compare_run_to_target (trusted) / keep_top_k(condition_group_id=…)
  → inspect_run(write_chart) → write_inspect_html
```

负例：改 Spec 留旧 hash 提交；坏 RunBundle 留旧 `bundle_hash` 复用/授权；缺收敛伪 live 入真实榜。

## 5. 与 F12 的衔接

F12 强调 worker/事务/只读与 Analyze 分离。本课强调：**只读预检成功 ≠ Analyze 授权**；**图表/指标来自同一已验证数据集**；合成图必须醒目标注。
