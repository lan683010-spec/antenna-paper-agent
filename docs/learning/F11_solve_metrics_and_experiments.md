# F11：求解任务、S 参数指标与实验对比

## 学习范围与前置

- 前置：F10、W06-R2 页跨度收尾、R11/R12/R16、T03/T05/T06/T08。
- 目标：理解 **checkpoint ≠ 外部求解事实**、幂等/unknown、端口次序、确定性指标、可比实验与 top-3 索引；Scripted 数学数据 ≠ 真实 HFSS 通过。

## Checkpoint 与外部任务事实

| 存储 | 作用 |
| --- | --- |
| 模型 checkpoint / SQLite thread | 对话与工具轨迹 |
| `reports/development/solve_runs/...` RunRecord | 求解生命周期与副作用台账 |
| request ledger | HTTP/模型尝试；与求解次数分开计量 |

崩溃或超时后状态可为 `unknown`：**先核对再决定**，禁止无条件重发 Analyze。

## 求解执行链

```text
build_solve_spec / prepare_solve_run
  → 冻结 spec_hash、action_id、RunRecord(state=prepared)
submit_solve_run
  → submitting → running|failed|unknown（幂等：已 running/succeeded 不重提）
query_solve_run
  → 对账；unknown 保持 unknown
export_solve_data
  → antenna_agent.sparam_v1 JSON（绑定 case/run/spec/data_hash）
LiveSolveAdapter
  → 无程序授权或本批禁用时 analyze_called=false
```

缺 `design_name`/`setup_name`：**拒绝编造默认设计/Setup**。

## S 参数与端口次序

- 契约：`frequencies`、`s_ri[f][i][j]=[re,im]`、`port_order`、`reference_impedance_ohm`、源模式与收敛/达标分立字段。
- Touchstone 本批仅 `# … S RI R z0`；**拒绝 MA/DB 猜测**；**2.x 未实现则拒绝**（不可当 1.x 读）。
- Touchstone 1.x **两端口**数据序为 S11,S21,S12,S22（非行主序）；端口数歧义时拒绝，**不取最小 N**。
- 指标：`reflection_db` / `coupling_db` / `bandwidth_intervals_db`（仅采样点，不外推）/ `active_reflection_db`（零激励拒绝除零）。
- 导出复用：**重算正文 hash**，不信文件内 `data_hash` 字段。

## 实验对比与 keep_top_k=3

- TargetSpec 条件缺失或不一致 → 不可比、不排名（未知≠匹配）。
- 资格来自运行台账证据，**不是**调用者 `verified=true` 自证；scripted/mock 与 verified_real **分榜**。
- 未知缺失不填 0；优化增益 ≠ 论文错误已证实。
- `keep_top_k` 只写选择清单；同 `condition_group_id`；`comparable=true` **不能**绕过 metric mismatch。
- `selection_index_dry_run` **不删除**原件/数据/审计。
- failed/unknown/未验证候选不进入真实最佳列表；不同 case/指标条件不合排。
- 提交预算计入每一次真实尝试（含 failed）；边界后异常 → `unknown`，禁止盲重发（详见 F12）。

## 页跨度收尾（W07-A）

`verify_page_span_localization`：登记源 hash + **真实页文本** 校验页码/起止；缺页、越界、倒序拒绝。ID 可解析 ≠ 证据已验证。

## 独立练习

1. Scripted：prepare→submit→export→reflection_db→中文对比报告；确认 `hfss_solved=false`。
2. 构造 `unknown` 提交后新进程 resume：不得重发。
3. 伪造 `p999` / 越界 span：resolver 失败。
4. Touchstone MA 行：导入拒绝。
5. 零激励 active reflection：拒绝。
6. C01：只读疑点清单，不编造八端口假结果、不选定 Xf。

## 大纲核对

T03 / T05 / T06 / T08；R11 / R12 / R16。代码存在与离线通过 ≠ 真实环境已测。
