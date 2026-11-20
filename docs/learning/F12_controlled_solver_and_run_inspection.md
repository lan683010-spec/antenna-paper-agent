# F12：受控求解接线与运行检查

对应 T03/T06/T07/T08 与 R11/R12/R16。在 F11（指标/对比）之上，本课覆盖 **worker 协议、提交事务、当前授权、RunBundle、只读检查视图**。本批 **不执行真实 Analyze**。

## 1. Worker 协议（固定操作，无自由代码）

桥接白名单（`antenna_agent.hfss.bridge.ALLOWED_OPS`）：

| 操作 | 作用 | Analyze？ |
|------|------|-----------|
| `ping` | 解释器可达性 | 否 |
| `read_readonly` | 只读打开工程清单 | 否 |
| `validate_solve_ready` | 路径/设计/Setup 预检 | 否 |
| `query_solve_status` | 查询已有作业（无作业→unknown） | 否 |
| `cancel_solve_owned` | 仅取消自有进程 | 否 |

`analyze` / 任意模型代码 **不在白名单**。协议校验见 `hfss/protocol.py`；worker 见 `_bridge_worker.py`。

## 2. 持久事务与副作用

`submit_solve_run` 在 **同一把 run 锁** 内：`读记录 → 判定 → 预留 attempts → 落盘 submitting → 调 backend`。

- **预算**：每次真实尝试都计数（含 failed），不豁免 prepared/failed。
- **边界后异常**：持久化为 `unknown`，禁止盲重发；先 `query_solve_run` 核对。
- **取消**：`cancel_requested` 与 `actually_cancelled` 分开。
- 事实在 `reports/development/solve_runs/...` 台账，不在模型 checkpoint。

## 3. 当前授权与 RunBundle

程序策略 `SolvePolicy`（默认 `allow_live_analyze=False`）：

- `spec.solve_authorized=true` **不够**；
- 环境变量 `ANTENNA_AGENT_ALLOW_LIVE_SOLVE` **不够**；
- 需要 `policy.allow_live_analyze`（及可选 RunBundle hash / work_copy pin）。

`build_run_bundle` / `prepare_run_bundle` 工具生成可审查准备包：`executable` 与 `analyze_authorized` 分开。准备包 **不等于** 已获求解授权。C01 缺端口/几何时显式阻塞，**不得**用 EngineeringDemo 默认值填空。

## 4. 真实只读 vs 真实求解

| 层级 | 含义 |
|------|------|
| stub / scaffold | 仅接口形状 |
| 代码已接线 | LiveSolveAdapter↔bridge 消息齐全 |
| 离线验证 | Scripted + 注入 worker 通过 |
| 真实只读预检 | 打开工作副本核对设计/Setup；**不要求** `solve_authorized` |
| 真实求解 | **本批未执行** Analyze |

分层字段：`schema_ok` / `paths_ok` / `model_verified` / `setup_verified` / `analyze_authorized`。path-schema 回显 **不是** 工程就绪。`validate_run_bundle` 汇总上述层；query/cancel 若仍为占位须诚实标注。

## 5. 运行视图与产物索引

- 工具 `inspect_run`（可选 `write_html`）→ 只读 HTML，无求解/删除按钮。
- 导出复用时 **重算正文 hash**，不信文件内 `data_hash`。
- Scripted 数据在 HTML 中醒目标注。

## 6. 真实函数链（练习）

```text
build_run_bundle → prepare_solve_run → submit_solve_run
  → query_solve_run → export_solve_data
  → compute_sparam_metrics → compare_experiment_report
  → inspect_run(write_html=true)
```

负例练习：Timeout 后状态为 `unknown`；改坏导出正文仍保留旧 hash → 复用拒绝；缺频率条件 → 不可比；scripted 与 live 分榜。

## 7. F11 订正要点

- Touchstone 1.x **两端口顺序**为 S11,S21,S12,S22；歧义 N 拒绝最小 N 猜测。
- 可比资格来自台账证据，不是调用者 `verified=true`。
- `keep_top_k` 必须同 `condition_group_id` / board，不能靠 `comparable=true` 绕过 metric。
