# F05：Checkpoint、中断与跨进程恢复（含 W02-R 修复）

## 学习范围与前置

- 前置：F04 Agentic 图；理解向量库 ≠ 工作流状态。
- 目标：本地 SQLite checkpointer、冲突 interrupt、新进程 resume、配置摘要核对、预算累计与重复 resume 幂等。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| SQLite checkpointer | `agent/persistence.py` `open_sqlite_checkpointer` |
| 线程元数据 | `reports/development/agent_threads/<id>.json`（owner + case/config/retrieval） |
| 请求账本 | `agent/request_ledger.py`（prepared/attempted/completed/unknown；非恰好一次网络） |
| 单写锁 | `ThreadWriteGuard` |
| interrupt/resume | `agent/graph.py` `node_interrupt`（决定写入 messages）；`run.resume_agent` |
| 重复 run | `run_agent` 对已有 thread → `duplicate_run_rejected` |
| 状态查询 | CLI `agent-status` |

三种存储：

1. 论文向量索引（Chroma）— 证据内容  
2. 工作流 checkpoint（SQLite）— 图进度/消息  
3. 外部执行记录（本批仍无 HFSS）— 求解副作用  

Checkpoint **不**证明物理量已验证，也**不**保存 API 密钥。请求账本**不**声称数据库保证网络恰好一次。

## W02-R 失败 → 修复轨迹

| 触发 | 错误行为 | 原因 | 修复 | 精确断言 |
| --- | --- | --- | --- | --- |
| resume 省略 config，文件已改 | 仍 finished | 仅显式传 config 才算 hash | 始终从存储 `config_rel` 重算 | `test_w02_03`：`PathSafetyError` |
| 同 thread 再 run | 预算重置、trace 叠加 | 重新 `initial_agent_state` | 拒绝重复启动 | `test_w02_04`：`duplicate_run_rejected` |
| 冲突后 resume | 决定未进模型 messages | 只写 `user_decision` | 注入 `human_decision` 用户消息 | `test_w02_07`：marker 在 messages |
| CLI `--script conflict` | 控制 live 冲突开关 | 演示参数污染生产策略 | `--enable-conflict-interrupt` | CLI 与 script 解耦 |

## 运行例子

```powershell
# 进程 A：冲突中断（冲突策略独立于 --script）
.\.venv-agent\Scripts\python.exe -m antenna_agent agent-run --workspace PATH --case-id case_beta --question "conflict" --mode mock --script conflict --thread-id thr_demo --enable-conflict-interrupt --config config/examples/config.example.json

# 进程 B：恢复（另开 shell；省略 --config 仍会重核存储路径）
.\.venv-agent\Scripts\python.exe -m antenna_agent agent-resume --workspace PATH --thread-id thr_demo --case-id case_beta --decision "{\"chosen\":\"0.85 mm\"}" --script two_search
.\.venv-agent\Scripts\python.exe -m antenna_agent agent-status --workspace PATH --thread-id thr_demo
```

改配置文件内容后再 resume（即使省略 `--config`）→ 应因 `config_hash` 拒绝。错 case_id / 重复 run 同样拒绝。

## W02-R2：内存标记 ≠ 持久提交；原始确认 ≠ 派生状态

| 触发 | 错误 | 修复 | 断言 |
| --- | --- | --- | --- |
| `begin_operation` 后 `os._exit` | 账本 operations=0 | 每次状态变更立即 `save_ledger`+fsync | `test_r2_02` |
| 再提交原样 `{"chosen":"0.85 mm"}` | `no_pending_interrupt` | `raw_decision_digest` 与派生字段分离 | `test_r2_03` |
| resume 改 `expected_identity_key` | 仍 finished | 完整检索身份强制核对 | `test_r2_04` |
| 双进程重复 run/resume | 可能双推进 | 写锁内检查 + 决定幂等 | `test_agent_w02r2_concurrency` |

**练习**

1. 子进程中 `reserve_attempt` 后 `os._exit(73)`，断言磁盘 `http_attempts==1`（内存 `__exit__` 未跑也必须落盘）。
2. 对已完成 resume 再提交键序不同的同一决定，断言 `resume_idempotent` 且 `model_requests` 不变。
3. 断言 `validated`/`conflict_id` 不参与原始确认摘要比较。

## W02-R3：改局部快照 ≠ 改图状态；首发预留 ≠ 覆盖内部重试

| 失败模式 | 错误 | 修复 | 真实函数 |
| --- | --- | --- | --- |
| resume 对账只改本地 `values` 字典 | 账本已满仍再发 HTTP | `compiled.update_state(config, patch)` 后再 `Command(resume=...)` | `run.resume_agent` |
| 仅在 `chat_completions` 入口 reserve 一次 | 内部 429 重试未预留，`os._exit` 只见 1 | `before_attempt` 每次 transport 发送前 `reserve_attempt` | `llm.client.DeepSeekClient.chat_completions` + `graph.node_model` |
| state 有 `max_wall_seconds`/`max_context_chars` 字段 | 报告看起来有界，图未检查 | `deadline_unix`/`max_context_chars` 在 model/tools 入口硬停 | `graph._deadline_stop` / `node_model` |

**严格练习**

1. 构造 checkpoint `http_attempts=1`、磁盘账本 `=2`、cap=2；resume 后断言 `len(transport.calls)==0` 且报告/账本/status 对账均为 2（见 `test_r3_01`）。
2. 子进程 transport 第 2 次入口 `os._exit(73)`；断言磁盘 `http_attempts==2` 且 `reserved_attempts>=2`（见 `test_r3_02`）。
3. `max_context_chars` 小于已有 messages 总长时，断言 adapter 回调次数为 0 且 `stop_reason==max_context_chars`（禁止把 `finished` 算通过）。

## 大纲核对

对应 09 计划 F05 + W02-R/R2/R3；跨进程必须用真实新 Python 进程；checkpoint 存在 ≠ 账本已提交；声明预算 ≠ 实际边界检查。
