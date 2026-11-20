# DeepSeek 客户端解析（W02 / W02-R）

## 范围

实现可注入 transport 的官方 Chat Completions 客户端；默认自测用 `ScriptedTransport`，**不**把脚本 HTTP 成功当成 DeepSeek 服务已验证。真实调用需用户凭据与预算；本批交接若未提供则标 live 未执行。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 应用配置 | `llm/config.py`（HTTPS 白名单、thinking=disabled、stream=false、严格预算校验） |
| Transport | `llm/transport.py` |
| 客户端 | `llm/client.py` `chat_completions(..., remaining_http_attempts=)` |
| 错误类型 | `llm/errors.py`（超时 usage_unknown，不伪造成 0 消耗） |
| 请求账本 | `agent/request_ledger.py`（发送前 prepared；不保证恰好一次） |

请求体只含协议字段（model/messages/tools/stream/thinking/max_tokens）；`api_key_env`、重试上限等留在应用层。Authorization 仅出现在真实请求头；日志/报告中的 transport 记录为 `<redacted>`。

## 预算口径（W02-R）

- **模型轮数** `max_model_requests`：进入 model 节点并完成一轮决策的次数。
- **HTTP 尝试数** `max_http_attempts` / `remaining_http_attempts`：每次实际 `transport.request` 计一次；上限 1 时 429 后不得再发。
- **超时**：默认不自动重试（可能已计费）；若显式允许重试，未知用量历史不得被后续成功抹掉。
- **bool / 0**：`require_positive_int` 拒绝 bool；`coalesce_budget` 不把 0 当成缺省。

## 失败 → 修复

| 触发 | 错误 | 修复 | 断言 |
| --- | --- | --- | --- |
| 上限 1 + 429 | 重试发第 2 次 | `remaining_http_attempts` 与图共享 | `test_w02_01` |
| 超时 | 当免费失败重试 | 默认 `retry_timeouts=False` | 客户端返回 `timed_out` + `usage_unknown` |

## W02-R2：异常计数 ≠ 猜测

连续 3 次 429 时，异常对象必须带 `http_attempts==3`，图/账本/transport.calls 三者一致；禁止 `max(delta,1)` 把 3 压成 1。

**练习**

1. `ScriptedTransport` 仅准备一条 429，调用 `remaining_http_attempts=1`，断言抛出限流且 `request_count==1`。
2. 传入 `before_attempt`：在第 N 次调用里抛错，断言 `len(transport.calls)==N-1`（预留失败不得发送）。
3. 区分 **HTTP 单次 timeout**（`request_timeout_seconds`）与 **总墙钟预算**（图状态 `deadline_unix`）；前者在 client，后者在 graph，不可混用。
2. 三条 429 + `remaining_http_attempts=3`，断言 `exc.http_attempts==3` 且 `len(transport.calls)==3`（`test_r2_01`）。
3. 发送前 `reserve_attempt` 后崩溃，新进程读账本仍见 attempted（`test_r2_02`）。
