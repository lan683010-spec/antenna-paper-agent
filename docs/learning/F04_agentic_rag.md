# F04：Agentic RAG 与工具调用（含 W02-R 修复）

## 学习范围与前置

- 前置：F01 图、F02/F03 检索与引用核验、DeepSeek 配置样例。
- 目标：模型在**程序预算与权限**下选择检索工具；case_id/路径由可信状态注入；回答经既有 `verify_citations`。
- **不是**：自由改案例、执行任意代码、或已验收真实 DeepSeek 推理质量。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 工具 schema / 执行 | `agent/tools.py`（`TOOL_SCHEMAS` / `validate_tool_arguments` / `execute_tool`） |
| Schema 子集校验 | `agent/schema_validate.py`（禁 bool→int、额外字段） |
| 脚本化模型（契约） | `agent/mock_model.py`（`ScriptedModelAdapter`） |
| DeepSeek 客户端 | `llm/client.py`（`remaining_http_attempts`）+ `llm/transport.py` |
| 共享 HTTP 预算 | `agent/budget.py` + state `http_attempts`/`max_http_attempts` |
| 状态图 | `agent/graph.py`（prepare→model→tools↔interrupt→finalize） |
| 入口 | `agent/run.py` / CLI `agent-run`（`--enable-conflict-interrupt` 独立于 `--script`） |

## W02-R 失败 → 修复轨迹

| 触发 | 错误行为 | 原因 | 修复 | 精确断言 |
| --- | --- | --- | --- | --- |
| HTTP 上限 1 + 429 | 仍发第 2 次 | 客户端重试未共享剩余额度 | `remaining_http_attempts` + 图累计 `http_attempts` | `test_w02_01`：`len(calls)==1` |
| 同一查询重复命中 | `no_progress` 被重置 | 旧 evidence_id 当新进展 | 新证据 = 本次 ID − 先前 ID | `test_w02_02`：`stop_reason==no_progress` |
| 同批 search+finish | 直接 answered | 先 finish 后查冲突 | 接受 finish 前检查冲突 | `test_w02_05`：`status==interrupted` |
| `top_k=true` + 未声明字段 | `ok=true` | 未执行 schema | `validate_tool_arguments` | `test_w02_06` |
| `finish_reason=length` + `id=null` | 仍执行工具 | 未校验整批协议 | `_validate_tool_call_batch` | `test_w02_08`：`protocol_rejected` |

## 正常与失败轨迹（mock）

```powershell
.\.venv-agent\Scripts\python.exe -m antenna_agent agent-run --workspace PATH --case-id case_alpha --question "What is length_demo?" --mode mock --script two_search --no-enable-conflict-interrupt
.\.venv-agent\Scripts\python.exe -m antenna_agent agent-run --workspace PATH --case-id case_alpha --question "x" --mode mock --script illegal --no-enable-conflict-interrupt
.\.venv-agent\Scripts\python.exe -m antenna_agent demo-w02 --workspace PATH
```

- `two_search`：至少两次不同检索工具调用后结束。
- `illegal`：未知工具 → `stop_reason=illegal_tool`。
- `cross_case`：参数里夹 `case_id` → schema/权限拒绝。
- live + ScriptedTransport：验证 Authorization 与 tool_calls 往返；**不等于**官方服务可用。
- 声明预算（写入 state / 报告字段）**不等于**边界已生效：必须在 `node_model` / `node_tools` 入口检查 `deadline_*` 与 `max_context_chars`，超限只允许 `budget_exhausted` 收尾。

## W02-R2：字段存在 ≠ 接线有效

CLI 索引指针契约字段是 `collection`，读取 `collection_name` 会把有效集合丢掉（`test_r2_05`）。向量应先解析指针身份再加载缓存 embedding；resume 不得悄悄改 `expected_identity_key`。

**练习**

1. 把 `default_two_search_script` 第二次查询改成另一个词，跑 `test_two_search_path_changes_trace`，确认 trace/tool 次数仍 ≥2。
2. 断言 `keyword_search(top_k=True)` 被拒绝（`test_w02_06`）。
3. 断言 CLI `--allow-vector` 转发 `collection`→`collection_name`（`test_r2_05`）。
4. 三条 429 时 `http_attempts` 报告与实际 calls 同为 3（`test_r2_01`）。

## 大纲核对

对应 09 计划 F04 + W02-R/R2；mock 准确率不得写成真实模型能力；HFSS/求解仍未授权。
