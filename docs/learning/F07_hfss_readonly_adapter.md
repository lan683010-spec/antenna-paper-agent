# F07：HFSS 只读适配与自有会话

## 学习范围与前置

- 前置：路径安全、证据语义（未求解 ≠ 已验证）。
- 目标：只打开**独立工作副本**，读取变量/端口/Setup 概要；不 Analyze、不改参、不关闭外来会话。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 副本准备 / 哈希 | `hfss/copy_guard.py` `prepare_work_copy`（独占创建） |
| 编排 | `hfss/readonly.py` `ReadOnlyHfssAdapter` |
| 离线替身 | `hfss/scripted.py` `ScriptedHfssBackend` |
| 实机后端 | `hfss/live_backend.py` `LivePyaedtBackend` |
| JSON 桥 | `hfss/bridge.py` + `hfss/protocol.py`（共享版本化合同） |
| Worker | `hfss/_bridge_worker.py`（`pack_read_readonly_response`） |
| 只读报告工具 | `agent/tools.py` `read_hfss_readonly_report` |
| CLI | `hfss-readonly --backend scripted\|bridge` |

安全要点：

- 副本 ≠ 原件（拒绝 samefile / symlink）
- 缺设计先列设计再拒绝，不隐式建空设计
- **成功打开 ≠ 无部分资源**：Desktop 已创建但选设计失败仍须释放
- 只 `close_project(save=False)` + `release_desktop` **owned** 会话
- **释放失败 ≠ 可丢报告**：`close_owned` 抛异常也写入结构化 `release`，hash 仍核对
- worker 退出 ≠ AEDT 已结束；超时记 `aedt_release.status=unknown`，不全局 kill
- 未读实体/材料/sweep 标 `not_read` / `unknown`，不得硬写 `[]` 冒充没有
- `hfss_solved` / `solve_authorized` 恒 false
- **孤立 mock 响应 ≠ 真实双方协议**：bridge 与 worker 共用 `protocol.py`；成功看 `business_ok`（`ok`+`source_unchanged`+`release=succeeded`+exit 0），不只看字段是否存在

## 一次成功 / 一次失败

1. **成功（scripted）**：同字节 source/copy → `read_completed` 且 `release.status=succeeded`。
2. **失败（部分打开）**：Desktop 创建后缺设计 → `close` 仍调用，`partial_open=true`。
3. **失败（release 抛异常）**：结构化 `release.status=failed`，主读取结果仍保留，`ok=false`。
4. **失败（旧嵌套合同）**：仅 `{"ok":true,"report":{...}}` 缺顶层字段 → bridge `contract_ok=false`。
5. **成功（真实 worker stdout）**：调用 `_bridge_worker.main()` 序列化，再交给 `run_bridge` 解析 → `status=ok`。

## 练习（严格独立）

1. 自定义 backend：`open_project` 设 `opened=True` 后抛错，断言 `close_owned` 调用次数为 1。
2. `raise_on_release` 断言异常不向外逃逸且报告含 `release.errors`。
3. `ScriptedHfssBackend(owned_session=False)` 断言不关闭外来会话。
4. 核心环境 `import antenna_agent` **不**导入 PyAEDT。
5. `ANTENNA_AGENT_HFSS_BACKEND=scripted` 跑真实子进程 worker→bridge，断言 `business_ok` 且 `missing_fields==[]`。
6. 手写缺 `hfss_solved` 的 JSON，断言 `validate_worker_payload` 拒绝。

## ModelingPlan 附注

`structure_valid` ≠ `information_complete` ≠ `executable`。空几何或 `missing` 非空不得声称可建模；拒绝 bool/NaN/重复实体 ID/未知操作。

## 大纲核对

对应 W03 / W03-R；live 证据必须单列命令/版本/哈希前后；历史 lesson05 报告标 replay，不能替代本轮 live。
