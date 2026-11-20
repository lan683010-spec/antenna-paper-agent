# F03：向量检索与两步 RAG 基础

## 学习范围与前置

- 前置：F02 chunk 与资源身份。
- 目标：本地 E5 + Chroma；检索→上下文→生成适配→引用核查；构建/查询共享完整编码契约。
- 默认模型：`intfloat/multilingual-e5-small`；pinned revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| Embedding | `LocalE5Embedder` / `PINNED_REVISION` |
| 索引身份 | `IndexIdentity`（含 normalize / query_prefix / passage_prefix） |
| 指针命名空间 | `index_pointer_rel(case_id, persist_rel)` — case + 存储范围 |
| **发布事务** | `build_or_replace_index`：staging→校验→sidecar→**指针提交**→可选 GC |
| 单写者锁 | `ExclusiveFileLock` + `index_lock_rel` |
| 查询契约 | `assert_collection_encoding`（缺字段拒绝；与 build 同一组字段） |
| 预过滤 | `_where_for_query`（WR04） |
| Mock 生成 | **fixture 字符串脚本**，不是证据判断无答案；真实语义 QA = 未评测 |
| DeepSeek | `not_implemented` / `not_executed` |

## 提交点 / 回滚 / 清理警告

1. **提交点**：指针 `replace_owned_pointer_file` 成功。此前任一步失败 → 旧指针与旧集合不变，清理本批 staging。
2. **权威记录**：案例索引指针；sidecar 标注 `rebuildable=True`，可重建缓存。
3. **提交后 GC 失败**：返回 `committed=True` + `cleanup_warnings`，不得回报成“未提交失败”。
4. GC 只删除元数据中 `case_id`+`persist_rel` 核对通过的集合；指针里的陌生名字不能删。

## 编码空间

Query 必须核对：model_id、revision、dimension、normalize、query_prefix、passage_prefix。旧集合缺字段 → 明确拒绝并要求重建。

## 运行例子

```powershell
.\.venv-agent\Scripts\python.exe scripts/w01_eval_retrieval.py --workspace PATH --repo-cases config/examples/cases --model-cache .cache/hf_models --with-mock-answers
.\.venv-agent\Scripts\python.exe -m antenna_agent demo-w01 --workspace PATH --with-embeddings --model-cache .cache/hf_models
```

评测中 mock「4/4 拒答」仅表示 fixture 脚本契约；另见 `test_no_answer_without_fixture_keywords`（空证据 / 错案例引用），不依赖题目关键词硬编码进检索模块。

## 练习（独立）

1. 对同一 case 使用 `indexes/chroma_a` 与 `indexes/chroma_b` 各建一次索引，确认指针路径不同且互不覆盖。
2. 用 `PublishHooks(before_pointer=...)` 注入失败，断言旧指针 hash 不变；再用 `gc_delete` 注入失败，断言 `committed=True` 且有 `cleanup_warnings`。

## 大纲核对

完成本地向量 RAG 与 W01-R2 身份/事务/编码契约；非 F04 Agentic，非真实 DeepSeek/HFSS 验收。
