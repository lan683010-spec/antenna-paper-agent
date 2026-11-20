# F09：分层知识库管理与检索路由

## 学习范围与前置

- 前置：F07/F08、R17、W05 / W05-R / W05-R2 / W05-R3。
- 目标：可信授权下的登记、registry 权威提交、语义 revision、持久 Chroma、生产 Graph `run/resume` → 引用**当前**有效性闭环。

## 权限交集

```text
有效 shared 库 = 工作区政策白名单 ∩ 任务授权库
allow_shared=False  ⇒ 空集
private_shared     ⇒ 另需 allowed_private_sources
模型参数不能传入 allow_shared / allowed_libraries / activate / access
```

## 最终检查仍有竞态（W05-R3 / W05R2-01）

提交前 CAS 不够：若 `get_source` 允许后再 `transition_source(active)`，disabled→active 仍会撤销停用。

```text
正确：activate_committed_revision(expected_revision=…) 在同一 registry 锁内核对状态+revision
或：ingest 将 activate 写入与 current_revision 同一 save
禁止：先检查再无条件 active；在途自动激活 allow_from_disabled=False
```

## 动作幂等 ≠ 证据当前性（W05-R3 / W05R2-02）

`action_results` 可复用同参计算结果，但 **不能缓存“授权/证据仍然有效”的结论**。  
finish 缓存回放与 `node_finalize` 共用 `_revalidate_finish_payload` → `evidence_still_valid`。

```text
暂停前 finish 已写入 action_results
外部停用/改 revision/撤权
新进程 resume 同参命中缓存 ⇒ 仍须重验 ⇒ needs_evidence
```

## E5 现场排序 ≠ 持久 Chroma

现场余弦：`route._try_semantic_rank`。  
持久索引：`knowledge/vector_index.publish_source_revision_index` 复用 `rag/index.build_or_replace_index`；查询先过滤再 `vector_search`。  
`publish_vector_index=True` 才在 ingest 时建库，避免测试默认加载权重。

## 下载 HTML ≠ 可定位正文

`html_extract.extract_html_units`：去 script/nav，取 article/main，按标题锚点切有界片段。  
整页 DOCTYPE 不得当一片。`docsearch:version` 记精确文档版；`local`/dev/stable 不作本机锁证明。  
Getting Started TOC 不能当端口步骤直接依据。

## 练习（对照失败前后）

1. `before_activate` 停用：最终 disabled，ingest ok=false（W05R2-01）。
2. SQLite 暂停→停用→新进程 resume 同 finish 缓存：answer_status=needs_evidence（W05R2-02）。
3. 未见中文「真空中电磁波的空间周期大约怎么算」：vector_ok 且首源 theory（严格）。
4. 官方 lumped_port HTML：命中段落含 API，非 DOCTYPE；pyaedt_version=1.9.0。

## 多源引用必须合并校验（W06 / W05R3-03）

生产 Graph 的 finish / 缓存回放 / finalize 共用 `agent/finish_revalidate.revalidate_finish_payload`：

```text
1. 先解析答案实际 citations
2. 只对【已引用】的 kb|* 做 evidence_still_valid
3. 将 live KB 行与会话中合法 case 片段合并后再 verify_citations
禁止：只用 KB accepted 列表核对全部 citations（会丢掉 case 证据）
禁止：未引用的旧 KB 停用 → 误拒仍有效的其它引用
仍须拒绝：伪造 / 跨 case / 错页 / 已引用但停用或撤权
```

## 来源定位透传与共享索引入口（W06-B）

`route.hits_to_context_blocks` 透传 `source_url` / `path_rel` / `anchor` / `locator_kind` / `locator`；HTML 无真实 URL fragment 时用结构定位，不把统一 `page=1` 冒充 PDF 页。  
CLI：`kb publish-vector` / `kb vector-query` / `kb vector-status`（仅缓存 E5；失败/降级如实报告）。  
向量 pointer 使用 `replace_owned_pointer_file` + `owner=antenna_agent.knowledge_vector_pointer`，不直接覆盖陌生文件。

## 大纲核对

R17 / W05–W06。合成样例 ≠ 官方全文；TOC ≠ 步骤支持；合同评测 ≠ DeepSeek 准确率；未验证 HFSS 求解与论文复现。
