# F02：文档处理与关键词检索

## 学习范围与前置

- 前置：工作区路径安全；声明与证据区分。
- 目标：合成多案例资料 → 文本/PDF 分页 → LangChain Document 切分 → 按 case_id 过滤的关键词检索。
- 计量：chunk 按**字符**（非 token）。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 文本/PDF 装载 | `rag.documents.load_text_pages` / `load_pdf_pages` |
| 切分 | `chunk_pages` + `RecursiveCharacterTextSplitter` |
| 证据身份 | `make_evidence_id` / `ChunkRecord.evidence_id` |
| **稳定资源键** | `rag.resource_id.stable_token` / `chunk_pointer_rel`（hash 原始 case_id，抗清洗碰撞） |
| 案例清单 | `write_chunk_manifest_safe` + 每案例指针；替换时核对完整 `case_id` |
| 输入保护 | `report_io.refuse_registered_inputs` |
| 临时指针文件 | `replace_owned_pointer_file`：唯一 `O_EXCL` 临时文件，不删除他人 `.tmp-*` |
| 关键词检索 | `rag.keyword.keyword_search` |

## 规范化 vs 唯一身份

`case-a` / `case.a` / `case_a` 若只做“非字母→下划线 + 截断40”，会落到同一路径。正确做法：可读短前缀 + **对原始字符串**的 hash（`prefix__digest`）。owner 字符串相同也不够：必须再核对完整 `case_id`（及索引侧的 `persist_rel` 命名空间）。

## 运行例子

```powershell
.\.venv-agent\Scripts\python.exe -m antenna_agent index-docs --workspace PATH --case-id case_alpha --source config/examples/cases/case_alpha/paper_en.txt --doc-id alpha_en
.\.venv-agent\Scripts\python.exe -m antenna_agent retrieve --workspace PATH --case-id case_alpha --query "length_demo" --method keyword
```

## 练习（独立）

构造 `case-a` 与 `case.a` 两份文本，分别 `write_chunk_manifest_safe`，断言 `current_pointer_relative` 路径不同且互不覆盖；再故意把某一指针的 `case_id` 改成另一案例后调用替换，确认被拒绝。

## 大纲核对

完成证据切分与关键词基线；W01-R2 补强资源身份。图像尺寸缺口仍标 `image_size_unparsed`。
