# F06：真实论文登记与参数证据

## 学习范围与前置

- 前置：F02 文档切块、F05 持久身份。
- 目标：把**原始 PDF**登记进案例工作区，用可核对提取生成参数证据表；缺口保留，不猜值。

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 案例源清单 | `papers/registry.py` `register_case_source` / `require_registered_source` |
| PDF 页提取 | `rag/documents.py` `load_pdf_pages`（`extraction_method=pypdf`） |
| 严格绑定 | `papers/evidence.py` `build_parameter_evidence_table` / `_extract_assignment` |
| 报告复验 | `papers/report.py` `validate_parameter_evidence_report` |
| 案例疑点 | `cases/<case_id>/known_doubts.json`（不得注入无关案例） |
| CLI | `register-paper` / `import-paper` / `paper-evidence` |

用户偏好：优先原始可下载 PDF；已有本地文件直接读；**不用截图拼全文**。图中尺寸不可靠时记 gaps / mention_only。

## 关键契约（W03-R / W03-R2）

1. **图号 ≠ 参数值**：`hs ... [Fig. 4(a)]` 不得得到 `hs=4`。
2. **候选 ≠ 明确值**：互斥赋值（如 `xf=0.7` 与 `xf=1.55`）时 `value=null`、`status=conflict`，默认不选第一条。
3. **邻参不串味**：`xf=0.7 mm, hf=0.5 mm` 中 `0.5` 不得进入 Xf 候选。
4. **源变更使旧证据失效**：改源文件后 `read_parameter_evidence_report` 必须因 hash 复验失败。
5. JSON 里的 `geometry_equivalence_verified` / `correction_verified` 只是声明，**不**提升权限。
6. **数字前缀 ≠ 完整表达式**：`d1=1 cm` 保留 `cm`；`d1=1/2 mm` 不得变成 `1`；`d1=1.2e mm` 不得变成 `1.2`。函数：`_extract_assignment`。
7. **同名符号 ≠ 支持引用**：chunk 必须 case/doc/完整 hash/page 一致，且文本覆盖赋值跨度。函数：`chunk_supports_row_occurrence` / `parse_page_evidence_id`。非空 ID ≠ 已验证。

## 一次成功 / 一次失败轨迹

1. **成功（合成）**：工作区文本含 `d1 = 0.35 mm` → 证据表 `status=paper_explicit`，几何等价仍为 false。
2. **失败（图号）**：仅 Fig. 引用 → `mention_only`，`value=null`。
3. **失败（截前缀）**：`d1 = 1.2e mm` → 非 `paper_explicit`。
4. **失败（错引用）**：另一 doc/hash/page 的同名 chunk → 不得进入 `evidence_ids`。
5. **失败（哈希）**：`import-paper` 的 `--expected-sha256` 不符 → `PathSafetyError`。

## 练习（严格独立）

1. 合成句 `hs produces an effect [Fig. 4(a)]`，断言 `value is None`。
2. 两页 `xf=0.7` / `xf=1.55`，断言 `status==conflict` 且 `doubt_issues==[]`（非 C01 案例）。
3. 对 `d1=1 cm` / `1/2 mm` / `1.2e mm` 断言单位完整或拒绝对截前缀升格。
4. 构造 FOREIGN chunk（错 doc/hash/page），断言其 `evidence_id` 不在结果中；对接受的 page-span ID 调用 `parse_page_evidence_id`。
5. 登记并写报告后改源文件，调用 `read_parameter_evidence_report`，断言 `ok is False`。

## 大纲核对

对应 W03 / W03-R；公开材料用合成路径；真实 C01 报告仅本地 `reports/development/`。
