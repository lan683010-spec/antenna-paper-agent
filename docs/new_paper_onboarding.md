# 新论文接入（离线）

不改核心符号分支。C01 只是验证实例。

## 步骤

1. **登记来源**（工作区内相对路径，记录 hash/许可）  
   `antenna-agent register-paper --case-id <ID> --doc-id <DOC> --source cases/<ID>/paper.pdf ...`
2. **提取证据**  
   `antenna-agent paper-evidence --case-id <ID> ...`  
   冲突保留多候选；缺值保持 unknown（不填 0）。
3. **索引 / 检索（可选）**  
   `index-docs` → `retrieve` / `rag-answer`（mock 默认）。
4. **建模或已有工程**  
   - 有工程：只读副本 + geometry-map  
   - 无工程：受约束 ModelingPlan（能力矩阵外结构要拒绝）
5. **主线**  
   `pipeline-run --config <case.json>`  
   非合成案例必须显式提供 design/setup/port_order/frequencies。
6. **可信比较**  
   `verified-compare --case-id <ID> --run-id <RUN>`（不可自填 ledger_verified）
7. **迁移预检**  
   `migration-preflight --case-id <ID>`  
   无合法真论文 → `awaiting_real_paper`（≠迁移成功）

## 边界

- 付费 DeepSeek / Analyze 默认关，见 `FINAL_decision_request.json`
- C03：`c03-boundaries` 验证缺尺寸/错引用/跨 case/过期结果等停止语义
