# F10：从证据到建模计划

## 学习范围与前置

- 前置：F08/F09、R14/R17、W06 / W06-R / W06-R2；页跨度收尾见 W07-A / F11。
- 目标：把论文/理论/软件依据变成可审查的字段依据、候选 ModelingPlan、依赖摘要与中文检查报告；**不**把检索片段当成结论，**不**把 Scripted 预检当成真实建模或求解。
- W07-A：`verify_page_span_localization` 校验真实页码/字符范围；文件 hash alone ≠ 定位真实。

## RAG 检索 ≠ 事实抽取/规划

```text
route_knowledge / keyword_search  →  证据片段进入 session
suggest_evidence_plan             →  字段依据 + 结构族 + 候选计划 + 缺口
offline_precheck_plan             →  schema / 依赖 / 操作支持 / 权限 分层
ScriptedBuildBackend dry-run      →  仍未创建真实 HFSS 几何、未求解
```

模型只能选白名单工具；纯数据变换在 `modeling/evidence_plan.py`。

## 字段依据

每个关键字段保留：

- 原始表达式、单位、几何定义/参考点（未知则空）
- evidence_id / 源版本 / 定位（`locator_kind`+`locator`）
- 依据用途（`paper_candidate` / `theory_estimate` / `engineering_demo_config` / …）
- 候选值 vs 实际采用值；未确认项单独列出

理论波长/半波初值 → `theory_estimate` + 条件；示例尺寸 → 参考；**禁止**写成 `paper_explicit`。

## 能力边界

- 已支持：`center_fed_straight_dipole`（EngineeringDemo 合成）。
- 目标为阵列/多端口/ME-dipole 等：返回缺少的建模操作与几何映射，而不是硬编码 C01 分支。
- 几何同义未确认时，不因同名变量或同数值自动修参。
- 未知字段不填 0；不得从 EngineeringDemo 默认配置偷补成论文尺寸。

## 计划摘要与依赖失效

```text
plan_hash            ← modeling.identity.plan_content_digest（含 dependency_hash）
dependency_hash      ← 完整依赖快照可重算；hash/count 摘要 ≠ 完整空依赖
resolve_live         ← registry/corpus 当前行；会话 history blocks ≠ live
```

源更新、停用、撤权或映射变化 → 旧候选失效，需重新检索/确认；**未使用**的库变更不应无故废弃独立计划。保留历史报告，不改写旧文件冒充新结论。

物理结构、引用、计划内容、授权四类检查结果分开标记。

### W06-R 五句合同（修复前后对照）

| 口号 | 含义 | 反例 |
| --- | --- | --- |
| 摘要 ≠ 来源验证 | `dependency_hash` 只证明内容身份，须再解析当前源 | W06-03 换空快照仍持旧 plan_hash |
| 历史 blocks ≠ 当前证据 | 停用后会话片段不能当 live | W06-02 |
| 缺快照 ≠ 无依赖 | hash/count stub 不能跳过成功 | W06-03 missing snapshot |
| 路径参数 ≠ 演示默认授权 | `dipole_config_rel` 不签发跨 case/merge defaults | W06-04 |
| 报告产物 ≠ 可覆盖用户输入 | 输出仅 `reports/development` 独占创建，保护登记输入 | W06-01 |

### W06-R2 五句合同（配置/授权/多源/归属/正例）

| 口号 | 含义 | 反例 / 函数 |
| --- | --- | --- |
| 配置快照 ≠ 当前输入 | `synthetic_config.authorized` 须重读 `config_rel`，核对 `file_sha256` 与规范化 `config_hash`（同一 `merge_defaults`/`defaults_rule_version`） | W06R-01；`verify_synthetic_config_currency` |
| 显式 False/[] ≠ 未提供 | 当前任务授权由程序注入；`dep.authorization` 只是历史；禁止 `or` 回退把撤权重新授权 | W06R-02；`offline_precheck_plan` 不传 `dep.authorization` |
| 多来源 resolver | 按证据类型分派：case-RAG 当前 pointer/manifest、`ev:` 页码跨度 + `require_registered_source`、`kb\|` 可见 corpus | W06R-03；`resolve_live_dependency_blocks` |
| 路径 hash ≠ 归属证明 | `persist` 同路径须校验 owner/case/规范 digest；`load` 拒绝缺失 owner/case；内容不同不得声称 `reused` | `persist_dependency_snapshot` / `load_dependency_snapshot` |
| 有效正例 + 有行为断言 | 正常论文依赖必须能解析通过；评测禁止 `eval_count_pad`；`resolve_live=False` 只报历史一致性，不得 `dependencies_valid=true` | W06R2 eval / 安装链 |

练习：改尺寸→预检失败；删配置→失败；显式 `allow_shared=False`→KB 计划失败；发布 case 论文→keyword→依赖 resolve 成功；同 digest 路径写入异文→`PathSafetyError`。

## Scripted 与真实运行

| 判断 | 含义 |
| --- | --- |
| schema_valid | 计划结构合法 |
| dependencies_valid | 声明依赖仍当前 |
| operations_supported | 构建器认识这些 op |
| execution_allowed | 默认 false（无 live 授权） |
| geometry_created / hfss_solved | 必须分开；预检二者皆 false |

## 调用链（可对照练习）

1. CLI：`antenna-agent evidence-plan --case-id … --task …`
2. 或 Graph 工具：`suggest_evidence_plan`
3. `suggest_evidence_plan` → `build_dependency_snapshot` → `attach_plan_digest`
4. `offline_precheck_plan` → `validate_modeling_plan` + `verify_dependency_currency` + Scripted dry-run
5. `render_chinese_check_report` 区分论文事实 / 理论估计 / 软件依据 / 模型建议 / 冲突 / 未执行

## 独立练习

1. EngineeringDemo：生成候选计划与中文报告；确认 `paper_reproduction_claimed=false`。
2. C01：Xf 同时保留 0.7 与 1.55；工程采用值不证明论文对错；不改原工程。
3. 停用已引用理论源后，依赖校验失败；停用**未引用**手册不拖垮独立计划。
4. 混合引用（case 论文 + 共享理论）须被生产 Graph 接受（见 W06-A / W05R3-03）。
5. 把输出路径指到 `config/input_evidence.json`：必须拒绝且输入字节不变（W06-01）。
6. OtherCase + EngineeringDemo 配置路径 +「1×8 阵列」任务：必须不支持且无演示计划（W06-04）。
7. 保持旧 `plan_hash`，只改 `dependency_snapshot` 为空：`verify_plan_identity` / 预检失败（W06-03）。

## 调用链补充（W06-R）

```text
suggest_evidence_plan
  → build_dependency_snapshot (+ synthetic_config 含 config_rel/file_sha256/merge 规则)
  → persist_dependency_snapshot（owner/case/digest 校验后不可变）
  → attach_plan_digest（plan_hash 绑定 dependency_hash）
offline_precheck_plan
  → load full snapshot（stub 不够；缺 owner/case 拒绝）
  → 当前 policy 注入（禁止 or dep.authorization）
  → resolve_live_dependency_blocks（case / page / kb 分派 + 配置重读）
  → verify_plan_identity + verify_dependency_currency
write_evidence_plan_outputs
  → resolve_output_path + refuse_registered_inputs（无 unlink 覆盖）
```

## 大纲核对

R12 / R14 / R17 / T02 / T04。合成样例 ≠ 论文复现；合同评测 ≠ DeepSeek 准确率；未验证 HFSS 求解。
