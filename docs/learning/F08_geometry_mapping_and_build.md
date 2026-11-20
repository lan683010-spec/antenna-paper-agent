# F08：几何映射与受控建模

## 学习范围与前置

- 前置：F06 参数证据、F07 HFSS 只读与 bridge 合同、W04-A 引用支持跨度门槛。
- 目标：在**引用绑定正确**之后，做只读几何/端口映射，并用白名单 ModelingPlan 在合成 EngineeringDemo 上新建/保存/重开；**不求解、不改 C01 参数**。

## 路径约束（HFSS / ADS）

- **工程/文件路径必须 ASCII**：Open/Save/SaveAs 不能走含中文的绝对路径。
- **Design 名可以含中文**（以及其它非 ASCII）。
- 工作区可以仍在中文目录下；对求解器只传 `path_alias` 映射后的 ASCII 拼写（本机如 `G:/aa_proj` → 工作区根）。`Path.resolve()` 会展开到中文真路径，求解器侧要用 `absolute()` 保留 ASCII。

## 实际数据流

```text
论文赋值跨度 → evidence_ids（符号+赋值）
     ↓（门槛通过后）
HFSS 只读副本（ASCII 路径拼写）→ variables/entities/ports
     ↓
geometry_mapping（中文报告；equivalence=false）
     ↓（另一路径：合成结构族）
EngineeringDemo 配置 → ModelingPlan → builder dry-run/execute
     ↓
保存自有 .aedt（ASCII 路径）→ 关闭 → 新会话重开 → 对象/端口对照
```

关键区分：

| 状态 | 含义 |
| --- | --- |
| `location_verified` | 定位到目标符号赋值跨度 |
| `geometry_equivalence_verified` | 几何参考已核对（本批仍 false） |
| `structure_valid` | 计划结构合法 |
| `supported_by_builder` | 执行器认识这些操作 |
| `geometry_created` / `saved` / `reopened` | 真实副作用阶段 |
| `hfss_solved` | 恒 false |

## 概念 → 代码

| 概念 | 位置 |
| --- | --- |
| 符号赋值跨度 | `papers/evidence.py` `assignment_span_in_text` / `chunk_supports_row_occurrence` |
| 几何映射 | `hfss/geometry_map.py` |
| 结构族 | `modeling/families.py` |
| 偶极子计划 | `modeling/dipole.py` |
| 执行器 | `modeling/builder.py`（Scripted）/ `hfss/live_build.py`（Live） |
| ASCII 工程路径 | `hfss/solver_paths.py`（`aedt_api_path` / `require_ascii_solver_path`） |
| CLI | `geometry-map` / `modeling-build` |
| Agent 工具 | `read_geometry_mapping_report` / `validate_dipole_modeling_plan` / `dry_run_modeling_build` |

## 正常 / 失败轨迹

1. **成功（引用门槛）**：同页 `d1=0.35` 与 `d2=0.35`，仅含 d2 的 chunk **不得**绑到 d1。
2. **成功（scripted）**：EngineeringDemo 计划 → 创建占位工程 → 保存 → 重开枚举对象/端口。
3. **失败（C01 构建）**：Agent 对 case_id=C01 调用 dry-run build → `unsupported`。
4. **失败（覆盖）**：输出 `.aedt` 已存在 → 拒绝覆盖。
5. **失败（中文工程路径）**：未配置 ASCII `path_alias` 时，HFSS Save/Open 拒绝非 ASCII 工程路径；Design 名含中文仍允许。

## 练习（严格独立）

1. 构造 `WRONG_SYMBOL_SAME_PAGE` chunk，断言不在 `evidence_ids`。
2. `build_center_fed_dipole_plan()` 断言 `paper_explicit is False` 且 `executable`。
3. Scripted 构建后核对 `object_map` 含 `arm_pos`/`arm_neg`/`port_sheet`。
4. 对未知结构族断言 `family_supported` 为 false。

## 大纲核对

对应 W04；EngineeringDemo ≠ C01/C02 复现成果；1 端口偶极子成功 ≠ 1×8 ME 阵列可自动创建。
