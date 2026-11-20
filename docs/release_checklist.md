# GitHub / 发布准备清单

状态：**待决定**（不擅自选许可证、不 push、不发布）。

## 建议排除

- 密钥与 `.env`
- 私有论文 PDF / 原工程 `.aedt`
- 本机绝对路径、HFSS 锁、缓存、`.venv*`、`reports/development/` 本地探针
- `DEEPSEEK_API_KEY` 及日志中的 Authorization

## 建议纳入

- `src/`、`tests/`、`config/examples/`（无密钥）
- `docs/`、`README.md`、`pyproject.toml`、`.github/workflows/ci.yml`
- 无密钥 DeepSeek 示例：`config/examples/deepseek.example.json`

## 未定项

| 项 | 状态 |
| --- | --- |
| 许可证 | undecided |
| 远程仓库 / 可见性 | undecided |
| 公开名 | 建议 `antenna-paper-agent` |

## CI

现有 `offline-ci`：core / workflow-rag-light / install-smoke。完整 `[agent]`+`[http]` 可在确定远程后扩展。
