# Offline foundation (B01 → B01-R → G01)

## What to learn

How declaration validation differs from evidence verification; how path identity protects inputs; how exclusive file creation closes a check-then-write race; why CLI JSON encoding must not depend on the Windows code page; why installed packages need an explicit data workspace.

## Key symbols

| Symbol | Role |
| --- | --- |
| `antenna_agent.paths.resolve_configured_workspace` | `--workspace` then `ANTENNA_AGENT_WORKSPACE` |
| `antenna_agent.inventory.run_inventory` | Listed-file inventory + SHA-256 |
| `antenna_agent.validate_config.validate_config_data` | Pure declaration checks |
| `antenna_agent.report_io.write_new_report_file` | `O_CREAT\|O_EXCL` UTF-8 write |
| `antenna_agent.report_io.emit_stdout_json` | Locale-independent UTF-8 stdout |
| `antenna_agent.cli.main` | Exit codes 0 / 2 / 3 |

## Input → output example

Config with `port_count: 2`, `source_status: inferred` → `status=needs_evidence`, exit 3, still `evidence_verified=false` and `solve_authorized=false`.

## Three B01-R fixes (still required)

1. Registered missing inputs cannot be created via `--output`.
2. Concurrent create after pre-check fails exclusively; original bytes preserved.
3. Non-ASCII workspace paths decode as UTF-8 without forcing `PYTHONUTF8`.

## G01 change vs isolation tree

Isolation used a source-tree default workspace. The formal package requires an explicit workspace and keeps `report_path` inside the saved JSON as well as stdout.

## Exercise

Temporarily make `refuse_input_as_output` ignore missing inputs. Run:

```text
python -m pytest tests/test_b01r_regressions.py::test_listed_missing_input_cannot_be_output -q
```

Expect failure. Restore the check.
