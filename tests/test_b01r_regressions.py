"""B01-R regressions retained after G01 migration (portable workspaces)."""

from __future__ import annotations

import json

import pytest

from antenna_agent.inventory import EXIT_INVALID, EXIT_OK, run_inventory
from antenna_agent.paths import PathSafetyError
from antenna_agent.report_io import write_new_report_file
from antenna_agent.validate_config import (
    EXIT_INVALID as VAL_EXIT_INVALID,
    run_validate_config,
)


def test_listed_missing_input_cannot_be_output(make_workspace, write_json) -> None:
    ws = make_workspace()
    listed_rel = "reports/development/listed_input.json"
    listed_abs = ws / listed_rel
    assert not listed_abs.exists()

    write_json(
        ws,
        "config/examples/manifest_listed_input.json",
        {"schema_version": 1, "files": [listed_rel]},
    )
    report, code = run_inventory(
        workspace=ws,
        manifest="config/examples/manifest_listed_input.json",
        output=listed_rel,
    )
    assert code == EXIT_INVALID
    assert any("registered input" in err for err in report["errors"])
    assert not listed_abs.exists()


def test_inventory_exclusive_create_preserves_racer_content(
    make_workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = make_workspace()
    out_rel = "reports/development/race_inv.json"
    out_abs = ws / out_rel
    marker = "ORIGINAL_RACER_CONTENT_INVENTORY\n"

    import antenna_agent.inventory as inventory_mod

    real_write = inventory_mod.write_new_report_file

    def plant_then_write(path, report):
        path.write_text(marker, encoding="utf-8")
        return real_write(path, report)

    monkeypatch.setattr(inventory_mod, "write_new_report_file", plant_then_write)
    report, code = run_inventory(workspace=ws, output=out_rel)
    assert code == EXIT_INVALID
    assert any("overwrite" in err or "existing" in err for err in report["errors"])
    assert out_abs.read_text(encoding="utf-8") == marker


def test_validate_exclusive_create_preserves_racer_content(
    make_workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = make_workspace()
    out_rel = "reports/development/race_val.json"
    out_abs = ws / out_rel
    marker = "ORIGINAL_RACER_CONTENT_VALIDATE\n"

    import antenna_agent.validate_config as validate_mod

    real_write = validate_mod.write_new_report_file

    def plant_then_write(path, report):
        path.write_text(marker, encoding="utf-8")
        return real_write(path, report)

    monkeypatch.setattr(validate_mod, "write_new_report_file", plant_then_write)
    report, code = run_validate_config(
        config="config/examples/config.example.json",
        workspace=ws,
        output=out_rel,
    )
    assert code == VAL_EXIT_INVALID
    assert out_abs.read_text(encoding="utf-8") == marker


def test_write_new_report_file_rejects_existing(make_workspace) -> None:
    ws = make_workspace()
    out_abs = ws / "reports" / "development" / "excl_direct.json"
    out_abs.write_text("keep-me\n", encoding="utf-8")
    with pytest.raises(PathSafetyError):
        write_new_report_file(out_abs, {"ok": True})
    assert out_abs.read_text(encoding="utf-8") == "keep-me\n"


def test_exclusive_create_succeeds_when_absent(make_workspace) -> None:
    ws = make_workspace()
    out_rel = "reports/development/excl_ok.json"
    report, code = run_inventory(workspace=ws, output=out_rel)
    assert code == EXIT_OK
    data = json.loads((ws / out_rel).read_text(encoding="utf-8"))
    assert data["evidence_type"] == "local_file_inventory"
    assert data["report_path"]
