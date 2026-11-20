from __future__ import annotations

from pathlib import Path

from antenna_agent.inventory import EXIT_INVALID, EXIT_MISSING, EXIT_OK, run_inventory


def test_default_inventory_complete(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_inventory(workspace=ws)
    assert code == EXIT_OK
    assert report["evidence_type"] == "local_file_inventory"
    assert report["complete"] is True
    assert report["evidence_verified"] is False
    assert report["hfss_executed"] is False
    assert report["solve_authorized"] is False
    assert report["files"][0]["path"] == "config/examples/config.example.json"
    assert len(report["files"][0]["sha256"]) == 64


def test_manifest_inventory(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_inventory(
        workspace=ws,
        manifest="config/examples/manifest.example.json",
    )
    assert code == EXIT_OK
    paths = {item["path"] for item in report["files"]}
    assert "config/examples/config.example.json" in paths
    assert "config/examples/config.port1.json" in paths


def test_manifest_missing_file(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(
        ws,
        "config/examples/manifest_missing.json",
        {
            "schema_version": 1,
            "files": [
                "config/examples/config.example.json",
                "missing/not_there.json",
            ],
        },
    )
    report, code = run_inventory(
        workspace=ws,
        manifest="config/examples/manifest_missing.json",
    )
    assert code == EXIT_MISSING
    assert any("missing/not_there.json" in m for m in report["missing"])


def test_manifest_path_escape(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_inventory(workspace=ws, manifest="../outside_manifest.json")
    assert code == EXIT_INVALID
    assert report["errors"]


def test_manifest_lists_escape_file(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(
        ws,
        "config/examples/manifest_escape.json",
        {"schema_version": 1, "files": ["../secret.txt"]},
    )
    report, code = run_inventory(
        workspace=ws,
        manifest="config/examples/manifest_escape.json",
    )
    assert code == EXIT_INVALID
    assert report["errors"]


def test_malformed_manifest(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(
        ws,
        "config/examples/manifest_bad.json",
        {"schema_version": 1, "files": []},
    )
    report, code = run_inventory(
        workspace=ws,
        manifest="config/examples/manifest_bad.json",
    )
    assert code == EXIT_INVALID


def test_report_path_written_to_file(make_workspace) -> None:
    ws = make_workspace()
    out_rel = "reports/development/inventory_out.json"
    report, code = run_inventory(workspace=ws, output=out_rel)
    assert code == EXIT_OK
    assert report["report_path"]
    saved = (ws / out_rel).read_text(encoding="utf-8")
    assert '"report_path"' in saved
    assert Path(report["report_path"]).name == "inventory_out.json"
