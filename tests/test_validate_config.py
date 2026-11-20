from __future__ import annotations

from pathlib import Path

import pytest

from antenna_agent.validate_config import (
    EXIT_INVALID,
    EXIT_NEEDS_EVIDENCE,
    EXIT_OK,
    run_validate_config,
    validate_config_data,
)


def _base(**overrides):
    data = {
        "schema_version": 1,
        "case_id": "synthetic-case-x",
        "design_name": "SyntheticDesignX",
        "port_count": 1,
        "mode": "mock",
        "geometry_verified": True,
        "parameters": [
            {
                "name": "length_demo",
                "raw_expression": "1.0mm",
                "value": 1.0,
                "unit": "mm",
                "source_status": "paper_explicit",
                "evidence_ids": ["synthetic-e1"],
            }
        ],
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    ("config_rel", "port_count", "case_id"),
    [
        ("config/examples/config.port1.json", 1, "synthetic-case-port1"),
        ("config/examples/config.port2.json", 2, "synthetic-case-port2"),
        ("config/examples/config.example.json", 8, "synthetic-case-001"),
    ],
)
def test_valid_port_variants(
    make_workspace, config_rel: str, port_count: int, case_id: str
) -> None:
    ws = make_workspace()
    report, code = run_validate_config(config=config_rel, workspace=ws)
    assert code == EXIT_OK
    assert report["status"] == "valid"
    assert report["port_count"] == port_count
    assert report["case_id"] == case_id
    assert report["evidence_verified"] is False
    assert report["validation_scope"] == "declarations_only"
    assert report["solve_authorized"] is False
    assert report["hfss_executed"] is False


def test_inferred_needs_evidence(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="tests/fixtures/valid_inferred.json",
        workspace=ws,
    )
    assert code == EXIT_NEEDS_EVIDENCE
    assert report["status"] == "needs_evidence"


def test_null_value_needs_evidence(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="tests/fixtures/needs_null_value.json",
        workspace=ws,
    )
    assert code == EXIT_NEEDS_EVIDENCE


def test_false_authorization_never_solves(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="tests/fixtures/false_authorization.json",
        workspace=ws,
    )
    assert code == EXIT_OK
    assert report["mode"] == "live"
    assert report["solve_authorized"] is False
    assert report["hfss_executed"] is False


def test_duplicate_json_keys(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="tests/fixtures/duplicate_keys.json",
        workspace=ws,
    )
    assert code == EXIT_INVALID
    assert report["case_id"] is None
    assert any("duplicate JSON key" in err for err in report["errors"])


def test_bool_port_count_invalid() -> None:
    assert validate_config_data(_base(port_count=True))["status"] == "invalid"


def test_bool_schema_version_invalid() -> None:
    assert validate_config_data(_base(schema_version=True))["status"] == "invalid"


def test_unknown_unit_invalid() -> None:
    params = _base()["parameters"]
    params[0] = {**params[0], "unit": "inch"}
    assert validate_config_data(_base(parameters=params))["status"] == "invalid"


def test_bool_value_invalid() -> None:
    params = _base()["parameters"]
    params[0] = {**params[0], "value": True}
    assert validate_config_data(_base(parameters=params))["status"] == "invalid"


def test_nan_infinity_invalid() -> None:
    params = _base()["parameters"]
    params[0] = {**params[0], "value": float("nan")}
    assert validate_config_data(_base(parameters=params))["status"] == "invalid"
    params[0] = {**params[0], "value": float("inf")}
    assert validate_config_data(_base(parameters=params))["status"] == "invalid"


def test_duplicate_parameter_names() -> None:
    param = _base()["parameters"][0]
    report = validate_config_data(_base(parameters=[param, dict(param)]))
    assert report["status"] == "invalid"


def test_empty_evidence_ids_needs_evidence() -> None:
    params = _base()["parameters"]
    params[0] = {**params[0], "evidence_ids": []}
    assert validate_config_data(_base(parameters=params))["status"] == "needs_evidence"


def test_absent_evidence_ids_invalid() -> None:
    params = _base()["parameters"]
    bad = dict(params[0])
    del bad["evidence_ids"]
    assert validate_config_data(_base(parameters=[bad]))["status"] == "invalid"


def test_missing_value_field_invalid() -> None:
    params = _base()["parameters"]
    bad = dict(params[0])
    del bad["value"]
    assert validate_config_data(_base(parameters=[bad]))["status"] == "invalid"


def test_geometry_unverified_needs_evidence() -> None:
    assert validate_config_data(_base(geometry_verified=False))["status"] == "needs_evidence"


def test_config_path_escape(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(config="../outside.json", workspace=ws)
    assert code == EXIT_INVALID


def test_output_no_overwrite(make_workspace) -> None:
    ws = make_workspace()
    existing = ws / "reports" / "development" / "existing_report.json"
    existing.write_text("{}\n", encoding="utf-8")
    report, code = run_validate_config(
        config="config/examples/config.example.json",
        workspace=ws,
        output="reports/development/existing_report.json",
    )
    assert code == EXIT_INVALID
    assert any("overwrite" in err for err in report["errors"])


def test_output_path_escape(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="config/examples/config.example.json",
        workspace=ws,
        output="config/examples/should_not_write.json",
    )
    assert code == EXIT_INVALID
    assert any("reports/development" in err for err in report["errors"])


def test_output_rejects_input_path(make_workspace) -> None:
    ws = make_workspace()
    report, code = run_validate_config(
        config="config/examples/config.example.json",
        workspace=ws,
        output="config/examples/config.example.json",
    )
    assert code == EXIT_INVALID


def test_live_mode_labelled_not_executed(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(ws, "config/examples/live_mode.json", _base(mode="live"))
    report, code = run_validate_config(
        config="config/examples/live_mode.json",
        workspace=ws,
    )
    assert code == EXIT_OK
    assert report["mode"] == "live"
    assert report["hfss_executed"] is False


def test_invalid_utf8(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(ws, "config/examples/bad_utf8.json", b"\xff\xfe{")
    report, code = run_validate_config(
        config="config/examples/bad_utf8.json",
        workspace=ws,
    )
    assert code == EXIT_INVALID
    assert any("UTF-8" in err or "utf-8" in err.lower() for err in report["errors"])


def test_non_object_root(make_workspace, write_json) -> None:
    ws = make_workspace()
    write_json(ws, "config/examples/list_root.json", [1, 2, 3])
    report, code = run_validate_config(
        config="config/examples/list_root.json",
        workspace=ws,
    )
    assert code == EXIT_INVALID


def test_report_path_consistent_on_disk(make_workspace) -> None:
    import json

    ws = make_workspace()
    out_rel = "reports/development/validate_out.json"
    report, code = run_validate_config(
        config="config/examples/config.example.json",
        workspace=ws,
        output=out_rel,
    )
    assert code == EXIT_OK
    saved = json.loads((ws / out_rel).read_text(encoding="utf-8"))
    assert saved["report_path"] == report["report_path"]
    assert Path(report["report_path"]) == (ws / out_rel).resolve()
