"""W03-A: unique install identity checks."""

from __future__ import annotations

from antenna_agent import __version__
from antenna_agent.install_identity import check_install_identity


def test_check_install_identity_structure() -> None:
    report = check_install_identity(expect_version=__version__)
    assert "ok" in report
    assert report["module_version"] == __version__
    assert report["package_name"] == "antenna-agent"
    assert isinstance(report["errors"], list)
    assert report["hfss_executed"] is False
    assert report["solve_authorized"] is False
