"""Regression tests for the 7 real-world issues discovered during live HFSS 2023.1
C02 + C01 end-to-end validation.

Covers:
1. Bug #1: papers/evidence.py plain-text columnar table extraction, Greek-prefixed
   symbol discovery (no bare 'r' split from 'ɛr'), and case symbol_aliases.json auto-loading.
2. Bug #2: security/approval.py explicit ANTENNA_AGENT_APPROVAL_TRUST_ROOT hint & warning
   for high-risk operations.
3. Bug #3: modeling/builder.py float-tolerant coordinate-list integration_line comparison.
4. Bug #4: hfss/live_backend.py AEDT 2023.1 setup.properties 'Passes'/'Delta S' aliases
   and fallback to setup.props.
5. Bug #5: hfss/live_backend.py native Solutions.ExportNetworkData and ReportSetup
   CSV fallbacks when PyAEDT post.get_solution_data fails.
6. Bug #6: modeling/universal_recipe.py automatic Perfect E assignment on surviving
   un-bounded 2D conductive sheets (and skipping sheets with explicit EM boundaries).
7. Bug #7: modeling/builder.py numeric+unit-aware _expression_close ('1.0mm' == '1mm').
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from antenna_agent.hfss.live_backend import LivePyaedtBackend
from antenna_agent.modeling.builder import (
    _expression_close,
    _integration_line_close,
    compare_reopen_to_plan,
)
from antenna_agent.modeling.universal_recipe import compile_antenna_recipe
from antenna_agent.papers.evidence import (
    build_parameter_evidence_table,
    discover_candidate_symbols,
    load_case_symbol_aliases,
)
from antenna_agent.security.approval import issue_approval, require_approval


def test_bug6_auto_perfect_e_for_2d_conductive_sheets_without_explicit_boundary():
    recipe = {
        "schema_version": "antenna_recipe_v1",
        "case_id": "Bug6AutoPEC",
        "design_name": "AutoPECDesign",
        "frequency_ghz": 5.9,
        "variables": {"ws": "20mm", "hs": "1.6mm", "wp": "10mm"},
        "materials": [{"name": "FR4_Test", "permittivity": 4.4, "loss_tangent": 0.02}],
        "stackup": {
            "origin": ["-ws/2", "-ws/2", "0mm"],
            "size_xy": ["ws", "ws"],
            "layers": [{"id": "Sub", "material": "FR4_Test", "thickness": "hs", "plane_name": "Top"}],
        },
        "parts": [
            {
                "id": "Ground",
                "type": "rectangle",
                "origin": ["-ws/2", "-ws/2", "0mm"],
                "size": {"x": "ws", "y": "ws"},
                "material": "copper",
                "layer": "M0",
            },
            {
                "id": "Patch",
                "type": "rectangle",
                "origin": ["-wp/2", "-wp/2", "0mm"],
                "size": {"x": "wp", "y": "wp"},
                "material": "copper",
                "layer": "Top",
            },
            {
                "id": "ThickBlock",
                "type": "box",
                "origin": ["-1mm", "-1mm", "0mm"],
                "size": {"x": "2mm", "y": "2mm", "z": "0.2mm"},
                "material": "copper",
                "layer": "Top",
            },
        ],
        "probe_feeds": [
            {
                "id": "Probe",
                "xy": ["2mm", "0mm"],
                "from_layer": "M0",
                "to_layer": "Top",
                "pin_diameter": "0.4mm",
                "antipad_diameter": "1.0mm",
                "ground_target": "Ground",
                "port_name": "Feed1",
            }
        ],
        "excitations_and_boundaries": [
            {"type": "perfect_e", "id": "ExplicitPatchPEC", "entity_ref": "Patch"},
            {"type": "air_region", "id": "AirBox", "frequency_ghz": 4.0, "boundary": "radiation"},
        ],
    }
    plan = compile_antenna_recipe(recipe)
    assert plan["status"] == "executable"
    pe_boundaries = [b for b in plan["boundaries"] if b["type"] == "Perfect E"]
    pe_refs = {b["entity_ref"] for b in pe_boundaries}
    # Ground gets automatic Perfect E; Patch keeps its explicit boundary without duplication;
    # 3D box ThickBlock and non-conductive port sheet do NOT get AutoPEC.
    assert pe_refs == {"Ground", "Patch"}
    assert sum(1 for b in pe_boundaries if b["entity_ref"] == "Patch") == 1
    assert any(b["id"] == "Ground_AutoPEC" and b["entity_ref"] == "Ground" for b in pe_boundaries)
    assert any(
        op.get("op") == "assign_perfect_e" and op.get("entity_ref") == "Ground"
        for op in plan["operations"]
    )


def test_bug3_and_bug7_builder_reopen_float_integration_line_and_unit_expressions():
    assert _expression_close("1mm", "1.0mm")
    assert _expression_close("0.15000000000000002mm", "0.15mm")
    assert _expression_close("5.9GHz", "5.90ghz")
    assert not _expression_close("1mHz", "1MHz")
    assert not _expression_close("1mm", "1cm")

    assert _integration_line_close(
        [[2.32, 0.0, 0.0], [2.62, 0.0, 0.0]],
        [[2.3200000000000003, 0.0, 0.0], [2.62, 0.0, 0.0]],
    )
    assert not _integration_line_close(
        [[2.32, 0.0, 0.0], [2.62, 0.0, 0.0]],
        [[2.50, 0.0, 0.0], [2.62, 0.0, 0.0]],
    )

    plan = {
        "entities": [
            {"id": "Ground", "type": "rectangle", "origin": {"x": -5, "y": -5, "z": 0}, "size": {"x": 10, "y": 10}, "material": "copper"},
            {"id": "PortSheet", "type": "rectangle", "origin": {"x": 2.26, "y": -0.12, "z": 0}, "size": {"x": 0.36, "y": 0.24}},
        ],
        "ports": [
            {
                "name": "Feed1",
                "entity_ref": "PortSheet",
                "impedance_ohm": 50.0,
                "integration_line": [[2.3200000000000003, 0.0, 0.0], [2.62, 0.0, 0.0]],
            }
        ],
        "boundaries": [],
        "operations": [{"op": "set_design_variable", "name": "pt", "expression": "1.0mm"}],
    }
    reopen = {
        "objects": [
            {"object_name": "Ground", "origin": {"x": -5.0, "y": -5.0, "z": 0.0}, "size": {"x": 10.0, "y": 10.0, "z": 0.0}, "material": "copper"},
            {"object_name": "PortSheet", "origin": {"x": 2.26, "y": -0.12, "z": 0.0}, "size": {"x": 0.36, "y": 0.24, "z": 0.0}, "material": "vacuum"},
        ],
        "ports": [
            {
                "name": "Feed1",
                "entity_ref": "PortSheet",
                "impedance_ohm": "50ohm",
                "integration_line": [[2.32, 0.0, 0.0], [2.62, 0.0, 0.0]],
            }
        ],
        "boundaries": [],
        "design_variables": {"pt": "1mm"},
    }
    cmp_res = compare_reopen_to_plan(plan, reopen)
    assert cmp_res["ok"] is True, cmp_res["errors"]


def test_bug4_create_setup_and_sweep_accepts_aedt_2023_passes_and_delta_s_keys():
    class _FakeSetup:
        def __init__(self, name: str):
            self.name = name
            self.props: dict = {}
            self.properties: dict = {}

        def update(self):
            self.properties = {
                "Name": self.name,
                "Solution Freq": self.props["Frequency"],
                "Passes": str(self.props["MaximumPasses"]),
                "Delta S": str(self.props["MaxDeltaS"]),
            }
            return True

    class _FakeHfss:
        def __init__(self):
            self.setups = []
            self._setup = None

        def create_setup(self, name: str):
            self._setup = _FakeSetup(name)
            self.setups.append(self._setup)
            return self._setup

        def get_setup(self, name: str):
            return self._setup

        def create_linear_count_sweep(self, **kwargs):
            return SimpleNamespace(name=kwargs["name"], props=kwargs)

        def save_project(self):
            return True

    backend = LivePyaedtBackend(aedt_version="2023.1", expected_executable="ansysedt.exe")
    backend._hfss = _FakeHfss()
    backend._owned = True

    res = backend.create_setup_and_sweep(
        setup_name="Setup1",
        fmin_ghz=4.0,
        fmax_ghz=9.0,
        count=101,
        solution_freq_ghz=8.1,
        max_passes=12,
        max_delta_s=0.02,
        sweep_type="Interpolating",
    )
    assert res["ok"] is True, res
    assert res["setup_name"] == "Setup1"
    assert res["sweep_name"] == "Sweep1"


def test_bug5_native_solutions_and_report_setup_fallbacks_when_get_solution_data_fails(tmp_path: Path):
    class _FailingPost:
        def get_solution_data(self, *args, **kwargs):
            raise KeyError("HFSS Terminal Network")

    class _FakeSolutions:
        def ExportNetworkData(self, variation, solutions, fmt, out_file, *args):
            Path(out_file).write_text(
                "# GHz S RI R 50\n"
                "5.9 0.1 -0.2\n"
                "8.1 0.05 0.05\n",
                encoding="utf-8",
            )

    class _FakeReportSetup:
        def __init__(self):
            self.deleted = []

        def CreateReport(self, *args):
            return True

        def ExportToFile(self, report_name, out_file, *args):
            Path(out_file).write_text(
                "Freq [GHz],Phi [deg],Theta [deg],dB(RealizedGainTotal) [],dB(GainTotal) [],dB(DirTotal) []\n"
                "5.9,0,0,1.2,1.8,5.1\n"
                "5.9,0,30,0.4,1.0,4.3\n"
                "5.9,90,0,1.2,1.8,5.1\n",
                encoding="utf-8",
            )

        def DeleteReports(self, names):
            self.deleted.extend(names)

    fake_rep = _FakeReportSetup()

    class _FakeDesign:
        def GetModule(self, name: str):
            if name == "Solutions":
                return _FakeSolutions()
            if name == "ReportSetup":
                return fake_rep
            return None

    class _FakeHfss:
        post = _FailingPost()
        odesign = _FakeDesign()

        def export_touchstone(self, *args, **kwargs):
            raise AttributeError("'NoneType' object has no attribute 'ExportNetworkData'")

    backend = LivePyaedtBackend(aedt_version="2023.1", expected_executable="ansysedt.exe", workspace=tmp_path)
    backend._hfss = _FakeHfss()
    backend._owned = True
    backend._injected = True

    sp = backend.export_sparams(port_order=["Feed1"], setup_name="Setup1", sweep_name="Sweep1")
    assert sp["ok"] is True, sp
    assert sp["export_method"] == "native_export_network_data"
    assert sp["frequencies_ghz"] == [5.9, 8.1]

    ff = backend.export_farfield(setup_name="Setup1", sweep_name="SweepFF", frequency_ghz=5.9)
    assert ff["ok"] is True, ff
    assert ff["export_method"] == "native_report_setup"
    assert ff["peak_gain_dbi"] == 1.8
    assert ff["peak_realized_gain_dbi"] == 1.2
    assert len(fake_rep.deleted) == 1


def test_bug2_high_risk_approval_mentions_trust_root_env(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ANTENNA_AGENT_APPROVAL_TRUST_ROOT", raising=False)
    issued = issue_approval(
        "build_live_project",
        workspace=tmp_path,
        target="hfss_work/C02/test.aedt",
        content_hash="abc123",
        reason="test",
    )
    assert issued["ok"] is True
    assert "ANTENNA_AGENT_APPROVAL_TRUST_ROOT" in issued.get("warning", "")

    denied = require_approval(
        "build_live_project",
        workspace=tmp_path,
        target="hfss_work/C02/test.aedt",
        content_hash="abc123",
    )
    assert denied["ok"] is False
    assert denied["error_type"] == "approval_untrusted"
    assert denied["requires_external_trust_root"] is True
    assert "ANTENNA_AGENT_APPROVAL_TRUST_ROOT" in denied["hint"]


def test_bug1_plain_table_greek_symbols_and_case_symbol_aliases(tmp_path: Path):
    c02_text = (
        "Table 1 describes Patch Copper with ɛr = 1 and Substrate FR4 epoxy with ɛr = 4.4.\n"
        "Table-2 Design Parameter for Proposed Antenna.\n"
        "Parameter Values (mm)\n"
        "Width of patch (w) 11.60\n"
        "Length of patch (L) 11.60\n"
        "Height of patch (t) 0.2\n"
        "Width of substrate (ws) 20.6\n"
        "Length of substrate (Ls) 20.6\n"
        "Height of substrate (Hs) 1.55\n"
        "Dielectric constant (ɛr) 4.4\n"
        "Height of ground (Hg) 0.5\n"
        "Extended patch length (ΔL) 0.692\n"
        "Inner radius of co-axial feed 0.12\n"
        "In table-2 show the precise dimension.\n"
    )
    pages = [{"page": 4, "doc_id": "d1", "case_id": "C02", "source_hash": "h" * 64, "text": c02_text}]
    discovered = discover_candidate_symbols(pages)
    assert "r" not in discovered
    assert "ɛr" in discovered
    for expected in ("w", "L", "t", "ws", "Ls", "Hs", "Hg", "ΔL"):
        assert expected in discovered

    # Verify symbol_aliases.json auto-loading
    alias_path = tmp_path / "cases" / "C02" / "symbol_aliases.json"
    alias_path.parent.mkdir(parents=True, exist_ok=True)
    alias_path.write_text(
        json.dumps({"case_id": "C02", "aliases": {"patch_side": [r"patch\s+side"]}}),
        encoding="utf-8",
    )
    loaded = load_case_symbol_aliases(tmp_path, "C02")
    assert loaded == {"patch_side": [r"patch\s+side"]}

    table = build_parameter_evidence_table(pages, case_id="C02", workspace=tmp_path)
    by_sym = {row["symbol"]: row for row in table["rows"]}
    assert by_sym["w"]["status"] == "paper_explicit"
    assert by_sym["w"]["value"] == "11.60"
    assert by_sym["w"]["unit"] == "mm"
    assert by_sym["Hs"]["value"] == "1.55"
    assert by_sym["Hs"]["unit"] == "mm"
    assert by_sym["ΔL"]["value"] == "0.692"
    assert by_sym["ΔL"]["unit"] == "mm"
    # ɛr has conflicting assignments (1 vs 4.4) and must remain conflict, never bare 'r'.
    assert "r" not in by_sym
    assert by_sym["ɛr"]["status"] == "conflict"


def test_bug8_create_setup_refreshes_owned_work_copy_inode_after_atomic_save(tmp_path: Path, monkeypatch):
    from antenna_agent.hfss import _bridge_worker
    from antenna_agent.hfss.copy_guard import record_owned_work_copy, verify_owned_work_copy

    work = tmp_path / "hfss_work" / "C02" / "case.aedt"
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text("$begin 'AnsoftProject'\n$end 'AnsoftProject'\n", encoding="utf-8")
    record_owned_work_copy(tmp_path, work)
    verify_owned_work_copy(tmp_path, work)

    class _AtomicSaveHfss:
        def save_project(self):
            # Simulate AEDT atomic save-to-temp + replace, which changes NTFS st_ino.
            tmp_file = work.with_suffix(".aedt.tmp_save")
            tmp_file.write_text("$begin 'AnsoftProject'\n# saved with setup\n$end 'AnsoftProject'\n", encoding="utf-8")
            tmp_file.replace(work)
            return True

    class _FakeBackend:
        def __init__(self):
            self._hfss = _AtomicSaveHfss()
            self.design_name = "D1"

        def open_project(self, **kwargs):
            return {"ok": True}

        def create_setup_and_sweep(self, **kwargs):
            return {"ok": True, "setup_name": "Setup1", "sweep_name": "Sweep1"}

        def close_owned(self):
            return {"status": "succeeded"}

    monkeypatch.setattr(_bridge_worker, "_make_backend", lambda payload: _FakeBackend())
    monkeypatch.setattr(_bridge_worker, "_resolve_backend_mode", lambda payload: "scripted")

    res, code = _bridge_worker._handle_create_setup_and_sweep(
        {
            "workspace": str(tmp_path),
            "work_copy": str(work),
            "design_name": "D1",
            "setup_name": "Setup1",
            "fmin_ghz": 5.0,
            "fmax_ghz": 8.0,
            "count": 11,
        }
    )
    assert code == 0 and res["ok"] is True, res
    # Ownership verification must still succeed after atomic save replaced the file inode.
    assert verify_owned_work_copy(tmp_path, work) == work.resolve()


def test_bug9_analyze_setup_detects_solved_via_existing_analysis_sweeps():
    class _FakeSetup:
        name = "Setup1"
        props = {}

        @property
        def is_solved(self):
            raise KeyError("HFSS Terminal Network")

    class _FakeHfss:
        setups = [_FakeSetup()]
        existing_analysis_sweeps = ["Setup1 : LastAdaptive", "Setup1 : Sweep1"]

        def analyze_setup(self, name: str, **kwargs):
            return True

    backend = LivePyaedtBackend(aedt_version="2023.1", expected_executable="ansysedt.exe")
    backend._hfss = _FakeHfss()
    backend._owned = True

    res = backend.analyze_setup(setup_name="Setup1", max_wall_time_minutes=1.0)
    assert res["ok"] is True and res["hfss_solved"] is True and res["state"] == "succeeded", res
    assert res["elapsed_s"] < 2.0


