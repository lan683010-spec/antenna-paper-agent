# Findings & Decisions

## Requirements
- Upgrade `antenna_agent` part-by-part (Parts 1 through 5) with transparent external-agent delegation (Kimi / Codex) and independent Antigravity diff audit + verification.
- Strictly forbid any per-paper Python modeling scripts, paper-specific builders, or paper-specific family registrations; fuse all reusable antenna engineering patterns into `antenna_recipe_v1`.
- Use **Planning with Files** (`.planning/2026-11-28-antenna-agent-architecture-upgrade/`) and **GitHub Spec Kit** (`.specify/` + `specs/`) to govern all ongoing and upcoming work.
- Preserve all frozen contracts (`BUILDER_OPERATIONS=6`, `ADVANCED_BUILDER_OPERATIONS=13`, `UNIVERSAL_CAD_OPERATIONS=19`, `TOOL_SCHEMAS=16`, `ALLOWED_TOOL_NAMES=32`, `PLANNED_EXTENSION_OPS` and bare `"analyze"` excluded from `ALLOWED_OPS`), never modify original PDFs in `G:\agent应用\十篇测试论文`, never `git commit`/`push`, and never launch live AEDT during pytest.

## Research Findings
- **Local ANSYS HFSS 2026.1 Antenna Library (8 classes)**: Planar/Multilayer/SIW/AiP, UWB/Flared/Vivaldi, 3D Rotational/Conical/Helical/Spiral, Waveguide/Horn/OEWG, Reflector/Lens/Radome, DRA/Chip, Metasurface/RIS/FSS/AMC/Floquet Periodic Unit Cells, and Installed/PML/Radiation Domains (`>= lambda/4` spacing rule in `antennamdgd.pdf`).
- **Verified PyAEDT 1.8.0 APIs (`.venv`)**:
  - `Primitives3D` / `Modeler3D`: `create_cone`, `create_sphere`, `create_torus`, `create_helix`, `create_spiral`, `create_equationbased_surface`, `connect`, `sweep_around_axis`, `sweep_along_path`, `intersect`, `move`, `rotate`, `mirror`, `duplicate_along_line`, `duplicate_around_axis`.
  - PML on existing faces: PyAEDT 1.8.0 lacks an `assign_pml` wrapper for existing faces; HFSS 2026.1 native `oboundary.CreatePML` is used with face-ID and generated-cover readback verification.
  - Far-Field APIs: `Hfss.insert_infinite_sphere(definition='Theta-Phi', phi_start=0, phi_stop=180, phi_step=10, theta_start=0, theta_stop=180, theta_step=10, units='deg', name=None) -> FarFieldSetup`, `PostProcessor3D.get_solution_data(..., report_category='Far Fields', context=sphere_name)`, and `Hfss.get_antenna_data(...)`.
- **Part 4 Audit Findings (`src/antenna_agent/hfss/` & `security/`)**:
  1. `bridge.py:345-346` unconditionally overwrote top-level `hfss_solved=False` and `solve_authorized=False` even when `submit_analyze` / `query_solve_status` succeeded.
  2. `_bridge_worker.py` `_handle_build_project` lacked pre-AEDT `preflight_check_modeling_plan(plan)` gating.
  3. `live_backend.py` hardcoded `save_fields=False, save_rad_fields=False` in `create_setup_and_sweep` and had no `insert_infinite_sphere` or `export_farfield`.
  4. `cli.py` only exposed `hfss-readonly`; missing `hfss-build`, `hfss-solve`, `hfss-export`, and missing hard approval token consumption in `_bridge_worker.py` for `build_live_project` and `submit_live_solve`.
- **Part 5 Audit Findings (`metrics/`, `eval/`, `experiments/`, `solve/charts.py`, `solve/inspect_view.py`, `delivery/`, `cli.py`)**:
  1. **Schema disconnect between Part 4 `antenna_agent.farfield_v1` and Part 5 consumers**:
     - `hfss/farfield.py` exports `antenna_agent.farfield_v1` (`peak_realized_gain_dbi`, `peak_gain_dbi`, `peak_directivity_dbi`, `min_axial_ratio_db`, `radiation_efficiency`, `total_efficiency`, `beam_peak_theta_deg`, `beam_peak_phi_deg`, `principal_cuts: [{phi_deg, theta_deg, realized_gain_dbi}]`).
     - `metrics/pattern.py` only reads legacy `{samples: [{theta_deg, phi_deg, gain_dbi, directivity_dbi, axial_ratio_db}]}` and cannot normalize/consume `antenna_agent.farfield_v1` (returns refusal!). Also `metrics/pattern.py` lacks a schema validator (`validate_farfield_dataset`) parallel to `metrics/sparam.py`'s `validate_sparam_dataset`.
     - `experiments/verified_results.py` (`compare_run_to_target`) only supports `reflection_db` and `coupling_db`; it cannot evaluate far-field metrics (`realized_gain_dbi`, `axial_ratio_db`, `radiation_efficiency`, `total_efficiency`) or verify far-field exports.
  2. **Visualization & Inspect View gaps (`solve/charts.py`, `solve/inspect_view.py`)**:
     - `solve/charts.py` only renders single-port `|S(i,i)| dB` (`write_reflection_chart`); missing multi-port isolation/coupling `|S(i,j)| dB` SVG charts and far-field radiation pattern principal-cut (`E-plane` / `H-plane` realized gain vs $\theta$) SVG charts, plus axis tick labels / reference threshold line (`-10 dB`) for readability.
     - `solve/inspect_view.py` only computes `reflection_db` for `port_order[0]` and writes one `_s11.svg`; does not surface multi-port coupling or far-field metrics/pattern SVGs when a far-field artifact is present.
  3. **Delivery Pack gaps (`delivery/pack.py`, `delivery/pdf_report.py`)**:
     - `delivery/pack.py` validates `json`, `sparam`, `aedt`, `html`, `markdown`, but has NO `farfield` artifact kind (`_farfield.json` / `antenna_agent.farfield_v1` validation, live vs synthetic attestation, and optional `require_farfield` gate) and NO `.svg`/`.pdf` artifact validation in `_artifact_quality`.
     - `reportlab`, `matplotlib`, and `pypdf` are all installed in `.venv-agent`, so CJK PDF generation works cleanly; however `cli.py` help text for `pdf-pack` still shows stale warning `"CJK may be '?'"`.
  4. **Missing Part 5 CLI Entrypoints (`cli.py`)**:
     - Existing CLI has `verified-compare` and `pdf-pack`, but lacks first-class CLI commands for:
       * `metrics-eval` (compute full S-parameter + Touchstone + `farfield_v1` metrics summary & SVG charts offline)
       * `eval-run` (invoke `run_full_automated_eval` + universal modeling / Part 4 bridge conformance gate from CLI)
       * `deliver-pack` (invoke `build_delivery_pack` + optional `--make-relocatable` + optional CJK PDF report generation from CLI)
  5. **Automated Eval Harness (`eval/harness.py`) coverage gap**:
     - Currently covers 4 modules: historical P01–P10 bad-pattern audit, 50-query bilingual KB/RAG benchmark, security/compaction red-team, and checker calibration.
     - Does NOT yet include a **Module 5: Universal Modeling & Bridge/Delivery Conformance Audit** verifying zero per-paper scripts/families, `antenna_recipe_v1` preset compilation + preflight, `farfield_v1` round-trip metric/chart/delivery validation, and approval-binding invariants offline.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Use `specify init --here --force --non-interactive --integration codex --script py` | Scaffolds official Spec Kit `.specify/` with Python helper scripts that run natively on Windows without PowerShell execution-policy blocks |
| Use named plan `2026-11-28-antenna-agent-architecture-upgrade` under `.planning/` | Keeps repo root clean while preserving native `planning-with-files` validation and hook compatibility |
| Export far-field metrics under versioned `antenna_agent.farfield_v1` schema | Separates S-parameter (`sparam_v1`) and radiation metrics cleanly; unavailable quantities remain `None` (never fabricated zeros) |
| Gate `enforce_approval=True` on all CLI live build/solve flows while keeping low-level worker default `False` | Locks real CLI/mainline runs to HMAC-signed single-use approval tokens without breaking legacy W07/W08/W09 protocol unit tests |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| `init-session.ps1` blocked by system PowerShell ExecutionPolicy | Executed `init-session.sh` cleanly via `C:\Program Files\Git\bin\sh.exe` |
| Codex 600s/900s timeouts on large multi-file batches | Audited completed files on disk, resumed session when needed, polished edge cases directly, and ran independent full regression |
| `_bridge_worker.py` `_backend_mode(payload)` broke 0-arg `monkeypatch.setattr(worker, "_backend_mode", lambda: "live")` in `test_final_b7/b8` | Added `_resolve_backend_mode(payload)` wrapper catching `TypeError` for 0-arg monkeypatches while preserving `payload` precedence |

## Resources
- Constitution: `.specify/memory/constitution.md`
- Active Plan: `.planning/2026-11-28-antenna-agent-architecture-upgrade/task_plan.md`
- Repo Conventions: `AGENTS.md`
- Universal Modeling Core: `src/antenna_agent/modeling/{families,universal_geometry,universal_recipe,universal_presets,preflight,dispatcher}.py`
- HFSS Bridge & Approval: `src/antenna_agent/hfss/{bridge,_bridge_worker,protocol,live_backend,live_build}.py`, `src/antenna_agent/security/approval.py`
