# PyAEDT 1.8.0 Technical Manual & Workflow Guide (solver_manual)

Curated official PyAEDT 1.8.0 (`ansys.aedt.core`) engineering workflow manual for HFSS 2026.1 automation.
`pyaedt_version = 1.8.0` | `aedt_version = 2026.1` | `knowledge_role = solver_manual` | `evidence_kind = software_instruction`.
All method names and parameter names below are verified directly against the local `.venv` install of `ansys.aedt.core 1.8.0`.

## 1. Desktop & Hfss Session Lifecycle (gRPC & Clean Shutdown)

- **Proxy Scrubbing before Import/Launch (Windows AEDT 2026.1)**:
  Always set `GRPC_ENABLE_HTTP_PROXY=0` and clear `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` before instantiating `Hfss(...)`, otherwise localhost gRPC connections hang indefinitely.
- **Creating / Opening a Project**:
  ```python
  from ansys.aedt.core import Hfss

  hfss = Hfss(
      project=str(aedt_path),          # creates new or opens existing .aedt
      design="AntennaDesign",
      solution_type="Modal",           # "Modal" (DrivenModal) | "Terminal" | "Eigenmode"
      version="2026.1",
      non_graphical=True,              # headless batch execution
      new_desktop=True,                # isolated AEDT desktop instance
      close_on_exit=True,
  )
  hfss.modeler.model_units = "mm"
  ```
- **Safe Save & Release**:
  Call `hfss.save_project()` explicitly before `hfss.release_desktop(close_projects=True, close_desktop=True)`. Track the spawned `ansysedt.exe` PID so any lingering owned gRPC child process can be terminated cleanly after release.
- 关键词: pyaedt / Hfss / Desktop / lifecycle / gRPC / non_graphical / new_desktop / save_project / release_desktop / solution_type.

## 2. Modeler3D: Primitives, Coordinate Systems & Boolean Operations

- **Core Primitives (`hfss.modeler`)**:
  - `hfss.modeler.create_box(origin=[x, y, z], sizes=[dx, dy, dz], name="sub", material="RO4350B")`
  - `hfss.modeler.create_cylinder(orientation="Z", origin=[x, y, z], radius=r, height=h, name="via", material="pec")`
  - `hfss.modeler.create_rectangle(orientation="XY", origin=[x, y, z], sizes=[wx, wy], name="patch")`
  - `hfss.modeler.create_circle(orientation="XY", origin=[x, y, z], radius=r, name="port_face")`
  - `hfss.modeler.create_polyline(points=[[x0,y0,z0], ...], name="line", close_surface=True, cover_surface=True)`
  - `hfss.modeler.create_air_region(x_pos=pad, y_pos=pad, z_pos=pad, x_neg=pad, y_neg=pad, z_neg=pad, is_percentage=False)`
- **Boolean Operations**:
  - **Conformal Via Drilling** (mandatory in AEDT 2026.1 since Material Override is OFF):
    `hfss.modeler.subtract(blank_list=["substrate"], tool_list=["via_1", "via_2"], keep_originals=True)`
  - **Destructive Air Groove / Slot Cutout**:
    `hfss.modeler.subtract(blank_list=["substrate"], tool_list=["cutter_box"], keep_originals=False)`
  - **Unite**: `hfss.modeler.unite(assignment=["arm1", "arm2"])`
- **Design Variables (Parametric Modeling)**:
  Assign parametric variables via `hfss["Lp"] = "12.5mm"`, `hfss["Wp"] = "15.0mm"` so Optimetrics or parameter sweeps can vary geometry cleanly without rebuilding from scratch.
- 关键词: modeler / create_box / create_cylinder / create_rectangle / create_circle / create_polyline / subtract / unite / keep_originals / create_air_region / design variables.

## 3. Custom RF Materials (`hfss.materials`)

- Always inspect or create custom substrate materials explicitly rather than relying on unverified library defaults:
  ```python
  mat = hfss.materials.add_material("Rogers_RO4350B_Custom")
  mat.permittivity = 3.66
  mat.dielectric_loss_tangent = 0.0037
  ```
- Verify material assignment on created solids via `obj.material_name`.
- For lossless quick tests, use built-in `"pec"` and `"vacuum"`; for realistic conductor loss, assign `"copper"` and ensure `obj.solve_inside = False`.
- 关键词: materials / add_material / permittivity / dielectric_loss_tangent / solve_inside / Rogers / custom material.

## 4. Boundaries & Excitations Recipes (PyAEDT 1.8.0 Verified Signatures)

- **Radiation Boundary**:
  `hfss.assign_radiation_boundary_to_objects("Region", name="Rad1")`
- **Perfect E Sheet (Patch / Strip / Ground Sheet)**:
  `hfss.assign_perfecte_to_sheets(["patch_1", "meander_1"], name="PerfE_Metal")`
- **Finite Conductivity Sheet**:
  `hfss.assign_finite_conductivity(assignment=["patch_1"], material="copper", use_thickness=True, thickness="0.035mm")`
- **Coaxial Wave Port (Internal with PEC Cap)**:
  ```python
  hfss.wave_port(
      assignment=port_sheet_name,       # circular/annular sheet on coax end
      create_port_sheet=False,
      create_pec_cap=True,              # required for internal wave ports
      impedance=50,
      modes=1,
      renormalize=True,
      name="Port1",
  )
  ```
- **Lumped Port (with Explicit Integration Line)**:
  ```python
  hfss.lumped_port(
      assignment=gap_sheet_name,
      create_port_sheet=False,
      integration_line=[[x0, y0, z0], [x1, y1, z1]],
      impedance=50,
      renormalize=True,
      name="LumpedPort1",
  )
  ```
- **Unit-Cell Periodic Boundaries + Floquet Port**:
  ```python
  hfss.assign_primary(assignment=face_xmin, u_start=..., u_end=..., name="PrimaryX")
  hfss.assign_secondary(assignment=face_xmax, primary_name="PrimaryX", u_start=..., u_end=..., name="SecondaryX")
  hfss.create_floquet_port(
      face=face_zmax,
      lattice_origin=...,
      lattice_a_end=...,
      lattice_b_end=...,
      nummodes=2,
      name="FloquetPort1",
      deembed_distance=deembed_mm,
  )
  ```
- 关键词: wave_port / lumped_port / create_floquet_port / assign_radiation_boundary_to_objects / assign_perfecte_to_sheets / assign_primary / assign_secondary / create_pec_cap.

## 5. Analysis Setup, Frequency Sweeps, Validation & Solve

- **Create Adaptive Setup**:
  ```python
  setup = hfss.create_setup(
      name="Setup1",
      Frequency="30GHz",
      MaximumPasses=18,
      MinimumPasses=2,
      MinimumConvergedPasses=2,
      MaxDeltaS=0.01,
  )
  ```
- **Add Frequency Sweeps (PyAEDT 1.8.0 Exact Keywords)**:
  - Note: in PyAEDT 1.8.0 the keywords are `start_frequency` and `stop_frequency` (NOT `frequency_start` / `f_stop` from 1.9.x docs!).
  - Wideband Interpolating Sweep:
    ```python
    setup.create_frequency_sweep(
        unit="GHz",
        start_frequency=20.0,
        stop_frequency=42.0,
        num_of_freq_points=221,
        name="SweepInterp",
        sweep_type="Interpolating",
        save_fields=False,
        interpolation_tol=0.5,
        interpolation_max_solutions=250,
    )
    ```
  - Discrete Far-Field Sweep (saves fields at key frequencies):
    ```python
    setup.create_linear_step_sweep(
        unit="GHz",
        start_frequency=24.0,
        stop_frequency=36.0,
        step_size=4.0,
        name="SweepDiscreteFF",
        sweep_type="Discrete",
        save_fields=True,
    )
    ```
- **Pre-Solve Validation & Execution**:
  ```python
  validation_msgs, is_valid = hfss.validate_full_design()
  if not is_valid:
      raise RuntimeError(f"HFSS validation failed: {validation_msgs}")
  hfss.analyze_setup("Setup1", cores=4)
  ```
- 关键词: create_setup / create_frequency_sweep / create_linear_step_sweep / start_frequency / stop_frequency / validate_full_design / analyze_setup / MaxDeltaS.

## 6. Post-Processing: S-Matrix, Touchstone & Far-Field Extraction

- **Retrieving Complex S-Parameters (`SolutionData`)**:
  ```python
  sol = hfss.post.get_solution_data(
      expressions=["S(1,1)", "S(2,1)", "S(2,2)"],
      setup_sweep_name="Setup1 : SweepInterp",
  )
  freqs, s11_db = sol.get_expression_data(expression="S(1,1)", formula="db20")
  freqs, s11_re = sol.get_expression_data(expression="S(1,1)", formula="real")
  freqs, s11_im = sol.get_expression_data(expression="S(1,1)", formula="imag")
  ```
  **PyAEDT 1.8.0 NumPy Safety Rule**: `get_expression_data()` returns NumPy arrays. Never write `if s11_db:`; always check `s11_db is not None and len(s11_db) > 0`.
- **Exporting Multi-Port Touchstone (`.sNp`)**:
  `hfss.export_touchstone(setup="Setup1", sweep="SweepInterp", output_file=str(snp_path))`
- **Infinite Sphere & Far-Field Realized Gain**:
  ```python
  sphere = hfss.insert_infinite_sphere(
      x_start=0, x_stop=360, x_step=5,
      y_start=-180, y_stop=180, y_step=2,
      name="InfiniteSphere1",
  )
  ff = hfss.post.get_solution_data(
      expressions=["dB(RealizedGainTotal)", "dB(RealizedGainL3X)", "dB(RealizedGainL3Y)"],
      setup_sweep_name="Setup1 : LastAdaptive",
      report_category="Far Fields",
      context="InfiniteSphere1",
      primary_sweep_variable="Theta",
      variations={"Freq": "28GHz", "Phi": ["0deg", "90deg"]},
  )
  ```
- **Reopen Verification Best Practice**:
  After saving and closing AEDT, re-open the `.aedt` file in a read-only check to confirm object list, port names, setup/sweep presence, and persisted solution data survive round-trip serialization.
- 关键词: post / get_solution_data / get_expression_data / export_touchstone / insert_infinite_sphere / RealizedGainTotal / Far Fields / reopen verification.

## 7. PyAEDT 1.8.0 vs Legacy 0.x / Newer 1.9.x Migration Pitfalls

- Import root is `ansys.aedt.core` (replaces deprecated `pyaedt` top-level package).
- Use `hfss.wave_port(...)` and `hfss.lumped_port(...)` (replaces legacy `create_wave_port_from_sheet` / `create_lumped_port_to_sheet`).
- Use `project=` and `design=` in `Hfss(...)` (replaces legacy `projectname=` / `designname=`).
- Use `new_desktop=` (replaces legacy `new_desktop_session=`).
- Sweep parameters in **1.8.0** remain `start_frequency` and `stop_frequency`; do not copy 1.9.x `frequency_start` snippets blindly.
- 关键词: migration / breaking changes / ansys.aedt.core / wave_port / lumped_port / pyaedt 1.8.0 / deprecated / signature mismatch.
