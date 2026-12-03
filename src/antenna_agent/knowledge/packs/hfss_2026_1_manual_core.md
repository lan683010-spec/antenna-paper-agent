# ANSYS HFSS 2026.1 Technical Manual Core Digest (solver_manual)

Curated core antenna-simulation chapters for Ansys Electronics Desktop (AEDT) / HFSS 2026.1.
`aedt_version = 2026.1` | `knowledge_role = solver_manual` | `evidence_kind = software_instruction`.
Scope: retains the high-value electromagnetic solver, boundary, port, meshing, sweep, array, and post-processing rules required for antenna design and paper reproduction; omits non-antenna modules (Multipaction, RF Discharge, Minerva, Workbench GUI administration).

## 1. Solution Types: Driven Modal vs Driven Terminal vs Eigenmode

- **HFSS Modal Network (Driven Modal)**: default for passive RF antennas, waveguides, coaxial transitions, and Floquet unit cells. Solves incident/reflected wave-mode S-parameters (`S(i,j)` or `S(Port1:1, Port2:1)`). Port impedance defaults to modal $Z_{pi}$ (power-current) or user-selected $Z_{pv}/Z_{vi}$, optionally renormalized to 50 ohm.
- **HFSS Terminal Network (Driven Terminal)**: expresses S-matrix in terms of terminal voltages and currents on multi-conductor transmission lines (differential pairs, coupled microstrips, PCB/BGA packages). Requires explicit reference conductor(s) on each port (`reference` argument).
- **Eigenmode**: solves source-free cavity/resonator eigenfrequencies and unloaded $Q$ factors (no ports/excitations). Useful for substrate-integrated cavity, dielectric resonator (DRA), and dispersion diagram analysis with Primary/Secondary phase shift.
- **SBR+ / Hybrid Regions**: combines full-wave FEM (antenna element/feed) with Shooting and Bouncing Rays or IE/PO for electrically large platforms (radomes, reflectors, vehicles).
- 关键词: solution type / 求解类型 / Driven Modal / Driven Terminal / Eigenmode / SBR+ / 模式驱动 / 终端驱动 / 本征模.

## 2. Assigning Materials & Loss Models (Ch. 5)

- **Dielectric Specification**: relative permittivity $\varepsilon_r$ (`permittivity`) and dielectric loss tangent $\tan\delta$ (`dielectric_loss_tangent`). For wideband millimeter-wave antennas (e.g., 24–40 GHz), verify whether the vendor datasheet value is specified at 10 GHz (IPC-TM-650) or higher; apply Djordjevic-Sarkar or frequency-dependent tabular datasets only when explicitly given by the paper or datasheet.
- **Conductors**:
  - `pec` (Perfect Electric Conductor): lossless, zero skin depth, zero internal mesh — ideal for initial geometry/resonance validation and fast sweeps.
  - `copper` ($\sigma \approx 5.8 \times 10^7\text{ S/m}$): use `Solve Inside = False` (surface impedance approximation) at RF/mmWave because skin depth $\delta = 1/\sqrt{\pi f \mu \sigma} \approx 0.38\,\mu\text{m}$ at 30 GHz is orders of magnitude smaller than trace thickness. Never enable `Solve Inside` on thin copper at GHz frequencies unless specifically modeling skin-depth current distribution with explicit seeding.
- **Surface Roughness (Huray / Groisse / Hammerstad)**: optional conductor loss correction at Ka/W-band when matching measured realized gain; keep disabled by default unless the target paper specifies surface roughness $R_q$.
- **Material Override Rule (AEDT 2026.1)**: `Enable Material Override` defaults to **OFF**. Any overlapping 3D solids with different materials (e.g., copper via inside Rogers substrate) trigger a hard validation error unless resolved via boolean subtraction (`subtract(..., keep_originals=True)`).
- 关键词: material / 材料 / permittivity / 介电常数 / loss tangent / 损耗角正切 / copper / pec / solve inside / skin depth / 趋肤深度 / surface roughness / material override.

## 3. Excitations: Wave Port, Lumped Port, Floquet Port & De-embedding (Ch. 19)

- **Wave Port**:
  - Solves the exact 2D cross-sectional waveguide/coax/microstrip field modes on the port face.
  - **Placement rule**: must lie on the exterior boundary of the solution domain OR be backed by a PEC cap (`create_pec_cap=True`) if located inside the airbox (internal wave port). For coaxial feeds, the port face is the annular Teflon dielectric face between inner pin ($r_{in}$) and outer shield ($r_{out}$); a PEC cap closes the exterior side so fields propagate strictly into the antenna.
  - **Microstrip wave port sizing**: width $\ge \max(10W, W + 6h)$ (or at least $5W$ on each side of the strip) and height $\ge 6h$ to $10h$ above the substrate to avoid perturbing fringing fields while keeping the port width $<\lambda_g/2$ so higher-order box modes do not propagate.
  - **De-embedding**: shifts the reference plane inward/outward along a uniform transmission line by a physical length $\Delta l$ using the exact solved propagation constant $\gamma(f)$ — alters S-parameter phase without re-meshing.
  - **Renormalization**: `RenormImp` (per-mode `Modes.Mode1.RenormImp = 50ohm`) normalizes S-parameters to 50 ohm even when the port's physical characteristic impedance $Z_0$ differs slightly from 50 ohm.
- **Lumped Port**:
  - Assigned to an **internal** rectangular/planar sheet bridging two conductors (e.g., dipole feed gap, patch probe gap, differential strip gap).
  - Requires an explicit **Integration Line** pointing from reference/ground conductor to signal conductor to define voltage polarity and phase reference.
  - Valid when the gap dimension is electrically small ($<\lambda/10$); introduces parasitic inductance if the sheet is overly tall/wide.
- **Floquet Port (Infinite Periodic Arrays / Metasurfaces / FSS)**:
  - Placed on the top (and optionally bottom) face of a periodic unit cell paired with Primary/Secondary side walls, spaced at least $\lambda_0/4$ (typically $\lambda_0/3$ to $\lambda_0/2$ at the lowest operating frequency) above the radiating aperture so evanescent higher-order Floquet modes decay before reaching the port.
  - Always include at least 2 fundamental propagating modes (`TE00`, `TM00`); add higher-order modes when electrical lattice spacing approaches grating-lobe onset ($d/\lambda_0 \ge 0.5/(1+\sin\theta_{max})$).
  - De-embed the Floquet port down to the antenna aperture plane when phase reflection/transmission coefficients are required.
- 关键词: excitation / 激励 / wave port / 波端口 / lumped port / 集总端口 / floquet port / 弗洛凯端口 / integration line / 积分线 / deembed / 去嵌入 / pec cap / renormalize / coaxial / 同轴馈电.

## 4. Boundaries: Radiation, PML, FE-BI, Primary-Secondary & Symmetry (Ch. 17 & 18)

- **Radiation Boundary (ABC — Absorbing Boundary Condition)**:
  - Second-order absorbing boundary; computationally cheap and ideal for single antennas and small arrays.
  - **Mandatory clearance**: place all radiation faces at least $\lambda_0/4$ away from every radiating structure at the **lowest** analysis frequency (e.g., at 24 GHz, $\lambda_0/4 \approx 3.125\text{ mm}$; use $\ge 4\text{–}5\text{ mm}$ margin for safety). Too close distorts input impedance and gain.
- **PML (Perfectly Matched Layer)**:
  - Anisotropic absorbing layer that absorbs grazing-incidence waves much better than Radiation ABC.
  - Recommended for high-accuracy end-fire antennas, low-sidelobe arrays, very low RCS, or compact airboxes (clearance can be reduced to $\lambda_0/8$–$\lambda_0/6$, though $\lambda_0/4$ remains safest). Must be created on planar orthogonal faces via the PML setup wizard / `assign_pml`.
- **FE-BI (Finite Element – Boundary Integral, Ch. 18)**:
  - Replaces the outer absorbing airbox with an exact integral-equation boundary conformal to the antenna (can hug the radiator closely at $\sim \lambda_0/10$); eliminates large air volume meshing for electrically dispersed or conformal antennas.
- **Primary / Secondary Boundaries (formerly Master / Slave)**:
  - Enforces Floquet periodic boundary conditions $\mathbf{E}_{sec} = \mathbf{E}_{pri} e^{-j\psi}$ on opposing parallel side walls of a periodic unit cell.
  - The U and V coordinate vectors on Primary and Secondary faces MUST be co-directional and exact translations of each other; reversed normals cause "mesh mismatch" or "invalid boundary pair" failures.
  - Scan angle $(\theta, \phi)$ is entered directly in Secondary boundary phase delay settings (`Use Scan Angles`).
- **Perfect E / Finite Conductivity / Layered Impedance**:
  - Use `Perfect E` for zero-thickness ideal metallic sheets (patches, slots, ground planes); use `Finite Conductivity` ($\sigma$, optional thickness) to include ohmic sheet loss without creating thin 3D copper slabs.
- **Symmetry Boundaries (Perfect E / Perfect H)**:
  - Halves or quarters simulation volume when BOTH geometry and modal excitation share exact symmetry planes; remember to apply the impedance multiplier (0.5 for E-plane symmetry, 2.0 for H-plane symmetry) when halving a port.
- 关键词: boundary / 边界条件 / radiation / 辐射边界 / PML / 完美匹配层 / FE-BI / Primary / Secondary / Master / Slave / 周期边界 / Perfect E / Finite Conductivity / symmetry / 对称面 / airbox / 空气盒.

## 5. Adaptive Meshing, Multi-Frequency Meshing & Mesh Operations (Ch. 10, 16, 27)

- **Adaptive Mesh Refinement**:
  - HFSS solves on an initial tetrahedral mesh, computes field error estimates, refines the highest-error tetrahedra (default `Percent Refinement Per Pass = 30%`), and repeats until $\max|\Delta S_{ij}| < \text{MaxDeltaS}$ for `Minimum Converged Passes` consecutive passes.
  - **Recommended Antenna Convergence Settings**:
    - Quick prototyping / coarse sanity check: `MaxDeltaS = 0.02`, `MaximumPasses = 12–15`, `MinimumConvergedPasses = 1–2`.
    - Publication / paper-reproduction accuracy (especially high-isolation dual-pol / deep nulls): `MaxDeltaS = 0.01`, `MaximumPasses = 18–20`, `MinimumConvergedPasses = 2`, `BasisOrder = Mixed Order` (default in 2026.1) or `First/Second Order`.
- **Solution Frequency Selection**:
  - Single-frequency adaptive setup: set solution frequency near the **upper end** of the operating band (e.g., 35–38 GHz for a 24–38 GHz wideband antenna) so mesh tetrahedra are fine enough at the shortest wavelength.
  - **Broadband / Multi-Frequency Adaptive Meshing**: for ultra-wideband (>1.5:1) or multi-band antennas, enable `Multi-Frequency` or `Broadband` adaptive setup (e.g., 24 GHz + 30 GHz + 38 GHz) so both low-frequency resonant features and high-frequency small wavelengths converge simultaneously.
- **Mesh Operations (Seeding)**:
  - `Length Based` (On Selection / Inside Selection): constrain max element length on critical narrow gaps, slot edges, coupling probes, or coaxial annuli (e.g., `max_length <= min_gap / 2` or `<= lambda_g / 15`).
  - `Skin Depth Based` / Surface Approximation: use curved-surface deviation limits on cylindrical vias, coaxial pins, and curved lenses so circular geometry is not coarsely faceted into polygons.
- 关键词: mesh / 网格 / adaptive / 自适应网格 / MaxDeltaS / convergence / 收敛 / multi-frequency / 多频自适应 / broadband / lambda refinement / length based / seeding / basis order / mixed order.

## 6. Frequency Sweeps: Interpolating vs Discrete vs Fast (Ch. 16)

- **Interpolating Sweep**:
  - Solves a small adaptively chosen subset of frequency points and constructs a rational-function model of the S-matrix across the band.
  - **Best for**: wideband antenna $S_{11}$ / $S_{21}$ sweeps (e.g., 20–42 GHz with 200+ output points). Set `Error Tolerance` (`interpolation_tol`) = `0.5%` (0.005) and `Max Solutions = 250`.
  - **Caveat**: does NOT store full 3D volumetric fields across the sweep; far-field radiation patterns can only be plotted at the adaptive solution frequency (or discrete points where fields were saved).
- **Discrete Sweep**:
  - Solves the full FEM matrix at every single frequency point.
  - **Best for**: exact far-field gain/pattern/efficiency extraction at specific frequencies (e.g., 24, 28, 32, 36 GHz with `Save Fields = True`), sharp high-Q resonances, and verifying deep reflection/isolation nulls predicted by an Interpolating sweep.
- **Fast Sweep**:
  - Uses ALPS (Adaptive Lanczos-Padé Sweep) reduced-order model from a single center frequency; yields full field solutions across the sweep, but loses accuracy far from the center frequency or with frequency-dependent materials/dispersive ports. Limit Fast Sweep to narrow/moderate bands ($\le 20\text{–}30\%$ fractional bandwidth).
- 关键词: frequency sweep / 扫频 / interpolating / 插值扫频 / discrete / 离散扫频 / fast sweep / 快速扫频 / save fields / 保存场 / far field frequency / broadband sweep.

## 7. Phased Array Modeling: Unit Cell vs Finite Array DDM (Ch. 21)

- **Infinite Periodic Unit Cell (Primary/Secondary + Floquet)**:
  - Fastest way to compute **Active S-Parameters** $S_{active}(\theta, \phi)$, active VSWR, scan impedance, and **scan blindness** (surface-wave / grating-lobe resonances) across arbitrary scan angles $(\theta, \phi)$.
  - Limitation: assumes infinite array (ignores edge truncation effects and finite ground diffraction).
- **Finite Array Domain Decomposition Method (FADDM / 3D Component Array)**:
  - Tiles the meshed unit-cell 3D component into an $M \times N$ finite lattice (including explicit active, passive, and dummy edge elements) and solves the coupled finite array using parallel domain decomposition.
  - Captures edge-element mismatch, finite-ground back-lobe, mutual coupling across the entire array, and exact embedded element patterns (EEP) without re-meshing the full array from scratch.
- **Edit Sources / Post-Processing Beam Steering**:
  - For $N$-port finite arrays, steer the beam in post-processing by setting port magnitudes $a_n$ (e.g., Taylor/Chebyshev taper) and progressive phases $\phi_n = -k_0 (x_n \sin\theta_0 \cos\phi_0 + y_n \sin\theta_0 \sin\phi_0)$ without re-solving the FEM matrix.
- 关键词: phased array / 相控阵 / unit cell / 单元 / active S / 有源S参数 / scan blindness / 扫描盲点 / FADDM / finite array / 有限阵 / DDM / embedded element pattern / 嵌入单元方向图 / edit sources.

## 8. Post-Processing: S-Parameters, Far-Field Infinite Sphere & Antenna Parameters (Ch. 23 & 28)

- **S-Parameter & Isolation Metrics**:
  - Reflection coefficient: `dB(S(1,1))` (or `dB(S(Port1,Port1))` in Terminal). Standard impedance bandwidth criterion: $|S_{11}| \le -10\text{ dB}$ ($\text{VSWR} \le 2.0$).
  - Port-to-port isolation (dual-pol / MIMO): `-dB(S(2,1))` (or `dB(S(2,1)) <= -20 dB`).
  - Active S-parameter for port $m$ under excitation vector $\mathbf{a}$: $S_{m,\text{active}} = \frac{1}{a_m}\sum_n S_{mn} a_n$.
- **Infinite Sphere Far-Field Setup**:
  - Create via `Radiation -> Insert Far Field Setup -> Infinite Sphere` (e.g., `Phi: 0..360 deg step 5`, `Theta: -180..180 deg step 2`, or principal planes `Phi = 0 deg` and `Phi = 90 deg`).
  - Always evaluate far-field reports at a frequency where fields were actually saved (adaptive solution frequency or a Discrete sweep point with `SaveFields=True`).
- **Key Far-Field Quantities**:
  - `Directivity`: $D(\theta,\phi) = 4\pi U(\theta,\phi)/P_{rad}$ (lossless geometric concentration).
  - `Gain`: $G = e_{cd} D$ (includes conductor + dielectric losses, excludes port mismatch).
  - `RealizedGain`: $G_{real} = (1 - |S_{11}|^2) G$ (includes impedance mismatch + ohmic/dielectric loss — **this is the quantity directly comparable to anechoic chamber measurements!**).
  - `Ludwig-3 Co-Pol / Cross-Pol` (`GainL3X`, `GainL3Y`) and `LHCP / RHCP` + `AxialRatio` (for circularly polarized antennas; standard criterion $\text{AR} \le 3\text{ dB}$).
  - `Radiation Efficiency` ($e_{rad} = P_{rad}/P_{acc}$) vs `Total Efficiency` ($e_{tot} = P_{rad}/P_{inc} = (1-|S_{11}|^2) e_{rad}$).
- 关键词: postprocessing / 后处理 / far field / 远场 / infinite sphere / 无限球 / realized gain / 实现增益 / directivity / 方向性系数 / axial ratio / 轴比 / cross pol / 交叉极化 / Ludwig-3 / radiation efficiency / 辐射效率 / touchstone / snp.

## 9. Validation & Common Solver Diagnostics (Ch. 22 & 28)

- Always run `Validate` (`validate_full_design()`) before launching `Analyze`: checks 3D modeler intersections, boundary overlaps, port calibration/integration lines, excitation connectivity, and mesh/sweep validity.
- **Unconverged Adaptive Pass**: if `Delta S` oscillates or fails to drop below `MaxDeltaS`, check (1) port sizing / spurious higher-order port mode, (2) radiation boundary too close ($<\lambda_0/4$), (3) razor-thin slivers or unsubtracted via intersections, or (4) adaptive frequency sitting right on a sharp notch (switch to Multi-Frequency or Broadband adaptive setup).
- **Non-passive S-matrix ($|S_{11}| > 1$ or eigenvalues $> 1$)**: usually caused by coarse mesh on a wave port, missing PEC cap on an internal wave port, or aggressive Interpolating sweep extrapolation outside solved points.
- 关键词: validate / 验证 / diagnostics / 诊断 / unconverged / 未收敛 / non-passive / 非无源 / S11 > 0 dB / sliver / port mode / 端口模式.
