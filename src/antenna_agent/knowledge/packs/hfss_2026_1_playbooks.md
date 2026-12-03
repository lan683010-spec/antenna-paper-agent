# HFSS 2026.1 + PyAEDT 1.8.0 Verified Local Playbooks (validated_experience)

Every card below was verified on this machine: AEDT 2026.1 + PyAEDT 1.8.0
(ansys.aedt.core 1.8.0) on Windows. evidence_kind = local_verified.
Version binding: aedt_version=2026.1, pyaedt_version=1.8.0 — treat other
versions as unverified. These cards guide modeling/solver behavior only; they
never change target-paper dimensions or facts.

## gRPC 代理卡死 GRPC_ENABLE_HTTP_PROXY grpc proxy hang

症状 / Symptom: PyAEDT `launch_desktop` / `Hfss(...)` hangs for minutes with
no AEDT window, or gRPC channel errors, on a machine running a local HTTP
proxy (Clash/v2ray, HTTP_PROXY/HTTPS_PROXY env set).

原因 / Cause: AEDT 2026.1 gRPC (localhost) traffic is routed through the HTTP
proxy by the grpc library; the handshake to 127.0.0.1 never completes.

已验证修复 / Verified fix:
- Set `GRPC_ENABLE_HTTP_PROXY=0` before starting Python/AEDT, and scrub
  `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` (upper+lower case) from the child
  process environment (project helper: `scrub_pyaedt_proxy_environ`).
- 关键词: 代理 / proxy / gRPC / 卡死 / hang / stuck / HTTP_PROXY /
  GRPC_ENABLE_HTTP_PROXY / localhost / 启动卡住.

## 金属过孔与介质相交 Material Override OFF conformal via subtract keep_originals

症状 / Symptom: `validate_full_design()` or Analyze reports
"Parts <via> and <substrate> intersect" (过孔与介质层相交报错) for plated
vias crossing dielectric layers, especially blind vias (盲孔) and TGV glass
vias.

原因 / Cause: AEDT 2026.1 defaults Material Override OFF; overlapping solid
bodies with different materials are a hard modeling error instead of an
automatic material-override intersection.

已验证修复 / Verified fix:
- Do NOT rely on material override. Drill the dielectric with the metal body:
  `modeler.subtract(blank_list=[dielectric], tool_list=[via],
  keep_originals=True)` — the via body stays intact while the dielectric gets
  a conformal (共形) hole. Repeat per intersected layer.
- For large via fields, collect all tool bodies and subtract once per layer.
- 关键词: 相交 / intersect / 过孔 / via / 盲孔 / blind via / 玻璃通孔 / TGV /
  material override / subtract / keep_originals / 钻孔 / drill / 共形 /
  conformal / Parts intersect.

## Wave Port 重归一化阻抗 Modes.Mode1.RenormImp wave port renormalize impedance

症状 / Symptom: S-parameters look unnormalized (e.g. |S11| > 1 or wrong dB
level) after renormalize at a wave port; reading `Modes.Mode1.Impedance`
returns the mode impedance instead of the renormalized reference.

原因 / Cause: In AEDT 2026.1 the renormalized reference impedance of a wave
port mode lives at `Modes.Mode1.RenormImp` (per-mode property), not at the
legacy `Impedance` entry. PyAEDT 1.8.0 `wave_port(..., renormalize=True,
impedance=50)` writes RenormImp for each mode.

已验证修复 / Verified fix:
- Inspect/set `oEditor`/boundary prop `Modes.Mode1.RenormImp` = 50ohm (or
  `Zpi`/`Zpv`/`Zvi` per `characteristic_impedance` choice in PyAEDT 1.8.0
  `wave_port(..., characteristic_impedance='Zpi')`).
- Post-process with the same reference: `get_expression_data(...,
  renormalize=True)` or explicitly de-renormalize in the report.
- 关键词: 波端口 / wave port / 重归一化 / RenormImp / renormalize /
  Renormalize / Modes.Mode1 / 阻抗 / impedance / S11 异常.

## PyAEDT 1.8 扫频参数 InsertFrequencySweep start_frequency stop_frequency

症状 / Symptom: Code written for pyaedt 1.9.0 docs fails on this machine
(e.g. unexpected keyword `frequency_start`), or sweep silently uses defaults.

原因 / Cause: PyAEDT 1.8.0 setup sweep API (verified signatures):
- `setup.create_frequency_sweep(unit=None, start_frequency=1.0,
  stop_frequency=10.0, num_of_freq_points=None, name=None, save_fields=True,
  save_rad_fields=False, sweep_type='Discrete', interpolation_tol=0.5,
  interpolation_max_solutions=250)` — parameter names are
  `start_frequency`/`stop_frequency` (NOT `frequency_start`/`f_stop`).
- `setup.create_linear_step_sweep(unit='GHz', start_frequency=0.1,
  stop_frequency=2.0, step_size=0.05, name=None, save_fields=True,
  save_rad_fields=False, sweep_type='Discrete')`.
- `setup.create_single_point_sweep(...)`, `setup.add_sweep(...)`,
  `setup.get_sweep(name)`, `setup.sweeps` property; the AEDT-side command is
  `InsertFrequencySweep` on the setup's `oModule` (SolveSetup).

已验证修复 / Verified fix: use the 1.8.0 keyword names above; verify with
`inspect.signature(SetupHFSS.create_frequency_sweep)` on the local .venv
before trusting any 1.9.x documentation.
- 关键词: 扫频 / sweep / InsertFrequencySweep / create_frequency_sweep /
  start_frequency / stop_frequency / 参数 / parameter / pyaedt 1.8.

## get_expression_data NumPy 真值判断 pitfall truth value ambiguous

症状 / Symptom: `if data.get_expression_data(...):` raises
"ValueError: The truth value of an array with more than one element is
ambiguous" or silently mis-branches.

原因 / Cause: PyAEDT 1.8.0 `SolutionData.get_expression_data()` returns NumPy
arrays (primary sweep + values); NumPy arrays have no scalar truth value.

已验证修复 / Verified fix:
- Never bool-test the return. Use `len(arr) > 0` / `arr.size > 0`, and check
  `data is not None` first; convert with `np.asarray` before math.
- 关键词: get_expression_data / numpy / 数组 / truth value / ambiguous /
  布尔判断 / bool / post / 后处理 / S参数提取.

## release_desktop 后孤儿 ansysedt 进程 owned PID terminate fallback

症状 / Symptom: After `desktop.release_desktop()`, an `ansysedt.exe
-grpcsrv ...` process lingers (orphan), holding licenses/locks; next launch
fails or attaches to the stale server.

原因 / Cause: On Windows, release_desktop can return before the gRPC server
child exits; if the Python parent dies first, the server is orphaned.

已验证修复 / Verified fix:
- Record the owned PID at launch; after release, poll `psutil.pid_exists`
  for a short grace period, then terminate only that owned PID (never a
  system-wide kill). Confirm port/pipe released before the next launch.
- 关键词: release_desktop / 孤儿进程 / orphan process / ansysedt / grpcsrv /
  terminate / PID / 超时 / timeout / 残留进程.

## .semaphore 陈旧锁 stale lock cleanup workspace

症状 / Symptom: A new run refuses to start or waits forever on a project or
workspace lock after a crashed/killed run.

原因 / Cause: Crash leaves `.semaphore` (or `*.lock`) files owned by a dead
PID; the file alone does not mean a live process.

已验证修复 / Verified fix:
- Check the PID/timestamp recorded in the lock; if the owning PID is dead,
  archive (rename) the stale `.semaphore` file instead of deleting blindly,
  then restart. Never remove a lock whose PID is alive.
- 关键词: .semaphore / 锁 / lock / stale / 陈旧 / cleanup / 清理 / PID /
  崩溃恢复 / crash recovery.

## Primary-Secondary 周期边界与 Floquet 端口规则 periodic boundary floquet rules

Verified rules for unit-cell (周期边界 / periodic boundary) simulation in
AEDT 2026.1 via PyAEDT 1.8.0:
- Use paired Primary/Secondary boundaries (主从边界; legacy naming
  Master/Slave) on the two facing lattice side walls: `hfss.assign_primary(...)`
  then `hfss.assign_secondary(..., primary=<name>)`; UV vectors must align
  with the lattice directions (u along x, v along y for a rectangular cell).
- Radiating aperture uses a Floquet port (`hfss.create_floquet_port(...)`) on
  a face at least ~lambda0/4 above the aperture, with the same lattice
  vectors; scan angle enters through the Floquet phase (phi/theta), not
  through geometry changes.
- The Secondary boundary must reference the Primary by name; mismatched
  lattice vectors or reversed face normals are the top cause of
  "boundary pair" errors.
- 关键词: 周期边界 / periodic boundary / Primary / Secondary / Master /
  Slave / 主从边界 / Floquet / 单元 / unit cell / 扫描角 / scan angle /
  assign_primary / assign_secondary / create_floquet_port.

## Interpolating 与 Discrete 扫频选择 sweep type selection

Verified guidance (AEDT 2026.1):
- Discrete (离散扫频): solves every requested frequency point; exact S at
  each point, robust for strong resonances/sharp nulls, slow for many points.
- Interpolating (插值扫频): adaptively solves a sparse set and rational-
  interpolates; best for smooth wideband responses (antenna S11 over
  2-3 octaves); set `interpolation_tol` (default 0.5%) and
  `interpolation_max_solutions` (default 250); always spot-check key
  frequencies with a Discrete sweep before trusting deep nulls.
- Fast sweep is not available for all setups; when S at specific frequencies
  (e.g. 28.0/28.5 GHz) must be exact, use Discrete or add single-point sweeps.
- 关键词: 插值扫频 / 离散扫频 / interpolating / discrete / sweep type /
  扫频选择 / broadband / 宽带 / 深零陷 / deep null / accuracy.

## validate_full_design 相交报错通用排查 parts intersect triage

通用排查顺序 (verified triage order for "Parts ... intersect" / 相交 errors):
1. Identify the two bodies from the message; check whether one is metal
   passing through dielectric (see the conformal-via card: subtract with
   keep_originals=True).
2. Check for unintended overlaps from unit mistakes (mil vs mm) or moved
   coordinate systems.
3. Confirm Material Override is not silently expected: AEDT 2026.1 default
   is OFF, so overlaps must be resolved by boolean operations.
4. Re-run `validate_full_design()` and only then re-analyze; keep the
   subtraction tools as separate bodies if later edits need them.
- 关键词: validate_full_design / 相交 / intersect / 报错 / error / 排查 /
  triage / overlap / 重叠 / 单位 / units / boolean / 布尔.
