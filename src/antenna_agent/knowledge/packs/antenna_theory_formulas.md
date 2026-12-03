# Antenna Theory Formula & Physical Sanity-Check Cards (theory_estimate)

Source basis: Balanis "Antenna Theory", Elliott "Antenna Theory and Design",
Mailloux "Phased Array Antenna Handbook", Pozar "Microwave Engineering"
(textbook-level public fundamentals, project-authored cards).
evidence_kind = theory_estimate; paper_explicit = false. These cards are
software-version independent and must never override target_paper facts.

## 自由空间波长公式 free-space wavelength lambda0

自由空间波长 / free-space wavelength:
lambda0 = c / f, with c = 299792458 m/s (exact, SI definition).

工程常用: lambda0[mm] ≈ 299.792458 / f[GHz].
Example: f = 3.0 GHz -> lambda0 ≈ 99.93 mm; f = 28 GHz -> lambda0 ≈ 10.71 mm.

Sanity checks:
- lambda0 scales inversely with frequency; doubling f halves lambda0.
- In a dielectric, wavelength shortens: lambda_g = lambda0 / sqrt(eps_eff)
  (see guided wavelength card). Never mix lambda0 and lambda_g in array spacing.
- 波长 / wavelength / lambda / 自由空间 / free space.

## 介质导波波长 guided wavelength lambda_g permittivity

介质导波波长 / guided wavelength in a dielectric or on a substrate:
lambda_g = lambda0 / sqrt(eps_eff), where eps_eff is the effective
permittivity (相对介电常数 / permittivity / dielectric constant / εr).

For a homogeneous dielectric filled line: eps_eff = eps_r.
For microstrip: eps_eff is between 1 and eps_r (see patch card).

Sanity checks:
- eps_r = 3.48 (RO4350B): sqrt ≈ 1.865, so lambda_g ≈ 0.536 lambda0.
- Higher eps_r shrinks all resonant dimensions proportionally to 1/sqrt(eps_r).
- 导波波长 / 介电常数 / permittivity / epsilon_r / effective permittivity.

## 微带贴片谐振尺寸 microstrip patch resonant length fringing

Rectangular microstrip patch (Balanis, Pozar), resonance at f_r:

Width:  W = c / (2 f_r) * sqrt(2 / (eps_r + 1))
Effective permittivity:
  eps_eff = (eps_r + 1)/2 + (eps_r - 1)/2 * (1 + 12 h/W)^(-1/2)
Fringing extension (边缘场 / fringing field):
  delta_L = 0.412 h * (eps_eff + 0.3)(W/h + 0.264) / ((eps_eff - 0.258)(W/h + 0.8))
Resonant length:  L = c / (2 f_r sqrt(eps_eff)) - 2 delta_L

Typical: eps_r = 4.4, h = 1.6 mm, f_r = 2.45 GHz -> W ≈ 37.2 mm, L ≈ 28.8 mm.

Sanity checks:
- L is slightly shorter than lambda_g/2 because of fringing (delta_L > 0).
- W/h should be > 1 for the thin-substrate formulas to hold.
- 贴片 / 微带 / patch / microstrip / resonant length / fringing / 谐振长度.

## 栅瓣判据 grating lobe criterion array spacing

均匀直线阵避免栅瓣 / grating lobe free condition (Mailloux, Balanis):

d / lambda0 < 1 / (1 + |sin(theta_max)|)

where d is element spacing (阵元间距 / element spacing) and theta_max is the
maximum scan angle (扫描角 / scan angle) from broadside.

Special cases:
- Broadside-only (theta_max = 0): d < lambda0.
- +/-90 deg full scan: d < lambda0 / 2.
- theta_max = 30 deg: d < lambda0 / 1.5 ≈ 0.667 lambda0.
- At 10 GHz (lambda0 ≈ 29.98 mm): theta_max = 30 deg -> d_max ≈ 19.99 mm.

Sanity checks:
- In dielectric, use guided wavelength for the electrical spacing but the
  grating-lobe condition in visible space is referenced to lambda0.
- 栅瓣 / grating lobe / 阵列 / array / scan angle / element spacing.

## 扫描盲点色散方程 scan blindness dispersion equation

Scan blindness (扫描盲点) in periodic arrays occurs when a Floquet harmonic
becomes a slow surface/guided wave that resonates with the array. The
dispersion (色散) condition for the n-th spatial harmonic (Mailloux):

beta_u - 2 n pi / d = k0 sin(theta_b),  n = ±1, ±2, ...

where beta_u is the guided/surface-wave propagation constant (导波 / guided
wave, beta_u = k0 sqrt(eps_eff) for a dielectric mode), d is the element
spacing, k0 = 2 pi / lambda0, and theta_b is the blind scan angle.

Equivalent form: the harmonic phase matches the surface wave:
k0 sin(theta_b) = beta_u - 2 n pi / d.

Sanity checks:
- Blindness appears when |beta_u - 2 n pi / d| <= k0 (real angle solution).
- Denser spacing (smaller d) pushes the -2 pi/d term up, moving blindness to
  larger scan angles; thick/high-eps substrates lower beta_u and invite it.
- Mitigation: air grooves (空气槽), shorting vias/pins (短路销钉/过孔),
  meander (微蛇形) elements, or smaller spacing.
- 扫描盲点 / 色散方程 / scan blindness / dispersion equation / Floquet /
  guided wave / surface wave.

## 同轴特性阻抗 coaxial characteristic impedance 50 ohm radius ratio

Coaxial line (同轴 / coaxial) characteristic impedance (特性阻抗):

Z0 = (60 / sqrt(eps_r)) * ln(r_out / r_in)   [ohms]

with r_out the inner radius of the outer conductor and r_in the radius of the
inner conductor (半径比 / radius ratio). For air (eps_r = 1):

50 ohm -> ln(r_out/r_in) = 50/60 = 0.8333 -> r_out/r_in ≈ e^0.8333 ≈ 2.30.
75 ohm -> ratio ≈ 3.49 (air line).

With PTFE (eps_r ≈ 2.2, sqrt ≈ 1.483): 50 ohm -> ratio ≈ e^(50*1.483/60) ≈ 3.47.

Sanity checks:
- Impedance rises with ratio and falls with sqrt(eps_r); a 50 ohm PTFE coax is
  fatter-ratio than an air coax of the same Z0.
- Coax feed inductance of a long pin can be tuned by the probe/pad geometry.
- 同轴 / 特性阻抗 / coaxial / characteristic impedance / Z0 / 50 ohm /
  radius ratio / 半径比.

## 磁电偶极子高度与L探针双模匹配 ME dipole height L-probe dual-mode matching

Magneto-electric dipole (磁电偶极子 / ME dipole, Luk & Wong):
- Combines an electric dipole (平面贴片臂) and a magnetic dipole (vertical
  shorted walls / cavity) for complementary, stable broadside patterns.
- Typical radiator height above ground: h ≈ 0.13-0.25 lambda0 at the center
  frequency (air or low-eps region between patches and PEC ground).
- Bandwidth: ~40-70% achievable with L-shaped probe feed.

L-shaped probe (L形探针 / L-shaped probe) dual-mode matching:
- The vertical arm couples to the magnetic dipole mode; the horizontal arm
  couples to the electric dipole mode. Dual-mode (双模) excitation of both
  resonances yields the wideband match.
- Tune probe height/length and the coupling gap for simultaneous resonance;
  input reactance crosses zero where both modes overlap.

Sanity checks:
- Pattern: low cross-pol, symmetric E/H plane, gain ~7-9 dBi single element.
- Height below ~0.1 lambda0 kills the magnetic-mode bandwidth.
- 磁电偶极子 / L形探针 / ME dipole / L-shaped probe / dual-mode / 双模 /
  magneto-electric / 高度 / height.

## Chu-Harrington 带宽品质因数上限 Chu-Harrington bandwidth-Q limit

Electrically small antennas (ka < 1, a = max radius enclosing the antenna)
have a minimum radiation Q (Chu / Harrington lower bound):

Q >= 1/(ka)^3 + 1/(ka)

Fractional bandwidth (VSWR-limited, matched at center):
FBW ≈ (VSWR - 1) / (Q sqrt(VSWR))

For a 10:1 VSWR criterion this is often written FBW_10 ≈ 2(ka)^3/(2π...) —
use the Q bound directly instead of memorized constants.

Sanity checks:
- Halving ka raises Q roughly 8x -> bandwidth collapses; superdirective
  efficiency drops simultaneously (gain-bandwidth-efficiency trade).
- ME dipoles and stacked patches beat the single-mode limit by using multiple
  coupled resonators (higher effective ka).
- 品质因数 / 带宽上限 / Chu / Harrington / bandwidth / Q factor / ka /
  electrically small / 小型化.

## 镜像电流与PEC地板 image current cancellation near PEC ground

An electric dipole parallel to a PEC ground (理想导体地板 / perfect electric
conductor) has a negative image: at height h -> 0 the far field cancels
(镜像电流抵消 / image current cancellation). Consequences:

- A horizontal electric dipole needs h >= ~0.15-0.25 lambda0 above PEC for
  usable broadside gain; at h ≈ 0.25 lambda0 the image adds in phase at
  broadside (maximum), while near h = 0.5 lambda0 a broadside null pattern
  split appears.
- Vertical (perpendicular) electric elements have positive images and keep
  radiation close to the ground.
- Magnetic dipoles (small loops) behave oppositely: horizontal loops radiate
  fine close to PEC, vertical loops cancel.

Sanity checks:
- If simulated gain collapses as an element approaches the ground, check
  polarization orientation vs the image rule before blaming the mesh.
- 镜像电流 / 地板 / 地平面 / image current / PEC / ground plane / perfect
  electric conductor / height above ground.

## 方向性增益与有效口径 directivity gain effective aperture Friis

Directivity (方向性 / directivity) D = 4 pi U_max / P_rad.
Gain (增益 / gain) G = e * D with radiation efficiency e (效率 / efficiency).
Effective aperture (有效口径 / effective aperture):
A_e = G lambda0^2 / (4 pi).
Friis transmission (弗里斯 / Friis):
P_r = P_t G_t G_r (lambda0 / (4 pi R))^2.

Sanity checks:
- A lossless aperture of area A has D_max ≈ 4 pi A / lambda0^2.
- Doubling frequency at fixed physical aperture raises D by ~6 dB.
- 增益 / 方向性 / 效率 / 有效面积 / gain / directivity / efficiency /
  effective aperture / Friis.

## P04 指数 Vivaldi 渐变与时域电阻加载 VCA-RL exponential taper group delay ringing

指数渐变外轮廓 / exponential Vivaldi taper，P04 Eqs. (1)–(3):

```text
y = c1 * exp(r*z) + c2
c1 = (y2-y1) / (exp(r*z2)-exp(r*z1))
c2 = (y2*exp(r*z1)-y1*exp(r*z2)) / (exp(r*z1)-exp(r*z2))
```

端点 `(z1,y1)`、`(z2,y2)` 与梯度因子 `r` 决定曲线；`r=0` 或 `z1=z2` 时该系数形式退化。正、负 `r` 均可由同一公式求值，但必须检查端点和数值稳定性。P04 未给出可执行建模所需的全部数值 `r` 与分段端点，因此缺失项必须保留为 `unknown`，不得从本理论卡或其他案例补成论文事实。

时域天线（TDA / time-domain antenna）除匹配外还需关注群时延 `GD = -d(phi)/d(omega)`；`omega=2*pi*f`，相位 `phi` 用弧度时 GD 单位为秒。窄带相位突变、色散和多次反射会加剧脉冲畸变与振铃（ringing）。VCA-RL 通过电阻加载（resistive loading）耗散低频/迟后电流能量、抑制长尾振铃并改善低频时域辐射，代价是部分功率转为电阻热损耗，不能据此宣称总效率提高。P04 的 `R1=R2=10000 ohm`、`R3=R4=60 ohm` 属于目标论文数据；具体响应仍须独立求解与测量验证。

关键词: Vivaldi / VCA / VCA-RL / exponential taper / 指数渐变 / time-domain / 时域 / group delay / 群时延 / ringing / 振铃 / resistive loading / 电阻加载 / P04。

## 小型化去耦磁电偶极子线阵 suspended blind-via columns post-fence decoupling Gamma probe

小型化磁电偶极子（miniaturized magnetoelectric dipole / ME dipole）可用悬空金属柱（suspended columns）延长贴片边缘的垂直电流路径。悬空柱若由盲孔（blind vias）构成，其下端不到地，必须与贯穿接地过孔区分；增加有效电流路径会降低谐振趋势，但实际频移、匹配和效率须由目标结构仿真或测量确认，不能把柱数或柱高经验直接写成论文尺寸。

Gamma-shaped probe（Γ 形探针 / Gamma probe）以垂直段和水平段分别调节耦合与输入电抗，可与磁、电偶极子共同形成多谐振宽带匹配。其馈电位置、臂长、臂宽和离地高度均需目标论文证据；不得把 L-shaped probe 的数值直接复用为 Gamma probe 的事实。

金属柱围栏（post fence / metallic post fence）置于相邻阵元之间时，可改变耦合电流和单元方向图，用于互耦抑制（mutual-coupling suppression / decoupling）及波束宽度调节。去耦量不是普适常数，应分别检查无源 S 参数、扫描时有源反射和方向图。

宽角直线相控阵（wide-angle scanning linear phased array）需同时检查最高频率处栅瓣、阵中互耦和有源阻抗。均匀线阵扫描相位可写为 `a_n = a_0 exp(-j n k0 d sin(theta0))`；端口 `m` 的有源 S 参数为 `S_m_active = sum_n(S_mn*a_n)/a_m`。在 31 GHz、最大扫描角 76° 的示例中，自由空间波长约 9.671 mm，无栅瓣保守间距判据给出 `d < lambda0/(1+|sin(76°)|) ≈ 4.91 mm`；该计算是理论检查，不替代有限阵列有源 S 参数与扫描方向图验证。

关键词: suspended blind vias / 悬空柱 / 盲孔 / current-path lengthening / 延长电流路径 / post fence / 去耦柱 / 围栏 / decoupling / Gamma-shaped probe / Γ形探针 / wide-angle / ±76° / linear phased array / 宽角线阵 / active S-parameters / 有源S参数。

## 频率选择阶梯贴片宽带磁电偶极子 frequency-selective stepped patch low-pass via filtering

频率选择性阶梯贴片（frequency-selective stepped patch）与阶梯连接过孔（stepped connecting vias）可构成多谐振辐射及等效低通滤波（low-pass filtering）网络：过孔电感、贴片电容和阶梯阻抗不连续共同塑造耦合响应，拓宽磁电偶极子（ME dipole）的匹配带宽并抑制非期望高频耦合。24–46 GHz（62.8% 分数带宽）是 P03 的目标论文结果，不是由理论卡保证的通用性能；必须通过目标结构的 S 参数、效率和方向图独立验证。

每单元四个下层方形贴片构成两组正交电偶极子，八个短路接地过孔围成十字形磁缝隙（cross-shaped magnetic slot）；四个上层阶梯贴片各由三个过孔连接下层贴片。两个正交 Γ 形探针分别激励 +45° 和 −45° 双极化，每个极化必须有独立 50 Ω 端口。LTCC 多层建模应对连接过孔、短路过孔和馈电针仅 subtract 相交介质，并保留金属工具体。

关键词: frequency-selective / stepped patch / 阶梯贴片 / stepped vias / 阶梯过孔 / low-pass via filtering / 低通过孔滤波 / 24-46 GHz / 62.8% / LTCC / Ferro A6M / cross-shaped magnetic slot / 十字形磁缝隙 / shorting vias / dual-polarized / ±45° / Gamma probe。

## 异质波束单元超表面宽角补偿 heterogeneous beam element HBE metasurface

异质波束单元（heterogeneous beam element, HBE）超表面可在阵列口径内引入不同的单元幅相或方向图响应，用以补偿有限阵列扫描时的有源阻抗、互耦和增益滚降，从而改善宽角扫描（wide-angle scanning）覆盖。HBE 不是“自动消除扫描盲点”的通用证明；应分别验证各扫描角的有源 S 参数、主极化/交叉极化方向图、栅瓣和实现增益。

对 4×4 双极化相控阵，±40° 扫描指标需要两个极化和两个主平面分别检查；0.23λ0 的小间距有利于抑制可见区栅瓣，但不能替代 HBE 补偿及有限阵列验证。理论相位递推可用 `a_mn = a_00 exp(-j k0 (m dx sin(theta0) cos(phi0) + n dy sin(theta0) sin(phi0)))`，实际幅相仍应以目标论文与求解结果为证据。

关键词: heterogeneous beam element / HBE / metasurface / 异质波束单元 / 超表面 / wide-angle compensation / 宽角补偿 / 4x4 / ±40° / active impedance / scan blindness / gain roll-off。

## W波段基片集成同轴线屏蔽 SICL shielding via-wall insertion loss

基片集成同轴线（substrate integrated coaxial line, SICL / 基片集成同轴线）将中心导体置于上下接地板之间，并用两侧金属化过孔墙（shielding via walls / 屏蔽过孔围栏）近似连续同轴外导体。相对开放微带，它可抑制背向辐射和线间串扰，适合 W-band AiP 的紧凑馈电；但屏蔽性能仍受孔径、过孔间距、介质损耗和转接不连续性限制。

过孔墙节距宜满足 `pitch < lambda_g/4`，其中 `lambda_g = lambda0/sqrt(eps_eff)`；这是抑制场泄漏的工程起点而非充分条件，还应检查最高频率、孔径与加工公差。P05 报告 SICL 馈电插入损耗低于 `0.4 dB/mm`，该数值属于目标结构结果，不是所有 SICL 的通用保证。75–110 GHz 全 W 波段设计必须分别验证插入损耗、回波损耗、隔离和转接寄生。

关键词: SICL / substrate integrated coaxial line / 基片集成同轴线 / W-band / 75-110 GHz / shielding / 屏蔽 / via wall / 过孔墙 / pitch / lambda_g/4 / insertion loss / 插入损耗 / 0.4 dB/mm / back radiation / 背向辐射。

## HDI堆叠激光微孔与电容补偿匹配 stacked microvia capture pads capacitive stub

高密度互连（HDI / 高密度互连）多层 AiP 可用逐层激光钻孔金属化微孔（laser-drilled metallized microvias / 激光微孔）堆叠成垂直互连，并在中间金属层设置捕获焊盘（capture pads / 捕获焊盘）。P05 的四个 L1 辐射贴片经四根堆叠过孔柱连接 L6 地，L2–L5 捕获焊盘既保证层间对准互连，又引入对地及 barrel-to-plate 寄生电容；其尺寸不可从通用工艺经验伪造成论文事实。

垂直馈电过孔、反焊盘和捕获焊盘形成的寄生电容会使全 W 波段匹配恶化。可在 L7 SICL 中心导体靠近馈电过孔处设置电容补偿/匹配枝节（capacitive matching stub / 匹配枝节），联同 L-probe 调节多谐振匹配；枝节长度、宽度与位置须由目标论文或优化证据确定。P05 的 75–110 GHz、超过 35 GHz 的 −10 dB IMBW、1.13×1.17 mm 单元和 6.6 dBi 最大增益是论文结果，不由拓扑卡自动保证。

建模时每个中间层捕获焊盘应与堆叠微孔同轴；介质钻孔仅 subtract 相交层并保留金属工具体。L6/L8 地平面、L7 中心条带和两侧屏蔽过孔墙需共同构成 SICL，不能把普通微带模型冒充该拓扑。

关键词: HDI / stacked laser microvia / 堆叠激光微孔 / capture pads / 捕获焊盘 / L2-L5 / parasitic capacitance / 寄生电容 / capacitive matching stub / 电容匹配枝节 / L-probe / ME dipole / 磁电偶极子 / AiP / full W-band / 全W波段 / 1.13 / 1.17 / conformal subtract / keep_originals。

## 共面无过孔磁电偶极子 TM10耦合贴片 局域亚波长磁缝隙 coplanar via-free ME dipole

共面磁电偶极子（coplanar magnetoelectric dipole / 共面磁电偶极子）把电偶极子电流 `Je` 与等效磁电流 `Jm` 同步激励在同一辐射层。P07 的 M1 两个偶极子臂由窄缝分开，M4 的 TM10-mode coupling patch（TM10 模耦合贴片）边缘场同时激励臂上表面电流与缝间强电场；局域亚波长磁缝隙（localized subwavelength magnetic gap）的等效磁电流为 `Jm = -n_hat × Egap`。它不依赖下层谐振 `lambda0/2` 长槽，因此避免 upper W-band 的电长槽高阶行为。

传统上下层 slot-based via-free ME dipole 的垂直间距 `d` 引入 vertical phase detuning（垂直相位失谐）`theta_d = kd = 2*pi*f*sqrt(eps_r)*d/c`。P07 指出 0.32 mm 间距在 75/110 GHz 对应约 50°/74° 相位变化；共面同步激励抑制的是这一层间传播相位项，而不是宣称所有寄生相位严格为零。75–110 GHz、75.3–110 GHz 3-dB gain bandwidth、8×8 阵列 22.7 dBi、70% efficiency 和超过 37.8% IMBW 都是 P07 Gan 的目标结构结果，须由 S 参数、方向图、效率及测量独立验证。

关键词: P07 / Gan / coplanar / via-free / ME dipole / 共面 / 无过孔 / 磁电偶极子 / TM10 / coupling patch / 耦合贴片 / localized subwavelength magnetic gap / 局域亚波长磁缝隙 / Je / Jm / Egap / synchronous / 同步 / vertical phase detuning / theta_d / kd / 75 / 110 / 75.3 / 22.7 dBi / 70 percent / 8x8 / full W band。

## 级联双层AMC宽带同相反射与HDI铜密度补偿 cascaded dual-layer AMC M2 M3

级联双层人工磁导体（cascaded dual-layer Artificial Magnetic Conductor / AMC / 人工磁导体）利用 M2、M3 两层周期贴片网格的耦合谐振合成宽带反射响应，使反射相位在目标频带内接近同相（in-phase reflection），从而降低水平偶极子靠近 PEC 地板时的镜像电流抵消。P07 的 71–110 GHz 稳定同相反射属于目标双层 AMC 结果，不是任意双层贴片都能保证的通用带宽；应检查反射相位随频率、单元周期、层间耦合和入射角的变化，不能只凭增益曲线判定 AMC。

50 µm HDI minimum line/space（50 微米最小线宽/线距）限制细密 AMC 网格的可制造性，a1/a2 贴片及间隙必须分别做设计规则检查。M2/M3 图形还承担 functional copper-density compensation（功能铜密度补偿），有利于 multilayer fabrication、reflow warpage compensation（回流翘曲补偿）与层压对称；但铜密度均匀不等于翘曲已验证，仍需结合叠层、铜厚、热机械工艺和实测。AMC 周期、格数及未标注坐标不得由理论卡补成论文事实。

关键词: cascaded / dual-layer / stacked AMC / Artificial Magnetic Conductor / 人工磁导体 / M2 / M3 / 71-110 GHz / in-phase reflection / 同相反射 / 50 um / 50 µm / HDI / minimum line space / 最小线宽线距 / copper density / 铜密度 / reflow / 回流 / warpage compensation / 翘曲补偿 / periodic patch grid / 周期贴片网格。

## 全金属开口矩形波导宽角有源扫描与四金属匹配墙 OEWG WAIM metallic matching walls

全金属开口矩形波导（all-metallic Open-Ended Rectangular Waveguide / OEWG / 开口矩形波导）以空气填充金属腔辐射，不需要介质 PCB 基板，因而没有介质损耗（zero dielectric substrate loss）；镀金铝合金的导体损耗、加工与装配误差仍须单独验证。P09 Chen 的 8×8 W-band 有源相控阵在口径边缘设置四个金属匹配墙作为 Wide-Angle Impedance Matching（WAIM / 宽角阻抗匹配）层，将常规 OEWG 在 30°–45° 扫描时约 3.8 的 VSWR 改善为 86.4–110 GHz、±30° E/H 面扫描内 active VSWR < 2；87.1%–89.2% radiation efficiency、92–94 GHz 的 25.1–25.3 dBi 仿真及 24.6–24.7 dBi 实测 broadside gain 均为目标论文结果，不是理论卡的性能保证。

扫描相控阵须同时检查有源阻抗、互耦与栅瓣。P09 的 `dx1=2.4 mm` 在 92 GHz 约为 `0.74 lambda0`，大于 `0.5 lambda0`，因此 30° H 面扫描出现超过 −10 dB 的 grating lobe（栅瓣）；WAIM 改善匹配不等于消除间距导致的栅瓣。不得把无介质基板误写为无导体损耗，也不得由嵌入单元方向图推断有限阵列扫描性能。

关键词: P09 / Chen / OEWG / open-ended rectangular waveguide / 开口矩形波导 / all-metallic / 全金属 / W-band / 8x8 / active scanning / 有源扫描 / WAIM / four metallic matching walls / 四金属匹配墙 / aperture rim / VSWR 3.8 / 86.4 / 110 / zero dielectric / 无介质基板 / 87.1 / 89.2 / efficiency / dx1 / 2.4 / 0.74 lambda / 92 GHz / grating lobe / 栅瓣 / 25.1 / 25.3 / 24.6 / 24.7 dBi。

## W波段斜切弯矩形波导扇出网络与WR-10转接 mitered cut bends fan-out network

矩形波导扇出网络（rectangular waveguide fan-out network / 波导扇出网络）可用 mitered/cut bends（斜切弯波导）在三维空间改变走线方向，将辐射口径的小间距扩展至 T/R 模块安装间距。P09 从 `dx1×dy1=2.4×1.8 mm` 扩展到 `dx2×dy2=6.6×6.75 mm`，Fig. 5 给出 `Hp1=0.35, Lp1=0.36, Hp2=0.36, Lp2=0.35, Hp3=0.17, Lp3=0.37 mm`；87–110 GHz 内 insertion loss < 0.1 dB、VSWR < 1.3 是该目标网络的结果，须用完整三维路径、弯角和端口求解验证，不能仅凭这六个局部尺寸重建全部路由。

WR-10 transition（WR-10 波导转接）为测试接口，P09 中心单元测得 88.9–110 GHz、21.1% 带宽。斜切补偿用于降低弯折不连续反射，但切角尺寸、金属壁厚、法兰、层间接缝和装配螺钉均会影响高频响应；缺少三维坐标时必须保留 unknown，不得以直波导或独立端口模型宣称完整扇出网络论文精确复现。

关键词: P09 / W-band / rectangular waveguide / fan-out network / 波导扇出 / mitered bend / cut bend / 斜切弯波导 / dx2 6.6 / dy2 6.75 / T/R module / Hp1 / Lp1 / Hp2 / Lp2 / Hp3 / Lp3 / insertion loss 0.1 dB / VSWR 1.3 / 87 110 GHz / WR-10 transition / 波导转接 / 88.9 / 110 / 21.1 percent。

## 堆叠玻璃晶圆级W波段天线与真空EIML stacked-glass wafer-level enclosed inverted microstrip line

P10 Chen 的堆叠玻璃晶圆级天线（stacked-glass wafer-level antenna / 堆叠玻璃晶圆级天线）将两片 `h_g1=h_g2=150 µm` 玻璃以金属化过孔键合，形成 `h_vac=30 µm` 真空间隙；四层金属 `MOG1–MOG4` 分别承载贴片、开槽地、EIML 中心条带和分段背面地。玻璃在 77 GHz 的 `er=4.48, tan_delta=0.012` 属于目标论文数据。每个贴片周边的 TGV fence（玻璃通孔围栏）用于提高隔离并抑制 surface waves（表面波）；MOG4 segmented backside ground（分段背面地）用于 stress release（应力释放），孔形与完整布局未公开时不得补成论文事实。

Enclosed Inverted Microstrip Line（EIML / 封闭倒置微带线）位于 MOG3，由 MOG2/MOG4 与跨真空间隙的屏蔽 vias/TGVs 包围，使电场主要集中在无损 `30 µm` 真空中。P10 报告 75–110 GHz 内 IL `<0.2 dB/mm`，比玻璃填充 EML 约低 `0.1 dB/mm`；这是目标结构结果而非通用保证，仍需完整馈线、转接和材料模型独立求解验证。

关键词: P10 / Chen / stacked glass / 堆叠玻璃 / wafer-level / 晶圆级 / W-band / MOG1 / MOG2 / MOG3 / MOG4 / h_g1 150 / h_g2 150 / h_vac 30 / er 4.48 / tan_delta 0.012 / 77 GHz / EIML / Enclosed Inverted Microstrip Line / 封闭倒置微带线 / vacuum bonding gap / 真空键合间隙 / insertion loss 0.2 dB/mm / glass-filled EML 0.1 / perimeter TGV fence / 表面波 / isolation / stress relief / segmented ground / 75 110 GHz。

## 硅MMIC到玻璃EIML准同轴转接与非均匀馈电布局 quasi-coaxial transition nonuniform array spacing

P10 的 quasi-coaxial vertical transition（准同轴垂直转接）经 `TGV2`、铜柱和 SnAg bumps 连接 silicon MMIC（硅单片微波集成电路）与 glass EIML；目标结构在 80–100 GHz 报告 `IL<0.5 dB, RL>20 dB`。479 个铜柱的 `26.8 µm` 高度、`48 µm` 直径及 SnAg bumps `11.17 µm` 高度属于论文装配数据，不能据此省略转接电磁仿真或宣称实际损耗已复现。

4×4 阵列水平间距为 `2.2 mm`，垂直间距采用 `2.13 / 2.34 / 2.13 mm` 的 slightly nonuniform spacing（轻微非均匀间距），中心行距加大可避免 MOG3 馈线 meandering（蛇形绕线）。相应 Fig. 13 中心坐标为 `X=[-3.3,-1.1,1.1,3.3] mm`、`Y=[-3.30,-1.17,1.17,3.30] mm`；非均匀布局不是任意优化变量，完整 8×2-to-4×4 馈电网络坐标未给出时必须保留 unknown。

关键词: P10 / quasi-coaxial / 准同轴 / vertical transition / 垂直转接 / silicon MMIC / 硅MMIC / TGV2 / copper pillars / 铜柱 / SnAg bumps / 479 / 26.8 / 48 / 11.17 / IL 0.5 dB / RL 20 dB / 80 100 GHz / nonuniform / 非均匀 / array spacing / 阵元间距 / 2.13 / 2.34 / 2.2 / meandering / 蛇形 / MOG3 / feed routing / 8x2-to-4x4 / Fig. 13。
