# Interface Contracts: Part 5 CLI & Public Module APIs

## 1. Python Module Contracts

### `antenna_agent.metrics.pattern`
- `validate_farfield_dataset(data: dict[str, Any]) -> dict[str, Any]`
  - Returns `{"ok": bool, "errors": list[str], "format": str | None, "n_cuts": int, "frequency_ghz": float | None, "source_mode": str | None, "synthetic": bool}`.
- `realized_gain_dbi(farfield, *, theta_deg=0.0, phi_deg=0.0, case_id=None) -> dict[str, Any]`
  - Accepts both `antenna_agent.farfield_v1` (looks up requested `(theta_deg, phi_deg)` in `principal_cuts`, or returns `peak_realized_gain_dbi` when angle matches `beam_peak_theta_deg`/`beam_peak_phi_deg` or when `theta_deg is None`) and legacy `{samples: [...]}`.
- `directivity_dbi(farfield, *, theta_deg=0.0, phi_deg=0.0, case_id=None) -> dict[str, Any]`
  - Accepts both `farfield_v1` (`peak_directivity_dbi` at beam peak / `theta_deg is None`) and legacy `{samples: [...]}`.
- `radiation_pattern(farfield, *, cut="E", case_id=None) -> dict[str, Any]`
  - Maps `E` → `phi_deg=0.0`, `H` → `phi_deg=90.0`, `ALL` → all points across `principal_cuts` when given `farfield_v1`; preserves legacy `{samples: [...]}` behavior.
- `axial_ratio_db(farfield, *, theta_deg=0.0, phi_deg=0.0, case_id=None) -> dict[str, Any]`
  - Accepts `farfield_v1` (`min_axial_ratio_db` when non-null) and legacy `{samples: [...]}`; refuses missing values without filling `0.0`.
- `summarize_farfield_metrics(farfield, *, case_id=None) -> dict[str, Any]`
  - Returns normalized KPI summary (`peak_realized_gain_dbi`, `peak_gain_dbi`, `peak_directivity_dbi`, `min_axial_ratio_db`, `radiation_efficiency`, `total_efficiency`, `beam_peak_theta_deg`, `beam_peak_phi_deg`, `available_cuts`, `missing_quantities`, `source_mode`, `synthetic`).

### `antenna_agent.solve.charts`
- `coupling_curve_points(data: dict[str, Any], *, port_i: str, port_j: str) -> dict[str, Any]`
- `write_coupling_chart(workspace: Path, data: dict[str, Any], *, port_i: str, port_j: str, rel: str, threshold_db: float | None = -10.0) -> dict[str, Any]`
- `farfield_cut_curves(farfield: dict[str, Any]) -> dict[str, Any]`
- `render_multi_curve_svg(curves: list[dict[str, Any]], *, x_label: str, y_label: str, title: str, source_mode: str | None = None, threshold_y: float | None = None, width: int = 640, height: int = 360) -> str`
- `write_farfield_chart(workspace: Path, farfield: dict[str, Any], *, rel: str) -> dict[str, Any]`

### `antenna_agent.experiments.verified_results`
- `resolve_verified_farfield(workspace: Path, *, case_id: str, run_id: str, farfield_rel: str | None = None) -> dict[str, Any]`
- `compare_run_to_target(..., metric: str = "reflection_db", farfield_rel: str | None = None, ...)`
  - Extended supported `metric` values: `"reflection_db"`, `"coupling_db"`, `"realized_gain_dbi"`, `"directivity_dbi"`, `"axial_ratio_db"`, `"radiation_efficiency"`, `"total_efficiency"`.

### `antenna_agent.delivery.pack`
- `build_delivery_pack(..., require_farfield: bool = False, ...)`
  - Backward-compatible default `require_farfield=False`.
  - `_artifact_quality` recognizes `kind in {"json", "sparam", "farfield", "aedt", "html", "markdown", "svg", "pdf"}`.

### `antenna_agent.eval.harness`
- `run_universal_conformance_audit(repo_root: Path | None = None) -> dict[str, Any]`
- `run_full_automated_eval(...)` includes `summary["modules"]["universal_conformance"]` and `summary["artifacts"]["universal_conformance"] = "universal_conformance.json"`.

## 2. CLI Contracts (`antenna_agent.cli`)

### `metrics-eval`
```text
antenna-agent metrics-eval [--workspace PATH]
  --case-id CASE_ID
  [--sparam-rel REL]
  [--touchstone-rel REL]
  [--farfield-rel REL]
  [--port PORT]
  [--threshold-db -10.0]
  [--charts-dir-rel REL]
  [--output-rel REL]
```
- Requires at least one of `--sparam-rel`, `--touchstone-rel`, or `--farfield-rel`.
- Prints structured JSON report containing S-parameter indicators (per-port best reflection, `-10 dB` bandwidth, max coupling across distinct port pairs) and/or far-field summary, plus generated SVG chart paths when `--charts-dir-rel` is supplied.

### `eval-run`
```text
antenna-agent eval-run [--workspace PATH]
  [--cases-dir REL]
  [--kb-workspace REL]
  [--out-dir REL]
  [--conformance-only]
```
- Runs offline automated evaluation (`run_universal_conformance_audit` alone when `--conformance-only`, or `run_full_automated_eval` otherwise) and prints JSON summary to stdout.

### `deliver-pack`
```text
antenna-agent deliver-pack [--workspace PATH]
  --case-id CASE_ID
  [--run-id RUN_ID]
  [--delivery-type case_complete|offline_partial]
  [--work-copy-rel REL]
  [--include-rel REL ...]
  [--require-farfield]
  [--no-require-native-project]
  [--no-require-sparam]
  [--make-relocatable]
  [--pdf-markdown-rel REL]
```
- Invokes `build_delivery_pack` (and optionally `write_markdown_pdf_pack` if `--pdf-markdown-rel` is provided, appending the generated PDF to the pack). Prints JSON result to stdout.
