# Data Model: Part 5 — Metrics, Visualization, Conformance Evaluation & Delivery

## 1. `FarfieldDatasetV1`
Canonical schema emitted by `antenna_agent.hfss.farfield` and validated by `metrics.pattern.validate_farfield_dataset`:

| Field | Type | Constraints |
|---|---|---|
| `format` | `str` | Required; MUST equal `"antenna_agent.farfield_v1"` |
| `ok` | `bool` | Optional (default `True` if directional data present); if explicitly `False`, validator marks invalid |
| `frequency_ghz` | `float \| None` | Finite positive float when present |
| `available_frequencies_ghz` | `list[float]` | Optional list of finite positive floats |
| `peak_realized_gain_dbi` | `float \| None` | Finite float or `None` (never NaN/Inf) |
| `peak_gain_dbi` | `float \| None` | Finite float or `None` |
| `peak_directivity_dbi` | `float \| None` | Finite float or `None` |
| `min_axial_ratio_db` | `float \| None` | Finite float >= 0 when present, or `None` |
| `radiation_efficiency` | `float \| None` | Finite float (> 0 when present; `<= 1.0` for ratio or `<= 100.0` when unit is `%`), or `None` |
| `total_efficiency` | `float \| None` | Finite float or `None` |
| `beam_peak_theta_deg` | `float \| None` | Finite float in `[-180, 180]` or `None` |
| `beam_peak_phi_deg` | `float \| None` | Finite float in `[-360, 360]` or `None` |
| `principal_cuts` | `list[PrincipalCut]` | Each cut MUST have finite `phi_deg`, non-empty finite `theta_deg`, and finite `realized_gain_dbi` of equal length |
| `source_mode` | `str \| None` | If present, MUST be in `{"scripted", "replay", "live", "mock"}` |
| `synthetic` | `bool` | Default `False`; if `True`, MUST NOT qualify as `verified_real` or `case_complete` live far-field |
| `case_id` / `run_id` / `data_hash` | `str \| None` | Optional identity/provenance fields required for `case_complete` delivery and ledger-verified comparison |

## 2. `PrincipalCut`
| Field | Type | Constraints |
|---|---|---|
| `phi_deg` | `float` | Required; finite angle in degrees |
| `theta_deg` | `list[float]` | Required; non-empty list of finite floats |
| `realized_gain_dbi` | `list[float]` | Required; non-empty list of finite floats, `len == len(theta_deg)` |

## 3. `ChartArtifact`
| Field | Type | Constraints |
|---|---|---|
| `ok` | `bool` | `True` only when SVG and companion data were written cleanly |
| `svg` | `str` | Workspace-relative forward-slash `.svg` path |
| `data` | `str` | Workspace-relative forward-slash `_data.json` path |
| `source_mode` | `str \| None` | Preserved from input dataset; triggers visible `SYNTHETIC` SVG watermark when in `{"scripted", "mock", "touchstone"}` |
| `chart_kind` | `str` | One of `"reflection"`, `"coupling"`, `"farfield_pattern"` |

## 4. `DeliveryArtifactEntry`
Extended kinds recognized by `delivery.pack._artifact_quality`:

| Kind | File Pattern | Validation Rules |
|---|---|---|
| `sparam` | `*_sparam.json` | Existing `validate_sparam_dataset` + live attestation for `case_complete` |
| `farfield` | `*_farfield.json` | `validate_farfield_dataset`; for `case_complete`: `source_mode not in {"scripted","mock","synthetic",""}`, `synthetic is not True`, identity match (`case_id`/`run_id`), and `data_hash` present |
| `svg` | `*.svg` | Non-empty UTF-8 containing `<svg` and `</svg>` |
| `pdf` | `*.pdf` | Size > 64 bytes, starts with `b"%PDF-"`, contains `b"%%EOF"` |
| `aedt` / `html` / `markdown` / `json` | Existing rules | Unchanged backward-compatible validation |

## 5. `UniversalConformanceAuditResult`
Emitted by `eval.harness.run_universal_conformance_audit`:

| Field | Type | Constraints |
|---|---|---|
| `ok` | `bool` | `True` iff all checks pass (`n_passed == n_checks` and `n_checks > 0`) |
| `n_checks` | `int` | Count of conformance checks executed (at least 5) |
| `n_passed` | `int` | Count of checks with `ok=True` |
| `checks` | `list[dict]` | Each entry has `{name: str, ok: bool, detail: str}` |
| `presets_checked` | `list[str]` | Sorted names of all universal presets compiled & preflighted |
