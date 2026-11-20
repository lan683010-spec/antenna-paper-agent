# HFSS 2026.1 ports and boundaries (public sample excerpt)

Synthetic/local sample aligned to AEDT 2026.1 topics for offline routing tests.
Not a full Ansys Help dump. Prefer official Help when available.

## Lumped Port

FORMULA: lumped port requires a sheet assignment and an integration line between conductors.

A lumped port in HFSS assigns excitation on a sheet with a defined impedance and
integration line direction. For a center-fed dipole with arms along x and a port
sheet in the XY plane spanning the feed gap, the integration line should follow
the gap axis (x), not an undeclared z thickness.

Version: AEDT 2026.1. GUI steps are not automatically equivalent to PyAEDT calls.

## Radiation Boundary

Radiation (or PML) boundaries are applied to outer air-box faces. Creating a
radiation boundary does not imply a solve was run. Saving and reopening a project
is separate from Analyze.
