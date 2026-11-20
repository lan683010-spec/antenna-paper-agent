# HFSS 2026.1 setup quick notes (synthetic sample)

## Ports
- Lumped port on feed gap; integration line along electric field.
- Wave port on coax when external excitation is modeled.

## Radiation box
- Record the reference wavelength used for a λ/4 radiation-box starting estimate. Verify boundary distance for the band and boundary type separately from mesh refinement.

## Sweep
- Record the adaptive setup frequency and its Delta S convergence target. Record the interpolating sweep band, frequency units and interpolation tolerance separately.
