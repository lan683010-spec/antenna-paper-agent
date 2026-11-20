# PyAEDT Modeler API notes (version-pinned sample)

Pinned for local routing tests against PyAEDT docs concepts. Match the installed
pyaedt version before treating calls as contracts. stable/dev URLs are not proof.

## create_box

`modeler.create_box(origin, sizes, name=..., material=...)` returns an object or
False/None on failure. A False return must not be recorded as applied.

## lumped_port

`hfss.lumped_port(assignment=..., integration_line=..., impedance=..., name=...)`
must receive the plan impedance and explicit integration endpoints. Hardcoding
50 ohm or silently swapping axis is a contract failure.

## Object materials and bbox

Prefer `object.material_name` and `object.bounding_box` on Object3d. Do not assume
`modeler.get_object_material(name)` exists on every install.
