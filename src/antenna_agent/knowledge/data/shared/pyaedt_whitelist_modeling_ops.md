# PyAEDT whitelist modeling ops (synthetic)

- `create_box` and `create_air_region` call `modeler.create_box` with an XYZ origin and XYZ sizes. Check model units against the plan.
- `create_rectangle` calls `modeler.create_rectangle` in the XY plane with an XYZ origin and XY sizes.
- `assign_material` takes an entity ID and a material name recognized by the project.
- `assign_lumped_port` calls `hfss.lumped_port` on the referenced sheet. The plan supplies impedance in ohms and the integration direction used to derive endpoints.
- `assign_radiation_boundary` calls `assign_radiation_boundary_to_objects` on the referenced air region. Check the region geometry and boundary applicability in the plan.
