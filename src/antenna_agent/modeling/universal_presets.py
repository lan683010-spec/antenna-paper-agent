"""Nominal starting geometries for HFSS antenna classes, in millimeters."""

from __future__ import annotations

from antenna_agent.modeling.universal_geometry import evaluate_exponential_taper
from antenna_agent.modeling.universal_validation import integer, positive
from antenna_agent.modeling.universal_recipe import ANTENNA_RECIPE_SCHEMA


def _recipe(name, frequency, parts, em, **extra):
    return {"schema_version": ANTENNA_RECIPE_SCHEMA, "case_id": name, "design_name": name,
            "frequency_ghz": frequency, "parts": parts, "excitations_and_boundaries": em, **extra}


def _box(name, origin, size, material="pec"):
    return {"id": name, "type": "box", "origin": origin, "size": dict(zip("xyz", size)), "material": material}


def _rect(name, origin, size, material=None, **extra):
    return {"id": name, "type": "rectangle", "origin": origin, "size": size,
            **({"material": material} if material else {}), **extra}


def _circle(name, radius, origin, material=None, **extra):
    return {"id": name, "type": "circle", "radius": radius, "origin": origin,
            **({"material": material} if material else {}), **extra}


def _foil(name, origin, size, **extra):
    return _rect(name, origin, size, "pec", **extra)


def _air(boundary="radiation"):
    return {"type": "air_region", "boundary": boundary}


def _lumped(name, ref, line):
    return {"type": "lumped_port", "name": name, "entity_ref": ref, "integration_line": line}


def pyramidal_horn_recipe(*, frequency_ghz=10.0, throat=(22.86, 10.16), aperture=(46., 32.),
                          length=38., guide_length=13., wall=1.) -> dict:
    """Hollow rectangular feed and two lofts defining the flared walls."""
    w, h = throat
    aw, ah = aperture
    def rim(eid, x, y, z, **extra):
        return {"id": eid, "type": "polyline", "closed": True, "cover_surface": True,
                "points": [[-x/2,-y/2,z], [x/2,-y/2,z], [x/2,y/2,z], [-x/2,y/2,z]], **extra}
    parts = [
        _box("Guide", (-w/2-wall, -h/2-wall, -guide_length), (w+2*wall, h+2*wall, guide_length)),
        _box("GuideVoid", (-w/2, -h/2, -guide_length-1), (w, h, guide_length+2), "vacuum"),
        rim("Flare", w+2*wall, h+2*wall, 0, loft_with="FlareMouth", material="pec"),
        rim("FlareMouth", aw+2*wall, ah+2*wall, length),
        rim("FlareVoid", w, h, 0, loft_with="VoidMouth", material="vacuum"),
        rim("VoidMouth", aw, ah, length),
        _rect("WaveSheet", [-w/2, -h/2, -guide_length], {"x": w, "y": h}),
    ]
    subtracts = [{"op": "subtract", "blank": a, "tools": [b], "keep_originals": False}
                 for a, b in (("Guide", "GuideVoid"), ("Flare", "FlareVoid"))]
    return _recipe("PyramidalHorn", frequency_ghz, parts, [
        {"type": "wave_port", "name": "Feed", "entity_ref": "WaveSheet", "create_pec_cap": True}, _air()],
        cad_operations=subtracts, dielectric_free=True)


def axial_helix_recipe(*, frequency_ghz=2.45, radius=19.5, pitch=27., turns=5,
                       wire_radius=.8, feed_gap=1., ground_radius=45.) -> dict:
    """Round-wire axial helix above a finite ground with a lumped feed."""
    parts = [
        _circle("Ground", ground_radius, [0, 0, 0], "pec"),
        {"id": "Winding", "type": "helix", "origin": [0,0,feed_gap], "axis": "Z",
         "radius": radius, "wire_radius": wire_radius, "pitch": pitch, "turns": turns, "material": "copper"},
        _rect("FeedSheet", [radius-wire_radius/2, 0, 0], {"x": wire_radius, "z": feed_gap}),
    ]
    return _recipe("AxialHelix", frequency_ghz, parts, [_lumped("Feed", "FeedSheet", "z+"), _air()],
                   dielectric_free=True)


def parabolic_reflector_recipe(*, frequency_ghz=10., dish_radius=55., focal_length=45.,
                               thickness=.8) -> dict:
    """Revolved parabola with a nominal focal dipole feed."""
    feed_gap = 1.
    arm = 299.792458 / (4*frequency_ghz) - feed_gap/2
    points = [[dish_radius*i/32, 0, (dish_radius*i/32)**2/(4*focal_length)] for i in range(33)]
    parts = [
        {"id": "Dish", "type": "equation_curve", "x_t": "_t", "y_t": 0,
         "z_t": f"_t^2/{4*focal_length:.15g}", "t_start": 0, "t_end": dish_radius,
         "num_points": 0, "sampled_points": points, "revolve": "Z",
         "cover_and_thicken_mm": thickness, "material": "pec"},
        _box("DipolePlus", (feed_gap/2, -.25, focal_length-.25), (arm, .5, .5)),
        _box("DipoleMinus", (-feed_gap/2-arm, -.25, focal_length-.25), (arm, .5, .5)),
        _rect("FeedSheet", [-feed_gap/2, -.25, focal_length], {"x": feed_gap, "y": .5}),
    ]
    return _recipe("ParabolicReflector", frequency_ghz, parts, [_lumped("Feed", "FeedSheet", "x+"), _air()],
                   dielectric_free=True)


def cylindrical_dra_recipe(*, frequency_ghz=5.8, radius=6., height=5., permittivity=10.) -> dict:
    """Ceramic resonator on an aperture ground with an adjacent probe."""
    parts = [
        _foil("Ground", [-15,-15,0], {"x": 30, "y": 30}),
        {"id": "Ceramic", "type": "cylinder", "origin": [0,0,0], "radius": radius,
         "height": height, "material": "CeramicDRA"},
        {"id": "Probe", "type": "cylinder", "origin": [radius+.3,0,0],
         "radius": .2, "height": height*.6, "material": "copper"},
        _rect("FeedSheet", [radius+.5,-.1,0], {"x": .5, "y": .2}),
    ]
    return _recipe("CylindricalDRA", frequency_ghz, parts, [_lumped("Feed", "FeedSheet", "x+"), _air()],
                   materials=[{"name":"CeramicDRA", "permittivity":permittivity, "loss_tangent":.001}],
                   cuts=[{**_circle("ProbeClearance", .7, [radius+.3,0,0]), "target": "Ground"}])


def periodic_unitcell_floquet_recipe(*, frequency_ghz=12., pitch=10., substrate_height=.6,
                                    spacer_height=.4, region_height=8.) -> dict:
    """Two-layer grounded patch/AMC unit cell with paired side walls."""
    h = pitch/2
    bottom = -substrate_height
    z = bottom + region_height
    parts = [
        _foil("Ground", [-h, -h, bottom], {"x": pitch, "y": pitch}),
        _foil("CellPatch", [-pitch*.33,-pitch*.33,0], {"x": pitch*.66, "y": pitch*.66}, layer="M2"),
    ]
    em = [
        {"type": "air_region", "id": "CellRegion", "boundary": "none",
         "origin": [-h,-h,bottom], "size": {"x": pitch, "y": pitch, "z": region_height}},
        {"type": "perfect_e", "id": "GroundPEC", "entity_ref": "Ground"},
        {"type": "lattice_pair", "id": "PeriodicX", "entity_ref": "CellRegion", "faces": ["xmin","xmax"]},
        {"type": "lattice_pair", "id": "PeriodicY", "entity_ref": "CellRegion", "faces": ["ymin","ymax"]},
        {"type": "floquet_port", "name": "Floquet", "entity_ref": "CellRegion", "face": "zmax",
         "lattice_origin": [-h,-h,z], "lattice_a_end": [h,-h,z], "lattice_b_end": [-h,h,z]},
    ]
    return _recipe("PeriodicFloquet", frequency_ghz, parts, em, materials=[{"name": "RT/duroid 5880", "id": "Laminate"}],
                   stackup={"origin": [-h,-h,bottom], "size_xy": [pitch,pitch], "layers": [
                       {"id": "LaminateLayer", "material": "Laminate", "thickness": substrate_height},
                       {"id": "Spacer", "material": "vacuum", "thickness": spacer_height}]})


def planar_multilayer_array_recipe(*, frequency_ghz=28., x_centers=(-4., 4.), y_centers=(0,),
                                   pitch_y=0., thickness=.22) -> dict:
    """Finite nonuniform patch array with a via fence, U-slots and independent feeds."""
    x_centers = list(x_centers)
    y_centers = [v + i*pitch_y for i, v in enumerate(y_centers)]
    x_min, x_max = min(x_centers)-4, max(x_centers)+4
    y_min, y_max = min(y_centers)-4, max(y_centers)+4
    grid = {"x_centers": x_centers, "y_centers": y_centers}
    parts = [
        _foil("Ground", [x_min,y_min,0], {"x": x_max-x_min, "y": y_max-y_min}),
        _foil("Patch", [-1.6,-1.25,0], {"x":3.2, "y":2.5}, layer="M2", array_grid=grid),
        _rect("FeedSheet", [0,-.12,0], {"y":.24, "z":2*thickness}, layer="M0", array_grid=grid),
    ]
    em = [_lumped(f"Feed_{i+1}_{j+1}", f"FeedSheet_{i+1}_{j+1}", "z+")
          for i in range(len(x_centers)) for j in range(len(y_centers))]
    vias = [{"id": f"Fence_{i+1}_{j+1}", "from_layer":"M0", "to_layer":"M2", "diameter":.18,
             "fence_center":[x,y], "fence_rx":2.5, "fence_ry":2.5, "count":8,
             "auto_drill_dielectrics":True}
            for i, x in enumerate(x_centers) for j, y in enumerate(y_centers)]
    return _recipe("PlanarMultilayerArray", frequency_ghz, parts, [*em, _air()],
                   materials=[{"name":"RO4350B", "id":"Laminate", "from_kb":True}],
                   stackup={"origin":[x_min,y_min,0], "size_xy":[x_max-x_min,y_max-y_min], "layers":[
                       {"id":"Lower", "thickness":thickness, "material":"Laminate"},
                       {"id":"Upper", "thickness":thickness, "material":"Laminate", "plane_name":"PatchPlane"}]},
                   vias_and_drills=vias, cuts=[{"id":"USlot", "type":"u_slot", "target":"Patch",
                       "origin":[-.8,-.65,0], "layer":"PatchPlane", "width":1.6, "length":1.2, "bar_width":.15}])


def vivaldi_tapered_slot_recipe(*, frequency_ghz=6., length=36., board_width=30., feed_gap=.8,
                               aperture_gap=24., rate=.065, samples=41, loading=None) -> dict:
    """Two copper sheets with a sampled exponential slot and a nominal lumped feed."""
    if not 0 < feed_gap < aperture_gap < board_width or length <= 0:
        raise ValueError("Vivaldi dimensions require positive length and feed_gap < aperture_gap < board_width")
    integer(samples, "taper samples", 2)
    near, far = feed_gap / 2, aperture_gap / 2
    step = length / (samples - 1)
    positions = [i * step for i in range(samples - 1)] + [length]
    parts = []
    for name, side in (("Plus", 1), ("Minus", -1)):
        edge = {"id": f"FlareCurve{name}", "type": "exponential_taper_curve", "plane": "XY",
                "y_start": side * near, "y_end": side * far, "z_start": 0, "z_end": length,
                "rate": rate, "samples": samples}
        points = [[x, evaluate_exponential_taper(x, side * near, 0, side * far, length, rate), 0]
                  for x in positions]
        outer = side * board_width / 2
        parts.extend((edge, {"id": f"Flare{name}", "type": "polyline", "closed": True,
                             "cover_surface": True, "material": "copper",
                             "points": points + [[length, outer, 0], [0, outer, 0]]}))
    parts.append(_rect("FeedSheet", [0, -near, 0], {"x": step / 4, "y": feed_gap}))
    em = [_lumped("Feed", "FeedSheet", [[0, -near, 0], [0, near, 0]])]
    if loading is not None:
        if not isinstance(loading, dict):
            raise ValueError("loading must be an object of RLC values")
        x = length / 3
        width = step / 4
        half_gap = evaluate_exponential_taper(x, near, 0, far, length, rate)
        outer_gap = evaluate_exponential_taper(x + width / 2, near, 0, far, length, rate)
        parts.append(_rect("LoadSheet", [x - width/2, -outer_gap, 0], {"x": width, "y": 2*outer_gap}))
        em.append({**loading, "type": "lumped_rlc", "id": "SlotLoad", "entity_ref": "LoadSheet",
                   "integration_line": [[x, -half_gap, 0], [x, half_gap, 0]]})
    return _recipe("VivaldiTaperedSlot", frequency_ghz, parts, [*em, _air()], dielectric_free=True,
                   assumptions=["The copper flares use a finite sampling of the nominal exponential edges.",
                                "The feed is represented by a lumped source across the slot."])


def dual_pol_me_dipole_stackup_recipe(*, frequency_ghz=10., footprint=16., lower_height=.8,
                                     upper_height=1.2, permittivity=3.35) -> dict:
    """Four grounded radiating arms and two orthogonal capacitively coupled probes."""
    for value, label in ((footprint, "footprint"), (lower_height, "lower_height"),
                         (upper_height, "upper_height")):
        positive(value, label)
    scale = footprint / 16
    half = footprint / 2
    parts = [_foil("Ground", [-half, -half, 0], {"x": footprint, "y": footprint}, layer="M0")]
    for name, x, y, sx, sy in (("DipoleXP", 1.2, -1.2, 4.6, 2.4), ("DipoleXN", -5.8, -1.2, 4.6, 2.4),
                                ("DipoleYP", -1.2, 1.2, 2.4, 4.6), ("DipoleYN", -1.2, -5.8, 2.4, 4.6)):
        parts.append(_rect(name, [x*scale, y*scale, 0], {"x": sx*scale, "y": sy*scale}, "copper", layer="M2"))
    vias = []
    for axis, nx, ny in (("x", 2, 4), ("y", 4, 2)):
        other = "y" if axis == "x" else "x"
        vias.append({"id": f"ReturnFence{axis.upper()}", "from_layer": "M0", "to_layer": "M2",
                     "diameter": .23*scale, "capture_pad_diameter": .45*scale,
                     "capture_pad_layers": ["M1", "M2"],
                     "rect_fence": {"center": [0, 0], "size_xy": [(.65 if a == axis else 1.8)*scale for a in "xy"],
                                    "nx": nx, "ny": ny},
                     "array_grid": {f"{axis}_centers": [-4.9*scale, 4.9*scale], f"{other}_centers": [0]}})
    probes = [{"id": f"Probe{name}", "xy": [x*scale, y*scale], "from_layer": "M0", "to_layer": "M1",
               "pin_diameter": .27*scale, "arm_length": 2.4*scale, "arm_width": .34*scale,
               "arm_direction": direction, "arm_thickness": lower_height / 8, "antipad_diameter": 1.0*scale,
               "ground_target": "Ground", "port_name": f"Feed{name}"}
              for name, x, y, direction in (("X", -.8, 0, "x+"), ("Y", .5, -.95, "y-"))]
    groove = {**_box("AirGroove", [-.3*scale, 1.6*scale, 0], [.6*scale, 1.35*scale, lower_height+upper_height],
                     "vacuum"), "target_all_dielectrics": True}
    return _recipe("DualPolMEDipoleStackup", frequency_ghz, parts, [_air()],
                   materials=[{"name": "StackLaminate", "permittivity": permittivity, "loss_tangent": .003}],
                   stackup={"origin": [-half, -half, 0], "size_xy": [footprint, footprint], "layers": [
                       {"id": "Lower", "material": "StackLaminate", "thickness": lower_height},
                       {"id": "Upper", "material": "StackLaminate", "thickness": upper_height}]},
                   vias_and_drills=vias, cuts=[groove], probe_feeds=probes,
                   assumptions=["Both layers use one nominal laminate.",
                                "Each port is a lumped radial sheet at its ground antipad."])


def oewg_metallic_array_recipe(*, frequency_ghz=15., nx=2, ny=2, opening=(14., 7.), pitch=None,
                               guide_length=15., wall=1.1, matching_height=2.5) -> dict:
    """Hollow rectangular waveguides in a shared metal block with raised aperture rims."""
    integer(nx, "nx")
    integer(ny, "ny")
    w, h = opening
    dx, dy = pitch if pitch is not None else (w + 3*wall, h + 3*wall)
    for value, label in ((w, "opening width"), (h, "opening height"), (wall, "wall"),
                         (guide_length, "guide length"), (matching_height, "matching height")):
        positive(value, label)
    if dx < w + 2*wall or dy < h + 2*wall:
        raise ValueError("waveguide pitch must leave space for both aperture walls")
    width, height = (nx - 1)*dx + w + 2*wall, (ny - 1)*dy + h + 2*wall
    grid = {"nx": nx, "ny": ny, "dx": dx, "dy": dy, "centered": True}
    z0 = -guide_length
    parts = [
        _box("GuideBlock", [-width/2, -height/2, z0], [width, height, guide_length]),
        _rect("WaveSheet", [-w/2, -h/2, z0], {"x": w, "y": h}, array_grid=grid),
    ]
    for name, x, y, sx, sy in (
        ("MatchXNeg", -w/2-wall, -h/2, wall, h), ("MatchXPos", w/2, -h/2, wall, h),
        ("MatchYNeg", -w/2-wall, -h/2-wall, w+2*wall, wall),
        ("MatchYPos", -w/2-wall, h/2, w+2*wall, wall),
    ):
        parts.append({**_box(name, [x, y, 0], [sx, sy, matching_height]), "array_grid": grid})
    cavity = _box("GuideCavity", [-w/2, -h/2, z0-wall], [w, h, guide_length+2*wall], "vacuum")
    return _recipe("OEWGMetallicArray", frequency_ghz, parts, [
        {"type": "wave_port", "name": "Feed", "array_from": "WaveSheet", "create_pec_cap": True}, _air()],
        dielectric_free=True, cuts=[{**cavity, "target": "GuideBlock", "array_grid": grid}],
        assumptions=["The guide block and aperture rims use ideal conducting walls.",
                     "Each guide has an independent wave port at the bottom aperture."])
