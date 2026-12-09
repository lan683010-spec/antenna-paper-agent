"""Declarative nominal CAD compiler for HFSS antenna recipes."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from itertools import product
from typing import Any

from antenna_agent.knowledge.packs import lookup_substrate_material
from antenna_agent.modeling.aedt_expression import evaluate, expression_tree, resolve_variables
from antenna_agent.modeling.families import FAMILY_UNIVERSAL_RECIPE
from antenna_agent.modeling.identity import attach_plan_digest
from antenna_agent.modeling.plan import build_modeling_plan
from antenna_agent.modeling.preflight import C_MM_GHZ, METALS, VACUUM, _fold_geometry, preflight_check_modeling_plan
from antenna_agent.modeling.universal_geometry import (
    AXES, BOUNDARY_TYPES, CREATE_TYPES, DUPLICATIONS, GEOMETRY_OPS, axis_index,
    conductor_intersects_box, em_record, entity_bounds, envelope, evaluate_exponential_taper,
    finite, hfss_exponential_taper_expression, positive_overlap,
)
from antenna_agent.modeling.universal_validation import integer, positive

ANTENNA_RECIPE_SCHEMA = "antenna_recipe_v1"
CREATE = {
    **{kind: op for op, kind in CREATE_TYPES.items()},
    "box": "create_box", "rectangle": "create_rectangle", "cylinder": "create_cylinder",
    "circle": "create_circle", "polyline": "create_polyline",
    "equation_curve": "create_equationbased_curve", "air_region": "create_air_region",
}
ARRAY_EM_TYPES = {"lumped_port", "wave_port", "lumped_rlc", "perfect_e", "finite_conductivity"}
LENGTH_FIELDS = {"radius", "height", "top_radius", "major_radius", "minor_radius", "pitch",
                 "wire_radius", "radius_increment", "width", "elevation"}


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value):
        raise ValueError(f"invalid AEDT identifier {value!r}")
    return value


def _rows(value, label):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{label} must be a list of objects")
    return value


def _grid(grid, num):
    if grid is None:
        return [("", 0, 0)]
    if "x_centers" in grid or "y_centers" in grid:
        if set(grid) != {"x_centers", "y_centers"}:
            raise ValueError("explicit array_grid requires x_centers and y_centers")
        x, y = ([num(v) for v in grid[f"{a}_centers"]] for a in "xy")
        if not x or not y or len(set(x)) != len(x) or len(set(y)) != len(y):
            raise ValueError("array centers must be nonempty and unique")
    else:
        nx, ny = (grid.get(k, 1) for k in ("nx", "ny"))
        integer(nx, "nx")
        integer(ny, "ny")
        dx, dy = (num(grid.get(k, 0)) for k in ("dx", "dy"))
        if nx > 1:
            positive(dx, "dx")
        if ny > 1:
            positive(dy, "dy")
        centered = grid.get("centered", False)
        if type(centered) is not bool:
            raise ValueError("array_grid centered must be boolean")
        x, y = ([(i - ((n - 1) / 2 if centered else 0)) * d for i in range(n)]
                for n, d in ((nx, dx), (ny, dy)))
    return [(f"_{i+1}_{j+1}", a, b) for (i, a), (j, b) in product(enumerate(x), enumerate(y))]


def _wound(points):
    if points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or len(set(map(tuple, points))) != len(points):
        raise ValueError("covered polygon requires at least three unique vertices")
    axis = next((i for i in range(3) if len({p[i] for p in points}) == 1), None)
    if axis is None:
        raise ValueError("covered polygon must be axis-aligned")
    u, v = (axis + 1) % 3, (axis + 2) % 3
    area = sum(a[u]*b[v] - a[v]*b[u] for a, b in zip(points, points[1:] + points[:1]))
    if abs(area) < 1e-12:
        raise ValueError("covered polygon has zero area")
    return (points if area > 0 else list(reversed(points))), AXES[axis].upper()


def _coordinates(value):
    return [value[a] for a in AXES] if isinstance(value, dict) else list(value)


def _length_sum(left, right):
    if left == 0:
        return right
    if right == 0:
        return left
    if not isinstance(left, str) and not isinstance(right, str):
        return left + right
    def term(value):
        return f"({value})" if isinstance(value, str) else f"({value}mm)"
    return f"{term(left)}+{term(right)}"


def _bind(entity, field, value):
    """Store validated CAD input alongside nominal millimetres for preflight."""
    def has_expression(item):
        if isinstance(item, dict):
            item = item.values()
        if isinstance(item, str):
            return True
        if isinstance(item, (int, float)):
            return False
        return any(has_expression(child) for child in item)

    if has_expression(value):
        entity[field + "_expr"] = value


class _Compiler:
    def __init__(self, recipe):
        self.recipe = recipe
        self.entities, self.materials, self.ops, self.ports, self.boundaries = [], [], [], [], []
        self.by_id, self.planes, self.arrays = {}, {}, {}
        self.plane_expressions = {}
        self.probe_ports = []
        self.conductive_sheets: list[str] = []
        self.aliases = {m: m for m in METALS | VACUUM}
        self.conductive = set(METALS)
        variables = recipe.get("variables", {})
        if not isinstance(variables, dict):
            raise ValueError("variables must be an object")
        self.nominal = resolve_variables(variables)
        self.frequency = recipe.get("frequency_ghz")
        if self.frequency is not None:
            positive(self.frequency, "frequency_ghz")
        self.dielectric_free = recipe.get("dielectric_free", False)
        if type(self.dielectric_free) is not bool:
            raise ValueError("dielectric_free must be boolean")
        self.ops.extend({"op": "set_design_variable", "name": k, "expression": variables[k]} for k in self.nominal)

    def rows(self, key):
        return _rows(self.recipe.get(key, []), key)

    def num(self, value):
        result = evaluate(expression_tree(value), self.nominal.__getitem__)
        if not finite(result):
            raise ValueError(f"invalid geometry number {value!r}")
        return result

    def point(self, value):
        if isinstance(value, dict):
            value = [value[a] for a in AXES]
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("expected three coordinates")
        return [self.num(v) for v in value]

    def material(self, name):
        result = self.aliases[name.lower()]
        if self.dielectric_free and result not in self.conductive | VACUUM:
            raise ValueError(f"dielectric_free recipe uses {name!r}")
        return result

    def define_materials(self):
        for row in self.rows("materials"):
            raw = row["name"]
            name = _id(row.get("id") or re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_"))
            if raw.lower() in self.aliases or name.lower() in self.aliases:
                raise ValueError(f"duplicate material {name}")
            er, loss = row.get("permittivity"), row.get("loss_tangent", row.get("dielectric_loss_tangent"))
            sigma = row.get("conductivity")
            card = lookup_substrate_material(raw, freq_ghz=self.frequency) if row.get("from_kb") or er is None and sigma is None else None
            material = {"name": name}
            if row.get("from_kb") and not card:
                raise ValueError(f"missing substrate KB card for {raw!r}")
            if card:
                data = card.get("nearest_frequency_point") or card
                er, loss = data.get("er", card.get("er")), data.get("tan_delta", card.get("tan_delta"))
                material.update(datasheet_name=card["name"], provenance="theory_estimate", frequency_ghz=data.get("freq_ghz"))
            if er is not None:
                er, loss = self.num(er), self.num(loss)
                positive(er, "permittivity")
                if loss < 0:
                    raise ValueError("loss_tangent must be non-negative")
                material.update(permittivity=er, dielectric_loss_tangent=loss)
            if sigma is not None:
                sigma = self.num(sigma)
                positive(sigma, "conductivity")
                material["conductivity"] = sigma
                self.conductive.add(name)
            if er is None and sigma is None:
                raise ValueError(f"material {raw!r} requires known or custom properties")
            if self.dielectric_free and sigma is None:
                raise ValueError("dielectric_free recipe declares a dielectric")
            self.aliases[raw.lower()] = self.aliases[name.lower()] = name
            self.materials.append(material)
            self.ops.append({"op": "define_material", **material})

    def add(self, entity, *, create=True):
        eid = _id(entity["id"])
        if eid in self.by_id:
            raise ValueError(f"duplicate entity {eid}")
        self.by_id[eid] = entity
        self.entities.append(entity)
        if create:
            self.ops.append({"op": CREATE[entity["type"]], "entity_id": eid})

    def stackup(self):
        stack = self.recipe.get("stackup")
        if stack is None:
            return
        if isinstance(stack, list):
            stack = {"layers": stack, **self.recipe.get("stackup_footprint", {})}
        x, y, z = self.point(stack.get("origin", [0, 0, 0]))
        sx, sy = map(self.num, stack["size_xy"])
        x_expr, y_expr, z_expr = _coordinates(stack.get("origin", [0, 0, 0]))
        self.plane_expressions["M0"] = z_expr
        self.planes["M0"] = z
        if stack.get("base_plane"):
            self.planes[_id(stack["base_plane"])] = z
            self.plane_expressions[stack["base_plane"]] = z_expr
        for i, layer in enumerate(_rows(stack["layers"], "stackup.layers"), 1):
            h = self.num(layer["thickness"])
            positive(h, "layer thickness")
            material = self.material(layer["material"])
            if material in self.conductive:
                raise ValueError("stackup layers require dielectric or vacuum")
            entity = {"id": layer["id"], "type": "box", "origin": dict(zip(AXES, (x, y, z))),
                      "size": dict(zip(AXES, (sx, sy, h))), "z_min": z, "z_max": z+h, "material": material}
            _bind(entity, "origin", dict(zip(AXES, (x_expr, y_expr, z_expr))))
            _bind(entity, "size", dict(zip(AXES, (*stack["size_xy"], layer["thickness"]))))
            self.add(entity)
            z_expr = _length_sum(z_expr, layer["thickness"])
            z += h
            for plane in {f"M{i}", _id(layer.get("plane_name", f"M{i}"))}:
                if plane in self.planes:
                    raise ValueError(f"duplicate stackup plane {plane}")
                self.planes[plane] = z
                self.plane_expressions[plane] = z_expr

    def taper(self, data):
        keys = ("y_start", "z_start", "y_end", "z_end", "rate")
        y1, z1, y2, z2, rate = (self.num(data.pop(k)) for k in keys)
        constant = self.num(data.pop("x_const", 0))
        axes = {"YZ": "xyz", "XY": "zyx", "XZ": "yxz"}
        plane = data.pop("plane", "YZ")
        if plane not in axes:
            raise ValueError("taper plane must be YZ, XY or XZ")
        order = axes[plane]
        count = data.pop("samples", 25)
        integer(count, "taper samples", 2)
        start, end = sorted((z1, z2))
        positions = [start + (end - start) * (i / (count - 1)) for i in range(count - 1)]
        positions.append(end)
        samples = []
        for z in positions:
            y = evaluate_exponential_taper(z, y1, z1, y2, z2, rate)
            point = dict(zip(order, (constant, y, z)))
            samples.append([point[axis] for axis in AXES])
        parameter = "_t*1mm"
        expressions = (f"{constant}mm", hfss_exponential_taper_expression(y1, z1, y2, z2, rate, var=parameter),
                       parameter)
        data.update({f"{axis}_t": expression for axis, expression in zip(order, expressions)})
        data.update(t_start=start, t_end=end, num_points=count, sampled_points=samples)

    def part(self, row, xy=(0, 0), suffix=""):
        data = deepcopy(row)
        eid, kind = _id(data.pop("id")) + suffix, data.pop("type")
        length_parameter = kind == "exponential_taper_curve"
        if length_parameter:
            self.taper(data)
            kind = "equation_curve"
        if kind not in CREATE or kind == "air_region":
            raise ValueError(f"unsupported part type {kind!r}")
        layer = data.pop("layer", None)
        offset = (*xy, self.planes[layer] if layer is not None else 0)
        def translate(point):
            return [a + b for a, b in zip(self.point(point), offset)]
        def cad_point(point):
            offsets = (*xy, self.plane_expressions.get(layer, offset[2]))
            return [_length_sum(a, b) for a, b in zip(_coordinates(point), offsets)]

        if any(key.endswith("_expr") or key == "cad_expressions" for key in data):
            raise ValueError("CAD bindings must be derived from declared dimensions")
        if kind in {"equation_curve", "equation_surface"}:
            param = "t" if kind == "equation_curve" else "uv"
            for i, axis in enumerate(AXES):
                key = f"{axis}_{param}"
                expression_tree(data[key])
                if offset[i]:
                    units = "mm" if length_parameter else ""
                    data[key] = f"({data[key]})+({offset[i]:.15g}{units})"
            if "sampled_points" in data:
                data["sampled_points"] = [translate(p) for p in data["sampled_points"]]
        elif kind == "polyline":
            _bind(data, "points", [cad_point(p) for p in data["points"]])
            data["points"] = [translate(p) for p in data["points"]]
            if len(set(map(tuple, data["points"]))) < 2:
                raise ValueError(f"polyline {eid} requires distinct points")
        elif kind == "spiral":
            data["elevation"] = self.num(data.get("elevation", 0)) + offset[2]
        else:
            _bind(data, "origin", dict(zip(AXES, cad_point(data.get("origin", [0, 0, 0])))))
            data["origin"] = dict(zip(AXES, translate(data.get("origin", [0, 0, 0]))))
        if "size" in data:
            _bind(data, "size", data["size"])
            data["size"] = {a: self.num(v) for a, v in data["size"].items()}
            if not set(data["size"]) <= set(AXES):
                raise ValueError(f"invalid size axes on {eid}")
        if kind in {"rectangle", "box"} and len(data.get("size", {})) != (2 if kind == "rectangle" else 3):
            raise ValueError(f"{kind} {eid} has incorrect size axes")
        if kind in {"circle", "cylinder"}:
            axis_index(data.get("axis", "Z"))
        for field in (LENGTH_FIELDS | {"turns", "t_start", "t_end", "u_start", "u_end", "v_start", "v_end"}) & data.keys():
            _bind(data, field, data[field])
            data[field] = self.num(data[field])
        data.pop("array_grid", None)
        thick = data.pop("cover_and_thicken_mm", None)
        mirrors = [data.pop("mirror_x", False), data.pop("mirror_y", False)]
        if any(type(flag) is not bool for flag in mirrors):
            raise ValueError("mirror flags must be boolean")
        mods = {key: data.pop(key) for key in ("revolve", "loft_with", "sweep_path") if key in data}
        if len(mods) > 1:
            raise ValueError(f"part {eid} has competing sweep/loft modifiers")
        normal = data.get("normal_axis", data.get("axis"))
        if thick is not None:
            thick = self.num(thick)
            positive(thick, "cover_and_thicken_mm")
            if kind == "polyline" and not mods:
                points, normal = _wound(data["points"])
                if "points_expr" in data:
                    bindings = dict(zip(map(tuple, data["points"]), data["points_expr"]))
                    data["points_expr"] = [bindings[tuple(p)] for p in points]
                data.update(points=points, closed=True, cover_surface=False)
            elif not mods and kind not in {"rectangle", "circle", "equation_surface"}:
                raise ValueError("thickening requires a sheet or swept profile")
        if "material" in data:
            data["material"] = self.material(data["material"])
        elif kind in {"box", "cylinder", "cone", "sphere", "torus", "helix", "spiral"}:
            raise ValueError(f"{kind} {eid} requires a material")
        self.add({"id": eid, "type": kind, **data})
        if kind == "spiral" and any(xy):
            self.ops.append({"op": "move", "entity_id": eid, "vector": [*xy, 0]})
        for axis, enabled in enumerate(mirrors):
            if enabled:
                self.ops.append({"op": "mirror", "entity_id": eid, "origin": [0, 0, 0],
                                 "vector": [int(i == axis) for i in range(3)]})
        return eid, kind, mods, thick, normal

    def reference(self, key, suffix):
        return key + suffix if key + suffix in self.by_id else key

    def parts(self):
        pending = []
        for row in self.rows("parts"):
            key = row["id"]
            if key in self.arrays:
                raise ValueError(f"duplicate part {key}")
            members = self.arrays[key] = []
            for suffix, x, y in _grid(row.get("array_grid"), self.num):
                result = self.part(row, (x, y), suffix)
                members.append((suffix, result[0], x, y))
                pending.append((*result, suffix))
        for eid, kind, mods, thick, axis, suffix in pending:
            if thick is not None and kind == "polyline" and not mods:
                self.ops.append({"op": "cover_lines", "entity_id": eid})
            if "revolve" in mods:
                rev = mods["revolve"]
                if isinstance(rev, str):
                    rev = {"axis": rev}
                self.ops.append({"op": "sweep_around_axis", "entity_id": eid,
                                 "axis": rev.get("axis", "Z"), "angle": self.num(rev.get("angle", 360))})
            if "loft_with" in mods:
                peers = mods["loft_with"]
                peers = [peers] if isinstance(peers, str) else peers
                self.ops.append({"op": "connect", "entities": [eid, *(self.reference(p, suffix) for p in peers)]})
            if "sweep_path" in mods:
                path = self.reference(mods["sweep_path"], suffix)
                points = self.by_id[path].get("points") or self.by_id[path].get("sampled_points")
                op = {"op": "sweep_along_path", "entity_id": eid, "path_id": path}
                if points:
                    op["path_start"] = points[0]
                self.ops.append(op)
            if thick is not None:
                op = {"op": "thicken_sheet", "entity_id": eid, "thickness": thick, "both_sides": bool(mods)}
                if axis is not None:
                    op["normal_axis"] = axis
                self.ops.append(op)
            material = self.by_id[eid].get("material")
            if material and (kind in {"rectangle", "circle", "polyline", "equation_curve", "equation_surface"}
                             or thick is not None):
                self.ops.append({"op": "assign_material", "entity_id": eid, "material": material})
            is_2d_sheet = (
                thick is None
                and not mods
                and (
                    kind in {"rectangle", "circle", "equation_surface"}
                    or (kind == "polyline" and bool(self.by_id[eid].get("cover_surface")))
                )
            )
            if is_2d_sheet and material in self.conductive:
                self.conductive_sheets.append(eid)

    def cad(self):
        for row in self.rows("cad_operations"):
            op = deepcopy(row)
            kind = op["op"]
            if kind not in GEOMETRY_OPS | {"unite", "subtract"}:
                raise ValueError(f"unsupported explicit CAD operation {kind!r}")
            if kind in DUPLICATIONS or kind == "intersect" and op.get("keep_originals"):
                results = op["result_ids"] if kind in DUPLICATIONS else [op["result_id"]]
                if not isinstance(results, list) or not results:
                    raise ValueError("duplication requires a nonempty result_ids list")
                source = self.by_id[op["entity_id"] if kind in DUPLICATIONS else op["entities"][0]]
                for eid in results:
                    self.add({**source, "id": eid}, create=False)
            self.ops.append(op)

    def partial(self):
        return {"entities": self.entities, "operations": self.ops}

    def dielectric_boxes(self, geometry, bounds):
        return {key: b for key, b in bounds.items() if b and geometry[key]["type"] == "box"
                and geometry[key].get("material") not in self.conductive | VACUUM | {None}}

    def vertical_span(self, row):
        z0, z1 = (self.planes[row[plane]] if plane in row else self.num(row[key])
                  for plane, key in (("from_layer", "z_start"), ("to_layer", "z_end")))
        positive(z1 - z0, "vertical conductor height")
        return z0, z1

    def cylinder(self, eid, x, y, z0, z1, radius, material):
        entity = {"id": eid, "type": "cylinder", "origin": dict(zip(AXES, (x, y, z0))),
                  "height": z1 - z0, "radius": radius, "material": material, "axis": "Z"}
        self.add(entity)
        return entity

    def drill_targets(self, entity, bounds, dielectrics):
        return [key for key, box in dielectrics.items() if conductor_intersects_box(entity, bounds, box)]

    def via_coordinates(self, row):
        styles = [key for key in ("rect_fence", "via_grid", "fence_center", "coordinates", "xy") if key in row]
        if len(styles) != 1:
            raise ValueError("via group requires exactly one coordinate style")
        if "rect_fence" in row:
            fence = row["rect_fence"]
            cx, cy = map(self.num, fence["center"])
            lx, ly = map(self.num, fence["size_xy"])
            positive(lx, "rect_fence width")
            positive(ly, "rect_fence length")
            nx, ny = fence["nx"], fence["ny"]
            integer(nx, "rect_fence nx", 2)
            integer(ny, "rect_fence ny", 2)
            xs = [cx + lx * (i / (nx - 1) - .5) for i in range(nx)]
            ys = [cy + ly * (j / (ny - 1) - .5) for j in range(ny)]
            return [*product(xs, (ys[0], ys[-1])), *product((xs[0], xs[-1]), ys[1:-1])]
        if "via_grid" in row:
            grid = dict(row["via_grid"])
            cx, cy = map(self.num, grid.pop("center", (0, 0)))
            return [(cx + x, cy + y) for _, x, y in _grid(grid, self.num)]
        if "fence_center" in row:
            cx, cy = map(self.num, row["fence_center"])
            rx, ry = (self.num(row[k]) for k in ("fence_rx", "fence_ry"))
            positive(rx, "fence_rx")
            positive(ry, "fence_ry")
            count = row["count"]
            integer(count, "fence count", 3)
            return [(cx + rx * math.cos(math.tau*i/count), cy + ry * math.sin(math.tau*i/count))
                    for i in range(count)]
        return [(self.num(x), self.num(y)) for x, y in
                (row["coordinates"] if "coordinates" in row else [row["xy"]])]

    def via_pads(self, row, radius, z0, z1):
        if not {"capture_pad_diameter", "capture_pad_layers"} & row.keys():
            return 0, []
        diameter = self.num(row["capture_pad_diameter"])
        positive(diameter, "capture pad diameter")
        layers = row["capture_pad_layers"]
        if not isinstance(layers, list) or not layers or len(set(layers)) != len(layers):
            raise ValueError("capture_pad_layers requires a nonempty list of distinct planes")
        if diameter < 2 * radius or row.get("drill_only"):
            raise ValueError("capture pads require a retained via and diameter at least as large as the via")
        planes = [(layer, self.planes[layer]) for layer in layers]
        if any(not z0 <= z <= z1 for _, z in planes):
            raise ValueError("capture pad planes must lie within the via span")
        return diameter / 2, planes

    def vias(self):
        rows = self.rows("vias_and_drills")
        if not rows:
            return
        geometry, bounds, _ = _fold_geometry(self.partial())
        dielectrics = self.dielectric_boxes(geometry, bounds)
        for row in rows:
            base = _id(row["id"])
            z0, z1 = self.vertical_span(row)
            radius = self.num(row["diameter"]) / 2
            positive(radius, "via radius")
            coords = self.via_coordinates(row)
            if not coords or len(set(coords)) != len(coords):
                raise ValueError("via coordinates must be nonempty and unique")
            material = self.material(row.get("material", "copper"))
            drill_only = row.get("drill_only", False)
            auto = row.get("auto_drill_dielectrics", True)
            if type(drill_only) is not bool or type(auto) is not bool or material not in self.conductive:
                raise ValueError("vias require conductive material and boolean drilling options")
            pad_radius, pad_planes = self.via_pads(row, radius, z0, z1)
            cuts = defaultdict(list)
            for suffix, dx, dy in _grid(row.get("array_grid"), self.num):
                for i, (x, y) in enumerate(coords, 1):
                    eid = base + suffix + (f"_{i}" if len(coords) > 1 else "")
                    x, y = x + dx, y + dy
                    ent = self.cylinder(eid, x, y, z0, z1, radius, material)
                    targets = self.drill_targets(ent, entity_bounds(ent), dielectrics) if auto else []
                    if drill_only and not targets:
                        raise ValueError(f"drill {eid} requires an intersected dielectric")
                    for j, key in enumerate(targets):
                        cuts[key, not drill_only or j < len(targets) - 1].append(eid)
                    for layer, z in pad_planes:
                        pad = self.part({"id": f"{eid}_Pad_{layer}", "type": "circle", "origin": [x, y, z],
                                         "radius": pad_radius, "material": material})[0]
                        self.ops.append({"op": "assign_material", "entity_id": pad, "material": material})
                        self.conductive_sheets.append(pad)
            for (key, keep), tools in sorted(cuts.items(), key=lambda pair: not pair[0][1]):
                self.ops.append({"op": "subtract", "blank": key, "tools": tools, "keep_originals": keep})

    def cut_profiles(self, row):
        kind = row["type"]
        if kind in {"rectangle", "circle", "box"}:
            profile = dict(row)
            if kind == "box":
                profile.setdefault("material", "vacuum")
            if "origin" not in profile and "layer" not in profile:
                raise ValueError(f"cut {row['id']} requires origin or layer")
            return [profile]
        if kind not in {"h_slot", "u_slot"}:
            raise ValueError(f"unsupported cut type {kind!r}")
        x, y, z = self.point(row["origin"])
        width, length, bar = (self.num(row[k]) for k in ("width", "length", "bar_width"))
        if not 0 < bar < min(width/2, length):
            raise ValueError(f"invalid slot dimensions on {row['id']}")
        ybar = y + (length-bar)/2 if kind == "h_slot" else y
        specs = [(x, y, bar, length), (x+width-bar, y, bar, length), (x+bar, ybar, width-2*bar, bar)]
        return [{"id": f"{row['id']}_{i}", "type": "rectangle", "origin": [a, b, z],
                 "size": {"x": sx, "y": sy}, **({"layer": row["layer"]} if "layer" in row else {})}
                for i, (a, b, sx, sy) in enumerate(specs, 1)]

    def cuts(self):
        rows = self.rows("cuts")
        if not rows:
            return
        geometry, bounds, _ = _fold_geometry(self.partial())
        dielectrics = self.dielectric_boxes(geometry, bounds)
        for row in rows:
            item = dict(row)
            target = item.pop("target", None)
            targets = item.pop("targets", None)
            automatic = item.pop("target_all_dielectrics", False)
            grid = item.pop("array_grid", None)
            if type(automatic) is not bool or sum((target is not None, targets is not None, automatic)) != 1:
                raise ValueError("cut requires exactly one of target, targets or target_all_dielectrics")
            profiles = self.cut_profiles(item)
            if automatic:
                if item["type"] != "box":
                    raise ValueError("target_all_dielectrics requires a volumetric box cut")
                for suffix, x, y in _grid(grid, self.num):
                    profile = profiles[0]
                    ox, oy, oz = self.point(profile.get("origin", (0, 0, 0)))
                    layer = profile.get("layer")
                    lo = (ox + x, oy + y, oz + (self.planes[layer] if layer is not None else 0))
                    sizes = [self.num(profile["size"][axis]) for axis in AXES]
                    for size in sizes:
                        positive(size, "cut box dimension")
                    hi = tuple(a + size for a, size in zip(lo, sizes))
                    blanks = [key for key, box in dielectrics.items() if positive_overlap((lo, hi), box)]
                    self.subtract_cut(blanks, profiles, (x, y), suffix)
                continue
            targets = [target] if target is not None else targets
            if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
                raise ValueError("cut targets must be a nonempty list of distinct IDs")
            groups = defaultdict(list)
            for key in targets:
                for suffix, eid, tx, ty in self.arrays.get(key, [("", key, 0, 0)]):
                    if eid not in bounds:
                        raise ValueError(f"unknown cut target {eid}")
                    for extra, x, y in _grid(grid, self.num):
                        group = groups[suffix + extra, x + tx, y + ty]
                        if eid not in group:
                            group.append(eid)
            seen = set()
            for index, ((suffix, x, y), blanks) in enumerate(groups.items(), 1):
                unique_suffix = f"{suffix}_Cut{index}" if suffix in seen else suffix
                seen.add(suffix)
                self.subtract_cut(blanks, profiles, (x, y), unique_suffix)

    def subtract_cut(self, blanks, profiles, xy, suffix):
        if not blanks:
            return
        tools = [self.part(profile, xy, suffix)[0] for profile in profiles]
        for index, eid in enumerate(blanks, 1):
            self.ops.append({"op": "subtract", "blank": eid, "tools": tools,
                             "keep_originals": index < len(blanks)})

    def probe_arm(self, row, eid, x, y, z, material):
        length = self.num(row["arm_length"])
        width = self.num(row["arm_width"])
        thickness = self.num(row.get("arm_thickness", 0))
        direction = row["arm_direction"]
        positive(length, "arm_length")
        positive(width, "arm_width")
        if thickness < 0 or direction not in {"x+", "x-", "y+", "y-"}:
            raise ValueError("probe arm requires non-negative thickness and an XY direction")
        axis, sign = direction
        sizes = {"x": width, "y": width}
        sizes[axis] = length
        origin = [x - width/2, y - width/2, z - thickness]
        i = AXES.index(axis)
        origin[i] = (x, y)[i] - (length if sign == "-" else 0)
        arm_id = f"{eid}_Arm"
        if thickness:
            self.part({"id": arm_id, "type": "box", "origin": origin, "size": {**sizes, "z": thickness},
                       "material": material})
            self.ops.append({"op": "unite", "entities": [eid, arm_id], "keep_originals": False})
        else:
            self.part({"id": arm_id, "type": "rectangle", "origin": origin, "size": sizes, "material": material})
            self.ops.append({"op": "assign_material", "entity_id": arm_id, "material": material})
            self.conductive_sheets.append(arm_id)
        return thickness, arm_id

    def probe_port(self, row, eid, suffix, x, y, z, radius, clearance, offset):
        name = _id(row["port_name"]) + suffix
        kind = row.get("port_type", "lumped_port")
        sheet = f"{eid}_PortSheet"
        size = row.get("port_size")
        if isinstance(size, (list, tuple)):
            first, second = map(self.num, size)
        elif size is not None:
            first = second = self.num(size)
        else:
            first, second = None, 2 * radius
        default_gap = clearance - radius if clearance else radius
        gap = self.num(row.get("port_gap_mm", first if kind == "lumped_port" and isinstance(size, (list, tuple))
                               else default_gap))
        positive(gap, "port gap")
        positive(second, "port width")
        stop = radius + gap
        line = self.offset_line(row["integration_line"], offset) if "integration_line" in row else None
        if kind == "lumped_port":
            # Extend the sheet slightly over the pin so it shares a finite edge of contact.
            start = radius / 2
            self.part({"id": sheet, "type": "rectangle", "origin": [x + start, y - second/2, z],
                       "size": {"x": stop - start, "y": second}})
            if line is None:
                line = [[x + radius, y, z], [x + stop, y, z]]
        elif kind == "wave_port":
            if first is None:
                self.part({"id": sheet, "type": "circle", "origin": [x, y, z], "radius": stop})
            else:
                positive(first, "port length")
                if min(first, second) <= 2 * radius:
                    raise ValueError("wave port dimensions must exceed the pin diameter")
                stop = first / 2
                self.part({"id": sheet, "type": "rectangle", "origin": [x - first/2, y - second/2, z],
                           "size": {"x": first, "y": second}})
            self.subtract_cut([sheet], [{"id": f"{eid}_PortPinClearance", "type": "circle",
                                         "origin": [x, y, z], "radius": radius}], (0, 0), "")
            if line is None:
                line = [[x + radius, y, z], [x + stop, y, z]]
        else:
            raise ValueError("probe port_type must be lumped_port or wave_port")
        self.probe_ports.append({"type": kind, "name": name, "entity_ref": sheet, "integration_line": line,
                                 "impedance_ohm": row.get("impedance_ohm", 50)})

    def probes(self):
        rows = self.rows("probe_feeds")
        if not rows:
            return
        geometry, bounds, _ = _fold_geometry(self.partial())
        dielectrics = self.dielectric_boxes(geometry, bounds)
        for row in rows:
            base = _id(row["id"])
            z0, z1 = self.vertical_span(row)
            bx, by = map(self.num, row.get("xy", (0, 0)))
            radius = self.num(row["pin_diameter"]) / 2
            positive(radius, "probe pin radius")
            material = self.material(row.get("material", "copper"))
            auto = row.get("auto_drill_dielectrics", True)
            if type(auto) is not bool or material not in self.conductive:
                raise ValueError("probes require conductive material and a boolean drilling option")
            clearance = None
            if {"antipad_diameter", "ground_target"} & row.keys():
                clearance = self.num(row["antipad_diameter"]) / 2
                positive(clearance - radius, "probe antipad clearance")
                _id(row["ground_target"])
            for suffix, dx, dy in _grid(row.get("array_grid"), self.num):
                eid, x, y = base + suffix, bx + dx, by + dy
                pin = self.cylinder(eid, x, y, z0, z1, radius, material)
                profile, occupied = pin, entity_bounds(pin)
                if {"arm_length", "arm_width", "arm_direction", "arm_thickness"} & row.keys():
                    thickness, arm = self.probe_arm(row, eid, x, y, z1, material)
                    if thickness:
                        occupied = envelope((*occupied, *entity_bounds(self.by_id[arm])))
                        profile = {**pin, "type": "box"}
                if auto:
                    for target in self.drill_targets(profile, occupied, dielectrics):
                        self.ops.append({"op": "subtract", "blank": target, "tools": [eid], "keep_originals": True})
                if clearance is not None:
                    ground = self.reference(row["ground_target"], suffix)
                    shape = bounds.get(ground)
                    if (not shape or shape[0][2] != shape[1][2]
                            or not z0 <= shape[0][2] <= z1
                            or not all(shape[0][i] <= p <= shape[1][i] for i, p in enumerate((x, y)))):
                        raise ValueError("probe antipad requires a horizontal ground sheet crossing the pin")
                    self.subtract_cut([ground], [{"id": base + "_Antipad", "type": "circle",
                                                   "origin": [x, y, shape[0][2]], "radius": clearance}],
                                      (0, 0), suffix)
                if "port_name" in row:
                    self.probe_port(row, eid, suffix, x, y, z0, radius, clearance, (dx, dy))

    def air(self, row):
        eid = row.get("id", "air_box")
        frequency = row.get("frequency_ghz", self.frequency)
        if frequency is not None:
            positive(frequency, "air_region frequency_ghz")
        if "size" in row:
            size = {a: self.num(row["size"][a]) for a in AXES}
            origin = dict(zip(AXES, self.point(row["origin"])))
        else:
            pad = row.get("padding_mm")
            if pad is None:
                positive(frequency, "air_region frequency_ghz")
                pad = C_MM_GHZ / (4*frequency)
            pad = self.num(pad)
            positive(pad, "air-region padding")
            _, bounds, _ = _fold_geometry(self.partial())
            if not bounds or any(b is None for b in bounds.values()):
                raise ValueError("automatic air sizing requires bounds for every surviving entity")
            lo, hi = envelope(p for b in bounds.values() for p in b)
            origin = dict(zip(AXES, (a-pad for a in lo)))
            size = dict(zip(AXES, (b-a+2*pad for a, b in zip(lo, hi))))
        entity = {"id": eid, "type": "air_region", "origin": origin, "size": size, "material": "vacuum"}
        if "size" in row:
            _bind(entity, "origin", dict(zip(AXES, _coordinates(row["origin"]))))
            _bind(entity, "size", row["size"])
        self.add(entity)
        outer = row.get("boundary", "radiation")
        if outer == "none":
            return
        if outer not in {"radiation", "pml"}:
            raise ValueError(f"unsupported outer boundary {outer!r}")
        bid = _id(row.get("boundary_id", f"{eid}_{outer}"))
        kind = "assign_pml_boundary" if outer == "pml" else "assign_radiation_boundary"
        op = {"op": kind, "boundary_id": bid, "entity_ref": eid}
        if outer == "pml":
            positive(frequency, "PML frequency_ghz")
            op["frequency_ghz"] = frequency
            op.update({k: row[k] for k in ("faces", "thickness", "rad_distance") if k in row})
            self.boundaries.append(em_record(op))
        else:
            self.boundaries.append({"id": bid, "entity_ref": eid, "type": "Radiation"})
        self.ops.append(op)

    def array_em_rows(self, rows):
        for row in rows:
            if "array_from" not in row:
                yield row
                continue
            part_id = row["array_from"]
            kind = row["type"]
            if kind not in ARRAY_EM_TYPES or "entity_ref" in row or "entity_refs" in row:
                raise ValueError("array_from requires a supported EM type without explicit entity references")
            name_field = "name" if kind in {"lumped_port", "wave_port"} else "id"
            base = _id(row.get(name_field) or row.get("name") or row.get("id"))
            for suffix, eid, x, y in self.arrays[part_id]:
                expanded = {key: val for key, val in row.items() if key not in {"array_from", "id", "name"}}
                expanded.update({name_field: base + suffix, "entity_ref": eid})
                if "integration_line" in expanded:
                    expanded["integration_line"] = self.offset_line(expanded["integration_line"], (x, y))
                yield expanded

    def em(self):
        rows = list(self.array_em_rows(self.rows("excitations_and_boundaries"))) + self.probe_ports
        for row in rows:
            if row["type"] == "air_region":
                self.air(row)
        _, active, _ = _fold_geometry(self.partial())
        em_assigned: set[str] = set()
        for row in rows:
            kind = row["type"]
            if kind == "air_region":
                continue
            op = {key: val for key, val in row.items() if key not in {"type", "id", "name"}}
            ref = row.get("entity_ref")
            refs = row.get("entity_refs") or ([ref] if ref else [])
            if not refs or not all(key in active for key in refs):
                raise ValueError(f"{kind} references unavailable entities {refs}")
            em_assigned.update(refs)
            if kind in {"lumped_port", "wave_port", "floquet_port"}:
                name = _id(row.get("name") or row.get("id"))
                if not ref:
                    raise ValueError(f"{kind} requires one entity_ref")
                op.update(op=f"assign_{kind}", port_name=name)
                label = {"lumped_port": "Lumped Port", "wave_port": "Wave Port", "floquet_port": "Floquet Port"}[kind]
                port = {"name": name, "type": label, "entity_ref": ref}
                if kind == "floquet_port":
                    for field in ("lattice_origin", "lattice_a_end", "lattice_b_end"):
                        if field in op:
                            op[field] = self.point(op[field])
                    port.update(em_record(op))
                    if "face" in op:
                        port["face"] = op["face"]
                else:
                    impedance = self.num(op.get("impedance_ohm", 50))
                    positive(impedance, "port impedance")
                    port["impedance_ohm"] = op["impedance_ohm"] = impedance
                    if kind == "lumped_port" or "integration_line" in op:
                        line = self.line(op["integration_line"])
                        port["integration_line"] = op["integration_line"] = line
                    if "create_pec_cap" in op and type(op["create_pec_cap"]) is not bool:
                        raise ValueError("create_pec_cap must be boolean")
                self.ports.append(port)
            else:
                label = {"lattice_pair": "Lattice Pair", "finite_conductivity": "Finite Conductivity",
                         "perfect_e": "Perfect E", "lumped_rlc": "Lumped RLC"}.get(kind)
                if label is None:
                    raise ValueError(f"unsupported excitation or boundary {kind!r}")
                bid = _id(row.get("id") or row.get("name"))
                name = "assign_lumped_rlc_to_sheet" if kind == "lumped_rlc" else f"assign_{kind}"
                op.update(op=name, boundary_id=bid)
                if kind == "finite_conductivity":
                    for field in ("conductivity", "thickness"):
                        if field in op:
                            op[field] = self.num(op[field])
                record = em_record(op) if name in BOUNDARY_TYPES else {
                    "id": bid, "type": label, "entity_ref": refs[0] if len(refs) == 1 else refs}
                if kind == "lumped_rlc":
                    if not ref:
                        raise ValueError("lumped_rlc requires one entity_ref")
                    op["integration_line"] = self.line(op["integration_line"])
                    for field in ("resistance_ohm", "inductance_h", "capacitance_f"):
                        if field in op:
                            record[field] = op[field] = self.num(op[field])
                            positive(op[field], field)
                    if not any(k in record for k in ("resistance_ohm", "inductance_h", "capacitance_f")):
                        raise ValueError("lumped_rlc requires at least one R, L or C value")
                self.boundaries.append(record)
            self.ops.append(op)
        # In HFSS, 2D conductive sheets do not use bulk material conductivity unless
        # an explicit Perfect E or Finite Conductivity boundary is assigned.
        existing_bids = {str(b.get("id") or "") for b in self.boundaries}
        seen_auto: set[str] = set()
        for eid in self.conductive_sheets:
            if eid in seen_auto or eid not in active or eid in em_assigned:
                continue
            seen_auto.add(eid)
            bid = f"{eid}_AutoPEC"
            idx = 2
            while bid in existing_bids:
                bid = f"{eid}_AutoPEC_{idx}"
                idx += 1
            existing_bids.add(bid)
            self.boundaries.append({"id": bid, "type": "Perfect E", "entity_ref": eid})
            self.ops.append({"op": "assign_perfect_e", "boundary_id": bid, "entity_ref": eid})

    def offset_line(self, value, xy):
        line = self.line(value)
        if isinstance(line, str):
            return line
        return [[x + xy[0], y + xy[1], z] for x, y, z in line]

    def line(self, value):
        if isinstance(value, str):
            if value not in {"x+", "y+", "z+", "x-", "y-", "z-",
                             "XPos", "YPos", "ZPos", "XNeg", "YNeg", "ZNeg"}:
                raise ValueError(f"invalid integration line {value!r}")
            return value
        start, stop = map(self.point, value)
        if start == stop:
            raise ValueError("integration line endpoints must differ")
        return [start, stop]


def _finish(recipe, *, missing=None, compiler=None, assumptions=None):
    plan = build_modeling_plan(
        case_id=str(recipe.get("case_id") or "universal_recipe"),
        design_name=str(recipe.get("design_name") or "UniversalAntenna"),
        missing=missing, **({} if compiler is None else {
            "entities": compiler.entities, "materials": compiler.materials,
            "ports": compiler.ports, "boundaries": compiler.boundaries, "operations": compiler.ops,
        }),
    )
    plan.update(family_id=FAMILY_UNIVERSAL_RECIPE, source_kind=ANTENNA_RECIPE_SCHEMA,
                status="needs_evidence" if missing else "executable", paper_exact=False,
                paper_explicit=False, solve_authorized=False, reproduction_complete=False)
    if compiler is not None:
        plan["z_planes"] = dict(sorted(compiler.planes.items()))
        if compiler.frequency is not None:
            plan["frequency_ghz"] = compiler.frequency
    if assumptions is not None:
        plan["assumptions"] = deepcopy(assumptions)
    return attach_plan_digest(plan)


def compile_antenna_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Compile a plain-data blueprint, gating incomplete or invalid geometry."""
    if not isinstance(recipe, dict):
        return _finish({}, missing=["recipe must be an object"])
    assumptions = None
    try:
        if recipe.get("schema_version") != ANTENNA_RECIPE_SCHEMA:
            raise ValueError(f"schema_version must be {ANTENNA_RECIPE_SCHEMA}")
        if "assumptions" in recipe:
            items = recipe["assumptions"]
            if not isinstance(items, list) or not all(isinstance(item, (str, dict)) for item in items):
                raise ValueError("assumptions must be a list of strings or objects")
            json.dumps(items, allow_nan=False, sort_keys=True)
            assumptions = items
        missing = recipe.get("missing_required", [])
        if not isinstance(missing, list) or any(not isinstance(item, str) or not item for item in missing):
            raise ValueError("missing_required must be a list of nonempty strings")
        if missing:
            return _finish(recipe, missing=list(missing), assumptions=assumptions)
        compiler = _Compiler(recipe)
        compiler.define_materials()
        compiler.stackup()
        compiler.parts()
        compiler.cad()
        compiler.vias()
        compiler.cuts()
        compiler.probes()
        compiler.em()
        for label, names in (("port", [p["name"] for p in compiler.ports]),
                             ("boundary", [b["id"] for b in compiler.boundaries])):
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate {label} names")
        plan = _finish(recipe, compiler=compiler, assumptions=assumptions)
        validation = plan["validation"]
        if not validation["executable"]:
            return _finish(recipe, missing=validation["errors"] or validation["warnings"], assumptions=assumptions)
        preflight = preflight_check_modeling_plan(plan)
        if not preflight["ok"]:
            return _finish(recipe, missing=preflight["errors"], assumptions=assumptions)
        return plan
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError, RecursionError) as exc:
        return _finish(recipe, missing=[f"invalid antenna recipe: {exc}"], assumptions=assumptions)
