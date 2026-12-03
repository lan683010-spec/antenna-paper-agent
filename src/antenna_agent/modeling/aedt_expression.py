"""Syntax checks and safe nominal evaluation for AEDT design expressions."""

from __future__ import annotations

import ast
import math
import operator
import re

from antenna_agent.modeling.universal_geometry import finite

LENGTH_MM = {"m": 1000, "cm": 10, "mm": 1, "um": .001, "µm": .001,
             "μm": .001, "nm": 1e-6, "mil": .0254, "in": 25.4, "ft": 304.8}
_UNITS = {**LENGTH_MM, "deg": math.pi / 180, "rad": 1, "Hz": 1, "kHz": 1e3,
          "MHz": 1e6, "GHz": 1e9, "THz": 1e12, "s": 1, "ms": .001, "us": 1e-6,
          "ns": 1e-9, "ps": 1e-12, "ohm": 1, "Ohm": 1, "S": 1, "F": 1,
          "pF": 1e-12, "nH": 1e-9, "V": 1, "A": 1, "W": 1, "dB": 1}
_NAME = re.compile(r"\$?[A-Za-z_][A-Za-z_0-9]*\Z")
_NUMBER_UNIT = re.compile(r"(?<![\w.])((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([A-Za-zµμ][A-Za-zµμ]*)\b")
_INVERSE = re.compile(r"/\s*\(?\s*(?:" + "|".join(LENGTH_MM) + r")\b", re.I)
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow, ast.UAdd: operator.pos,
              ast.USub: operator.neg}
_FUNCTIONS = {name: getattr(math, name) for name in
              ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log", "log10",
               "sqrt", "ceil", "floor", "sinh", "cosh", "tanh")}
_FUNCTIONS.update(abs=abs, min=min, max=max, pow=pow, ln=math.log)


def valid_name(name):
    return isinstance(name, str) and _NAME.fullmatch(name) is not None and not name.startswith("__aedt_")


def expression_tree(value):
    if finite(value):
        return ast.Constant(value=value)
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ValueError("expected finite number or AEDT expression")
    if "__aedt_" in value or "#" in value or _INVERSE.search(value):
        raise ValueError(f"invalid AEDT expression or inverse-length unit: {value!r}")
    def quantity(match):
        number, unit = match.groups()
        # Regex backtracking can see a scientific exponent as a unit.
        if unit in {"e", "E"}:
            return match.group()
        if unit not in _UNITS:
            raise ValueError(f"unknown AEDT unit {unit!r}")
        return f"__aedt_quantity({number}, {unit!r})"
    text = _NUMBER_UNIT.sub(quantity, value.strip())
    text = re.sub(r"\$([A-Za-z_]\w*)", r"__aedt_project_\1", text)
    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"malformed AEDT expression: {value!r}") from exc
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("AEDT expression is too complex")
    evaluate(tree, lambda _: None)
    return tree


def evaluate(node, resolve, *, length_unit="mm"):
    def visit(child):
        return evaluate(child, resolve, length_unit=length_unit)
    if isinstance(node, ast.Constant) and finite(node.value):
        return node.value
    if isinstance(node, ast.Name):
        name = node.id.replace("__aedt_project_", "$", 1)
        if name in {"nan", "inf", "infinity", "NaN", "Inf"}:
            raise ValueError("non-finite AEDT expression")
        if name in {"pi", "e"}:
            return getattr(math, name)
        return resolve(name)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        args, fn = [visit(node.left), visit(node.right)], _OPERATORS[type(node.op)]
        if isinstance(node.op, ast.Pow) and args[1] is not None and abs(args[1]) > 1024:
            raise ValueError("AEDT exponent is too large")
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        args, fn = [visit(node.operand)], _OPERATORS[type(node.op)]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id == "__aedt_quantity":
            num, unit = node.args
            scale = _UNITS[unit.value]
            if unit.value in LENGTH_MM:
                scale /= LENGTH_MM[length_unit]
            args, fn = [visit(num), scale], operator.mul
        elif node.func.id in _FUNCTIONS:
            args, fn = [visit(arg) for arg in node.args], _FUNCTIONS[node.func.id]
            # Check arity even for symbolic arguments.
            try:
                fn(*(1 for _ in args))
            except TypeError as exc:
                raise ValueError("invalid AEDT function arity") from exc
            except (ArithmeticError, ValueError):
                pass
        else:
            raise ValueError(f"unsupported AEDT function {node.func.id!r}")
    else:
        raise ValueError("unsupported AEDT expression")
    if any(value is None for value in args):
        return None
    try:
        result = fn(*args)
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise ValueError("invalid AEDT expression result") from exc
    if not finite(result):
        raise ValueError("non-finite AEDT expression result")
    return result


def resolve_variables(variables, *, length_unit="mm"):
    trees = {}
    for name, value in variables.items():
        if not valid_name(name) or name in {"pi", "e"}:
            raise ValueError(f"invalid AEDT variable name: {name!r}")
        trees[name] = expression_tree(value)
    values, active = {}, set()

    def resolve(name):
        if name in active:
            raise ValueError(f"cyclic AEDT variable: {name}")
        if name not in trees:
            raise ValueError(f"undefined AEDT variable: {name}")
        if name not in values:
            active.add(name)
            values[name] = evaluate(trees[name], resolve, length_unit=length_unit)
            active.remove(name)
        return values[name]

    for name in trees:
        resolve(name)
    return values
