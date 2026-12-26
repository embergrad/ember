"""`ember.compile`: a Python formula as one loop or one GPU kernel.

A formula written with array operations runs one pass over memory for each
operation. `compile` runs the function once with placeholders instead of
arrays, which records the expression. From the expression it writes a Mojo
module with the formula as an `ember.ops.map` formula and, for each input,
the derivative as a second formula. The Mojo compiler that the package
depends on builds the module, and the result is cached on disk, so each
formula compiles once per machine.

This file has four parts: the expression (tuples, with constructors that
simplify), the placeholder that builds it from Python and NumPy operations,
the derivative, and the Mojo code with its build and cache.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import math
import numbers
import os
from pathlib import Path

import numpy as np
from ember_backend import _spark_collector
from ember_backend import select as _select_backend

__all__ = ["compile"]

# `map` takes eight values. The loop on arrays spends one on the output, and
# the backward formula one on the gradient.
MAX_ARGUMENTS = 7
MAX_MULTI_ARGUMENTS = 12

# --------------------------------------------------------------------------- #
# The expression
# --------------------------------------------------------------------------- #
#
# A node is a tuple: ("x", i) is tensor argument i, ("s", j) scalar argument
# j, ("c", value) a constant, and (op, *operands) an operation. Equal tuples
# are the same subexpression, which the code generator computes once.
#
# The constructors simplify only where float32 gives the same bits (x * 1,
# x + 0, x + x, -1 * x, constants with constants): the compiled formula
# rounds as the operations that the function wrote.

_MASKS = {"lt", "le", "gt", "ge", "eq", "ne", "and", "or", "not"}
_ZERO = ("c", 0.0)
_ONE = ("c", 1.0)


def _const(value) -> tuple:
    return ("c", float(value))


def _is_const(n: tuple) -> bool:
    return n[0] == "c"


def _is_mask(n: tuple) -> bool:
    return n[0] in _MASKS


def _num(n: tuple) -> tuple:
    """A mask as numbers: 1 where it holds, 0 elsewhere."""
    return ("where", n, _ONE, _ZERO) if _is_mask(n) else n


def _add(a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if _is_const(a) and _is_const(b):
        return _const(a[1] + b[1])
    if a == _ZERO:
        return b
    if b == _ZERO:
        return a
    if a == b:
        return _mul(_const(2.0), a)
    return ("add", a, b)


def _sub(a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if _is_const(a) and _is_const(b):
        return _const(a[1] - b[1])
    if b == _ZERO:
        return a
    if a == _ZERO:
        return _neg(b)
    return ("sub", a, b)


def _mul(a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if _is_const(a) and _is_const(b):
        return _const(a[1] * b[1])
    if a == _ZERO or b == _ZERO:
        return _ZERO
    if _is_const(b):  # constants first, so equal products are one node
        a, b = b, a
    if a == _ONE:
        return b
    if a == _const(-1.0):
        return _neg(b)
    return ("mul", a, b)


def _div(a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if _is_const(a) and _is_const(b) and b[1] != 0:
        return _const(a[1] / b[1])
    if b == _ONE:
        return a
    if a == _ZERO:
        return _ZERO
    return ("div", a, b)


def _neg(a: tuple) -> tuple:
    a = _num(a)
    if _is_const(a):
        return _const(-a[1])
    if a[0] == "neg":
        return a[1]
    if a[0] == "mul" and _is_const(a[1]):
        return ("mul", _const(-a[1][1]), a[2])
    return ("neg", a)


def _pow(a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if _is_const(b):
        e = b[1]
        if e == 0:
            return _ONE
        if e == 1:
            return a
        if e == 0.5:
            return _unary("sqrt", a)
        if e == -1:
            return _div(_ONE, a)
        if e in (2, 3, 4):  # products: `pow` takes 10 ns for an element
            out = a
            for _ in range(int(e) - 1):
                out = _mul(out, a)
            return out
    return ("pow", a, b)


_FOLD = {
    "exp": math.exp,
    "log": math.log,
    "log1p": math.log1p,
    "sqrt": math.sqrt,
    "tanh": math.tanh,
    "abs": abs,
}


def _unary(op: str, a: tuple) -> tuple:
    a = _num(a)
    if _is_const(a) and op in _FOLD:
        try:
            return _const(_FOLD[op](a[1]))
        except (ValueError, OverflowError):
            pass
    return (op, a)


def _binary(op: str, a: tuple, b: tuple) -> tuple:
    """max and min."""
    a, b = _num(a), _num(b)
    if _is_const(a) and _is_const(b):
        return _const(max(a[1], b[1]) if op == "max" else min(a[1], b[1]))
    return (op, a, b)


def _compare(op: str, a: tuple, b: tuple) -> tuple:
    return (op, _num(a), _num(b))


def _mask(n: tuple) -> tuple:
    """A condition from numbers: where they are not 0."""
    return n if _is_mask(n) else ("ne", n, _ZERO)


def _where(c: tuple, a: tuple, b: tuple) -> tuple:
    a, b = _num(a), _num(b)
    if a == b:
        return a
    return ("where", _mask(c), a, b)


# --------------------------------------------------------------------------- #
# The placeholder
# --------------------------------------------------------------------------- #


def _node(value) -> tuple:
    """The expression of an operand: a placeholder or a number."""
    if isinstance(value, _Sym):
        return value.n
    if isinstance(value, (bool, np.bool_)):
        return _const(1.0 if value else 0.0)
    if isinstance(value, numbers.Real):
        return _const(value)
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return _const(value.item())
    if isinstance(value, np.ndarray):
        raise TypeError(
            "ember.compile: an array inside the function is not an input of the"
            " formula; pass it as an argument"
        )
    raise TypeError(
        f"ember.compile: cannot use a {type(value).__name__} in a formula; a"
        " compiled function takes arrays, Values and numbers and combines them"
        " elementwise"
    )


_UFUNCS = {
    "add": lambda a, b: _add(a, b),
    "subtract": lambda a, b: _sub(a, b),
    "multiply": lambda a, b: _mul(a, b),
    "divide": lambda a, b: _div(a, b),
    "true_divide": lambda a, b: _div(a, b),
    "negative": lambda a: _neg(a),
    "positive": lambda a: _num(a),
    "power": lambda a, b: _pow(a, b),
    "float_power": lambda a, b: _pow(a, b),
    "square": lambda a: _mul(a, a),
    "reciprocal": lambda a: _div(_ONE, a),
    "exp": lambda a: _unary("exp", a),
    "exp2": lambda a: _unary("exp", _mul(a, _const(math.log(2.0)))),
    "log": lambda a: _unary("log", a),
    "log2": lambda a: _mul(_unary("log", a), _const(1.0 / math.log(2.0))),
    "log10": lambda a: _mul(_unary("log", a), _const(1.0 / math.log(10.0))),
    "log1p": lambda a: _unary("log1p", a),
    "sqrt": lambda a: _unary("sqrt", a),
    "tanh": lambda a: _unary("tanh", a),
    "absolute": lambda a: _unary("abs", a),
    "fabs": lambda a: _unary("abs", a),
    "maximum": lambda a, b: _binary("max", a, b),
    "fmax": lambda a, b: _binary("max", a, b),
    "minimum": lambda a, b: _binary("min", a, b),
    "fmin": lambda a, b: _binary("min", a, b),
    "sign": lambda a: _where(
        _compare("gt", a, _ZERO),
        _ONE,
        _where(_compare("lt", a, _ZERO), _const(-1.0), _ZERO),
    ),
    "less": lambda a, b: _compare("lt", a, b),
    "less_equal": lambda a, b: _compare("le", a, b),
    "greater": lambda a, b: _compare("gt", a, b),
    "greater_equal": lambda a, b: _compare("ge", a, b),
    "equal": lambda a, b: _compare("eq", a, b),
    "not_equal": lambda a, b: _compare("ne", a, b),
    "logical_and": lambda a, b: ("and", _mask(a), _mask(b)),
    "bitwise_and": lambda a, b: ("and", _mask(a), _mask(b)),
    "logical_or": lambda a, b: ("or", _mask(a), _mask(b)),
    "bitwise_or": lambda a, b: ("or", _mask(a), _mask(b)),
    "logical_not": lambda a: ("not", _mask(a)),
    "invert": lambda a: ("not", _mask(a)),
}


class _Sym:
    """Stands for an argument while `compile` runs the function: operations
    on it record the expression instead of computing a value."""

    __slots__ = ("n",)
    __array_priority__ = 1000.0  # NumPy lets this class handle array + _Sym

    def __init__(self, n: tuple) -> None:
        self.n = n

    def __add__(self, o):
        return _Sym(_add(self.n, _node(o)))

    def __radd__(self, o):
        return _Sym(_add(_node(o), self.n))

    def __sub__(self, o):
        return _Sym(_sub(self.n, _node(o)))

    def __rsub__(self, o):
        return _Sym(_sub(_node(o), self.n))

    def __mul__(self, o):
        return _Sym(_mul(self.n, _node(o)))

    def __rmul__(self, o):
        return _Sym(_mul(_node(o), self.n))

    def __truediv__(self, o):
        return _Sym(_div(self.n, _node(o)))

    def __rtruediv__(self, o):
        return _Sym(_div(_node(o), self.n))

    def __pow__(self, o):
        return _Sym(_pow(self.n, _node(o)))

    def __rpow__(self, o):
        return _Sym(_pow(_node(o), self.n))

    def __neg__(self):
        return _Sym(_neg(self.n))

    def __pos__(self):
        return _Sym(_num(self.n))

    def __abs__(self):
        return _Sym(_unary("abs", self.n))

    def __lt__(self, o):
        return _Sym(_compare("lt", self.n, _node(o)))

    def __le__(self, o):
        return _Sym(_compare("le", self.n, _node(o)))

    def __gt__(self, o):
        return _Sym(_compare("gt", self.n, _node(o)))

    def __ge__(self, o):
        return _Sym(_compare("ge", self.n, _node(o)))

    def __eq__(self, o):
        return _Sym(_compare("eq", self.n, _node(o)))

    def __ne__(self, o):
        return _Sym(_compare("ne", self.n, _node(o)))

    __hash__ = None

    def __and__(self, o):
        return _Sym(("and", _mask(self.n), _mask(_node(o))))

    __rand__ = __and__

    def __or__(self, o):
        return _Sym(("or", _mask(self.n), _mask(_node(o))))

    __ror__ = __or__

    def __invert__(self):
        return _Sym(("not", _mask(self.n)))

    def __bool__(self):
        raise TypeError(
            "ember.compile: `if` and `and`/`or` cannot branch on the values of a"
            " formula: the function runs once, for all elements. Use"
            " np.where(condition, a, b), and & and | between conditions."
        )

    def __float__(self):
        raise TypeError(
            "ember.compile: the math module needs a number, and the function"
            " runs with placeholders; use the NumPy function, e.g. np.exp"
        )

    def __index__(self):
        raise TypeError(
            "ember.compile: a number passed as an argument is a run-time value"
            " of the formula and cannot count a loop; use a variable from"
            " outside the function for that"
        )

    def __getattr__(self, name):
        # An AttributeError: NumPy asks for optional attributes this way.
        raise AttributeError(
            f"ember.compile: .{name} is not supported in a formula; a compiled"
            " function combines its arguments elementwise"
        )

    # Methods that `ember.relu`, `ember.sigmoid` and `ember.tanh` call.
    def relu(self):
        return _Sym(_binary("max", self.n, _ZERO))

    def sigmoid(self):
        return _Sym(_unary("sigmoid", self.n))

    def tanh(self):
        return _Sym(_unary("tanh", self.n))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        build = _UFUNCS.get(ufunc.__name__)
        if method != "__call__" or kwargs or build is None:
            raise TypeError(
                f"ember.compile: np.{ufunc.__name__} is not supported in a"
                " formula"
                + ("" if method == "__call__" and not kwargs else " in this form")
            )
        return _Sym(build(*[_node(i) for i in inputs]))

    def __array_function__(self, func, types, args, kwargs):
        if func is np.where and len(args) == 3 and not kwargs:
            c, a, b = (_node(v) for v in args)
            return _Sym(_where(c, a, b))
        if func is np.clip and len(args) == 3 and not kwargs:
            a, low, high = args
            n = _node(a)
            if low is not None:
                n = _binary("max", n, _node(low))
            if high is not None:
                n = _binary("min", n, _node(high))
            return _Sym(n)
        raise TypeError(
            f"ember.compile: np.{func.__name__} is not supported in a formula"
        )


# --------------------------------------------------------------------------- #
# The derivative
# --------------------------------------------------------------------------- #


def _diff(n: tuple, wrt: tuple, memo: dict) -> tuple:
    """The derivative of `n` with respect to the tensor argument `wrt`."""
    if n in memo:
        return memo[n]
    op = n[0]
    d = functools.partial(_diff, wrt=wrt, memo=memo)
    if op == "x":
        out = _ONE if n == wrt else _ZERO
    elif op in ("s", "c") or op in _MASKS:
        out = _ZERO
    elif op == "add":
        out = _add(d(n[1]), d(n[2]))
    elif op == "sub":
        out = _sub(d(n[1]), d(n[2]))
    elif op == "mul":
        out = _add(_mul(d(n[1]), n[2]), _mul(n[1], d(n[2])))
    elif op == "div":
        # (a / b)' = (a' - (a / b) b') / b
        out = _div(_sub(d(n[1]), _mul(n, d(n[2]))), n[2])
    elif op == "neg":
        out = _neg(d(n[1]))
    elif op == "pow":
        a, b = n[1], n[2]
        da, db = d(a), d(b)
        out = _mul(_mul(b, _pow(a, _sub(b, _ONE))), da)
        if db != _ZERO:
            out = _add(out, _mul(_mul(n, _unary("log", a)), db))
    elif op == "exp":
        out = _mul(n, d(n[1]))
    elif op == "log":
        out = _div(d(n[1]), n[1])
    elif op == "log1p":
        out = _div(d(n[1]), _add(_ONE, n[1]))
    elif op == "sqrt":
        out = _div(d(n[1]), _mul(_const(2.0), n))
    elif op == "tanh":
        out = _mul(_sub(_ONE, _mul(n, n)), d(n[1]))
    elif op == "sigmoid":
        out = _mul(_mul(n, _sub(_ONE, n)), d(n[1]))
    elif op == "abs":
        # 0 at 0, as PyTorch.
        da = d(n[1])
        out = _where(
            _compare("gt", n[1], _ZERO),
            da,
            _where(_compare("lt", n[1], _ZERO), _neg(da), _ZERO),
        )
    elif op == "max":
        # The second operand wins a tie: relu, max(x, 0), has slope 0 at 0.
        out = _where(_compare("gt", n[1], n[2]), d(n[1]), d(n[2]))
    elif op == "min":
        out = _where(_compare("lt", n[1], n[2]), d(n[1]), d(n[2]))
    elif op == "where":
        out = _where(n[1], d(n[2]), d(n[3]))
    else:  # pragma: no cover
        raise AssertionError(op)
    memo[n] = out
    return out


# --------------------------------------------------------------------------- #
# Mojo code
# --------------------------------------------------------------------------- #

_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/", "and": "&", "or": "|"}
_CALLS = {
    "exp": "activation.exponential",
    "log": "activation.log",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "abs": "abs",
    "tanh": "activation.tanh",
    "sigmoid": "activation.sigmoid",
    "max": "max",
    "min": "min",
    "pow": "elementwise.pow",
}


def _literal(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"ember.compile: the formula contains the constant {value}")
    text = repr(float(value))
    return f"T({text})"


def _body(root: tuple) -> list[str]:
    """The statements that compute `root`, each subexpression once."""
    names: dict[tuple, str] = {}
    lines: list[str] = []

    def emit(n: tuple) -> str:
        if n in names:
            return names[n]
        op = n[0]
        if op == "x":
            return f"x{n[1]}"
        if op == "s":
            return f"s{n[1]}"
        if op == "c":
            return _literal(n[1])
        a = [emit(c) for c in n[1:]]
        if op in _INFIX:
            text = f"{a[0]} {_INFIX[op]} {a[1]}"
        elif op in _CALLS:
            text = f"{_CALLS[op]}({', '.join(a)})"
        elif op == "neg":
            text = f"-{a[0]}"
        elif op == "not":
            text = f"~{a[0]}"
        elif op == "where":
            text = f"{a[0]}.select({a[1]}, {a[2]})"
        elif op == "ne":
            # SIMD.ne is ordered. Match eager inequality for NaN operands.
            text = f"~{a[0]}.eq({a[1]})"
        else:  # comparisons
            text = f"{a[0]}.{op}({a[1]})"
        name = f"t{len(names)}"
        names[n] = name
        lines.append(f"    var {name} = {text}")
        return name

    if root[0] == "tuple":
        # All results share this expression table, including their intermediates.
        result = "(" + ", ".join(emit(r) for r in root[1:]) + ")"
    else:
        result = emit(root)
    lines.append(f"    return {result}")
    return lines


def _contains_exp(n: tuple) -> bool:
    return n[0] == "exp" or any(
        _contains_exp(arg) for arg in n[1:] if isinstance(arg, tuple)
    )


def _formula(name: str, params: list[str], root: tuple, bf16: bool) -> str:
    """A formula in float32. For a bfloat16 tape a second function takes and
    returns bfloat16 and computes in float32, as Ember's own activations."""
    typed = ", ".join(f"{p}: SIMD[F32, w]" for p in params)
    out = [
        "@always_inline",
        f"def {name + '_f32' if bf16 else name}[w: Int]({typed}) -> SIMD[F32, w]:",
        "    comptime T = SIMD[F32, w]",
        *_body(root),
        "",
        "",
    ]
    if bf16:
        narrow = ", ".join(f"{p}: SIMD[D, w]" for p in params)
        casts = ", ".join(f"{p}.cast[F32]()" for p in params)
        value = f"{name}_f32[w]({casts})"
        result = (
            f"_narrow_exp({value})" if _contains_exp(root) else f"{value}.cast[D]()"
        )
        out += [
            "@always_inline",
            f"def {name}[w: Int]({narrow}) -> SIMD[D, w]:",
            f"    return {result}",
            "",
            "",
        ]
    return "\n".join(out)


_HEADER = """# Written by ember.compile. Do not edit: it is rebuilt from the Python function.
from std.math import log1p, sqrt
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from ember.autograd import Tape, Value
from ember.interop import numpy_view
from ember.kernels.cpu import activation
import ember.kernels.cpu.elementwise as elementwise
from ember.ops.map import (
    _add,
    _first,
    _pack1,
    _pack2,
    _pack3,
    _pack4,
    _pack5,
    _pack6,
    _pack7,
    _pack8,
    _run_inputs,
)
from ember.tensor import Tensor

comptime F32 = DType.float32
"""

_BF16_EXP = """
from std.memory import bitcast
from std.sys.info import is_gpu


@always_inline
def _narrow_exp[w: Int](y: SIMD[F32, w]) -> SIMD[DType.bfloat16, w]:
    # Keep formula intermediates in float32. At the final cast, x86 may
    # flush subnormals, including small negative derivatives, to zero.
    var narrowed = y.cast[DType.bfloat16]()
    comptime if is_gpu():
        return narrowed
    else:
        var bits = bitcast[DType.uint32, w](y)
        var sub = (bits & 0x7F800000).eq(SIMD[DType.uint32, w](0))
        var rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).cast[DType.uint16]()
        return sub.select(bitcast[DType.bfloat16, w](rounded), narrowed)


"""


def _dispatch(operation: int, indent: str, *lines: str) -> list[str]:
    """Keep the ordinary path free of profiler symbols and launch overhead."""
    if not operation:
        return list(lines)
    return [
        f"{indent}_spark.push[{operation}]()",
        f"{indent}try:",
        *["    " + line for line in lines],
        f"{indent}finally:",
        f"{indent}    _spark.pop()",
    ]


def _one_pass(
    indent: str,
    formula: str,
    dtype: str,
    values: list[tuple[str, bool]],
    result: str | None = None,
    into: str | None = None,
    operation: int = 0,
) -> list[str]:
    """The Mojo statements that run `formula` over `values` in one pass.

    Each value is an expression and whether it is a scalar. With `result`,
    the statements make a new tensor of that name, as `ember.ops.map` does.
    With `into` they write the tensor of that name. With neither they write
    the first value, as `map_` does.

    They are the body of `map` and not a call of it. At the first use of
    `map` in a module, the compiler checks each function of that name, and
    that makes the build of each formula longer.
    """
    name = "map" if result or into else "map_"
    first = values[0][0]
    count = len(values)
    scalars = sum(1 << j for j, (_, scalar) in enumerate(values) if scalar)
    lines = [
        f"{indent}var addresses = _first({first}, {name == 'map_'})",
        f"{indent}var constants = SIMD[{dtype}, elementwise.MAP_VALUES](0)",
    ]
    lines += [
        f'{indent}_add("{name}", {first}, {j}, {value}, addresses, constants)'
        for j, (value, _) in enumerate(values)
        if j
    ]
    target = into or first
    if result:
        target = result
        lines += [
            f"{indent}var {result} = Tensor[{dtype}].uninitialized(",
            f"{indent}    {first}.layout.shape, {first}.device()",
            f"{indent})",
        ]
    lines += _dispatch(
        operation,
        indent,
        f"{indent}_run_inputs[{count}, {scalars}, _pack{count}[{dtype}, {formula}, ...]](",
        f"{indent}    {first}, Int({target}._gpu_ptr()), addresses, constants",
        f"{indent})",
    )
    return lines


def _multi_source(root: tuple, tensors: int, scalars: int, operation: int = 0) -> str:
    """Use the native map adapters for a tuple, without a backward function."""
    outputs = len(root) - 1
    inputs = tensors + scalars
    adapter = (
        "_new_outputs" if _select_backend().generic else f"_new{inputs}to{outputs}"
    )
    xs = [f"x{i}" for i in range(tensors)]
    ss = [f"s{i}" for i in range(scalars)]
    params = xs + ss
    typed = ", ".join(f"{p}: SIMD[F32, w]" for p in params)
    returns = ", ".join(["SIMD[F32, w]"] * outputs)
    load_s = [f"    var {s} = Float64(py=scalars[{i}])" for i, s in enumerate(ss)]
    # As in map, the adapter ignores the result slots. Mask them as constants
    # to avoid reading the uninitialized destination arrays.
    mask = (1 << outputs) - 1 | (((1 << scalars) - 1) << (outputs + tensors))
    out = [
        _HEADER,
        "from std.sys import size_of",
        "from ember.tensor._gpu import _CONTEXTS",
        "from ember.ops.map import (",
        f"    MAP_SLOTS, _add_output, _add_slot, _first_output, _run_outputs, {adapter}, map_,",
        ")",
        "",
        "@always_inline",
        f"def _f[w: Int]({typed}) -> Tuple[{returns}]:",
        "    comptime T = SIMD[F32, w]",
        *_body(root),
        "",
        "def eager(",
        "    arrays: PythonObject, scalars: PythonObject, dst: PythonObject",
        ") raises -> PythonObject:",
        *[f"    var o{i} = numpy_view[F32](dst[{i}])" for i in range(outputs)],
        *[f"    var {x} = numpy_view[F32](arrays[{i}])" for i, x in enumerate(xs)],
        *load_s,
        '    var addresses = _first_output("map", o0)',
        "    var constants = SIMD[F32, MAP_SLOTS](0)",
        *[
            f'    _add_output("map", o0, {i}, o{i}, addresses)'
            for i in range(1, outputs)
        ],
        *[
            f'    _add_slot("map", o0, {outputs + i}, {p}, addresses, constants)'
            for i, p in enumerate(params)
        ],
        f"    _run_outputs[{inputs + outputs}, {outputs}, {mask}, {adapter}[F32, _f, ...]](",
        "        o0, addresses, constants",
        "    )",
        "    return dst",
        "",
        "",
    ]
    functions = ["eager"]
    if tensors >= outputs:
        functions.append("update")
        out += [
            "def update(addresses: PythonObject, scalars: PythonObject, context: PythonObject) raises -> PythonObject:",
            "    var expected = Int(py=context)",
            "    if expected != 0 and expected != Int(_CONTEXTS.get_or_create_ptr()):",
            '        raise Error("ember.compile: the GPU context is not shared with Ember")',
            *[
                f"    ref {x} = MutPointer[Tensor[F32], MutAnyOrigin]("
                f"unsafe_from_address=Int(py=addresses[{i}]))[]"
                for i, x in enumerate(xs)
            ],
            *load_s,
        ]
        if tensors > outputs:
            # map_ checks the outputs against one another. Check any remaining
            # input views against those outputs before writing or marking them.
            out += [
                "    var size = x0.size * size_of[F32]()",
                *[
                    f"    if abs(Int(x{i}._gpu_ptr()) - Int(x{j}._gpu_ptr())) < size:\n"
                    '        raise Error("ember.compile: output overlaps another input")'
                    for i in range(outputs)
                    for j in range(outputs, tensors)
                ],
            ]
        out += [
            *_dispatch(operation, "    ", f"    map_[_f]({', '.join(params)})"),
            "    return addresses",
            "",
            "",
        ]
    return _export(out, functions)


def _source(
    root: tuple, tensors: int, scalars: int, bf16: bool, operation: int = 0
) -> str:
    """The Mojo module of a formula, with `@NAME@` for the module's name."""
    if root[0] == "tuple":
        return _multi_source(root, tensors, scalars, operation)
    run = functools.partial(_one_pass, operation=operation)
    xs = [f"x{i}" for i in range(tensors)]
    ss = [f"s{j}" for j in range(scalars)]
    params = xs + ss
    args = ", ".join(params)
    dtype = "bfloat16" if bf16 else "float32"
    out = [
        _HEADER + f"comptime D = DType.{dtype}\n\n\n" + (_BF16_EXP if bf16 else ""),
        _formula("_f", params, root, bf16),
    ]
    # The gradient of the output is the last value of each backward formula:
    # below a sum or a mean it is one number (`Tape.uniform_grad`), which
    # `map` takes as a scalar, and its first value must be a tensor.
    # A second formula adds this product to the gradient that an input
    # already has, the value after `grad`, if `map` has a value left for it.
    grads = []
    adds = tensors + scalars + 2 <= 8
    for i in range(tensors):
        d = _diff(root, ("x", i), {})
        grads.append(d != _ZERO)
        if d != _ZERO:
            product = _mul(("x", "grad"), d)
            out.append(
                _formula(f"_g{i}", [*params, "grad"], product, bf16).replace(
                    "xgrad", "grad"
                )
            )
            if adds:
                # Reuse the derivative, including its rounding to the tape
                # dtype before accumulation on a bfloat16 tape.
                typed = ", ".join(
                    f"{p}: SIMD[D, w]" for p in [*params, "grad", "prior"]
                )
                out += [
                    "@always_inline",
                    f"def _a{i}[w: Int]({typed}) -> SIMD[D, w]:",
                    f"    return prior + _g{i}[w]({args}, grad)",
                    "",
                    "",
                ]

    load_x = [f"    var x{i} = tape._handle(Int(py=ids[{i}]))" for i in range(tensors)]
    load_s = [f"    var s{j} = Float64(py=scalars[{j}])" for j in range(scalars)]
    values = [(f"tape[x{i}]", False) for i in range(tensors)]
    values += [(s, True) for s in ss]
    attrs = f"[{', '.join(ss)}]" if ss else "List[Float64]()"

    def passes(
        grad: str, uniform: bool, indent: str, taken: list[str] | None = None
    ) -> list[str]:
        """One pass for each input that needs a gradient. The pass writes
        the gradient buffer of a parameter, or adds to the gradient that
        the input already has (`Tape.grad_in_place`). Else it makes a new
        tensor, which becomes the gradient, or runs `taken`."""
        lines = []
        given = [*values, (grad, uniform)]
        deep = indent + "        "
        for i in range(tensors):
            if not grads[i]:
                continue
            place = f"tape.grad_in_place(x{i})"
            if not uniform:
                place += f" and {grad}.is_contiguous()"
            new_tensor = taken or [
                *run(deep, f"_g{i}", "D", given, result="d"),
                f"{deep}tape.accumulate(x{i}, d^)",
            ]
            lines += [f"{indent}if tape.needs_grad(x{i}):"]
            if adds:
                lines += [
                    f"{indent}    if {place}:",
                    f"{deep}var add_to = tape.has_grad(x{i})",
                    f"{deep}var buffer = tape.grad_buffer(x{i})",
                    f"{deep}if add_to:",
                    *run(
                        deep + "    ",
                        f"_a{i}",
                        "D",
                        [*given, ("buffer", False)],
                        into="buffer",
                    ),
                    f"{deep}else:",
                    *run(deep + "    ", f"_g{i}", "D", given, into="buffer"),
                    f"{deep}tape.set_has_grad(x{i})",
                ]
            else:
                # Eight values already: a gradient that the input has is
                # added in a second pass.
                lines += [
                    f"{indent}    if not tape.has_grad(x{i}) and {place}:",
                    f"{deep}var buffer = tape.grad_buffer(x{i})",
                    *run(deep, f"_g{i}", "D", given, into="buffer"),
                    f"{deep}tape.set_has_grad(x{i})",
                ]
            lines += [f"{indent}    else:", *new_tensor]
        return lines

    in_place = tensors == 1 and grads[0]
    if in_place:
        typed = ", ".join(f"{p}: SIMD[D, w]" for p in ["grad", *params])
        out += [
            "@always_inline",
            f"def _g0_into[w: Int]({typed}) -> SIMD[D, w]:",
            '    """`_g0` for `map_`, whose first value is the output."""',
            f"    return _g0[w]({', '.join([*params, 'grad'])})",
            "",
            "",
        ]
    out += [
        "def _backward(mut tape: Tape[D], i: Int) raises:",
        *[f"    var x{i} = tape.nodes[i].inputs[{i}]" for i in range(tensors)],
        *[f"    var s{j} = tape.nodes[i].attrs[{j}]" for j in range(scalars)],
        "    var y = tape.nodes[i].output",
    ]
    if any(grads):
        out += [
            "    var one = tape.uniform_grad(y)",
            "    if one:",
            "        var g = one.value()",
            *passes("g", True, "        "),
            "        return",
        ]
    if in_place:
        out += passes(
            "tape.grad(y)",
            False,
            "    ",
            taken=[
                "            # The gradient of the output is not read again: it",
                "            # becomes the gradient of the input.",
                "            var dx = tape.take_grad(y)",
                *run(" " * 12, "_g0_into", "D", [("dx", False), *values]),
                "            tape.accumulate(x0, dx^)",
            ],
        )
    elif any(grads):
        out += passes("tape.grad(y)", False, "    ")
    else:
        out.append("    pass")
    out += [
        "",
        "",
        "def record(",
        "    address: PythonObject,",
        "    ids: PythonObject,",
        "    scalars: PythonObject,",
        "    name: PythonObject,",
        ") raises -> PythonObject:",
        '    """Run the formula on values of a tape of the main extension and',
        '    record it there, with its backward function."""',
        "    var pointer = MutPointer[Tape[D], MutAnyOrigin](",
        "        unsafe_from_address=Int(py=address)",
        "    )",
        "    ref tape = pointer[]",
        *load_x,
        *load_s,
        *run("    ", "_f", "D", values, result="result"),
        "    var v = tape.record(",
        "        String(name),",
        f"        [{', '.join(xs)}],",
        "        result^,",
        "        _backward,",
        f"        attrs={attrs},",
        f"        keeps=[{', '.join(xs)}],",
        "        takes_uniform=True,",
        "    )",
        "    return PythonObject(v.id)",
        "",
        "",
    ]
    functions = ["record"]
    if not bf16:
        functions.append("eager")
        dst_params = ", ".join(f"{p}: SIMD[F32, w]" for p in ["dst"] + params)
        out += [
            "@always_inline",
            f"def _into[w: Int]({dst_params}) -> SIMD[F32, w]:",
            '    """The formula for `map_`, whose first value is the output."""',
            f"    return _f[w]({args})",
            "",
            "",
            "def eager(",
            "    arrays: PythonObject, scalars: PythonObject, dst: PythonObject",
            ") raises -> PythonObject:",
            '    """dst = formula(arrays, scalars) for float32 C-contiguous arrays',
            '    of one shape."""',
            "    var o = numpy_view[F32](dst)",
            *[f"    var x{i} = numpy_view[F32](arrays[{i}])" for i in range(tensors)],
            *load_s,
            *_one_pass(
                "    ",
                "_into",
                "F32",
                [("o", False), *[(x, False) for x in xs], *[(s, True) for s in ss]],
            ),
            "    return dst",
            "",
            "",
        ]
    return _export(out, functions)


def _export(out: list[str], functions: list[str]) -> str:
    out += [
        "@export",
        'def PyInit_@NAME@() abi("C") -> PythonObject:',
        "    try:",
        '        var m = PythonModuleBuilder("@NAME@")',
        *[f'        m.def_function[{f}]("{f}")' for f in functions],
        "        return m.finalize()",
        "    except e:",
        '        abort(String("ember.compile: cannot create the module: ", e))',
        "",
    ]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Build and cache
# --------------------------------------------------------------------------- #


def _cache_dir() -> Path:
    """Where compiled formulas are kept: `EMBER_COMPILE_CACHE`, else
    `ember-mojo/compiled` in the user's cache directory."""
    custom = os.environ.get("EMBER_COMPILE_CACHE")
    if custom:
        return Path(custom)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return Path(base) / "ember-mojo" / "compiled"


@functools.cache
def _library() -> tuple[Path, str]:
    """The directory to import `ember` from in Mojo, and a hash of the
    library and the compiler: a formula is rebuilt when either changes."""
    selected = _select_backend()
    package = (
        selected.root / "ember" if selected.driver else Path(__file__).resolve().parent
    )
    if not (package / "ops" / "map.mojo").is_file():
        raise RuntimeError(
            "ember.compile needs the Mojo library next to the Python package, as"
            " in an installed ember-mojo wheel; this is a source tree"
        )
    hasher = hashlib.sha256()
    if selected.driver:
        # The overlay key covers the actual SDK, beyond the official wheel pin.
        hasher.update(selected.root.name.encode())
    try:
        hasher.update(importlib.metadata.version("mojo").encode())
    except importlib.metadata.PackageNotFoundError:
        pass
    for path in sorted(package.rglob("*.mojo")):
        hasher.update(str(path.relative_to(package)).encode())
        hasher.update(path.read_bytes())
    return package.parent, hasher.hexdigest()


def _register_formula(collector: str, name: str) -> int:
    """Register even on disk hits. Only the numeric ID goes into Mojo source."""
    import ctypes

    label = ("compile." + ("formula" if name == "<lambda>" else name)).encode()
    try:
        register = ctypes.CDLL(collector).spark_register_name
    except AttributeError as exc:
        raise RuntimeError(
            "Rebuild the Spark target with a collector supporting spark_register_name"
        ) from exc
    register.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    register.restype = ctypes.c_uint64
    operation = register(label, len(label))
    if not operation:
        raise RuntimeError("Spark rejected the compiled formula name")
    return operation


def _build(source: str):
    """Compile a module of `_source` if the cache lacks it, and load it."""
    from mojo.run import subprocess_run_mojo

    from ._api import gpu_count

    _select_backend().check_driver()
    include, library = _library()
    # Without a visible GPU, Mojo leaves the GPU code out of the module.
    library += "gpu" if gpu_count() else "cpu"
    flags = []
    if _spark_collector:
        collector, digest = _spark_collector
        library += digest + collector
        flags = ["-D", "EMBER_SPARK=1", "-Xlinker", collector]
        source = "from ember import _spark\n" + source
    key = hashlib.sha256((library + source).encode()).hexdigest()[:20]
    name = f"ember_formula_{key}"
    cache = _cache_dir()
    library_file = cache / f"{name}.so"
    if not library_file.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        source_file = cache / f"{name}.mojo"
        source_file.write_text(source.replace("@NAME@", name), encoding="utf-8")
        # Built under another name and renamed, so that a second process
        # never loads half a file.
        partial = cache / f"{name}.{os.getpid()}.so"
        result = subprocess_run_mojo(
            [
                "build",
                str(source_file),
                "--emit",
                "shared-lib",
                "-o",
                str(partial),
                "-I",
                str(include),
                *flags,
            ],
            capture_output=True,
        )
        if result.returncode != 0:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                "ember.compile: the Mojo compiler rejected the formula. This is"
                f" a bug in ember.compile; the module is {source_file}.\n"
                + result.stderr.decode(errors="replace")[-4000:]
            )
        os.replace(partial, library_file)
    loader = importlib.machinery.ExtensionFileLoader(name, str(library_file))
    spec = importlib.util.spec_from_file_location(name, library_file, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# The compiled function
# --------------------------------------------------------------------------- #


class _Static:
    """An argument that is neither a tensor nor a number: the function is
    traced once for each of its values."""

    __slots__ = ("value",)

    def __init__(self, value) -> None:
        self.value = value

    def __eq__(self, other) -> bool:
        return isinstance(other, _Static) and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)


class CompiledFunction:
    """A function that `ember.compile` made: call it as the original."""

    def __init__(self, fn, name: str | None = None) -> None:
        self._fn = fn
        self._signature = inspect.signature(fn)
        self._positional = 0  # the argument count of a call without names
        # `out=` names the result array, unless the function has such an
        # argument itself.
        self._takes_out = "out" not in self._signature.parameters
        for p in self._signature.parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TypeError(
                    "ember.compile: the function must not take *args or **kwargs"
                )
            if p.kind is p.KEYWORD_ONLY:
                self._positional = -1
            elif self._positional >= 0:
                self._positional += 1
        self.name = name or getattr(fn, "__name__", "formula")
        self._traces: dict = {}
        self._modules: dict = {}
        functools.update_wrapper(self, fn)

    def __repr__(self) -> str:
        return f"<ember.compile of {self.name}>"

    # -- tracing ------------------------------------------------------------

    def _bind(self, args, kwargs):
        """The arguments in order, and what each is: "x" for a tensor, "s"
        for a number, else a `_Static`."""
        from . import _api

        if not kwargs and len(args) == self._positional:
            values = args
        else:
            bound = self._signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = list(bound.arguments.values())
        kinds = []
        has_tensor = False
        for v in values:
            if isinstance(v, _api.Tensor):
                has_tensor = True
                kinds.append("x")
            elif isinstance(v, (_api.Value, _api.Parameter)):
                kinds.append("x")
            elif isinstance(v, (bool, np.bool_, str, type(None))):
                kinds.append(_Static(v))
            elif isinstance(v, (numbers.Real, np.number)) or (
                isinstance(v, np.ndarray) and v.ndim == 0
            ):
                kinds.append("s")
            elif isinstance(v, (np.ndarray, list, tuple)):
                kinds.append("x")
            else:
                try:
                    hash(v)
                except TypeError:
                    raise TypeError(
                        f"ember.compile: cannot pass a {type(v).__name__} to"
                        f" {self.name}"
                    ) from None
                kinds.append(_Static(v))
        return values, tuple(kinds), has_tensor

    def _trace(self, kinds: tuple):
        """The expression of the function for arguments of these kinds, and
        the counts of its tensors and scalars."""
        if kinds in self._traces:
            return self._traces[kinds]
        tensors = scalars = 0
        symbols = []
        for kind in kinds:
            if kind == "x":
                symbols.append(_Sym(("x", tensors)))
                tensors += 1
            elif kind == "s":
                symbols.append(_Sym(("s", scalars)))
                scalars += 1
            else:
                symbols.append(kind.value)
        if tensors == 0:
            raise TypeError(
                f"ember.compile: {self.name} needs at least one array or Value"
            )
        result = self._fn(*symbols)
        limit = MAX_MULTI_ARGUMENTS if isinstance(result, tuple) else MAX_ARGUMENTS
        if tensors + scalars > limit:
            raise TypeError(
                f"ember.compile: {self.name} takes {tensors + scalars} arrays and"
                f" numbers; a formula takes at most {limit}"
            )
        if isinstance(result, tuple):
            if not 2 <= len(result) <= 4 or not all(
                isinstance(r, _Sym) for r in result
            ):
                raise TypeError(
                    "ember.compile: return a tuple of 2 to 4 formula expressions"
                )
            root = ("tuple", *(_num(r.n) for r in result))
        elif isinstance(result, _Sym):
            root = _num(result.n)
        else:
            raise TypeError(
                f"ember.compile: {self.name} must return one formula of its"
                f" arguments, not a {type(result).__name__}"
            )
        trace = (root, tensors, scalars)
        self._traces[kinds] = trace
        return trace

    def _module(self, kinds: tuple, bf16: bool):
        key = (kinds, bf16)
        if key not in self._modules:
            root, tensors, scalars = self._trace(kinds)
            operation = (
                _register_formula(_spark_collector[0], self.name)
                if _spark_collector
                else 0
            )
            self._modules[key] = _build(
                _source(root, tensors, scalars, bf16, operation)
            )
        return self._modules[key]

    def source(self, *args, **kwargs) -> str:
        """The Mojo module that these arguments compile to, as text."""
        _, kinds, has_tensor = self._bind(args, kwargs)
        root, tensors, scalars = self._trace(kinds)
        if has_tensor and root[0] != "tuple":
            raise TypeError("pass tape.input(tensor) for a single-output formula")
        return _source(root, tensors, scalars, False).replace("@NAME@", "formula")

    # -- calling ------------------------------------------------------------

    def _multi(self, kinds, tensors, scalars, out, count):
        from . import _api, _ext

        if any(isinstance(v, _api.Value) for v in tensors):
            raise TypeError("ember.compile: tuple formulas do not support tape Values")
        if out is not None and (not isinstance(out, tuple) or len(out) != count):
            raise ValueError(f"ember.compile: out must be a tuple of {count} outputs")
        resident = (_api.Tensor, _api.Parameter)
        if any(isinstance(v, resident) for v in tensors):
            if not all(isinstance(v, resident) for v in tensors):
                raise TypeError("ember.compile: cannot mix resident tensors and arrays")
            if (
                out is None
                or len(tensors) < count
                or any(v is not tensors[i] for i, v in enumerate(out))
            ):
                raise ValueError(
                    f"ember.compile: out must be the first {count} Tensor or Parameter inputs"
                )
            if len({id(v) for v in out}) != count:
                raise ValueError("ember.compile: outputs must not overlap")
            shape, device = tensors[0].shape, tensors[0].device
            for v in tensors:
                if v.dtype != "float32":
                    raise TypeError(
                        "ember.compile: resident tensors must have dtype float32"
                    )
                if v.shape != shape or v.device != device:
                    raise ValueError(
                        "ember.compile: tensors must share shape and device"
                    )
            if not math.prod(shape):
                return out
            module = self._module(kinds, False)
            context = 0 if device == "cpu" else _ext._formula_context()
            # Keep each native owner alive through the synchronous dispatch.
            # GPU graph retention is handled by the same Tensor path as map_.
            owners = [v._p if isinstance(v, _api.Parameter) else v._t for v in tensors]
            if any(type(o) not in (_ext.Parameter, _ext.Tensor) for o in owners):
                raise TypeError("ember.compile: invalid native tensor owner")
            addresses = tuple(owner._formula_address() for owner in owners)
            module.update(addresses, scalars, context)
            return out

        arrays = tuple(
            np.require(v, dtype=np.float32, requirements=["C", "A"]) for v in tensors
        )
        shape = arrays[0].shape
        if any(a.shape != shape for a in arrays):
            raise ValueError("ember.compile: arrays must share one shape")
        if out is None:
            out = tuple(np.empty(shape, dtype=np.float32) for _ in range(count))
        else:
            for i, dst in enumerate(out):
                if not (
                    isinstance(dst, np.ndarray)
                    and dst.dtype == np.float32
                    and dst.shape == shape
                    and dst.flags.c_contiguous
                    and dst.flags.aligned
                    and dst.flags.writeable
                ):
                    raise ValueError(
                        f"ember.compile: out must contain writeable C-contiguous "
                        f"float32 arrays of shape {shape}"
                    )
                if any(
                    dst is prior or np.shares_memory(dst, prior) for prior in out[:i]
                ):
                    raise ValueError("ember.compile: outputs must not overlap")
                if any(
                    np.shares_memory(dst, a) and dst.ctypes.data != a.ctypes.data
                    for a in arrays
                ):
                    raise ValueError("ember.compile: partial input/output overlap")
        if arrays[0].size:
            self._module(kinds, False).eager(arrays, scalars, out)
        return out

    def __call__(self, *args, **kwargs):
        from . import _api

        out = kwargs.pop("out", None) if self._takes_out else None
        values, kinds, has_tensor = self._bind(args, kwargs)
        tensors = [v for v, k in zip(values, kinds) if k == "x"]
        scalars = tuple(float(v) for v, k in zip(values, kinds) if k == "s")
        if not tensors:
            raise TypeError(
                f"ember.compile: {self.name} needs at least one array or Value"
            )
        root, _, _ = self._traces.get(kinds) or self._trace(kinds)
        if root[0] == "tuple":
            return self._multi(kinds, tensors, scalars, out, len(root) - 1)
        if has_tensor:
            raise TypeError(
                "an ember.Tensor runs on a tape: pass tape.input(tensor) to"
                " the compiled function, or tensor.numpy() for an array"
            )
        tape = next((v._tape for v in tensors if isinstance(v, _api.Value)), None)
        if tape is None and any(isinstance(v, _api.Parameter) for v in tensors):
            raise TypeError(
                f"ember.compile: {self.name} got a Parameter but no Value; pass"
                " tape.param(parameter)"
            )
        if tape is None:
            arrays = tuple(np.ascontiguousarray(v, dtype=np.float32) for v in tensors)
            shape = arrays[0].shape
            for a in arrays[1:]:
                if a.shape != shape:
                    raise ValueError(
                        f"ember.compile: {self.name} got arrays of shapes {shape}"
                        f" and {a.shape}; a formula does not broadcast"
                    )
            if out is None:
                out = np.empty(shape, dtype=np.float32)
            elif not (
                isinstance(out, np.ndarray)
                and out.dtype == np.float32
                and out.flags.c_contiguous
                and out.flags.writeable
                and out.shape == shape
            ):
                raise ValueError(
                    f"ember.compile: out must be a writeable C-contiguous float32"
                    f" array of shape {shape}"
                )
            if out.size:
                self._module(kinds, False).eager(arrays, scalars, out)
            return out
        if out is not None:
            raise TypeError(
                f"ember.compile: {self.name} got out= with a Value; on a tape the"
                " result is a new Value"
            )

        ids = []
        for v in tensors:
            if isinstance(v, _api.Value):
                tape._check(v)
            elif isinstance(v, _api.Parameter):
                v = tape.param(v)
            else:
                v = tape.input(v)
            ids.append(v._id)
        bf16 = tape.dtype == "bfloat16"
        module = self._module(kinds, bf16)
        id = module.record(tape._tape.address(), tuple(ids), scalars, self.name)
        return _api.Value(tape, id)


def compile(fn=None, *, name: str | None = None):
    """Compile an elementwise formula into one loop, or one GPU kernel.

    A formula written with operations on arrays or Values runs one pass over
    memory, and makes one temporary, for each operation. The compiled
    function runs one pass with no temporaries, and on a tape it is one node
    whose backward pass is one more pass for each input.

        >>> @ember.compile
        ... def gelu(x):
        ...     return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
        >>> y = gelu(array)            # a float32 array
        >>> v = gelu(layer(tape_value))  # a Value: recorded, with its gradient

    The function may use `+ - * / **`, comparisons, `&`, `|` and `~` between
    conditions, NumPy's `exp`, `log`, `log1p`, `sqrt`, `tanh`, `abs`,
    `maximum`, `minimum`, `where`, `clip`, `square` and `sign`, and
    `ember.relu`, `ember.sigmoid` and `ember.tanh`.

    For one result, arguments are arrays or Values of one shape (no broadcasting)
    and numbers, at most seven together. A number may change between calls
    without a new compilation. The derivative comes from the expression: no
    backward function is needed.

    On arrays the result is a new float32 array, or the array passed as
    `out=`, which may be one of the inputs. A new array of 64 MB costs more
    than the formula: its pages are mapped at the first write.

    A tuple of two to four expressions shares intermediate computations and
    supports up to twelve arrays and numbers together. On NumPy arrays the
    result is a tuple of float32 arrays, optionally supplied with `out=`.
    For a resident update, pass contiguous float32 Tensors or Parameters on
    one device and supply the first result-count tensor arguments as `out=`.
    Tuple formulas do not record gradients on a tape.

        >>> @ember.compile
        ... def momentum(p, velocity, grad, lr):
        ...     v = 0.9 * velocity + grad
        ...     return p - lr * v, v
        >>> momentum(p, v, p.grad_tensor(), 0.01, out=(p, v))

    The function runs once, with placeholders instead of data. Python `if`
    cannot branch on the values (use `np.where`), and a variable from outside
    the function is fixed at its value of the first call.

    The first call for a kind of arguments writes a Mojo module and compiles
    it, which takes a few seconds. The result is kept in
    `~/.cache/ember-mojo/compiled` (or `EMBER_COMPILE_CACHE`) and reused by
    later processes.

    Mojo code writes the formula as a function of SIMD vectors and passes it
    to `ember.ops.map` and `ember.autograd.map`, which this function drives.

    :param fn: Elementwise function. Omit it to use the decorator with options.
    :param name: Operation name on a tape. Defaults to the function name.
    :return: A decorator if ``fn`` is omitted. Otherwise a function with the
        arguments of ``fn``. Its ``source(*args)`` returns the
        Mojo module that a call with these arguments compiles.
    """
    if fn is None:
        return lambda f: CompiledFunction(f, name)
    return CompiledFunction(fn, name)
