"""A formula over the elements of tensors, in one pass.

An expression of tensor operations runs one loop for each operation: as
`y = a * b + c`, one loop writes `a * b` to a temporary tensor and a second
loop reads it again. `map` takes the formula as a function of SIMD vectors
and compiles it into the loop, so each input is read once and the output
is written once, with no temporary tensors. On a GPU the formula becomes
one kernel.

```mojo
from ember.ops import map

comptime F32 = DType.float32


def step[
    w: Int
](p: SIMD[F32, w], g: SIMD[F32, w], lr: SIMD[F32, w]) -> SIMD[F32, w]:
    return p - lr * g


var updated = map[step](params, grads, learning_rate)
```

A formula takes one to eight values. The first is a tensor; each of the
others is a tensor of the same shape on the same device, or a scalar: a
`Scalar` of the element type or a `Float64`, which the formula gets in
every lane of a vector. A number that is known when the program is
compiled can also be written in the formula itself.

The formula must work for every vector width `w`: the CPU loop uses the
SIMD width of the machine and width 1 for the last elements, and a GPU
thread uses 4 elements of float32. It may call other such functions, as the
formulas in `ember.kernels.cpu.activation` (`tanh`, `sigmoid`, `relu`). It
is a compile-time parameter, so it cannot read variables of the caller: a
value that is only known at run time is passed as a scalar.

Every count of values runs the same loop (`formula` in
`ember.kernels.cpu.elementwise`) and the same GPU kernel; the `map` and
`map_` functions below differ only in how many values they pass on.

A formula can also have two or three results. It returns them as a tuple,
and `map_` writes them into its first two or three tensors, in one pass:

```mojo
def momentum_step[
    w: Int
](
    p: SIMD[F32, w],
    velocity: SIMD[F32, w],
    g: SIMD[F32, w],
    lr: SIMD[F32, w],
    momentum: SIMD[F32, w],
) -> Tuple[SIMD[F32, w], SIMD[F32, w]]:
    var v2 = momentum * velocity + g
    return (p - lr * v2, v2)


map_[momentum_step](params, velocity, grads, learning_rate, 0.9)
```

Such a formula takes up to 12 values. Each step of the loop loads all its
values before it stores a result, so a result can use the old elements of
every output. The outputs must not share memory. The loop is `formulas` in
`ember.kernels.cpu.elementwise`, and the functions come from
`scripts/gen_map_outputs.py`.
"""

from std.collections import Array
from std.sys import has_accelerator, size_of

from ember.kernels.cpu.elementwise import (
    MAP_SLOTS,
    MAP_VALUES,
    OutputsFn,
    Values,
    ValuesFn,
)
from ember.kernels.cpu.elementwise import formula as cpu_formula
from ember.kernels.cpu.elementwise import formulas as cpu_formulas
import ember.kernels.gpu.elementwise as gpu_elementwise
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context

comptime _Addresses = SIMD[DType.int64, MAP_VALUES]
"""Where the tensors of a formula start, by value; 0 for a scalar."""

comptime _Slots = SIMD[DType.int64, MAP_SLOTS]
"""The addresses of a formula with several outputs, by value."""

comptime _is_scalar[T: AnyType, dtype: DType] = (0 if T == Tensor[dtype] else 1)
"""1 if a value of type `T` is a scalar, 0 if it is a tensor."""

comptime Formula1[dtype: DType] = def[w: Int](SIMD[dtype, w]) thin -> SIMD[
    dtype, w
]
"""A formula of one value, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula2[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of two values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula3[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of three values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula4[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of four values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula5[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of five values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula6[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of six values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula7[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of seven values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula8[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of eight values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""


@always_inline
def _pack1[
    dtype: DType, f: Formula1[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0])


@always_inline
def _pack2[
    dtype: DType, f: Formula2[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1])


@always_inline
def _pack3[
    dtype: DType, f: Formula3[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2])


@always_inline
def _pack4[
    dtype: DType, f: Formula4[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2], values[3])


@always_inline
def _pack5[
    dtype: DType, f: Formula5[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2], values[3], values[4])


@always_inline
def _pack6[
    dtype: DType, f: Formula6[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0], values[1], values[2], values[3], values[4], values[5]
    )


@always_inline
def _pack7[
    dtype: DType, f: Formula7[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
    )


@always_inline
def _pack8[
    dtype: DType, f: Formula8[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
    )


def _first[
    dtype: DType
](name: StringLiteral, a: Tensor[dtype]) raises -> _Addresses:
    """The addresses of a formula whose first value is `a`."""
    if not a.is_contiguous():
        raise Error(name, ": the tensor ", a.layout, " is not contiguous")
    var addresses = _Addresses(0)
    addresses[0] = Int64(Int(a._gpu_ptr()))
    return addresses


def _value[
    dtype: DType, T: AnyType
](name: StringLiteral, a: Tensor[dtype], value: T) raises -> Tuple[
    Int64, Scalar[dtype]
]:
    """One value of a formula as (address, scalar): the address of a tensor
    like `a` and 0, or 0 and a scalar."""
    comptime if T == Tensor[dtype]:
        ref t = rebind[Tensor[dtype]](value)
        if not t.is_contiguous():
            raise Error(name, ": the tensor ", t.layout, " is not contiguous")
        if t.layout.shape != a.layout.shape:
            raise Error(
                name, ": shapes ", a.layout, " and ", t.layout, " differ"
            )
        if t.device() != a.device():
            raise Error(
                name,
                ": tensors on ",
                a.device(),
                " and ",
                t.device(),
                ": move one with .to() first",
            )
        return (Int64(Int(t._gpu_ptr())), Scalar[dtype](0))
    elif T == Scalar[dtype]:
        return (Int64(0), rebind[Scalar[dtype]](value))
    elif T == Float64:
        return (Int64(0), Scalar[dtype](rebind[Float64](value)))
    else:
        comptime assert False, (
            "map: each value after the first is a Tensor of the element"
            " type, a Scalar of that type or a Float64"
        )


def _add[
    dtype: DType, T: AnyType
](
    name: StringLiteral,
    a: Tensor[dtype],
    j: Int,
    value: T,
    mut addresses: _Addresses,
    mut constants: SIMD[dtype, MAP_VALUES],
) raises:
    """Record value j of a formula: a tensor like `a`, or a scalar."""
    var pair = _value(name, a, value)
    addresses[j] = pair[0]
    constants[j] = pair[1]


def _add_slot[
    dtype: DType, T: AnyType
](
    name: StringLiteral,
    a: Tensor[dtype],
    j: Int,
    value: T,
    mut addresses: _Slots,
    mut constants: SIMD[dtype, MAP_SLOTS],
) raises:
    """`_add` for a formula with several outputs."""
    var pair = _value(name, a, value)
    addresses[j] = pair[0]
    constants[j] = pair[1]


def _run[
    dtype: DType, //, n: Int, scalars: Int, f: ValuesFn[dtype]
](
    a: Tensor[dtype],
    dst: Int,
    addresses: _Addresses,
    constants: SIMD[dtype, MAP_VALUES],
) raises:
    """Run the formula over the elements, on the device of `a`, into the
    memory at `dst`."""
    var out_ = MutPointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=dst)
    if a.device().is_cpu():
        cpu_formula[n, scalars, f](out_, addresses, constants, a.size)
        return
    comptime if has_accelerator():
        gpu_elementwise.formula[n, scalars, f](
            gpu_context(a.device()), out_, addresses, constants, a.size
        )
    else:
        raise Error("map: Ember was compiled without GPU support")


def _first_output[
    dtype: DType
](name: StringLiteral, a: Tensor[dtype]) raises -> _Slots:
    """The addresses of a formula with several outputs, of which `a` is the
    first."""
    if not a.is_contiguous():
        raise Error(name, ": the tensor ", a.layout, " is not contiguous")
    var addresses = _Slots(0)
    addresses[0] = Int64(Int(a._gpu_ptr()))
    return addresses


def _add_output[
    dtype: DType
](
    name: StringLiteral,
    a: Tensor[dtype],
    k: Int,
    t: Tensor[dtype],
    mut addresses: _Slots,
) raises:
    """Record output k of a formula: a tensor like `a` that shares no
    memory with the outputs before it."""
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_slot(name, a, k, t, addresses, constants)
    var bytes = a.size * size_of[dtype]()
    for j in range(k):
        var distance = Int(addresses[k]) - Int(addresses[j])
        if distance < bytes and -distance < bytes:
            raise Error(
                name, ": outputs ", j + 1, " and ", k + 1, " share memory"
            )


def _run_outputs[
    dtype: DType,
    //,
    n: Int,
    outs: Int,
    scalars: Int,
    f: OutputsFn[dtype, n, outs],
](
    a: Tensor[dtype], addresses: _Slots, constants: SIMD[dtype, MAP_SLOTS]
) raises:
    """Run a formula with `outs` results over the elements, on the device
    of `a`, into the first `outs` tensors."""
    if a.device().is_cpu():
        cpu_formulas[n, outs, scalars, f](addresses, constants, a.size)
        return
    comptime if has_accelerator():
        gpu_elementwise.formulas[n, outs, scalars, f](
            gpu_context(a.device()), addresses, constants, a.size
        )
    else:
        raise Error("map_: Ember was compiled without GPU support")


def map[
    dtype: DType, //, f: Formula1[dtype]
](a: Tensor[dtype]) raises -> Tensor[dtype]:
    """Apply `f` to each element of `a`, in one pass.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[1, 0, _pack1[dtype, f, ...]](
        a, Int(result._gpu_ptr()), addresses, constants
    )
    return result^


def map[
    dtype: DType, B: AnyType, //, f: Formula2[dtype]
](a: Tensor[dtype], b: B) raises -> Tensor[dtype]:
    """Apply `f` to each element of `a` and `b`, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[2, _is_scalar[B, dtype] << 1, _pack2[dtype, f, ...]](
        a, Int(result._gpu_ptr()), addresses, constants
    )
    return result^


def map[
    dtype: DType, B: AnyType, C: AnyType, //, f: Formula3[dtype]
](a: Tensor[dtype], b: B, c: C) raises -> Tensor[dtype]:
    """Apply `f` to each element of the three values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        3,
        _is_scalar[B, dtype] << 1 | _is_scalar[C, dtype] << 2,
        _pack3[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType, B: AnyType, C: AnyType, D: AnyType, //, f: Formula4[dtype]
](a: Tensor[dtype], b: B, c: C, d: D) raises -> Tensor[dtype]:
    """Apply `f` to each element of the four values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        4,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3,
        _pack4[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    //,
    f: Formula5[dtype],
](a: Tensor[dtype], b: B, c: C, d: D, e: E) raises -> Tensor[dtype]:
    """Apply `f` to each element of the five values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        5,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4,
        _pack5[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    //,
    f: Formula6[dtype],
](a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G) raises -> Tensor[dtype]:
    """Apply `f` to each element of the six values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        6,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: Formula7[dtype],
](
    a: Tensor[dtype],
    b: B,
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
) raises -> Tensor[
    dtype
]:
    """Apply `f` to each element of the seven values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    _add("map", a, 6, h, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        7,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: Formula8[dtype],
](
    a: Tensor[dtype],
    b: B,
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
) raises -> Tensor[
    dtype
]:
    """Apply `f` to each element of the eight values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    _add("map", a, 6, h, addresses, constants)
    _add("map", a, 7, i, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        8,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map_[dtype: DType, //, f: Formula1[dtype]](mut a: Tensor[dtype]) raises:
    """In place: a = f(a) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.

    Raises:
        An error if a tensor is not contiguous.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _run[1, 0, _pack1[dtype, f, ...]](
        a, Int(a._gpu_ptr()), addresses, constants
    )


def map_[
    dtype: DType, B: AnyType, //, f: Formula2[dtype]
](mut a: Tensor[dtype], b: B) raises:
    """In place: a = f(a, b) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _run[2, _is_scalar[B, dtype] << 1, _pack2[dtype, f, ...]](
        a, Int(a._gpu_ptr()), addresses, constants
    )


def map_[
    dtype: DType, B: AnyType, C: AnyType, //, f: Formula3[dtype]
](mut a: Tensor[dtype], b: B, c: C) raises:
    """In place: a = f(a, b, c) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _run[
        3,
        _is_scalar[B, dtype] << 1 | _is_scalar[C, dtype] << 2,
        _pack3[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType, B: AnyType, C: AnyType, D: AnyType, //, f: Formula4[dtype]
](mut a: Tensor[dtype], b: B, c: C, d: D) raises:
    """In place: a = f(a, b, c, d) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _run[
        4,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3,
        _pack4[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    //,
    f: Formula5[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E) raises:
    """In place: a = f(a, b, c, d, e) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _run[
        5,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4,
        _pack5[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    //,
    f: Formula6[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G) raises:
    """In place: a = f(a, b, c, d, e, g) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _run[
        6,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: Formula7[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G, h: H,) raises:
    """In place: a = f(a, ..., h) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _add("map_", a, 6, h, addresses, constants)
    _run[
        7,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: Formula8[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G, h: H, i: I,) raises:
    """In place: a = f(a, ..., i) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _add("map_", a, 6, h, addresses, constants)
    _add("map_", a, 7, i, addresses, constants)
    _run[
        8,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


# The `map_` functions with two and three results, for up to 12 values. A
# script writes them, because Mojo 1.2 cannot express them as one function.
# --- Generated by scripts/gen_map_outputs.py: do not edit. ---

comptime _Formula2to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w]
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack2to2[
    dtype: DType, f: _Formula2to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 2]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](values[0], values[1])
    return [r[0], r[1]]


def map_[
    dtype: DType, //, f: _Formula2to2[dtype]
](mut a: Tensor[dtype], mut b: Tensor[dtype]) raises:
    """In place, in one pass: (a, b) = f(a, b) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _run_outputs[2, 2, 0, _pack2to2[dtype, f, ...]](a, addresses, constants)


comptime _Formula3to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack3to2[
    dtype: DType, f: _Formula3to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 3]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](values[0], values[1], values[2])
    return [r[0], r[1]]


def map_[
    dtype: DType, C: AnyType, //, f: _Formula3to2[dtype]
](mut a: Tensor[dtype], mut b: Tensor[dtype], c: C) raises:
    """In place, in one pass: (a, b) = f(a, b, c) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _run_outputs[3, 2, _is_scalar[C, dtype] << 2, _pack3to2[dtype, f, ...]](
        a, addresses, constants
    )


comptime _Formula4to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack4to2[
    dtype: DType, f: _Formula4to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 4]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](values[0], values[1], values[2], values[3])
    return [r[0], r[1]]


def map_[
    dtype: DType, C: AnyType, D: AnyType, //, f: _Formula4to2[dtype]
](mut a: Tensor[dtype], mut b: Tensor[dtype], c: C, d: D) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _run_outputs[
        4,
        2,
        _is_scalar[C, dtype] << 2 | _is_scalar[D, dtype] << 3,
        _pack4to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula5to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack5to2[
    dtype: DType, f: _Formula5to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 5]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](values[0], values[1], values[2], values[3], values[4])
    return [r[0], r[1]]


def map_[
    dtype: DType, C: AnyType, D: AnyType, E: AnyType, //, f: _Formula5to2[dtype]
](mut a: Tensor[dtype], mut b: Tensor[dtype], c: C, d: D, e: E) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _run_outputs[
        5,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4,
        _pack5to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula6to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack6to2[
    dtype: DType, f: _Formula6to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 6]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0], values[1], values[2], values[3], values[4], values[5]
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    //,
    f: _Formula6to2[dtype],
](mut a: Tensor[dtype], mut b: Tensor[dtype], c: C, d: D, e: E, g: G) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _run_outputs[
        6,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula7to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack7to2[
    dtype: DType, f: _Formula7to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 7]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: _Formula7to2[dtype],
](
    mut a: Tensor[dtype], mut b: Tensor[dtype], c: C, d: D, e: E, g: G, h: H
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _run_outputs[
        7,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula8to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack8to2[
    dtype: DType, f: _Formula8to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 8]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: _Formula8to2[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h, i) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _run_outputs[
        8,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula9to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack9to2[
    dtype: DType, f: _Formula9to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 9]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    //,
    f: _Formula9to2[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h, i, j) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _run_outputs[
        9,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8,
        _pack9to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula10to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack10to2[
    dtype: DType, f: _Formula10to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 10]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    //,
    f: _Formula10to2[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h, i, j, k) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _run_outputs[
        10,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9,
        _pack10to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula11to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack11to2[
    dtype: DType, f: _Formula11to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 11]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    L: AnyType,
    //,
    f: _Formula11to2[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    l: L,
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h, i, j, k, l) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        L: The type of `l`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.
        l: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _add_slot("map_", a, 10, l, addresses, constants)
    _run_outputs[
        11,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9
        | _is_scalar[L, dtype] << 10,
        _pack11to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula12to2[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack12to2[
    dtype: DType, f: _Formula12to2[dtype], w: Int
](values: Array[SIMD[dtype, w], 12]) -> Array[SIMD[dtype, w], 2]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
        values[11],
    )
    return [r[0], r[1]]


def map_[
    dtype: DType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    L: AnyType,
    M: AnyType,
    //,
    f: _Formula12to2[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    l: L,
    m: M,
) raises:
    """In place, in one pass: (a, b) = f(a, b, c, d, e, g, h, i, j, k, l, m) for each
    element. The formula has two results.

    Parameters:
        dtype: The element type.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        L: The type of `l`.
        M: The type of `m`.
        f: The formula. It returns a tuple of two vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.
        l: A tensor like `a`, or a scalar.
        m: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_slot("map_", a, 2, c, addresses, constants)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _add_slot("map_", a, 10, l, addresses, constants)
    _add_slot("map_", a, 11, m, addresses, constants)
    _run_outputs[
        12,
        2,
        _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9
        | _is_scalar[L, dtype] << 10
        | _is_scalar[M, dtype] << 11,
        _pack12to2[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula3to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack3to3[
    dtype: DType, f: _Formula3to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 3]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](values[0], values[1], values[2])
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType, //, f: _Formula3to3[dtype]
](mut a: Tensor[dtype], mut b: Tensor[dtype], mut c: Tensor[dtype]) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _run_outputs[3, 3, 0, _pack3to3[dtype, f, ...]](a, addresses, constants)


comptime _Formula4to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack4to3[
    dtype: DType, f: _Formula4to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 4]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](values[0], values[1], values[2], values[3])
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType, D: AnyType, //, f: _Formula4to3[dtype]
](
    mut a: Tensor[dtype], mut b: Tensor[dtype], mut c: Tensor[dtype], d: D
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _run_outputs[4, 3, _is_scalar[D, dtype] << 3, _pack4to3[dtype, f, ...]](
        a, addresses, constants
    )


comptime _Formula5to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack5to3[
    dtype: DType, f: _Formula5to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 5]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](values[0], values[1], values[2], values[3], values[4])
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType, D: AnyType, E: AnyType, //, f: _Formula5to3[dtype]
](
    mut a: Tensor[dtype], mut b: Tensor[dtype], mut c: Tensor[dtype], d: D, e: E
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _run_outputs[
        5,
        3,
        _is_scalar[D, dtype] << 3 | _is_scalar[E, dtype] << 4,
        _pack5to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula6to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack6to3[
    dtype: DType, f: _Formula6to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 6]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0], values[1], values[2], values[3], values[4], values[5]
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType, D: AnyType, E: AnyType, G: AnyType, //, f: _Formula6to3[dtype]
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _run_outputs[
        6,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula7to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack7to3[
    dtype: DType, f: _Formula7to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 7]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: _Formula7to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _run_outputs[
        7,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula8to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack8to3[
    dtype: DType, f: _Formula8to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 8]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: _Formula8to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h, i) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _run_outputs[
        8,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula9to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack9to3[
    dtype: DType, f: _Formula9to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 9]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    //,
    f: _Formula9to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h, i, j) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _run_outputs[
        9,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8,
        _pack9to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula10to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack10to3[
    dtype: DType, f: _Formula10to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 10]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    //,
    f: _Formula10to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h, i, j, k) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _run_outputs[
        10,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9,
        _pack10to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula11to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack11to3[
    dtype: DType, f: _Formula11to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 11]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    L: AnyType,
    //,
    f: _Formula11to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    l: L,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h, i, j, k, l) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        L: The type of `l`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.
        l: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _add_slot("map_", a, 10, l, addresses, constants)
    _run_outputs[
        11,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9
        | _is_scalar[L, dtype] << 10,
        _pack11to3[dtype, f, ...],
    ](a, addresses, constants)


comptime _Formula12to3[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> Tuple[SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]]


@always_inline
def _pack12to3[
    dtype: DType, f: _Formula12to3[dtype], w: Int
](values: Array[SIMD[dtype, w], 12]) -> Array[SIMD[dtype, w], 3]:
    var r = f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
        values[11],
    )
    return [r[0], r[1], r[2]]


def map_[
    dtype: DType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
    K: AnyType,
    L: AnyType,
    M: AnyType,
    //,
    f: _Formula12to3[dtype],
](
    mut a: Tensor[dtype],
    mut b: Tensor[dtype],
    mut c: Tensor[dtype],
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    l: L,
    m: M,
) raises:
    """In place, in one pass: (a, b, c) = f(a, b, c, d, e, g, h, i, j, k, l, m) for each
    element. The formula has three results.

    Parameters:
        dtype: The element type.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        J: The type of `j`.
        K: The type of `k`.
        L: The type of `l`.
        M: The type of `m`.
        f: The formula. It returns a tuple of three vectors, for SIMD
            vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the first output.
        b: A tensor like `a`, and the second output.
        c: A tensor like `a`, and the third output.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.
        j: A tensor like `a`, or a scalar.
        k: A tensor like `a`, or a scalar.
        l: A tensor like `a`, or a scalar.
        m: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, if the shapes or the
        devices of the tensors differ, or if two outputs share memory.
    """
    var addresses = _first_output("map_", a)
    var constants = SIMD[dtype, MAP_SLOTS](0)
    _add_output("map_", a, 1, b, addresses)
    _add_output("map_", a, 2, c, addresses)
    _add_slot("map_", a, 3, d, addresses, constants)
    _add_slot("map_", a, 4, e, addresses, constants)
    _add_slot("map_", a, 5, g, addresses, constants)
    _add_slot("map_", a, 6, h, addresses, constants)
    _add_slot("map_", a, 7, i, addresses, constants)
    _add_slot("map_", a, 8, j, addresses, constants)
    _add_slot("map_", a, 9, k, addresses, constants)
    _add_slot("map_", a, 10, l, addresses, constants)
    _add_slot("map_", a, 11, m, addresses, constants)
    _run_outputs[
        12,
        3,
        _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7
        | _is_scalar[J, dtype] << 8
        | _is_scalar[K, dtype] << 9
        | _is_scalar[L, dtype] << 10
        | _is_scalar[M, dtype] << 11,
        _pack12to3[dtype, f, ...],
    ](a, addresses, constants)


# --- End of the generated functions. ---
