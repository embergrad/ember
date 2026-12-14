"""Formulas on the tape, with their derivatives.

`map` records a formula of one to three values as one operation. The
forward pass is `ember.ops.map`: one loop, or one GPU kernel. The backward
pass needs the derivative of the formula with respect to each value, as a
formula of the same values, and multiplies it by the gradient of the output
in one more pass per value that needs a gradient.

For a parameter the pass writes directly into the layer's gradient buffer.
It can also add to an existing gradient when the tape owns it exclusively.
Shared gradients still go through `Tape.accumulate`.
"""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.elementwise import MAP_VALUES, Values, ValuesFn
from ember.ops.map import (
    Formula1,
    Formula2,
    Formula3,
    _pack1,
    _pack2,
    _pack3,
    _run,
)
from ember.ops.map import map as map_eager
from ember.tensor import Tensor


def map[
    dtype: DType, //, f: Formula1[dtype], df: Formula1[dtype]
](mut tape: Tape[dtype], x: Value, name: String = "map") raises -> Value:
    """Apply `f` to each element in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `df(x)`, also in one pass.
    Nothing checks that `df` is the derivative of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        df: Its derivative with respect to x, as a function of x.

    Args:
        tape: The tape.
        x: The input.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `x`.

    Raises:
        An error if the tape already ran its backward pass, or if `x` is
        not contiguous.
    """
    tape[x]._check_elementwise()
    return tape.record(
        name,
        [x],
        map_eager[f](tape[x]),
        _backward1[dtype, df],
        keeps=[x],
        takes_uniform=True,
    )


def map[
    dtype: DType,
    //,
    f: Formula2[dtype],
    da: Formula2[dtype],
    db: Formula2[dtype],
](
    mut tape: Tape[dtype], a: Value, b: Value, name: String = "map"
) raises -> Value:
    """Apply `f` to each pair of elements in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `da(a, b)` for `a` and by
    `db(a, b)` for `b`, one pass for each that needs a gradient. Nothing
    checks that they are the derivatives of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        da: Its derivative with respect to a, as a function of a and b.
        db: Its derivative with respect to b.

    Args:
        tape: The tape.
        a: The first input.
        b: The second input, with the shape of `a`.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `a`.

    Raises:
        An error if the tape already ran its backward pass, if the shapes
        differ, or if an input is not contiguous.
    """
    tape[a]._check_elementwise()
    tape[b]._check_elementwise()
    return tape.record(
        name,
        [a, b],
        map_eager[f](tape[a], tape[b]),
        _backward2[dtype, da, db],
        keeps=[a, b],
        takes_uniform=True,
    )


def map[
    dtype: DType,
    //,
    f: Formula3[dtype],
    da: Formula3[dtype],
    db: Formula3[dtype],
    dc: Formula3[dtype],
](
    mut tape: Tape[dtype],
    a: Value,
    b: Value,
    c: Value,
    name: String = "map",
) raises -> Value:
    """Apply `f` to each triple of elements in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `da(a, b, c)` for `a`, and
    by `db` and `dc` for the others, one pass for each that needs a
    gradient. Nothing checks that they are the derivatives of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        da: Its derivative with respect to a, as a function of a, b and c.
        db: Its derivative with respect to b.
        dc: Its derivative with respect to c.

    Args:
        tape: The tape.
        a: The first input.
        b: The second input, with the shape of `a`.
        c: The third input, with the shape of `a`.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `a`.

    Raises:
        An error if the tape already ran its backward pass, if the shapes
        differ, or if an input is not contiguous.
    """
    tape[a]._check_elementwise()
    tape[b]._check_elementwise()
    tape[c]._check_elementwise()
    return tape.record(
        name,
        [a, b, c],
        map_eager[f](tape[a], tape[b], tape[c]),
        _backward3[dtype, da, db, dc],
        keeps=[a, b, c],
        takes_uniform=True,
    )


@always_inline
def _times[
    dtype: DType, k: Int, d: ValuesFn[dtype], adds: Bool, w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    """The gradient that a formula of `k` inputs gives one of them: the
    gradient of the output, value `k`, times the derivative `d` of the
    inputs, values 0 to `k - 1`. With `adds`, value `k + 1` is the
    gradient that the input has so far, and the result is their sum."""
    var product = values[k] * d[w](values)
    comptime if adds:
        return values[k + 1] + product
    else:
        return product


def _give[
    dtype: DType, //, k: Int, d: ValuesFn[dtype]
](mut tape: Tape[dtype], i: Int, j: Int) raises:
    """Give input `j` of node `i`, a formula of `k` inputs, its gradient: the
    gradient of the output times `d`, in one pass.

    The gradient of the output is a tensor or, below a `sum` or a `mean`,
    one number (`Tape.uniform_grad`), which the pass takes as a scalar and
    does not read from memory.

    The pass writes where the gradient of the input lives, when the tape
    has such a place (`Tape.grad_in_place`): the gradient buffer of a
    parameter, or a gradient that the input already has. It overwrites a
    buffer without a gradient and adds to one with a gradient, as the
    built-in operations do for the weight of a layer. Else the result is a
    new tensor, which becomes the gradient of the input without a copy.
    """
    var v = tape.nodes[i].inputs[j]
    if not tape.needs_grad(v):
        return
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var addresses = SIMD[DType.int64, MAP_VALUES](0)
    var constants = SIMD[dtype, MAP_VALUES](0)
    comptime for m in range(k):
        addresses[m] = Int64(Int(tape[tape.nodes[i].inputs[m]]._gpu_ptr()))
    var one = tape.uniform_grad(y)
    var dense = True
    if one:
        constants[k] = Scalar[dtype](one.value())
    else:
        dense = tape.grad(y).is_contiguous()
        addresses[k] = Int64(Int(tape.grad(y)._gpu_ptr()))
    var direct = dense and tape.grad_in_place(v)
    var result: Tensor[dtype]
    if direct:
        result = tape.grad_buffer(v)
    elif k == 1 and not one:
        # A unary formula has no further use for the output gradient.
        # take_grad makes a contiguous copy if it cannot be reused.
        result = tape.take_grad(y)
        addresses[k] = Int64(Int(result._gpu_ptr()))
    else:
        if not dense:
            raise Error(
                "map: the gradient ", tape.grad(y).layout, " is not contiguous"
            )
        result = Tensor[dtype].uninitialized(tape.shape(x), tape[x].device())

    var dst = Int(result._gpu_ptr())
    if direct and tape.has_grad(v):
        addresses[k + 1] = Int64(dst)
        if one:
            _run[k + 2, 1 << k, _times[dtype, k, d, True, ...]](
                tape[x], dst, addresses, constants
            )
        else:
            _run[k + 2, 0, _times[dtype, k, d, True, ...]](
                tape[x], dst, addresses, constants
            )
    elif one:
        _run[k + 1, 1 << k, _times[dtype, k, d, False, ...]](
            tape[x], dst, addresses, constants
        )
    else:
        _run[k + 1, 0, _times[dtype, k, d, False, ...]](
            tape[x], dst, addresses, constants
        )
    if direct:
        tape.set_has_grad(v)
    else:
        tape.accumulate(v, result^)


def _backward1[
    dtype: DType, df: Formula1[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    _give[1, _pack1[dtype, df, ...]](tape, i, 0)


def _backward2[
    dtype: DType, da: Formula2[dtype], db: Formula2[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    _give[2, _pack2[dtype, da, ...]](tape, i, 0)
    _give[2, _pack2[dtype, db, ...]](tape, i, 1)


def _backward3[
    dtype: DType, da: Formula3[dtype], db: Formula3[dtype], dc: Formula3[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    _give[3, _pack3[dtype, da, ...]](tape, i, 0)
    _give[3, _pack3[dtype, db, ...]](tape, i, 1)
    _give[3, _pack3[dtype, dc, ...]](tape, i, 2)
