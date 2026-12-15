"""Elementwise derivatives with broadcast-aware accumulation."""
from ember.tensor import Tensor
from ember.autograd.tape import Tape, Value
from ember.ops.reduce import sum_to_shape
import ember.ops.math_ops as math
from ember.ops.map import map


def _give[d: DType](mut t: Tape[d], v: Value, var g: Tensor[d]) raises:
    if g.shape() != t.shape(v):
        g = sum_to_shape(g, t.shape(v))
    t.accumulate(v, g^)


def _clip_grad[
    d: DType, w: Int
](x: SIMD[d, w], dy: SIMD[d, w], lo: SIMD[d, w], hi: SIMD[d, w]) -> SIMD[d, w]:
    return (x.ge(lo) & x.le(hi)).select(dy, SIMD[d, w](0))


def _unary_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var x = t.nodes[i].inputs[0]
    var y = t.nodes[i].output
    var name = t.nodes[i].name
    var g = t.grad(y).view()
    if name == "neg":
        t.accumulate(x, math.neg(g))
    elif name == "exp":
        t.accumulate(x, g * t[y])
    elif name == "log":
        t.accumulate(x, g / t[x])
    elif name == "sqrt":
        t.accumulate(x, g / (t[y] * Scalar[d](2)))
    elif name == "abs":
        t.accumulate(x, g * t[x]._map[math._unary[d, 4, ...]]())
    else:
        var dx = map[_clip_grad[d, ...]](
            t[x], g, t.nodes[i].attrs[0], t.nodes[i].attrs[1]
        )
        t.accumulate(x, dx^)


def _pow_base[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return b.eq(SIMD[d, w](0)).select(SIMD[d, w](0), b * (a ** (b - 1)))


def _binary_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var a = t.nodes[i].inputs[0]
    var b = t.nodes[i].inputs[1]
    var y = t.nodes[i].output
    var name = t.nodes[i].name
    var g = t.grad(y).view()
    if name == "sub":
        if t.needs_grad(b):
            _give(t, b, math.neg(g))
        if t.needs_grad(a):
            _give(t, a, t.take_grad(y))
    elif name == "div":
        if t.needs_grad(a):
            _give(t, a, g / t[b])
        if t.needs_grad(b):
            _give(t, b, math.neg(g * t[y] / t[b]))
    else:
        if t.needs_grad(a):
            _give(t, a, g * t[a]._zip[_pow_base[d, ...]](t[b]))
        if t.needs_grad(b):
            var db = t[y] * math.log(t[a])
            var zero = math._scalar(db, 0)
            var positive = math.gt(t[b], zero)
            var masked = math.where(
                positive, math.where(math.equal(t[a], zero), zero, db), db
            )
            _give(t, b, g * masked)


def _where_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var a = t.nodes[i].inputs[0]
    var b = t.nodes[i].inputs[1]
    var m = t.nodes[i].keeps[0]
    var g = t.grad(t.nodes[i].output).view()
    if t.needs_grad(a):
        _give(t, a, map[math._pick[d, ...]](t[m], g, Float64(0)))
    if t.needs_grad(b):
        _give(t, b, map[math._pick[d, ...]](t[m], Float64(0), g))


def neg[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Apply elementwise neg on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record("neg", [x], math.neg(tape[x]), _unary_grad[dtype])


def exp[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Apply elementwise exp on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "exp", [x], math.exp(tape[x]), _unary_grad[dtype], keep_output=True
    )


def log[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Apply elementwise log on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "log", [x], math.log(tape[x]), _unary_grad[dtype], keeps=[x]
    )


def abs[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Apply elementwise abs on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "abs", [x], math.abs(tape[x]), _unary_grad[dtype], keeps=[x]
    )


def sqrt[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Apply elementwise sqrt on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "sqrt", [x], math.sqrt(tape[x]), _unary_grad[dtype], keep_output=True
    )


def clamp[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, lo: Float64, hi: Float64) raises -> Value:
    """Apply elementwise clamp on the tape.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        lo: Inclusive lower bound.
        hi: Inclusive upper bound.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "clamp",
        [x],
        math.clamp(tape[x], lo, hi),
        _unary_grad[dtype],
        keeps=[x],
        attrs=[lo, hi],
    )


def sub[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Compute a - b with broadcasting.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record("sub", [a, b], tape[a] - tape[b], _binary_grad[dtype])


def div[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Compute a / b with broadcasting.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "div",
        [a, b],
        tape[a] / tape[b],
        _binary_grad[dtype],
        keeps=[b],
        keep_output=True,
    )


def pow[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Compute a ** b with broadcasting.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "pow",
        [a, b],
        tape[a] ** tape[b],
        _binary_grad[dtype],
        keeps=[a, b],
        keep_output=True,
    )


def scalar[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, value: Float64) raises -> Value:
    """Create a scalar constant on the device of the input.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        value: Fill value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var data = math._scalar(tape[x], value)
    return tape.input(data^)


def where[
    dtype: DType, //
](
    mut tape: Tape[dtype], mask: Tensor[DType.bool], a: Value, b: Value
) raises -> Value:
    """Select values and route gradients to the selected branches.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        mask: Boolean condition.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var condition = math._condition(mask, tape[a], tape[b])
    var y = map[math._pick[dtype, ...]](
        condition,
        tape[a].broadcast_to(condition.shape()),
        tape[b].broadcast_to(condition.shape()),
    )
    var m = tape.input(condition^)
    return tape.record("where", [a, b], y^, _where_grad[dtype], keeps=[m])


def masked_fill[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, mask: Tensor[DType.bool], value: Float64
) raises -> Value:
    """Replace masked values and suppress their gradients.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        mask: Boolean condition.
        value: Fill value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return where(tape, mask, scalar(tape, x, value), x)
