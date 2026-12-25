"""Absolute error on the tape."""

import std.math as math
from ember.autograd._loss import _elementwise_loss
from ember.autograd.tape import Tape, Value

comptime _F = DType.float32


def _value[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return math.abs(x - t)


def _dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    var r = x - t
    var zero = SIMD[_F, w](0)
    return r.gt(zero).select(
        SIMD[_F, w](1), r.lt(zero).select(SIMD[_F, w](-1), zero)
    )


def _dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return -_dx(x, t, option)


def l1_loss[
    d: DType, //
](
    mut tape: Tape[d],
    input: Value,
    target: Value,
    *,
    reduction: String = "mean",
) raises -> Value:
    """Compute absolute differences, with zero gradient at equality.

    Parameters:
        d: The tape element type, Float32 or BFloat16.

    Args:
        tape: The recording tape.
        input: Nonempty contiguous predictions.
        target: Contiguous values of the same shape on the same device.
        reduction: `none` for elementwise errors, `sum`, or `mean` over elements.

    Returns:
        A scalar or, for `none`, a value with the input shape.

    Raises:
        An error for invalid inputs or reduction.
    """
    return _elementwise_loss[_value, _dx, _dt, opposite=True](
        tape, "l1_loss", input, target, reduction
    )
