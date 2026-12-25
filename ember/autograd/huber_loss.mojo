"""Huber loss on the tape."""

import std.math as math
from ember.autograd._loss import _elementwise_loss
from ember.autograd.tape import Tape, Value

comptime _F = DType.float32


def _value[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], delta: SIMD[_F, w]) -> SIMD[_F, w]:
    var a = math.abs(x - t)
    return a.lt(delta).select(0.5 * a * a, delta * (a - 0.5 * delta))


def _dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], delta: SIMD[_F, w]) -> SIMD[_F, w]:
    var r = x - t
    return r.lt(-delta).select(-delta, r.gt(delta).select(delta, r))


def _dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], delta: SIMD[_F, w]) -> SIMD[_F, w]:
    return -_dx(x, t, delta)


def _check_delta(name: String, delta: Float64) raises:
    var limit = Float32(delta)
    if not (limit > 0 and math.isfinite(limit)):
        raise Error(name, ": delta must be finite and positive in Float32")


def huber_loss[
    d: DType, //
](
    mut tape: Tape[d],
    input: Value,
    target: Value,
    *,
    reduction: String = "mean",
    delta: Float64 = 1.0,
) raises -> Value:
    """Compute half the squared error up to `delta`, then grow linearly.

    Parameters:
        d: The tape element type, Float32 or BFloat16.

    Args:
        tape: The recording tape.
        input: Nonempty contiguous predictions.
        target: Contiguous values of the same shape on the same device.
        reduction: `none` for elementwise errors, `sum`, or `mean` over elements.
        delta: Maximum absolute slope. Must be finite and positive in Float32.

    Returns:
        A scalar or, for `none`, a value with the input shape.

    Raises:
        An error for invalid inputs, reduction or delta.
    """
    _check_delta("huber_loss", delta)
    return _elementwise_loss[_value, _dx, _dt, opposite=True](
        tape, "huber_loss", input, target, reduction, delta
    )
