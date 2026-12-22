"""Leaky rectified linear units on the tape."""

from ember.autograd._activation import _record_activation
from ember.autograd.tape import Tape, Value
from ember.ops._activation import _F
from ember.ops.leaky_relu import _check_leaky_relu, _leaky_relu


def _dx[w: Int](x: SIMD[_F, w], slope: SIMD[_F, w]) -> SIMD[_F, w]:
    return x.gt(0).select(SIMD[_F, w](1), slope)


def leaky_relu[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, *, negative_slope: Float64 = 0.01
) raises -> Value:
    """Record LeakyReLU, using `negative_slope` at zero as well.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        x: The input, including strided views.
        negative_slope: Multiplier for nonpositive inputs, finite in Float32.

    Returns:
        A value with the shape and device of `x`.

    Raises:
        An error for an invalid slope, dtype, tape or input.
    """
    _check_leaky_relu(negative_slope)
    return _record_activation[1, _leaky_relu, _dx](
        tape, "leaky_relu", x, [negative_slope]
    )
