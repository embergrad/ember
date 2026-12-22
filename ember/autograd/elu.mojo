"""Exponential linear units on the tape."""

from ember.autograd._activation import _record_activation
from ember.autograd.tape import Tape, Value
from ember.ops.elu import _check_elu, _elu


def elu[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, *, alpha: Float64 = 1.0) raises -> Value:
    """Record ELU with slope `alpha` at zero and NaN at NaN.

    PyTorch 2.15 can return either NaN or 1 for the slope at NaN,
    depending on the device and vector lane.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        x: The input, including strided views.
        alpha: Scale for nonpositive inputs, finite in Float32.

    Returns:
        A value with the shape and device of `x`.

    Raises:
        An error for an invalid scale, dtype, tape or input.
    """
    _check_elu(alpha)
    return _record_activation[1, _elu[False, ...], _elu[True, ...]](
        tape, "elu", x, [alpha]
    )
