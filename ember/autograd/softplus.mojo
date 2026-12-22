"""Softplus on the tape."""

from ember.autograd._activation import _record_activation
from ember.autograd.tape import Tape, Value
from ember.ops.softplus import _check_softplus, _softplus


def softplus[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    *,
    beta: Float64 = 1.0,
    threshold: Float64 = 20.0,
) raises -> Value:
    """Record Softplus with slope `sigmoid(beta * x)` up to and including the threshold.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        x: The input, including strided views.
        beta: Positive scale, finite in Float32.
        threshold: Use the identity above this finite Float32 scaled input.

    Returns:
        A value with the shape and device of `x`.

    Raises:
        An error for invalid options, dtype, tape or input.
    """
    _check_softplus(beta, threshold)
    return _record_activation[2, _softplus[False, ...], _softplus[True, ...]](
        tape, "softplus", x, [beta, threshold]
    )
