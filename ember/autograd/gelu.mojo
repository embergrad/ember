"""Gaussian error linear units on the tape."""

from ember.autograd._activation import _record_activation
from ember.autograd.tape import Tape, Value
from ember.ops.gelu import _check_gelu, _gelu


def gelu[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, *, approximate: String = "none") raises -> Value:
    """Record GELU and differentiate the selected formula.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        x: The input, including strided views.
        approximate: `none` for exact GELU or `tanh` for the cubic approximation.

    Returns:
        A value with the shape and device of `x`.

    Raises:
        An error for an invalid mode, dtype, tape or input.
    """
    _check_gelu(approximate)
    if approximate == "tanh":
        return _record_activation[
            0, _gelu[True, False, ...], _gelu[True, True, ...]
        ](tape, "gelu", x)
    return _record_activation[
        0, _gelu[False, False, ...], _gelu[False, True, ...]
    ](tape, "gelu", x)
