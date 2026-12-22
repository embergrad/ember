"""Sigmoid linear units on the tape."""

from ember.autograd._activation import _record_activation
from ember.autograd.tape import Tape, Value
from ember.ops.silu import _silu


def silu[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Record SiLU and differentiate it using the saved input.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        x: The input, including strided views.

    Returns:
        A value with the shape and device of `x`.

    Raises:
        An error for an invalid dtype, tape or input.
    """
    return _record_activation[0, _silu[False, ...], _silu[True, ...]](
        tape, "silu", x
    )
