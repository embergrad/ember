"""Storage-sharing broadcast views on a tape."""

from ember.autograd.tape import Tape, Value
from ember.ops.reduce import sum_to_shape


def _backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dx = sum_to_shape(tape.grad(y), tape.shape(x))
    tape.accumulate(x, dx^)


def expand[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, shape: List[Int]) raises -> Value:
    """Share storage and sum repeated gradients during backward.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        shape: Target dimensions as for `Tensor.expand`.

    Returns:
        The broadcast view on the tape.

    Raises:
        An error if the requested shape is not compatible.
    """
    var y = tape[x].expand(shape)
    return tape.record("expand", [x], y^, _backward[dtype])


def broadcast_to[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, shape: List[Int]) raises -> Value:
    """Share storage and sum repeated gradients during backward.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        shape: Target dimensions as for `Tensor.broadcast_to`.

    Returns:
        The broadcast view on the tape.

    Raises:
        An error if the requested shape is not compatible.
    """
    var y = tape[x].broadcast_to(shape)
    return tape.record("broadcast_to", [x], y^, _backward[dtype])
