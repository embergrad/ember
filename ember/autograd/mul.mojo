"""Elementwise multiplication on the tape."""

from ember.autograd.tape import Tape, Value
from ember.ops.reduce import sum_to_shape


def mul[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Elementwise product a * b. Singleton and missing leading axes broadcast.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        a: The first operand.
        b: The second operand.

    Returns:
        The product, in the broadcast shape.

    Raises:
        An error if the shapes cannot broadcast.
    """
    var dense = (
        tape[a].device().is_gpu()
        and tape[a].is_contiguous()
        and tape[b].is_contiguous()
        and tape.shape(a) == tape.shape(b)
    )
    return tape.record(
        "mul",
        [a, b],
        tape[a] * tape[b],
        _mul_backward[dtype],
        keeps=[a, b],
        takes_uniform=dense,
    )


def _mul_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    var uniform = tape.uniform_grad(y)
    if uniform:
        # Match the rounding of the dense seed without filling it. Retained
        # products still get their gradient tensor at the end of backward.
        var scale = Scalar[dtype](uniform[])
        if tape.needs_grad(a):
            tape.accumulate(a, tape[b] * scale)
        if tape.needs_grad(b):
            tape.accumulate(b, tape[a] * scale)
        return
    if tape.needs_grad(a):
        var da = tape.grad(y) * tape[b]
        if tape.shape(a) != tape.shape(y):
            da = sum_to_shape(da, tape.shape(a))
        tape.accumulate(a, da^)
    if tape.needs_grad(b):
        var db = tape.grad(y) * tape[a]
        if tape.shape(b) != tape.shape(y):
            db = sum_to_shape(db, tape.shape(b))
        tape.accumulate(b, db^)
