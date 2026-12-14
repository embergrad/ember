"""Addition on the tape, with a bias broadcast over rows."""

from ember.autograd.tape import Tape, Value
from ember.ops.reduce import sum_to_shape
from ember.ops.scale import add_rows


def _is_row_broadcast(a: List[Int], b: List[Int]) -> Bool:
    """Whether `b` is a row of the 2D shape `a`: [n] or [1, n]."""
    if len(a) != 2:
        return False
    var n = a[1]
    return (len(b) == 1 and b[0] == n) or (
        len(b) == 2 and b[0] == 1 and b[1] == n
    )


def add[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Elementwise sum a + b.

    Singleton axes and missing leading axes broadcast.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        a: The first operand.
        b: The second operand.

    Returns:
        The sum in the broadcast shape.

    Raises:
        An error if the shapes are not compatible.
    """
    ref sa = tape[a].layout.shape
    ref sb = tape[b].layout.shape
    if (
        sa != sb
        and _is_row_broadcast(sa, sb)
        and tape[a].is_contiguous()
        and tape[b].is_contiguous()
    ):
        return tape.record(
            "add", [a, b], add_rows(tape[a], tape[b]), _add_backward[dtype]
        )
    return tape.record("add", [a, b], tape[a] + tape[b], _add_backward[dtype])


def _add_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    if tape.needs_grad(b):
        if tape.shape(b) == tape.shape(y):
            tape.accumulate(b, tape.grad(y).copy())
        else:
            var db = sum_to_shape(tape.grad(y), tape.shape(b))
            tape.accumulate(b, db^)
    if tape.needs_grad(a):
        if tape.shape(a) == tape.shape(y):
            tape.accumulate(a, tape.take_grad(y))
        else:
            var da = sum_to_shape(tape.grad(y), tape.shape(a))
            tape.accumulate(a, da^)
