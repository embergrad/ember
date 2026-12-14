"""Addition on the tape, with a bias broadcast over rows."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_rows
from ember.ops.reduce import sum_rows as sum_rows_on_device
from ember.ops.scale import add_rows
from ember.tensor import Tensor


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

    The shapes must be equal, or `a` is 2D [m, n] and `b` is a row of shape
    [n] or [1, n]. Then `b` is added to each row of `a`, as for a bias.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        a: The first operand.
        b: The second operand.

    Returns:
        The sum, with the shape of `a`.

    Raises:
        An error if the shapes are not compatible.
    """
    ref sa = tape[a].layout.shape
    ref sb = tape[b].layout.shape
    if sa == sb:
        return tape.record(
            "add", [a, b], tape[a] + tape[b], _add_backward[dtype]
        )
    if not _is_row_broadcast(sa, sb):
        raise Error(
            "add: shapes ",
            tape[a].layout,
            " and ",
            tape[b].layout,
            " are not equal, and the second is not a row of the first",
        )
    tape[a]._check_elementwise()
    tape[b]._check_elementwise()
    if tape[a].device() != tape[b].device():
        raise Error("add: tensors on different devices")
    return tape.record(
        "add", [a, b], add_rows(tape[a], tape[b]), _add_backward[dtype]
    )


def _add_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    if tape.needs_grad(b):
        if tape.shape(b) == tape.shape(y):
            tape.accumulate(b, tape.grad(y).copy())
        else:
            # The forward pass added b to each row: sum the rows.
            if tape.grad(y).device().is_gpu():
                var sums = sum_rows_on_device(tape.grad(y))
                tape.accumulate(b, sums.view(tape.shape(b).copy()))
                tape.accumulate(a, tape.take_grad(y))
                return
            var db = Tensor[dtype].uninitialized(tape.shape(b))
            ref dy = tape.grad(y)
            sum_rows(
                db.unsafe_ptr(),
                dy.unsafe_ptr(),
                dy.layout.shape[0],
                dy.layout.shape[1],
            )
            tape.accumulate(b, db^)
    tape.accumulate(a, tape.take_grad(y))
