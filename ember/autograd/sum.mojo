"""Sum and mean of all elements on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_all
from ember.ops.reduce import sum as sum_on_device
from ember.ops.scale import full_by
from ember.tensor import Tensor


def sum[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """The sum of all elements.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The sum, a tensor of shape [].

    Raises:
        An error if the tape already ran its backward pass.
    """
    if not tape[x].is_contiguous():
        raise Error("sum: expected a contiguous tensor")
    if tape[x].device().is_gpu():
        return tape.record(
            "sum",
            [x],
            sum_on_device(tape[x]),
            _sum_backward[dtype],
            attrs=[1.0],
            takes_uniform=True,
        )
    var total = sum_all(tape[x].unsafe_ptr(), tape[x].size)
    return tape.record(
        "sum",
        [x],
        Tensor[dtype].scalar(Scalar[dtype](total)),
        _sum_backward[dtype],
        attrs=[1.0],
        takes_uniform=True,
    )


def mean[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """The mean of all elements.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The mean, a tensor of shape [].

    Raises:
        An error if the tape already ran its backward pass.
    """
    if not tape[x].is_contiguous() or tape[x].size == 0:
        raise Error("mean: expected a non-empty contiguous tensor")
    var scale = 1.0 / Float64(tape[x].size)
    if tape[x].device().is_gpu():
        var total = sum_on_device(tape[x])
        return tape.record(
            "mean",
            [x],
            total * Scalar[dtype](scale),
            _sum_backward[dtype],
            attrs=[scale],
            takes_uniform=True,
        )
    var total = sum_all(tape[x].unsafe_ptr(), tape[x].size)
    return tape.record(
        "mean",
        [x],
        Tensor[dtype].scalar(Scalar[dtype](total * scale)),
        _sum_backward[dtype],
        attrs=[scale],
        takes_uniform=True,
    )


def _sum_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    """Every element gets the output gradient times the scale in attrs[0].

    Where the host knows the output gradient (it is the loss, or in host
    memory), the input gets that one number and no tensor of equal
    elements: see `Tape.accumulate_uniform`. A gradient on a GPU that is
    not the loss's stays there, and `full_by` writes the tensor."""
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var scale = tape.nodes[i].attrs[0]
    var known = tape.host_grad(y)
    if known:
        tape.accumulate_uniform(x, known.value() * scale)
        return
    tape.accumulate(x, full_by(tape.shape(x).copy(), tape.grad(y), scale))
