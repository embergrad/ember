"""ReLU on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu import activation
from ember.kernels.cpu.elementwise import binary_inplace_right, unary_inplace
from ember.ops.activation import relu as relu_eager, relu_ as relu_inplace


def relu[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """ReLU activation: max(0, x).

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The output, with the shape of `x`.

    Raises:
        An error if the tape already ran its backward pass.
    """
    var result = tape.record(
        "relu",
        [x],
        relu_eager(tape[x]),
        _relu_backward[dtype],
        keep_output=True,
    )
    if tape.needs_grad(result):
        tape.nodes[len(tape.nodes) - 1]._builtin_relu = True
    return result


def relu_[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """ReLU that overwrites its input, as `torch.relu_`.

    The output takes the memory of `x`, so the step holds one tensor
    instead of two. Use it after an operation whose output nothing else
    reads, such as a convolution. `x` is freed: reading it later gives an
    empty tensor, and an operation that uses it raises an error.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input: the output of an operation that no recorded backward
            function keeps.

    Returns:
        The output, with the shape of `x`.

    Raises:
        An error if `x` is an input, leaf or parameter, is kept or retained,
        is not contiguous, shares its memory with another tensor (e.g. the
        output of `reshape`), or if the backward pass already ran.
    """
    tape._check(x)
    if tape._backward_done:
        raise Error("relu_: the backward pass already ran; call reset()")
    if not tape._is_output[x.id]:
        raise Error(
            "relu_: ", tape.name(x), " is not the output of an operation"
        )
    if tape._retained[x.id] or tape._kept()[x.id]:
        raise Error(
            "relu_: a backward function or retain() keeps ", tape.name(x)
        )
    if not tape._values[x.id].is_contiguous():
        raise Error("relu_: ", tape.name(x), " is not contiguous")
    if not tape._values[x.id]._is_sole_owner():
        # A view, e.g. from `reshape`: overwriting it would change the value
        # it views, which a backward function may read.
        raise Error(
            "relu_: ", tape.name(x), " shares its memory with another tensor"
        )
    relu_inplace(tape._values[x.id])
    var y = tape._values[x.id].view()
    tape._free(x)
    var result = tape.record(
        "relu_", [x], y^, _relu_backward[dtype], keep_output=True
    )
    if tape.needs_grad(result):
        tape.nodes[len(tape.nodes) - 1]._builtin_relu = True
    return result


def _relu_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dx = tape.take_grad(y)
    if dx.device().is_gpu():
        dx = tape[y]._zip[activation.relu_grad[dtype, ...]](dx)
    else:
        binary_inplace_right[activation.relu_grad[dtype, ...]](
            dx.unsafe_ptr(), tape[y].unsafe_ptr(), dx.size
        )
    tape.accumulate(x, dx^)
