"""The linear map y = x Wᵀ + b on the tape."""

from ember.autograd.add import _is_row_broadcast
from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.elementwise import add, binary, binary_inplace
from ember.kernels.cpu.reduce import sum_rows
from ember.ops.reduce import sum_rows as sum_rows_on_device
from ember.ops.scale import add_rows_
from ember.ops.matmul import matmul, matmul_nt, matmul_tn_into
from ember.tensor import Tensor


def linear[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, weight: Value) raises -> Value:
    """The linear map y = x Wᵀ, without a bias.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, shape [batch, in_features].
        weight: The weight, shape [out_features, in_features].

    Returns:
        The output, shape [batch, out_features].

    Raises:
        An error if the shapes do not match.
    """
    return tape.record(
        "linear",
        [x, weight],
        matmul_nt(tape[x], tape[weight]),
        _linear_backward[dtype],
        keeps=[x, weight],
    )


def linear[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, weight: Value, bias: Value) raises -> Value:
    """The linear map y = x Wᵀ + b, as `torch.nn.functional.linear`.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, shape [batch, in_features].
        weight: The weight, shape [out_features, in_features].
        bias: The bias, shape [out_features] or [1, out_features].

    Returns:
        The output, shape [batch, out_features].

    Raises:
        An error if the shapes do not match.
    """
    if tape[weight].rank() != 2 or tape[x].rank() != 2:
        raise Error("linear: expected a matrix input and weight")
    if tape[bias].device() != tape[x].device():
        raise Error(
            "linear: input on ",
            tape[x].device(),
            " and bias on ",
            tape[bias].device(),
        )
    if not tape[bias].is_contiguous():
        raise Error("linear: bias must be contiguous")
    if not _is_row_broadcast(
        [tape[x].layout.shape[0], tape[weight].layout.shape[0]],
        tape[bias].layout.shape,
    ):
        raise Error(
            "linear: bias shape ",
            tape[bias].layout,
            " does not match the weight ",
            tape[weight].layout,
        )
    var y = matmul_nt(tape[x], tape[weight])
    if y.device().is_gpu():
        add_rows_(y, tape[bias])
    else:
        var cols = y.layout.shape[1]
        for i in range(y.layout.shape[0]):
            var row = y.unsafe_ptr().unsafe_offset(i * cols)
            binary_inplace[add[dtype, ...]](row, tape[bias].unsafe_ptr(), cols)
    return tape.record(
        "linear",
        [x, weight, bias],
        y^,
        _linear_backward[dtype],
        keeps=[x, weight],
    )


def _linear_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var weight = tape.nodes[i].inputs[1]
    var has_bias = len(tape.nodes[i].inputs) == 3
    var y = tape.nodes[i].output
    # dx = dy W, dW = dyᵀ x, db = the sum of the rows of dy.
    if tape.needs_grad(x):
        tape.accumulate(x, matmul(tape.grad(y), tape[weight]))
    if tape.needs_grad(weight):
        # Straight into the gradient buffer: for a parameter, that is the
        # layer's own buffer, so the large weight gradient is not copied.
        var add_to = tape.has_grad(weight)
        var dw = tape.grad_buffer(weight)
        matmul_tn_into(dw, tape.grad(y), tape[x], accumulate=add_to)
        tape.set_has_grad(weight)
    if has_bias:
        var bias = tape.nodes[i].inputs[2]
        if tape.needs_grad(bias) and tape.grad(y).device().is_gpu():
            var sums = sum_rows_on_device(tape.grad(y))
            tape.accumulate(bias, sums.view(tape.shape(bias).copy()))
        elif tape.needs_grad(bias):
            var db = Tensor[dtype].uninitialized(tape.shape(bias))
            ref dy = tape.grad(y)
            sum_rows(
                db.unsafe_ptr(),
                dy.unsafe_ptr(),
                dy.layout.shape[0],
                dy.layout.shape[1],
            )
            tape.accumulate(bias, db^)
