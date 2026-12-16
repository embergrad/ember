"""2D convolution and max pooling on the tape.

Neither operation keeps more than its input for the backward pass. The
convolution builds its im2col matrix again, a chunk at a time, and max
pooling finds the position of each maximum again. PyTorch keeps 64-bit
indices for max pooling: twice the memory of a float32 output.
"""

from ember.autograd.tape import Tape, Value
from ember.tensor import Tensor, TensorLayout
from ember.ops.conv import (
    _conv2d_grads,
    _can_pool_relu,
    _pool_backward,
    channel_sums,
    conv2d as conv2d_eager,
    conv_geometry,
    max_pool2d as max_pool2d_eager,
    max_pool2d_backward,
)


def conv2d[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    weight: Value,
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Value:
    """2D convolution without a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return tape.record(
        "conv2d",
        [x, weight],
        conv2d_eager(tape[x], tape[weight], stride=stride, padding=padding),
        _conv2d_backward[dtype],
        int_attrs=[stride, padding],
        keeps=[x, weight],
    )


def conv2d[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    weight: Value,
    bias: Value,
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Value:
    """2D convolution with a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        bias: The bias, [out_channels].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return tape.record(
        "conv2d",
        [x, weight, bias],
        conv2d_eager(
            tape[x], tape[weight], tape[bias], stride=stride, padding=padding
        ),
        _conv2d_backward[dtype],
        int_attrs=[stride, padding],
        keeps=[x, weight],
    )


def _conv2d_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var weight = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    var g = conv_geometry(
        tape[x],
        tape[weight],
        tape.nodes[i].int_attrs[0],
        tape.nodes[i].int_attrs[1],
    )
    # All gradients in one pass over the batch. The weight gradient goes
    # straight into its buffer, as for `linear`. The bias gradient comes
    # from the same pass only when it can be overwritten or added to in the
    # same way as the weight's.
    var none = Tensor[dtype](TensorLayout([0]))
    var dw = none.copy()
    var db = none.copy()
    var add_to = False
    var want_w = tape.needs_grad(weight)
    if want_w:
        add_to = tape.has_grad(weight)
        dw = tape.grad_buffer(weight)
    var bias = Value(-1, 0)
    var want_b = False
    if len(tape.nodes[i].inputs) == 3:
        bias = tape.nodes[i].inputs[2]
        want_b = tape.needs_grad(bias)
    var fused_b = want_b and want_w and tape.has_grad(bias) == add_to
    if fused_b:
        db = tape.grad_buffer(bias)
    var want_x = tape.needs_grad(x)
    var dx = _conv2d_grads(
        tape.grad(y),
        tape[x],
        tape[weight],
        g,
        input_grad=want_x,
        dw=dw,
        db=db,
        accumulate=add_to,
    )
    if want_w:
        tape.set_has_grad(weight)
    if fused_b:
        tape.set_has_grad(bias)
    elif want_b:
        tape.accumulate(bias, channel_sums(tape.grad(y)))
    if want_x:
        tape.accumulate(x, dx^)


def max_pool2d[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, kernel: Int, stride: Int = 0
) raises -> Value:
    """Max pooling over square windows, as `torch.nn.functional.max_pool2d`
    without padding.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The output, [batch, channels, out_h, out_w].

    Raises:
        An error if the input does not fit.
    """
    var s = kernel if stride == 0 else stride
    return tape.record(
        "max_pool2d",
        [x],
        max_pool2d_eager(tape[x], kernel, s),
        _max_pool2d_backward[dtype],
        int_attrs=[kernel, s],
        keeps=[x],
    )


def _max_pool2d_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    # An adjacent producer runs next in reverse order. Every other
    # consumer already ran, so any other contribution is visible here.
    # A retained ReLU output needs the unmasked gradient itself.
    comptime if dtype == DType.bfloat16:
        if (
            i > 0
            and tape.nodes[i - 1]._builtin_relu
            and tape.nodes[i - 1].output == x
            and tape._freeable(x)
            and not tape.has_grad(x)
            and tape.nodes[i].int_attrs[0] == 2
            and tape.nodes[i].int_attrs[1] == 2
            and _can_pool_relu(tape[x])
        ):
            var source = tape.nodes[i - 1].inputs[0]
            tape.accumulate(
                source, _pool_backward[True](tape[x], tape.grad(y), 2, 2)
            )
            # The intermediate's gradient reached it but was consumed
            # immediately. No slot remains for the ReLU callback.
            tape._got_grad[x.id] = True
            return
    tape.accumulate(
        x,
        max_pool2d_backward(
            tape[x],
            tape.grad(y),
            tape.nodes[i].int_attrs[0],
            tape.nodes[i].int_attrs[1],
        ),
    )
