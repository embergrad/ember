"""Whole-tensor and axis reductions on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_all
from ember.ops.reduce import _sum_all as sum_on_device
from ember.ops.scale import full_by
from ember.tensor import Tensor
from ember.tensor._shape import _Reduction
from ember.ops._axis import _SUM, _MEAN, _MAX, _MIN, _VAR, _STD, _backward
from ember.ops.reduce import _reduce


def _all_sum[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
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
    var data = tape[x].contiguous()
    if tape[x].device().is_gpu():
        return tape.record(
            "sum",
            [x],
            sum_on_device(data),
            _sum_backward[dtype],
            attrs=[1.0],
            takes_uniform=True,
        )
    var total = sum_all(data.unsafe_ptr(), tape[x].size)
    return tape.record(
        "sum",
        [x],
        Tensor[dtype].scalar(Scalar[dtype](total)),
        _sum_backward[dtype],
        attrs=[1.0],
        takes_uniform=True,
    )


def _all_mean[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value) raises -> Value:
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
    var data = tape[x].contiguous()
    if data.size == 0:
        raise Error("mean: expected a non-empty tensor")
    var scale = 1.0 / Float64(tape[x].size)
    if tape[x].device().is_gpu():
        var total = sum_on_device(data)
        return tape.record(
            "mean",
            [x],
            total * Scalar[dtype](scale),
            _sum_backward[dtype],
            attrs=[scale],
            takes_uniform=True,
        )
    var total = sum_all(data.unsafe_ptr(), tape[x].size)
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


def _record[
    dtype: DType
](
    mut tape: Tape[dtype],
    x: Value,
    name: String,
    op: Int,
    dims: List[Int],
    keepdim: Bool,
    correction: Int,
) raises -> Value:
    if len(dims) == 0 and not keepdim:
        if op == _SUM:
            return _all_sum(tape, x)
        if op == _MEAN:
            return _all_mean(tape, x)
    var y = _reduce(tape[x], op, dims, keepdim, correction)
    var keeps = List[Value]()
    if op != _SUM and op != _MEAN:
        keeps.append(x)
    return tape.record(
        name,
        [x],
        y^,
        _axes_backward[dtype],
        int_attrs=dims.copy(),
        attrs=[Float64(op), Float64(correction)],
        keeps=keeps^,
    )


def _axes_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    ref node = tape.nodes[i]
    var x = node.inputs[0]
    var y = node.output
    var op = Int(node.attrs[0])
    var correction = Int(node.attrs[1])
    var plan = _Reduction(tape.shape(x), node.int_attrs, True)
    if op == _SUM or op == _MEAN:
        var dy = tape.take_grad(y)
        if op == _MEAN:
            dy = dy * Scalar[dtype](1.0 / Float64(plan.width))
        var dx = dy.view(plan.result).broadcast_to(tape.shape(x))
        tape.accumulate(x, dx^)
    else:
        var dx = _backward(tape[x], tape.grad(y), plan, op, correction)
        tape.accumulate(x, dx^)


def sum[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dims: List[Int] = [], keepdim: Bool = False
) raises -> Value:
    """Compute the sum over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced sum on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "sum", _SUM, dims, keepdim, 0)


def sum[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, keepdim: Bool = False
) raises -> Value:
    """Compute the sum over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced sum on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "sum", _SUM, [dim], keepdim, 0)


def mean[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dims: List[Int] = [], keepdim: Bool = False
) raises -> Value:
    """Compute the arithmetic mean over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced arithmetic mean on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "mean", _MEAN, dims, keepdim, 0)


def mean[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, keepdim: Bool = False
) raises -> Value:
    """Compute the arithmetic mean over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced arithmetic mean on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "mean", _MEAN, [dim], keepdim, 0)


def max[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dims: List[Int] = [], keepdim: Bool = False
) raises -> Value:
    """Compute the maximum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced maximum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "max", _MAX, dims, keepdim, 0)


def max[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, keepdim: Bool = False
) raises -> Value:
    """Compute the maximum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced maximum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "max", _MAX, [dim], keepdim, 0)


def min[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dims: List[Int] = [], keepdim: Bool = False
) raises -> Value:
    """Compute the minimum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced minimum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "min", _MIN, dims, keepdim, 0)


def min[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, keepdim: Bool = False
) raises -> Value:
    """Compute the minimum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced minimum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "min", _MIN, [dim], keepdim, 0)


def variance[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    dims: List[Int] = [],
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Value:
    """Compute the variance over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced variance on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "variance", _VAR, dims, keepdim, correction)


def variance[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    dim: Int,
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Value:
    """Compute the variance over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced variance on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "variance", _VAR, [dim], keepdim, correction)


def stddev[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    dims: List[Int] = [],
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Value:
    """Compute the standard deviation over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced standard deviation on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "stddev", _STD, dims, keepdim, correction)


def stddev[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    dim: Int,
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Value:
    """Compute the standard deviation over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced standard deviation on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _record(tape, x, "stddev", _STD, [dim], keepdim, correction)
