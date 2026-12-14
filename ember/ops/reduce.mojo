"""Reductions over all or selected axes."""

from std.sys import has_accelerator

from ember.tensor import Tensor
from ember.tensor._shape import _Reduction
from ember.ops._axis import (
    _SUM,
    _MEAN,
    _MAX,
    _MIN,
    _VAR,
    _STD,
    _ARGMAX,
    _forward,
)
from ember.tensor._gpu import gpu_context
import ember.kernels.cpu.reduce as cpu_reduce
import ember.kernels.gpu.reduce as gpu_reduce


def _contiguous[dtype: DType](x: Tensor[dtype], name: String) raises:
    if not x.is_contiguous():
        raise Error(name, ": the tensor ", x.layout, " is not contiguous")


def _sum_all[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """The sum of all elements, accumulated in Float64.

    Parameters:
        dtype: The element type.

    Args:
        x: The tensor, contiguous.

    Returns:
        A 0-dimensional tensor on the device of `x`.

    Raises:
        An error if `x` is not contiguous.
    """
    _contiguous(x, "sum")
    var device = x.device()
    if x.size == 0:
        return Tensor[dtype].zeros(List[Int](), device)
    if device.is_cpu():
        return Tensor[dtype].scalar(
            Scalar[dtype](cpu_reduce.sum_all(x.unsafe_ptr(), x.size))
        )
    var result = Tensor[dtype].uninitialized(List[Int](), device)
    comptime if has_accelerator():
        gpu_reduce.sum_all(
            gpu_context(device), result._gpu_ptr(), x._gpu_ptr(), x.size
        )
    return result^


def sum_rows[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """The sum over the rows of a matrix: out[j] = sum over i of x[i, j].

    This is the gradient of a bias that was added to each row.

    Parameters:
        dtype: The element type.

    Args:
        x: The matrix, [rows, cols], contiguous.

    Returns:
        A [cols] tensor on the device of `x`.

    Raises:
        An error if `x` is not a contiguous matrix.
    """
    if x.rank() != 2:
        raise Error("sum_rows: the tensor ", x.layout, " is not 2D")
    _contiguous(x, "sum_rows")
    var rows = x.layout.shape[0]
    var cols = x.layout.shape[1]
    var device = x.device()
    if x.size == 0:
        return Tensor[dtype].zeros([cols], device)
    var result = Tensor[dtype].uninitialized([cols], device)
    if device.is_cpu():
        cpu_reduce.sum_rows(result.unsafe_ptr(), x.unsafe_ptr(), rows, cols)
        return result^
    comptime if has_accelerator():
        gpu_reduce.sum_rows(
            gpu_context(device),
            result._gpu_ptr(),
            x._gpu_ptr(),
            rows,
            cols,
        )
    return result^


def _reduce[
    dtype: DType
](
    x: Tensor[dtype], op: Int, dims: List[Int], keepdim: Bool, correction: Int
) raises -> Tensor[dtype]:
    var plan = _Reduction(x.shape(), dims, keepdim)
    if len(plan.axes) == x.rank() and (op == _SUM or op == _MEAN):
        if op == _MEAN and x.size == 0:
            raise Error("mean: expected a non-empty tensor")
        var data = x.contiguous()
        var total = _sum_all(data)
        if op == _MEAN:
            total = total * Scalar[dtype](1.0 / Float64(x.size))
        return total.view(plan.result)
    if (
        op == _SUM
        and x.rank() == 2
        and len(plan.axes) == 1
        and plan.axes[0] == 0
        and x.is_contiguous()
    ):
        return sum_rows(x).view(plan.result)
    return _forward[dtype](x, plan, op, correction)


def _indices[
    dtype: DType
](x: Tensor[dtype], dims: List[Int], keepdim: Bool) raises -> Tensor[
    DType.int32
]:
    if len(dims) > 1:
        raise Error("argmax expects one dimension or a flattened input")
    var plan = _Reduction(x.shape(), dims, keepdim)
    return _forward[DType.int32](x, plan, _ARGMAX, 0)


def sum[
    dtype: DType, //
](
    x: Tensor[dtype], dims: List[Int] = [], keepdim: Bool = False
) raises -> Tensor[dtype]:
    """Compute the sum over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced sum on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _SUM, dims, keepdim, 0)


def sum[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, keepdim: Bool = False) raises -> Tensor[dtype]:
    """Compute the sum over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced sum on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _SUM, [dim], keepdim, 0)


def mean[
    dtype: DType, //
](
    x: Tensor[dtype], dims: List[Int] = [], keepdim: Bool = False
) raises -> Tensor[dtype]:
    """Compute the arithmetic mean over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced arithmetic mean on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MEAN, dims, keepdim, 0)


def mean[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, keepdim: Bool = False) raises -> Tensor[dtype]:
    """Compute the arithmetic mean over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced arithmetic mean on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MEAN, [dim], keepdim, 0)


def max[
    dtype: DType, //
](
    x: Tensor[dtype], dims: List[Int] = [], keepdim: Bool = False
) raises -> Tensor[dtype]:
    """Compute the maximum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced maximum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MAX, dims, keepdim, 0)


def max[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, keepdim: Bool = False) raises -> Tensor[dtype]:
    """Compute the maximum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced maximum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MAX, [dim], keepdim, 0)


def min[
    dtype: DType, //
](
    x: Tensor[dtype], dims: List[Int] = [], keepdim: Bool = False
) raises -> Tensor[dtype]:
    """Compute the minimum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced minimum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MIN, dims, keepdim, 0)


def min[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, keepdim: Bool = False) raises -> Tensor[dtype]:
    """Compute the minimum value over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced minimum value on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _MIN, [dim], keepdim, 0)


def variance[
    dtype: DType, //
](
    x: Tensor[dtype],
    dims: List[Int] = [],
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Tensor[dtype]:
    """Compute the variance over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced variance on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _VAR, dims, keepdim, correction)


def variance[
    dtype: DType, //
](
    x: Tensor[dtype], dim: Int, keepdim: Bool = False, correction: Int = 1
) raises -> Tensor[dtype]:
    """Compute the variance over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced variance on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _VAR, [dim], keepdim, correction)


def stddev[
    dtype: DType, //
](
    x: Tensor[dtype],
    dims: List[Int] = [],
    keepdim: Bool = False,
    correction: Int = 1,
) raises -> Tensor[dtype]:
    """Compute the standard deviation over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: Distinct axes, or an empty list for all dimensions.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced standard deviation on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _STD, dims, keepdim, correction)


def stddev[
    dtype: DType, //
](
    x: Tensor[dtype], dim: Int, keepdim: Bool = False, correction: Int = 1
) raises -> Tensor[dtype]:
    """Compute the standard deviation over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.
        correction: Subtract this from the sample count.

    Returns:
        The reduced standard deviation on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _reduce(x, _STD, [dim], keepdim, correction)


def argmax[
    dtype: DType, //
](
    x: Tensor[dtype], dims: List[Int] = [], keepdim: Bool = False
) raises -> Tensor[DType.int32]:
    """Compute the first maximum index over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dims: One axis or an empty list to flatten.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced first maximum index on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _indices(x, dims, keepdim)


def argmax[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, keepdim: Bool = False) raises -> Tensor[
    DType.int32
]:
    """Compute the first maximum index over selected axes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input.
        dim: Axis, counting negative indices from the end.
        keepdim: Retain reduced axes with extent one.

    Returns:
        The reduced first maximum index on the input device.

    Raises:
        An error for an invalid axis or undefined reduction.
    """
    return _indices(x, [dim], keepdim)


def sum_to_shape[
    dtype: DType
](x: Tensor[dtype], shape: List[Int]) raises -> Tensor[dtype]:
    """Sum broadcast dimensions to recover the original input shape.

    Parameters:
        dtype: The gradient element type.

    Args:
        x: A gradient in the broadcast shape.
        shape: The operand shape before expansion.

    Returns:
        A gradient with the requested shape, sharing storage if unchanged.

    Raises:
        An error if the requested shape cannot broadcast to the input.
    """
    var lead = x.rank() - len(shape)
    if lead < 0:
        raise Error("sum_to_shape: cannot add axes")
    var axes = List[Int]()
    for i in range(x.rank()):
        if i < lead:
            axes.append(i)
        elif shape[i - lead] != x.shape()[i]:
            if shape[i - lead] != 1:
                raise Error("sum_to_shape: incompatible shapes")
            axes.append(i)
    if len(axes) == 0:
        return x.view()
    return sum(x, axes).view(shape)
