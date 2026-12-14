"""Reductions: the sum of all elements, and the sum of the rows of a
matrix. Both run on the device of their input."""

from std.sys import has_accelerator

from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context
import ember.kernels.cpu.reduce as cpu_reduce
import ember.kernels.gpu.reduce as gpu_reduce


def _contiguous[dtype: DType](x: Tensor[dtype], name: String) raises:
    if not x.is_contiguous():
        raise Error(name, ": the tensor ", x.layout, " is not contiguous")


def sum[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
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
