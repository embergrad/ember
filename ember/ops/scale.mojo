"""Bias rows and scaling by a one-element tensor, on the tensors' device.

The backward functions of the tape use them: a loss gradient is a
one-element tensor on the device of the loss, so scaling by it on the GPU
does not wait for its value.
"""

from std.sys import has_accelerator

from ember.kernels.cpu.elementwise import add, binary, binary_inplace
import ember.kernels.gpu.train as gpu_train
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context


def _same_device[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype], name: String) raises:
    if a.device() != b.device():
        raise Error(
            name, ": device mismatch between ", a.device(), " and ", b.device()
        )


def add_rows[
    dtype: DType
](a: Tensor[dtype], row: Tensor[dtype]) raises -> Tensor[dtype]:
    """Add `row` to each row of a matrix, as a bias: a[i, j] + row[j].

    Parameters:
        dtype: The element type.

    Args:
        a: The matrix, [rows, cols], contiguous.
        row: `cols` contiguous elements, on the device of `a`.

    Returns:
        The sum, a new tensor on the device of `a`.

    Raises:
        An error if the tensors are on different devices.
    """
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _add_rows_into(result, a, row)
    return result^


def add_rows_[dtype: DType](mut a: Tensor[dtype], row: Tensor[dtype]) raises:
    """Add `row` to each row of a matrix, in place.

    Parameters:
        dtype: The element type.

    Args:
        a: The matrix, [rows, cols], contiguous.
        row: `cols` contiguous elements, on the device of `a`.

    Raises:
        An error if the tensors are on different devices.
    """
    var view = a.view()
    _add_rows_into(a, view, row)


def _add_rows_into[
    dtype: DType
](mut dst: Tensor[dtype], a: Tensor[dtype], row: Tensor[dtype]) raises:
    _same_device(a, row, "add_rows")
    if (
        a.rank() != 2
        or row.size != a.layout.shape[1]
        or not a.is_contiguous()
        or not row.is_contiguous()
    ):
        raise Error("add_rows: expected a contiguous matrix and matching bias")
    if a.size == 0:
        return
    dst._mark_write()
    var rows = a.layout.shape[0]
    var cols = a.layout.shape[1]
    if a.device().is_cpu():
        for i in range(rows):
            binary[add[dtype, ...]](
                dst.unsafe_ptr().unsafe_offset(i * cols),
                a.unsafe_ptr().unsafe_offset(i * cols),
                row.unsafe_ptr(),
                cols,
            )
        return
    comptime if has_accelerator():
        gpu_train.add_rows(
            gpu_context(a.device()),
            dst._gpu_ptr(),
            a._gpu_ptr(),
            row._gpu_ptr(),
            rows,
            cols,
        )


def scale_by[
    dtype: DType
](x: Tensor[dtype], s: Tensor[dtype], factor: Float64 = 1) raises -> Tensor[
    dtype
]:
    """Scale `x` by `s[0] * factor`, where `s` has one element, e.g. the
    gradient of a loss. On the GPU the kernel reads `s` when it runs.

    Parameters:
        dtype: The element type.

    Args:
        x: The tensor, contiguous.
        s: One element, on the device of `x`.
        factor: A constant factor.

    Returns:
        The product, a new tensor on the device of `x`.

    Raises:
        An error if the tensors are on different devices.
    """
    var result = Tensor[dtype].uninitialized(x.layout.shape, x.device())
    _same_device(x, s, "scale_by")
    if s.size != 1 or not x.is_contiguous():
        raise Error("scale_by requires a contiguous input and one scale value")
    if x.device().is_cpu():
        var k = Scalar[dtype](Float64(s.load(0)) * factor)
        for i in range(x.size):
            result.unsafe_ptr().unsafe_store(
                i, x.unsafe_ptr().unsafe_load(i) * k
            )
        return result^
    comptime if has_accelerator():
        gpu_train.scale(
            gpu_context(x.device()),
            result._gpu_ptr(),
            x._gpu_ptr(),
            s._gpu_ptr(),
            factor,
            x.size,
        )
    return result^


def scale_by_[
    dtype: DType
](mut x: Tensor[dtype], s: Tensor[dtype], factor: Float64 = 1) raises:
    """Multiply `x` by s[0] * factor in place, where `s` has one element.

    Parameters:
        dtype: The element type.

    Args:
        x: The tensor, contiguous.
        s: One element, on the device of `x`.
        factor: A constant factor.

    Raises:
        An error if the tensors are on different devices.
    """
    _same_device(x, s, "scale_by_")
    if s.size != 1 or not x.is_contiguous():
        raise Error("scale_by requires a contiguous input and one scale value")
    x._mark_write()
    if x.device().is_cpu():
        var k = Scalar[dtype](Float64(s.load(0)) * factor)
        for i in range(x.size):
            x.unsafe_ptr().unsafe_store(i, x.unsafe_ptr().unsafe_load(i) * k)
        return
    comptime if has_accelerator():
        var p = x._gpu_ptr()
        gpu_train.scale(
            gpu_context(x.device()), p, p, s._gpu_ptr(), factor, x.size
        )


def full_by[
    dtype: DType
](shape: List[Int], s: Tensor[dtype], factor: Float64 = 1) raises -> Tensor[
    dtype
]:
    """A tensor with every element s[0] * factor, on the device of `s`.

    Parameters:
        dtype: The element type.

    Args:
        shape: The shape of the result.
        s: One element.
        factor: A constant factor.

    Returns:
        The new tensor.

    Raises:
        An error if the GPU launch fails.
    """
    if s.size != 1:
        raise Error("full_by: expected one scale value")
    var result = Tensor[dtype].uninitialized(shape, s.device())
    if s.device().is_cpu():
        result.fill(Scalar[dtype](Float64(s.load(0)) * factor))
        return result^
    comptime if has_accelerator():
        gpu_train.fill_scaled(
            gpu_context(s.device()),
            result._gpu_ptr(),
            s._gpu_ptr(),
            factor,
            result.size,
        )
    return result^
