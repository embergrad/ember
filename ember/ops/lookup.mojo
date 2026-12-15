"""Indexed reads, deterministic scatter sums and ordered selections."""
from std.sys import has_accelerator
from std.math import ceildiv
from max.gpu import global_idx
from ember.kernels.gpu.elementwise import GpuPointer
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context
from ember.ops.join import narrow
from ember.ops.math_ops import masked_fill

comptime _I = DType.int64


def _check_indices(x: Tensor[_I], limit: Int) raises -> Int:
    # Validate exactly, including int64 values outside the int32 range.
    var host = x.contiguous().cpu()
    var largest = -1
    for i in range(host.size):
        var v = Int(host.load(i))
        if v < 0 or v >= limit:
            raise Error("index out of range: ", v)
        largest = max(largest, v)
    return largest


def _line[
    d: DType
](
    src: GpuPointer[d],
    dst: GpuPointer[d],
    idx: GpuPointer[_I],
    lane: Int,
    n: Int,
    k: Int,
    stride: Int,
    mode: Int,
):
    # One worker owns a complete axis line, so repeated indices never race.
    var a = (lane // stride) * n * stride + lane % stride
    var b = (lane // stride) * k * stride + lane % stride
    if mode < 2:
        for j in range(k):
            var pos = b + j * stride
            var column = Int(idx.unsafe_load(pos))
            if column < 0 or column >= n:
                continue
            var offset = a + column * stride
            if mode == 0:
                dst.unsafe_store(pos, src.unsafe_load(offset))
            else:
                dst.unsafe_store(
                    offset, dst.unsafe_load(offset) + src.unsafe_load(pos)
                )
        return
    # Stable insertion into a sorted prefix bounded by k.
    for j in range(n):
        var value = src.unsafe_load(a + j * stride)
        var pos = min(j, k)
        while pos > 0:
            var prev = b + (pos - 1) * stride
            var other = dst.unsafe_load(prev)
            var better = value > other if mode == 3 else value < other
            if mode == 3:
                better = better or (value != value and other == other)
            else:
                better = better or (value == value and other != other)
            if not better:
                break
            if pos < k:
                dst.unsafe_store(prev + stride, other)
                idx.unsafe_store(prev + stride, idx.unsafe_load(prev))
            pos -= 1
        if pos < k:
            dst.unsafe_store(b + pos * stride, value)
            idx.unsafe_store(b + pos * stride, Int64(j))


def _kernel[
    d: DType
](
    src: GpuPointer[d],
    dst: GpuPointer[d],
    idx: GpuPointer[_I],
    lanes: Int64,
    n: Int64,
    k: Int64,
    stride: Int64,
    mode: Int64,
):
    var lane = Int(global_idx.x)
    if lane < Int(lanes):
        _line(src, dst, idx, lane, Int(n), Int(k), Int(stride), Int(mode))


def _run[
    d: DType
](
    x: Tensor[d], idx: Tensor[_I], axis: Int, shape: List[Int], mode: Int
) raises -> Tensor[d]:
    var out = Tensor[d].zeros(shape, x.device()) if mode == 1 else Tensor[
        d
    ].uninitialized(shape, x.device())
    if idx.size == 0:
        return out^
    var src = x.contiguous()
    var stride = 1
    for j in range(axis + 1, len(shape)):
        stride *= shape[j]
    var n = shape[axis] if mode == 1 else x.shape()[axis]
    var k = idx.shape()[axis]
    var lanes = idx.size // k
    var a = src._gpu_ptr()
    var b = out._gpu_ptr()
    var c = idx._gpu_ptr()
    if x.device().is_cpu():
        for lane in range(lanes):
            _line(a, b, c, lane, n, k, stride, mode)
    else:
        comptime if has_accelerator():
            gpu_context(x.device()).enqueue_function[_kernel[d]](
                a,
                b,
                c,
                Int64(lanes),
                Int64(n),
                Int64(k),
                Int64(stride),
                Int64(mode),
                grid_dim=ceildiv(lanes, 128),
                block_dim=128,
            )
        else:
            raise Error("GPU unavailable")
    return out^


def _index_grid[
    d: DType
](x: Tensor[d], axis: Int, indices: Tensor[_I]) raises -> Tensor[_I]:
    if indices.rank() != 1:
        raise Error("index_select requires a vector")
    var dims = List[Int](length=x.rank(), fill=1)
    dims[axis] = indices.size
    var shape = x.shape().copy()
    shape[axis] = indices.size
    return indices.contiguous().view(dims).broadcast_to(shape)


def _prefix[
    d: DType
](x: Tensor[d], axis: Int, indices: Tensor[_I]) raises -> Tensor[d]:
    if x.device() != indices.device() or indices.rank() != x.rank():
        raise Error("gather: rank or device mismatch")
    var data = x.view()
    for j in range(x.rank()):
        if j != axis and indices.shape()[j] != x.shape()[j]:
            data = narrow(data, j, 0, indices.shape()[j])
    return data^


def _ordered[
    d: DType
](x: Tensor[d], k: Int, dim: Int, descending: Bool) raises -> Tuple[
    Tensor[d], Tensor[_I]
]:
    var axis = Tensor[d]._axis(dim, x.rank())
    if k < 0 or k > x.shape()[axis]:
        raise Error("topk: invalid k")
    var shape = x.shape().copy()
    shape[axis] = k
    var idx = Tensor[_I].uninitialized(shape, x.device())
    var out = _run(x, idx, axis, shape, 3 if descending else 2)
    return (out^, idx^)


def _triangle[
    d: DType
](x: Tensor[d], diagonal: Int, upper: Bool) raises -> Tensor[d]:
    if x.rank() < 2:
        raise Error("triangular mask requires a matrix")
    var width = x.shape()[x.rank() - 1]
    var height = x.shape()[x.rank() - 2]
    var host = Tensor[DType.bool].uninitialized([height, width])
    for i in range(height):
        for j in range(width):
            host.unsafe_ptr().unsafe_store(
                i * width + j, j - i < diagonal if upper else j - i > diagonal
            )
    return masked_fill(x, host.to(x.device()), 0)


def gather[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, indices: Tensor[DType.int64]) raises -> Tensor[
    dtype
]:
    """Gather along one axis using a same-rank index tensor.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        indices: Integer indices.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, x.rank())
    var data = _prefix(x, axis, indices)
    _ = _check_indices(indices, x.shape()[axis])
    return _run(data, indices.contiguous(), axis, indices.shape(), 0)


def index_select[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, indices: Tensor[DType.int64]) raises -> Tensor[
    dtype
]:
    """Select entries using a vector of indices.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        indices: Integer indices.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, x.rank())
    return gather(x, axis, _index_grid(x, axis, indices))


def sort[
    dtype: DType, //
](x: Tensor[dtype], dim: Int = -1, descending: Bool = False) raises -> Tuple[
    Tensor[dtype], Tensor[DType.int64]
]:
    """Return stably sorted values and their int64 indices.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        descending: Sort in descending order.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return _ordered(
        x, x.shape()[Tensor[dtype]._axis(dim, x.rank())], dim, descending
    )


def topk[
    dtype: DType, //
](
    x: Tensor[dtype], k: Int, dim: Int = -1, largest: Bool = True
) raises -> Tuple[Tensor[dtype], Tensor[DType.int64]]:
    """Return the sorted first k values and their int64 indices.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        k: Number of entries.
        dim: Axis, counting negative axes from the end.
        largest: Select the largest entries.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return _ordered(x, k, dim, largest)


def tril[
    dtype: DType, //
](x: Tensor[dtype], diagonal: Int = 0) raises -> Tensor[dtype]:
    """Keep the lower triangle.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        diagonal: Offset of the main diagonal.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return _triangle(x, diagonal, False)


def triu[
    dtype: DType, //
](x: Tensor[dtype], diagonal: Int = 0) raises -> Tensor[dtype]:
    """Keep the upper triangle.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        diagonal: Offset of the main diagonal.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return _triangle(x, diagonal, True)


def one_hot(
    indices: Tensor[DType.int64], classes: Int = -1
) raises -> Tensor[DType.int64]:
    """Encode integer indices with a final class dimension.

    Args:
        indices: Integer indices.
        classes: Number of classes.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    if classes == 0 or classes < -1:
        raise Error("one_hot: invalid class count")
    var high = _check_indices(indices, classes if classes > 0 else Int.MAX)
    var n = classes if classes > 0 else high + 1
    if n == 0:
        raise Error("one_hot: cannot infer classes from empty input")
    var shape = indices.shape().copy()
    shape.append(n)
    var host = indices.contiguous().cpu()
    var out = Tensor[DType.int64].zeros(shape, host.device())
    for i in range(host.size):
        out.unsafe_ptr().unsafe_store(i * n + Int(host.load(i)), Int64(1))
    return out.to(indices.device())
