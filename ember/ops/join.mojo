"""Axis slices and concatenation using existing strided copies."""
from ember.tensor import Tensor
from ember.tensor.layout import TensorLayout


def _region[
    d: DType
](x: Tensor[d], dim: Int, start: Int, size: Int) raises -> Tensor[d]:
    var axis = Tensor[d]._axis(dim, x.rank())
    if (
        start < 0
        or size < 0
        or start > x.shape()[axis]
        or size > x.shape()[axis] - start
    ):
        raise Error("narrow: slice outside input")
    var shape = x.shape().copy()
    shape[axis] = size
    var offset = (
        0 if size == 0 or x.size == 0 else start * x.layout.strides[axis]
    )
    return Tensor[d](
        _data=x._data.unsafe_offset(offset),
        _layout=TensorLayout(shape, x.layout.strides),
        _buffer=x._buffer.copy(),
    )


def narrow[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, start: Int, size: Int) raises -> Tensor[dtype]:
    """Share a consecutive range along an axis.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        start: First index.
        size: Size of each part except possibly the last.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return _region(x, dim, start, size)


def select[
    dtype: DType, //
](x: Tensor[dtype], dim: Int, start: Int) raises -> Tensor[dtype]:
    """Select one index and remove its dimension.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        start: First index.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, x.rank())
    var i = start + x.shape()[axis] if start < 0 else start
    return _region(x, axis, i, 1).squeeze(axis)


def cat[
    dtype: DType, //
](xs: List[Tensor[dtype]], dim: Int = 0) raises -> Tensor[dtype]:
    """Concatenate tensors along an existing dimension.

    Parameters:
        dtype: The element type.

    Args:
        xs: Inputs in output order.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    if len(xs) == 0:
        raise Error("cat requires at least one tensor")
    var shape = xs[0].shape().copy()
    var axis = Tensor[dtype]._axis(dim, len(shape))
    var device = xs[0].device()
    shape[axis] = 0
    for x in xs:
        if x.device() != device or x.rank() != len(shape):
            raise Error("cat: incompatible rank or device")
        for j in range(len(shape)):
            if j != axis and x.shape()[j] != shape[j]:
                raise Error("cat: incompatible shapes")
        if x.shape()[axis] > Int.MAX - shape[axis]:
            raise Error("cat: extent overflow")
        shape[axis] += x.shape()[axis]
    var result = Tensor[dtype].uninitialized(shape, device)
    var start = 0
    for x in xs:
        var dst = _region(result, axis, start, x.shape()[axis])
        dst.copy_from(x)
        start += x.shape()[axis]
    return result^


def stack[
    dtype: DType, //
](xs: List[Tensor[dtype]], dim: Int = 0) raises -> Tensor[dtype]:
    """Stack equally shaped inputs on a new axis.

    Parameters:
        dtype: The element type.

    Args:
        xs: Inputs in output order.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var parts = List[Tensor[dtype]]()
    for x in xs:
        parts.append(x.unsqueeze(dim))
    return cat(parts, dim)


def split[
    dtype: DType, //
](x: Tensor[dtype], size: Int, dim: Int = 0) raises -> List[Tensor[dtype]]:
    """Split into views with a possibly shorter last part.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        size: Size of each part except possibly the last.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    if size <= 0:
        raise Error("split: size must be positive")
    var n = x.shape()[Tensor[dtype]._axis(dim, x.rank())]
    var parts = List[Tensor[dtype]]()
    for i in range(0, max(n, 1), size):
        parts.append(_region(x, dim, i, min(size, n - i)))
    return parts^
