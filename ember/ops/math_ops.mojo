"""Elementwise math and mask operations."""
import std.math as math
from ember.kernels.cpu import activation
from ember.tensor import Tensor
from ember.tensor._shape import _broadcast_shape
from ember.ops.map import map


def _scalar[
    dtype: DType
](x: Tensor[dtype], value: Float64) raises -> Tensor[dtype]:
    var out = Tensor[dtype].uninitialized(List[Int](), x.device())
    out.fill(Scalar[dtype](value))
    return out^


def _unary[d: DType, op: Int, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    comptime if op == 0:
        return -x
    elif op == 1 and d.is_floating_point():
        return activation.exponential(x)
    elif op == 2 and d.is_floating_point():
        return activation.log(x)
    elif op == 3:
        return math.abs(x)
    else:
        return x.gt(SIMD[d, w](0)).select(
            SIMD[d, w](1),
            x.lt(SIMD[d, w](0)).select(SIMD[d, w](-1), SIMD[d, w](0)),
        )


def _clip[
    d: DType, w: Int
](x: SIMD[d, w], lo: SIMD[d, w], hi: SIMD[d, w]) -> SIMD[d, w]:
    var y = x.lt(lo).select(lo, x)
    return y.gt(hi).select(hi, y)


def _pick[
    d: DType, w: Int
](m: SIMD[d, w], a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return m.ne(SIMD[d, w](0)).select(a, b)


def _cmp[d: DType, op: Int, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    comptime if op == 0:
        return a.lt(b).select(SIMD[d, w](1), SIMD[d, w](0))
    elif op == 1:
        return a.le(b).select(SIMD[d, w](1), SIMD[d, w](0))
    elif op == 2:
        return a.gt(b).select(SIMD[d, w](1), SIMD[d, w](0))
    elif op == 3:
        return a.ge(b).select(SIMD[d, w](1), SIMD[d, w](0))
    elif op == 4:
        return a.eq(b).select(SIMD[d, w](1), SIMD[d, w](0))
    else:
        # SIMD.ne is ordered. Inequality must also hold for unordered pairs.
        return a.eq(b).select(SIMD[d, w](0), SIMD[d, w](1))


def neg[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Negate each element.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return x._map[_unary[dtype, 0, ...]]()


def exp[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Compute elementwise exponentials.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return x._map[_unary[dtype, 1, ...]]()


def log[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Compute natural logarithms.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return x._map[_unary[dtype, 2, ...]]()


def abs[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Compute absolute values.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return x._map[_unary[dtype, 3, ...]]()


def sqrt[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Compute square roots.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return x.sqrt()


def clamp[
    dtype: DType, //
](x: Tensor[dtype], lo: Float64, hi: Float64) raises -> Tensor[dtype]:
    """Limit elements to the given interval.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        lo: Inclusive lower bound.
        hi: Inclusive upper bound.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return map[_clip[dtype, ...]](x, lo, hi)


def lt[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with lt.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 0, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def le[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with le.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 1, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def gt[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with gt.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 2, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def ge[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with ge.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 3, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def equal[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with equal.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 4, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def not_equal[
    dtype: DType, //
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[DType.bool]:
    """Compare broadcast inputs elementwise with not_equal.

    Parameters:
        dtype: The element type.

    Args:
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var shape = _broadcast_shape(a.shape(), b.shape())
    return (
        a.broadcast_to(shape)
        ._zip[_cmp[dtype, 5, ...]](b.broadcast_to(shape))
        .cast[DType.bool]()
    )


def where[
    dtype: DType, //
](
    mask: Tensor[DType.bool], a: Tensor[dtype], b: Tensor[dtype]
) raises -> Tensor[dtype]:
    """Choose the left value where the condition is true.

    Parameters:
        dtype: The element type.

    Args:
        mask: Boolean condition.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var m = _condition(mask, a, b)
    return map[_pick[dtype, ...]](
        m, a.broadcast_to(m.shape()), b.broadcast_to(m.shape())
    )


def _condition[
    d: DType
](mask: Tensor[DType.bool], a: Tensor[d], b: Tensor[d]) raises -> Tensor[d]:
    var shape = _broadcast_shape(
        mask.shape(), _broadcast_shape(a.shape(), b.shape())
    )
    return mask.cast[d]().broadcast_to(shape)


def masked_fill[
    dtype: DType, //
](x: Tensor[dtype], mask: Tensor[DType.bool], value: Float64) raises -> Tensor[
    dtype
]:
    """Replace selected values with a scalar.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.
        mask: Boolean condition.
        value: Fill value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return where(mask, _scalar(x, value), x)
