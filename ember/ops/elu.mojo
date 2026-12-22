"""Exponential linear units."""

from std.math import expm1, isfinite

from ember.kernels.cpu.activation import exponential
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _check_elu(alpha: Float64) raises:
    if not isfinite(Float32(alpha)):
        raise Error("elu: alpha must be finite in Float32")


def _elu[
    slope: Bool, w: Int
](x: SIMD[_F, w], alpha: SIMD[_F, w]) -> SIMD[_F, w]:
    # Bound both exponentials even on inactive lanes. min can hide a NaN.
    var positive = x.gt(0)
    var z = positive.select(SIMD[_F, w](0), x)
    comptime if slope:
        # The value can round to -alpha while the slope is still nonzero.
        return positive.select(SIMD[_F, w](1), alpha * exponential(z))
    else:
        return positive.select(x, alpha * expm1(z))


def elu[
    dtype: DType, //
](x: Tensor[dtype], *, alpha: Float64 = 1.0) raises -> Tensor[dtype]:
    """Return `x` above zero and `alpha * expm1(x)` elsewhere.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        x: The input tensor, including strided views.
        alpha: Scale for nonpositive inputs, finite in Float32.

    Returns:
        A new tensor with the shape, device and dtype of `x`.

    Raises:
        An error for an invalid scale or dtype, or a failed device operation.
    """
    _check_elu(alpha)
    _check_activation_dtype[dtype]("elu")
    return _activation[1, _elu[False, ...]](x, [alpha])
