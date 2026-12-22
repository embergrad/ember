"""Softplus with a linear branch above the scaled threshold."""

from std.math import isfinite, log1p

from ember.kernels.cpu.activation import exponential
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _check_softplus(beta: Float64, threshold: Float64) raises:
    if not isfinite(Float32(beta)) or Float32(beta) <= 0:
        raise Error("softplus: beta must be positive and finite in Float32")
    if not isfinite(Float32(threshold)):
        raise Error("softplus: threshold must be finite in Float32")


def _softplus[
    slope: Bool, w: Int
](
    x: SIMD[_F, w], beta: SIMD[_F, w], threshold: SIMD[_F, w]
) -> SIMD[_F, w]:
    comptime V = SIMD[_F, w]
    var z = beta * x
    var tail = exponential(-abs(z))
    comptime if slope:
        # Evaluate sigmoid directly, including the half slope at zero.
        var sigmoid = z.lt(0).select(tail, V(1)) / (1 + tail)
        return z.gt(threshold).select(V(1), sigmoid)
    else:
        var curved = (max(z, V(0)) + log1p(tail)) / beta
        return z.gt(threshold).select(x, curved)


def softplus[
    dtype: DType, //
](
    x: Tensor[dtype], *, beta: Float64 = 1.0, threshold: Float64 = 20.0
) raises -> Tensor[dtype]:
    """Return `log(1 + exp(beta * x)) / beta` without exponentiating positive inputs.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        x: The input tensor, including strided views.
        beta: Positive scale, finite in Float32.
        threshold: Return `x` when `beta * x` exceeds this finite Float32 value.

    Returns:
        A new tensor with the shape, device and dtype of `x`.

    Raises:
        An error for invalid options or dtype, or a failed device operation.
    """
    _check_softplus(beta, threshold)
    _check_activation_dtype[dtype]("softplus")
    return _activation[2, _softplus[False, ...]](x, [beta, threshold])
