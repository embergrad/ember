"""Leaky rectified linear units."""

from std.math import isfinite
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _check_leaky_relu(negative_slope: Float64) raises:
    if not isfinite(Float32(negative_slope)):
        raise Error("leaky_relu: negative_slope must be finite in Float32")


def _leaky_relu[w: Int](x: SIMD[_F, w], slope: SIMD[_F, w]) -> SIMD[_F, w]:
    return x.gt(0).select(x, x * slope)


def leaky_relu[
    dtype: DType, //
](x: Tensor[dtype], *, negative_slope: Float64 = 0.01) raises -> Tensor[dtype]:
    """Scale nonpositive inputs and preserve positive inputs.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        x: The input tensor, including strided views.
        negative_slope: Multiplier for nonpositive inputs, finite in Float32.

    Returns:
        A new tensor with the shape, device and dtype of `x`.

    Raises:
        An error for an invalid slope or dtype, or a failed device operation.
    """
    _check_leaky_relu(negative_slope)
    _check_activation_dtype[dtype]("leaky_relu")
    return _activation[1, _leaky_relu](x, [negative_slope])
