"""Sigmoid linear units."""

from ember.kernels.cpu.activation import exponential
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _silu[slope: Bool, w: Int](x: SIMD[_F, w]) -> SIMD[_F, w]:
    comptime V = SIMD[_F, w]
    # Split exp(x) across the product on the negative side. At -90 the
    # sigmoid is subnormal but both SiLU and its derivative are normal.
    var half = exponential(-0.5 * abs(x))
    var tail = half * half
    var negative = x.lt(V(0))
    var factor = negative.select(half, V(1))
    var scale = 1 / (1 + tail)
    comptime if slope:
        # Compute sigmoid(-x) directly, even when sigmoid(x) rounds to 1.
        var complement = negative.select(V(1), tail) * scale
        return ((1 + x * complement) * factor) * (factor * scale)
    else:
        return (x * factor) * (factor * scale)


def silu[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Multiply each input by its sigmoid.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        x: The input tensor, including strided views.

    Returns:
        A new tensor with the shape, device and dtype of `x`.

    Raises:
        An error for an unsupported dtype or a failed device operation.
    """
    _check_activation_dtype[dtype]("silu")
    return _activation[0, _silu[False, ...]](x)
