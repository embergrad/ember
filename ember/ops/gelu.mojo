"""Gaussian error linear units, exact and tanh-approximated."""

import std.math as math

from ember.kernels.cpu.activation import exponential
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _check_gelu(approximate: String) raises:
    if approximate != "none" and approximate != "tanh":
        raise Error("gelu: approximate must be 'none' or 'tanh'")


def _gelu[
    tanh: Bool, slope: Bool, w: Int
](x: SIMD[_F, w]) -> SIMD[_F, w]:
    # Both tails have saturated in Float32 by 20. Bound the powers before
    # evaluating them, but keep the original input for the linear branch.
    comptime V = SIMD[_F, w]
    var z = x.gt(V(20)).select(V(20), x)
    z = z.lt(V(-20)).select(V(-20), z)
    comptime if tanh:
        comptime scale = 0.7978845608028654
        var u = scale * (z + 0.044715 * z * z * z)
        # sigmoid(2u) avoids losing the negative tail in 1 + tanh(u).
        var tail = exponential(-2 * abs(u))
        var s = u.lt(V(0)).select(tail, V(1)) / (1 + tail)
        comptime if slope:
            var du = scale * (1 + 0.134145 * z * z)
            var grad = s * (1 + 2 * z * (1 - s) * du)
            return math.isfinite(x).select(grad, x - x)
        else:
            return x * s
    else:
        var p = 0.5 * math.erfc(-0.7071067811865476 * z)
        comptime if slope:
            return p + x * 0.3989422804014327 * exponential(-0.5 * z * z)
        else:
            return x * p


def gelu[
    dtype: DType, //
](x: Tensor[dtype], *, approximate: String = "none") raises -> Tensor[dtype]:
    """Multiply each input by its standard normal cumulative probability.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        x: The input tensor, including strided views.
        approximate: `none` for exact GELU or `tanh` for the cubic approximation.

    Returns:
        A new tensor with the shape, device and dtype of `x`. Exact GELU
        preserves positive infinity, where PyTorch 2.15 on x86 CPU can
        return NaN. The tanh approximation preserves it in both libraries.

    Raises:
        An error for an invalid mode or dtype, or a failed device operation.
    """
    _check_gelu(approximate)
    _check_activation_dtype[dtype]("gelu")
    if approximate == "tanh":
        return _activation[0, _gelu[True, False, ...]](x)
    return _activation[0, _gelu[False, False, ...]](x)
