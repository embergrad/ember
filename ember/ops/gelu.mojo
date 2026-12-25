"""Gaussian error linear units, exact and tanh-approximated."""

import std.math as math
from std.math.math import _erfc_exp, _scale_pow2
from std.math.polynomial import polynomial_evaluate
from std.sys.info import is_nvidia_gpu

from ember.kernels.cpu.activation import exponential
from ember.ops._activation import _F, _activation, _check_activation_dtype
from ember.tensor import Tensor


def _check_gelu(approximate: String) raises:
    if approximate != "none" and approximate != "tanh":
        raise Error("gelu: approximate must be 'none' or 'tanh'")


# Adapted from Mojo 1.3.0 std.math._erfc_f32 (10bc34d0), Copyright (c) 2026
# Modular Inc. Licensed under Apache-2.0 WITH LLVM-exception.
# Select each lane's rational numerator and denominator *before* division.
# Keep the same polynomials, rounding order and scaled tail as stock erfc.
@always_inline
def _gelu_erfc[w: Int](x: SIMD[_F, w]) -> SIMD[_F, w]:
    comptime V = SIMD[_F, w]
    var ax = abs(x)
    var small = ax.lt(0.84375)
    var central = ax.lt(1.25)
    var near_tail = ax.lt(V(from_bits=UInt32(0x4036DB8C)))
    # The unused tail must not divide by zero on central lanes.
    var t = central.select(V(1.25), ax)
    var z = x * x
    var s = ax - 1.0
    var r = 1.0 / (t * t)
    var numerator = small.select(
        polynomial_evaluate[
            [Float32(1.28379166e-01), -3.36030394e-01, -1.86261395e-03]
        ](z),
        polynomial_evaluate[
            [Float32(3.65041046e-06), 4.15109307e-01, -2.09395722e-01, 8.67677554e-02]
        ](s),
    )
    var denominator = small.select(
        polynomial_evaluate[
            [Float32(1.0), 3.12324315e-01, 2.16070414e-02, -1.98859372e-03]
        ](z),
        polynomial_evaluate[
            [Float32(1.0), 4.95560974e-01, 3.71248513e-01, 3.92478965e-02]
        ](s),
    )
    var tail_numerator = near_tail.select(
        polynomial_evaluate[
            [Float32(-9.88156721e-03), -5.43658376e-01, -1.66828310e00, -6.91554189e-01]
        ](r),
        polynomial_evaluate[
            [Float32(-9.86496918e-03), -5.48049808e-01, -1.84115684e00]
        ](r),
    )
    var tail_denominator = near_tail.select(
        polynomial_evaluate[
            [Float32(1.0), 4.48581553e00, 4.10799170e00, 5.53855181e-01]
        ](r),
        polynomial_evaluate[
            [Float32(1.0), 4.87132740e00, 3.04982710e00, -7.61900663e-01]
        ](r),
    )
    var ratio = central.select(numerator, tail_numerator) / central.select(
        denominator, tail_denominator
    )
    var lo = x.lt(0.25).select(
        1.0 - (x + x * ratio), 0.5 - (x * ratio + (x - 0.5))
    )
    comptime erx = Float32(8.42697144e-01)
    var neg = x.lt(0)
    var mid = neg.select(1.0 + (erx + ratio), (1.0 - erx) - ratio)
    var hi = V(from_bits=t.to_bits[.uint32]() & 0xFFFFE000)
    var e = _erfc_exp(hi * hi, (hi - t) * (hi + t) + ratio)
    var tail = _scale_pow2(e[0] / t, e[1])
    var big = neg.select(2.0 - tail, tail)
    var result = central.select(
        small.select(lo, mid), ax.lt(11.0).select(big, neg.select(V(2), 0.0))
    )
    return math.isnan(x).select(x, x.le(-5.0).select(V(2), result))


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
        var arg = -0.7071067811865476 * z
        var p: V
        comptime if is_nvidia_gpu["sm_120"]() or is_nvidia_gpu["sm_120a"]():
            p = 0.5 * _gelu_erfc(arg)
        else:
            p = 0.5 * math.erfc(arg)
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
