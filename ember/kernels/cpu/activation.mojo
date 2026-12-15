"""Activation formulas and their derivatives, on SIMD vectors.

Each function has the shape that `elementwise.unary` or `elementwise.binary`
expects. To add an activation, write its formula and the formula of its
backward function here, and an operation in `ember.ops.activation` that
runs them.
"""

import std.math as math
from std.memory import bitcast
from std.sys.info import is_gpu


@always_inline
def relu[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """ReLU: max(x, 0).

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise ReLU.
    """
    return max(x, SIMD[d, w](0))


@always_inline
def relu_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """ReLU backward: the gradient where the output is positive, else 0.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `relu`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `relu`.
    """
    return output.gt(SIMD[d, w](0)).select(grad_output, SIMD[d, w](0))


@always_inline
def sigmoid[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Sigmoid: 1 / (1 + exp(-x)), within 2.4 ulp in float32 on the GPU
    and 5.2 on the CPU, 2 in float64, and 0.5 in the 16-bit types, which
    are computed in float32. A NaN stays one.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise sigmoid.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    comptime if d == DType.float64:
        # The library's float64 exp is 43,000 ulp off at -11, more beyond.
        var v = x.cast[DType.float64]()
        return _keep_nan(v, 1 / (1 + _exp64[False](-v))).cast[d]()
    else:
        var v = x.cast[DType.float32]()
        comptime if d == DType.float32:
            # The library's exp is 12 ulp off at -11 on the GPU and 60 at
            # -84. On the CPU it is within 5 and 4% faster than `_exp32`.
            comptime if is_gpu():
                return _keep_nan(v, 1 / (1 + _exp32[False](-v))).cast[d]()
            else:
                return _keep_nan(v, 1 / (1 + math.exp(-v))).cast[d]()
        else:
            # 16-bit types: the library's errors round away.
            return _keep_nan(v, 1 / (1 + math.exp(-v))).cast[d]()


@always_inline
def _keep_nan[d: DType, w: Int](x: SIMD[d, w], y: SIMD[d, w]) -> SIMD[d, w]:
    """y, and x where x is a NaN. The library's exp returns infinity for a
    NaN on the CPU, so sigmoid returned 0. (`x.ne(x)` cannot find a NaN:
    it is an ordered comparison, false for one.)"""
    return x.eq(x).select(y, x)


@always_inline
def exponential[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Compute exp across the full floating-point range.

    Parameters:
        d: Floating-point type.
        w: Number of lanes.

    Args:
        x: Exponents.

    Returns:
        The exponential, preserving NaN and rounding overflow to infinity.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    comptime if d == DType.float64:
        return _exp64[True](x.cast[DType.float64]()).cast[d]()
    elif d == DType.bfloat16 and not is_gpu():
        # Native BF16 conversion can flush subnormals on x86. Round the
        # positive result to nearest even in bits and preserve input NaNs.
        var y = _exp32[True](x.cast[DType.float32]())
        var bits = bitcast[DType.uint32, w](y)
        var rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        return _keep_nan(x, bitcast[d, w](rounded.cast[DType.uint16]()))
    else:
        return _exp32[True](x.cast[DType.float32]()).cast[d]()


@always_inline
def _exp32[
    full_range: Bool, w: Int
](z0: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """exp(z) in float32: 2^k exp(r) with z = k ln(2) + r and
    exp(r) from the polynomial of Cephes' expf. ln(2) is in two parts, the
    first with 9 bits, so that k times it is exact: with one part the
    error grows with |k|.

    The sigmoid specialization holds z between -87.3 (2^-126, the smallest scale) and 89, where k is
    128 and the scale's bits are those of infinity. The
    cast of a NaN to an integer is undefined."""
    comptime T = SIMD[DType.float32, w]
    # Bound the integer conversion even for NaNs and infinities.
    comptime low = -104.0 if full_range else -87.3
    var z = z0.gt(T(low)).select(z0, T(low))
    z = z.lt(T(89)).select(z, T(89))
    var k = math.floor(z.fma(T(1.44269504088896341), T(0.5)))
    var r = k.fma(T(-0.693359375), z)
    r = k.fma(T(2.12194440e-4), r)
    var p = T(1.9875691500e-4)
    p = p.fma(r, 1.3981999507e-3)
    p = p.fma(r, 8.3334519073e-3)
    p = p.fma(r, 4.1665795894e-2)
    p = p.fma(r, 1.6666665459e-1)
    p = p.fma(r, 5.0000001201e-1)
    var e = p.fma(r * r, r) + 1
    comptime if full_range:
        # Keep both factors normal. Only the final product may overflow
        # or round into the subnormal range.
        var power = k.cast[DType.int32]()
        var half = power >> 1
        var a = bitcast[DType.float32, w]((half + 127) << 23)
        var b = bitcast[DType.float32, w]((power - half + 127) << 23)
        return _keep_nan(z0, (e * a) * b)
    else:
        return e * bitcast[DType.float32, w](
            (k.cast[DType.int32]() + 127) << 23
        )


@always_inline
def _exp64[
    full_range: Bool, w: Int
](z0: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    """exp(z) in float64, as `_exp32`: the Taylor series to
    degree 13 for exp(r), with a narrower range for sigmoid."""
    comptime T = SIMD[DType.float64, w]
    # Bound the integer conversion even for NaNs and infinities.
    comptime low = -746.0 if full_range else -708.3
    var z = z0.gt(T(low)).select(z0, T(low))
    z = z.lt(T(710)).select(z, T(710))
    var k = math.floor(z.fma(T(1.4426950408889634), T(0.5)))
    var r = k.fma(T(-6.93147180369123816490e-01), z)
    r = k.fma(T(-1.90821492927058770002e-10), r)
    var e = T(1.0 / 6227020800.0)
    e = e.fma(r, 1.0 / 479001600.0)
    e = e.fma(r, 1.0 / 39916800.0)
    e = e.fma(r, 1.0 / 3628800.0)
    e = e.fma(r, 1.0 / 362880.0)
    e = e.fma(r, 1.0 / 40320.0)
    e = e.fma(r, 1.0 / 5040.0)
    e = e.fma(r, 1.0 / 720.0)
    e = e.fma(r, 1.0 / 120.0)
    e = e.fma(r, 1.0 / 24.0)
    e = e.fma(r, 1.0 / 6.0)
    e = e.fma(r, 0.5)
    e = e.fma(r, 1.0)
    e = e.fma(r, 1.0)
    comptime if full_range:
        # Keep both factors normal. Only the final product may overflow
        # or round into the subnormal range.
        var power = k.cast[DType.int64]()
        var half = power >> 1
        var a = bitcast[DType.float64, w]((half + 1023) << 52)
        var b = bitcast[DType.float64, w]((power - half + 1023) << 52)
        return _keep_nan(z0, (e * a) * b)
    else:
        return e * bitcast[DType.float64, w](
            (k.cast[DType.int64]() + 1023) << 52
        )


@always_inline
def log[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Natural logarithm for `map` formulas, within 0.76 ulp in float32.
    The 16-bit types are computed in float32; float64 uses the library.

    The library's float32 `log` is off by 40,000 ulp next to 1 on the GPU,
    where it is accurate to an absolute 1e-7 only. On the CPU it is within
    0.87 ulp, but it does not get faster with threads: 524,288 elements
    take 289 µs with it and 102 µs with this function.

    log(0) is -infinity, a negative number gives a NaN, and infinity and
    a NaN stay.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise logarithm.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    comptime if d == DType.float64:
        return math.log(x)
    else:
        return _log32(x.cast[DType.float32]()).cast[d]()


@always_inline
def _log32[w: Int](x0: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """log(x) in float32, as Cephes' logf: x = 2^e m with m between
    sqrt(1/2) and sqrt(2), and log(m) from a polynomial of degree 8 in
    m - 1. e times ln(2) is added in two parts, the first with 9 bits, so
    that it is exact.

    A subnormal number has no exponent field to read: it is multiplied by
    2^23 first. Zero, negative numbers, infinity and NaNs get their
    results by selects at the end."""
    comptime T = SIMD[DType.float32, w]
    comptime I = SIMD[DType.int32, w]
    var subnormal = x0.lt(T(1.17549435e-38))
    var x = subnormal.select(x0 * 8388608.0, x0)
    var bits = bitcast[DType.int32, w](x)
    # The fraction with the exponent of 0.5: m is in [0.5, 1).
    var m = bitcast[DType.float32, w]((bits & 0x007FFFFF) | 0x3F000000)
    var e = (((bits >> 23) & 0xFF) - 126).cast[DType.float32]()
    e = subnormal.select(e - 23, e)
    # Below sqrt(1/2), 2 m - 1 takes the place of m - 1; both are exact.
    var low = m.lt(T(0.707106781186547524))
    e = low.select(e - 1, e)
    m = low.select(m + m, m) - 1
    var z = m * m
    var p = T(7.0376836292e-2)
    p = p.fma(m, -1.1514610310e-1)
    p = p.fma(m, 1.1676998740e-1)
    p = p.fma(m, -1.2420140846e-1)
    p = p.fma(m, 1.4249322787e-1)
    p = p.fma(m, -1.6668057665e-1)
    p = p.fma(m, 2.0000714765e-1)
    p = p.fma(m, -2.4999993993e-1)
    p = p.fma(m, 3.3333331174e-1)
    var y = p * m * z
    y = e.fma(T(-2.12194440e-4), y)
    y = z.fma(T(-0.5), y)
    var r = e.fma(T(0.693359375), m + y)
    var infinity = bitcast[DType.float32, w](I(0x7F800000))
    r = x0.eq(T(0)).select(-infinity, r)
    r = x0.lt(T(0)).select(bitcast[DType.float32, w](I(0x7FC00000)), r)
    r = x0.eq(infinity).select(infinity, r)
    return x0.eq(x0).select(r, x0)


@always_inline
def sigmoid_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """Sigmoid backward: grad_output * s * (1 - s), with s the output.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `sigmoid`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `sigmoid`.
    """
    return grad_output * output * (1 - output)


@always_inline
def tanh[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Hyperbolic tangent: within 4.8 ulp in float32 and 2.6 in float64,
    and within 0.5 in the 16-bit types, which are computed in float32. A
    NaN stays one, large values return exactly 1 or -1, and no result
    exceeds them.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise tanh.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    comptime if d == DType.float64:
        return _tanh64(x.cast[DType.float64]()).cast[d]()
    else:
        var x32 = x.cast[DType.float32]()
        comptime if d == DType.float32:
            return _tanh32(x32).cast[d]()
        else:
            # 16-bit types, in float32. On the GPU the library's tanh is
            # off by 128 float32 ulp, which rounds away in 16 bits, and
            # it is 17% faster than `_tanh32` when the tensor fits in L2.
            comptime if is_gpu():
                return math.tanh(x32).cast[d]()
            else:
                return _tanh32(x32).cast[d]()


@always_inline
def _tanh32[w: Int](x0: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """tanh in float32, within 4.8 ulp: the quotient of two polynomials in
    x^2 that Eigen uses for float (a minimax fit of degree 13 over degree
    6), with one leading coefficient for both, so that a tiny x returns
    itself.

    The quotient first rounds to 1 at 7.932197 and exceeds 1 further out
    (by 2 ulp at 8.5), so x is held there: larger values return exactly
    1 or -1 and nothing exceeds them. The selects keep a NaN, which a
    minimum would replace."""
    comptime T = SIMD[DType.float32, w]
    var x = x0.gt(T(7.932197)).select(T(7.932197), x0)
    x = x.lt(T(-7.932197)).select(T(-7.932197), x)
    var x2 = x * x
    var p = T(-2.76076847742355e-16)
    p = p.fma(x2, 2.00018790482477e-13)
    p = p.fma(x2, -8.60467152213735e-11)
    p = p.fma(x2, 5.12229709037114e-08)
    p = p.fma(x2, 1.48572235717979e-05)
    p = p.fma(x2, 6.37261928875436e-04)
    p = p.fma(x2, 4.89352518554385e-03)
    var q = T(1.19825839466702e-06)
    q = q.fma(x2, 1.18534705686654e-04)
    q = q.fma(x2, 2.26843463243900e-03)
    q = q.fma(x2, 4.89352518554385e-03)
    return x * (p / q)


@always_inline
def _tanh64[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    """tanh in float64, within 2.6 ulp: -m / (m + 2) with
    m = expm1(-2 |x|), which loses nothing near 0.

    With -2 |x| = k ln(2) + r and |r| <= ln(2) / 2,
    m = 2^k (exp(r) - 1) + (2^k - 1): exp(r) - 1 is r times a polynomial
    of degree 12 (the Taylor series; what is left out is under 2e-17 of
    it), and 2^k - 1 is exact. From |x| = 20 on, m rounds to -1 and the
    result to 1 or -1. A NaN is computed as 20 and put back at the end:
    the cast of a NaN to an integer is undefined."""
    comptime T = SIMD[DType.float64, w]
    var a = abs(x)
    a = a.lt(T(20)).select(a, T(20))
    var z = -2 * a
    var k = math.floor(z.fma(T(1.4426950408889634), T(0.5)))
    # ln(2) in two parts: k times the first is exact.
    var r = k.fma(T(-6.93147180369123816490e-01), z)
    r = k.fma(T(-1.90821492927058770002e-10), r)
    var e = T(1.0 / 6227020800.0)
    e = e.fma(r, 1.0 / 479001600.0)
    e = e.fma(r, 1.0 / 39916800.0)
    e = e.fma(r, 1.0 / 3628800.0)
    e = e.fma(r, 1.0 / 362880.0)
    e = e.fma(r, 1.0 / 40320.0)
    e = e.fma(r, 1.0 / 5040.0)
    e = e.fma(r, 1.0 / 720.0)
    e = e.fma(r, 1.0 / 120.0)
    e = e.fma(r, 1.0 / 24.0)
    e = e.fma(r, 1.0 / 6.0)
    e = e.fma(r, 0.5)
    e = e.fma(r, 1.0)
    e = e * r
    var scale = bitcast[DType.float64, w]((k.cast[DType.int64]() + 1023) << 52)
    var m = scale.fma(e, scale - 1)
    return _keep_nan(x, math.copysign(-m / (m + 2), x))


@always_inline
def tanh_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """Tanh backward: grad_output * (1 - t * t), with t the output.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `tanh`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `tanh`.
    """
    return grad_output * (1 - output * output)
