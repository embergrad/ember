"""Update loops of the optimizers in `ember.optim`.

Plain SGD uses `axpy` from `ember.kernels.cpu.elementwise`; SGD with
weight decay or momentum and the optimizers with state (Adam, RMSprop)
have a fused loop here that reads each element once.
"""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.math import sqrt
from std.memory import bitcast
from std.sys import simd_width_of

from ember.kernels.cpu.parallel import parallel_vectorize
from ember.tensor._pointer import DataPointer


@always_inline
def sgd_master[
    dtype: DType, sdtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    alpha: Scalar[sdtype],
    size: Int,
):
    """The SGD update of a 16-bit parameter with a wider master copy:
    master[i] += alpha * grad[i] in `sdtype`, as `axpy` computes it, then
    param[i] = master[i] rounded to `dtype`.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the master copy.

    Args:
        param: The parameter, overwritten.
        master: The master copy, updated in place.
        grad: The gradient.
        alpha: The factor of the gradient, minus the learning rate.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm param, imm master, imm grad, imm alpha}:
        var x = (
            grad.unsafe_load[width=w](i)
            .cast[sdtype]()
            .fma(alpha, master.unsafe_load[width=w](i))
        )
        master.unsafe_store(i, x)
        param.unsafe_store(i, x.cast[dtype]())

    parallel_vectorize[simd_width_of[sdtype]()](size, body)


def sgd_update[
    dtype: DType, sdtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    buf: MutPointer[Scalar[sdtype], _],
    size: Int,
    lr: Scalar[sdtype],
    momentum: Scalar[sdtype],
    keep: Scalar[sdtype],
    weight_decay: Scalar[sdtype],
    *,
    has_momentum: Bool,
    first: Bool,
    nesterov: Bool,
):
    """One SGD step with weight decay or momentum for `size` contiguous
    elements, in place.

    The order of the operations follows `torch.optim.SGD`:

    ```text
    d = g + weight_decay * p                    (if weight_decay != 0)
    buf = d                                     (first step with momentum)
    buf = momentum * buf + (1 - dampening) * d  (later steps)
    d = d + momentum * buf if nesterov else buf (with momentum)
    p = p - lr * d
    ```

    The decay, the buffer and the update are in `sdtype`. If it differs
    from `dtype` (a 16-bit parameter), the update goes to `master` and the
    parameter becomes it rounded; otherwise `master` is the parameter.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the buffer and the master copy.

    Args:
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        buf: The momentum buffer, unused without momentum.
        size: The number of elements.
        lr: The learning rate.
        momentum: The momentum factor.
        keep: 1 - dampening, the coefficient of the gradient in the buffer,
            computed on the host as torch computes it.
        weight_decay: The weight decay factor, 0 for none.
        has_momentum: Whether the group has momentum.
        first: Whether the buffer starts in this step.
        nesterov: Whether to use Nesterov momentum.
    """
    if not has_momentum:
        _sgd_loop[0, False](
            param, master, grad, buf, size, lr, momentum, 0, weight_decay
        )
        return
    if first:
        if nesterov:
            _sgd_loop[1, True](
                param, master, grad, buf, size, lr, momentum, keep, weight_decay
            )
        else:
            _sgd_loop[1, False](
                param, master, grad, buf, size, lr, momentum, keep, weight_decay
            )
    elif nesterov:
        _sgd_loop[2, True](
            param, master, grad, buf, size, lr, momentum, keep, weight_decay
        )
    else:
        _sgd_loop[2, False](
            param, master, grad, buf, size, lr, momentum, keep, weight_decay
        )


@always_inline
def _sgd_loop[
    dtype: DType, sdtype: DType, //, mode: Int, nesterov: Bool
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    buf: MutPointer[Scalar[sdtype], _],
    size: Int,
    lr: Scalar[sdtype],
    momentum: Scalar[sdtype],
    keep: Scalar[sdtype],
    weight_decay: Scalar[sdtype],
):
    """The loop of `sgd_update`. `mode` is 0 without momentum, 1 for the
    first step of the buffer and 2 for later steps; `keep` is
    1 - dampening."""
    var alpha = -lr

    def body[
        w: Int
    ](i: Int) {
        imm param,
        imm master,
        imm grad,
        imm buf,
        imm momentum,
        imm keep,
        imm weight_decay,
        imm alpha,
    }:
        var d = grad.unsafe_load[width=w](i).cast[sdtype]()
        var p = master.unsafe_load[width=w](i)
        if weight_decay != 0:
            d = p.fma(weight_decay, d)
        comptime if mode != 0:
            var b: SIMD[sdtype, w]
            comptime if mode == 1:
                b = d
            else:
                b = d.fma(keep, buf.unsafe_load[width=w](i) * momentum)
            buf.unsafe_store(i, b)
            comptime if nesterov:
                d = b.fma(momentum, d)
            else:
                d = b
        p = d.fma(alpha, p)
        master.unsafe_store(i, p)
        comptime if dtype != sdtype:
            param.unsafe_store(i, p.cast[dtype]())

    parallel_vectorize[simd_width_of[sdtype]()](size, body)


@always_inline
def adam_update[
    dtype: DType, sdtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    m: MutPointer[Scalar[sdtype], _],
    v: MutPointer[Scalar[sdtype], _],
    size: Int,
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    keep1: Scalar[sdtype],
    keep2: Scalar[sdtype],
    step_size: Scalar[sdtype],
    bias_correction2_sqrt: Scalar[sdtype],
    weight_decay: Scalar[sdtype] = 0,
    factor: Scalar[sdtype] = 1,
    decoupled: Bool = False,
):
    """One Adam step for `size` contiguous elements, in place.

    The order of the operations and their rounding follow
    `torch.optim.Adam` on the CPU, with `keep1` = 1 - beta1 and
    `keep2` = 1 - beta2:

    ```text
    g = fma(weight_decay, p, g)                    (coupled decay)
    p = p * factor                                 (decoupled decay)
    m = lerp(m, g, keep1)
    v = fma(keep2 * g, g, v * beta2)
    p = p + (-step_size * m) / (sqrt(v) / bias_correction2_sqrt + eps)
    ```

    `fma` rounds once, and every other product and sum is rounded on its
    own (`_mul_rn`), never contracted. `lerp` is torch's: below a weight
    of 0.5 it is `fma(keep1, g - m, m)`, otherwise
    `fma(keep1 - 1, g - m, g)`. Like torch, it skips the decay when
    `weight_decay` is 0. torch's float32 square root on the CPU (MKL) is
    not always correctly rounded; this one is.

    The scalars come from Float64 values, each rounded once, as torch
    rounds its Python floats: `keep1`, `keep2`, the step size
    `lr / (1 - beta1**t)`, `bias_correction2_sqrt` = `(1 - beta2**t)**0.5`
    and the decoupled decay `factor` = `1 - lr * weight_decay`.

    The moments and the update are in `sdtype`. If it differs from `dtype`
    (a 16-bit parameter), the update goes to `master` and the parameter
    becomes it rounded; otherwise `master` is the parameter itself.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the moments and the master copy.

    Args:
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        m: The first moment, updated in place.
        v: The second moment, updated in place.
        size: The number of elements.
        beta2: The decay rate of the second moment.
        eps: The term added to the denominator.
        keep1: 1 - beta1, the weight of the gradient in the first moment.
        keep2: 1 - beta2, the weight of its square in the second moment.
        step_size: The learning rate divided by `1 - beta1**t`.
        bias_correction2_sqrt: The square root of `1 - beta2**t`.
        weight_decay: The weight decay factor, 0 for none.
        factor: `1 - lr * weight_decay`, for decoupled decay.
        decoupled: Whether to decay the parameter instead of the gradient.
    """
    if weight_decay == 0:
        _adam_loop[0](
            param,
            master,
            grad,
            m,
            v,
            size,
            beta2,
            eps,
            keep1,
            keep2,
            step_size,
            bias_correction2_sqrt,
            0,
        )
    elif decoupled:
        _adam_loop[2](
            param,
            master,
            grad,
            m,
            v,
            size,
            beta2,
            eps,
            keep1,
            keep2,
            step_size,
            bias_correction2_sqrt,
            factor,
        )
    else:
        _adam_loop[1](
            param,
            master,
            grad,
            m,
            v,
            size,
            beta2,
            eps,
            keep1,
            keep2,
            step_size,
            bias_correction2_sqrt,
            weight_decay,
        )


@always_inline
def _adam_loop[
    dtype: DType, sdtype: DType, //, decay: Int
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    m: MutPointer[Scalar[sdtype], _],
    v: MutPointer[Scalar[sdtype], _],
    size: Int,
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    keep1: Scalar[sdtype],
    keep2: Scalar[sdtype],
    step_size: Scalar[sdtype],
    bias_correction2_sqrt: Scalar[sdtype],
    factor: Scalar[sdtype],
):
    """The loop of `adam_update`. `decay` is 0 for none, 1 for coupled
    decay with `factor` the weight decay, 2 for decoupled decay with
    `factor` = 1 - lr * weight_decay."""
    var neg_step = -step_size
    # torch's lerp: the weight and the base of the fused multiply-add.
    var small = abs(keep1) < 0.5
    var weight = keep1 if small else keep1 - 1

    def body[
        w: Int
    ](i: Int) {
        imm param,
        imm master,
        imm grad,
        imm m,
        imm v,
        imm beta2,
        imm eps,
        imm keep2,
        imm neg_step,
        imm bias_correction2_sqrt,
        imm factor,
        imm small,
        imm weight,
    }:
        var g = grad.unsafe_load[width=w](i).cast[sdtype]()
        var p = master.unsafe_load[width=w](i)
        comptime if decay == 1:
            g = p.fma(factor, g)
        elif decay == 2:
            p = _mul_rn(p, SIMD[sdtype, w](factor))
        var m_old = m.unsafe_load[width=w](i)
        var m_new = (g - m_old).fma(weight, m_old if small else g)
        var v_new = _mul_rn(SIMD[sdtype, w](keep2), g).fma(
            g, _mul_rn(v.unsafe_load[width=w](i), SIMD[sdtype, w](beta2))
        )
        var denom = sqrt(v_new) / bias_correction2_sqrt + eps
        m.unsafe_store(i, m_new)
        v.unsafe_store(i, v_new)
        p = p + _mul_rn(SIMD[sdtype, w](neg_step), m_new) / denom
        master.unsafe_store(i, p)
        comptime if dtype != sdtype:
            param.unsafe_store(i, p.cast[dtype]())

    parallel_vectorize[simd_width_of[sdtype]()](size, body)


def rmsprop_update[
    dtype: DType, sdtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    square_avg: MutPointer[Scalar[sdtype], _],
    grad_avg: MutPointer[Scalar[sdtype], _],
    buf: MutPointer[Scalar[sdtype], _],
    size: Int,
    lr: Scalar[sdtype],
    alpha: Scalar[sdtype],
    eps: Scalar[sdtype],
    weight_decay: Scalar[sdtype],
    momentum: Scalar[sdtype],
    keep: Scalar[sdtype],
    *,
    centered: Bool,
    has_momentum: Bool,
):
    """One RMSprop step for `size` contiguous elements, in place.

    The order of the operations follows `torch.optim.RMSprop`, with
    `keep` = 1 - alpha:

    ```text
    g = fma(weight_decay, p, g)              (if weight_decay != 0)
    square_avg = fma(keep * g, g, square_avg * alpha)
    grad_avg = lerp(grad_avg, g, keep)       (centered)
    avg = sqrt(fma(-grad_avg, grad_avg, square_avg)) + eps   (centered)
    avg = sqrt(square_avg) + eps             (otherwise)
    buf = buf * momentum + g / avg           (with momentum)
    p = fma(buf, -lr, p)                     (with momentum)
    p = p + (-lr * g) / avg                  (otherwise)
    ```

    Each line rounds as torch's CPU kernels do: `fma` rounds once, and
    every other product and sum is rounded on its own (`_mul_rn`), never
    contracted. `lerp` is torch's: below a weight of 0.5 it is
    `fma(keep, g - grad_avg, grad_avg)`, otherwise
    `fma(keep - 1, g - grad_avg, g)`.

    The buffers and the update are in `sdtype`. If it differs from `dtype`
    (a 16-bit parameter), the update goes to `master` and the parameter
    becomes it rounded; otherwise `master` is the parameter.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the buffers and the master copy.

    Args:
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        square_avg: The mean of the squared gradient, updated in place.
        grad_avg: The mean of the gradient, unused unless centered.
        buf: The momentum buffer, unused without momentum.
        size: The number of elements.
        lr: The learning rate.
        alpha: The decay rate of the means.
        eps: The term added to the denominator.
        weight_decay: The weight decay factor, 0 for none.
        momentum: The momentum factor.
        keep: 1 - alpha, computed on the host as torch computes it.
        centered: Whether to divide by the centered variance.
        has_momentum: Whether the group has momentum.
    """
    if centered:
        if has_momentum:
            _rmsprop_loop[True, True](
                param,
                master,
                grad,
                square_avg,
                grad_avg,
                buf,
                size,
                lr,
                alpha,
                eps,
                weight_decay,
                momentum,
                keep,
            )
        else:
            _rmsprop_loop[True, False](
                param,
                master,
                grad,
                square_avg,
                grad_avg,
                buf,
                size,
                lr,
                alpha,
                eps,
                weight_decay,
                momentum,
                keep,
            )
    elif has_momentum:
        _rmsprop_loop[False, True](
            param,
            master,
            grad,
            square_avg,
            grad_avg,
            buf,
            size,
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            keep,
        )
    else:
        _rmsprop_loop[False, False](
            param,
            master,
            grad,
            square_avg,
            grad_avg,
            buf,
            size,
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            keep,
        )


@always_inline
def _rmsprop_loop[
    dtype: DType, sdtype: DType, //, centered: Bool, has_momentum: Bool
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    square_avg: MutPointer[Scalar[sdtype], _],
    grad_avg: MutPointer[Scalar[sdtype], _],
    buf: MutPointer[Scalar[sdtype], _],
    size: Int,
    lr: Scalar[sdtype],
    alpha: Scalar[sdtype],
    eps: Scalar[sdtype],
    weight_decay: Scalar[sdtype],
    momentum: Scalar[sdtype],
    keep: Scalar[sdtype],
):
    """The loop of `rmsprop_update`."""
    var neg_lr = -lr
    # torch's lerp: the weight and the base of the fused multiply-add.
    var small = abs(keep) < 0.5
    var weight = keep if small else keep - 1

    def body[
        w: Int
    ](i: Int) {
        imm param,
        imm master,
        imm grad,
        imm square_avg,
        imm grad_avg,
        imm buf,
        imm alpha,
        imm eps,
        imm weight_decay,
        imm momentum,
        imm keep,
        imm neg_lr,
        imm small,
        imm weight,
    }:
        var g = grad.unsafe_load[width=w](i).cast[sdtype]()
        var p = master.unsafe_load[width=w](i)
        if weight_decay != 0:
            g = p.fma(weight_decay, g)
        var sa = _mul_rn(SIMD[sdtype, w](keep), g).fma(
            g, _mul_rn(square_avg.unsafe_load[width=w](i), alpha)
        )
        square_avg.unsafe_store(i, sa)
        var avg: SIMD[sdtype, w]
        comptime if centered:
            var ga = grad_avg.unsafe_load[width=w](i)
            ga = (g - ga).fma(weight, ga if small else g)
            grad_avg.unsafe_store(i, ga)
            avg = sqrt((-ga).fma(ga, sa))
        else:
            avg = sqrt(sa)
        avg = avg + eps
        comptime if has_momentum:
            var b = _mul_rn(buf.unsafe_load[width=w](i), momentum) + g / avg
            buf.unsafe_store(i, b)
            p = b.fma(neg_lr, p)
        else:
            p = p + neg_lr * g / avg
        master.unsafe_store(i, p)
        comptime if dtype != sdtype:
            param.unsafe_store(i, p.cast[dtype]())

    parallel_vectorize[simd_width_of[sdtype]()](size, body)


@always_inline
def _mul_rn[
    dtype: DType, width: SIMDLength, //
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """`a * b`, rounded on its own: the compiler never contracts it into a
    fused multiply-add, as it may contract `*` (`mul.rn` on NVIDIA GPUs).

    RMSprop rounds the products that torch rounds with this.
    """
    return SIMD[dtype, width](
        mlir_value=__mlir_op.`pop.mul`[
            fastmathFlags=__mlir_attr.`#pop.fmf<none>`
        ](a._mlir_value, b._mlir_value)
    )


# Adam's bias corrections `1 - beta**t`. torch computes them in Python
# from `beta**step`; Ember rounds beta**t to Float64 once, correctly (ties
# to even), before the subtraction, with the same code on the CPU and the
# GPU, so a state resumes on either device with the same bits. Python's
# `**` calls the C library's `pow`, which differs from the correctly
# rounded power by one Float64 step in rare cases.
#
# `_pow_dd` computes beta**t in double-double, about 106 bits. With
# u = 2**-53, each `_dd_square` or `_dd_mul_d` of a double-double
# x0 + x1 with |x1| <= u |x0| returns h + l with |l| <= u |h| and a
# relative error below 8 u**2 (1 + 6 u) < 2**-102.99: the product x0 * y0
# is exact (`_two_mul`), each of the at most three other roundings and the
# dropped x1 * y1 contribute at most u**2, 2 u**2 and 3 u**2 of |x0 y0|,
# and the final sum is exact. A multiplication tree for beta**t carries
# the error factor of each node once per use of its value, which is at
# most k - 1 factors for a node that computes beta**k. So any such tree,
# binary powering or one multiplication per step, returns
# beta**t (1 + theta) with |theta| <= (1 + 2**-102.99)**(t - 1) - 1, less
# than t * 2**-103 for t < 2**53. `_rounds_to_hi` assumes twice that,
# t * 2**-102, which also covers the rounding of the test itself. The
# bound holds while every value stays above 2**-900, where no product or
# error term underflows.


@always_inline
def _exp2(k: Int) -> Float64:
    """2**k, exactly, for -1074 <= k <= 1023."""
    if k >= -1022:
        return bitcast[DType.float64](UInt64(k + 1023) << 52)
    return bitcast[DType.float64](UInt64(1) << UInt64(k + 1074))


@always_inline
def _two_sum_fast(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """The rounded sum and its error, exact for |a| >= |b|."""
    var s = a + b
    return (s, b - (s - a))


@always_inline
def _two_mul(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """The rounded product and its error, exact without underflow."""
    var p = _mul_rn(a, b)
    return (p, a.fma(b, -p))


@always_inline
def _dd_square(x: Tuple[Float64, Float64]) -> Tuple[Float64, Float64]:
    """The square of a double-double, renormalized."""
    var p = _two_mul(x[0], x[0])
    var cross = _mul_rn(x[0], x[1])
    return _two_sum_fast(p[0], p[1] + (cross + cross))


@always_inline
def _dd_mul_d(
    x: Tuple[Float64, Float64], b: Float64
) -> Tuple[Float64, Float64]:
    """A double-double times a Float64, renormalized."""
    var p = _two_mul(x[0], b)
    return _two_sum_fast(p[0], p[1] + _mul_rn(x[1], b))


@always_inline
def _pow_dd(beta: Float64, t: UInt64) -> Tuple[Float64, Float64]:
    """beta**t in double-double for t >= 1, squaring from the top bit of
    `t` and multiplying by beta for each set bit below it."""
    var x = (beta, Float64(0))
    var bit = 62 - Int(count_leading_zeros(t))
    while bit >= 0:
        x = _dd_square(x)
        if (t >> UInt64(bit)) & 1 != 0:
            x = _dd_mul_d(x, beta)
        bit -= 1
    return x


@always_inline
def _rounds_to_hi(hi: Float64, lo: Float64, t: Float64) -> Bool:
    """Whether beta**t rounds to `hi`, given hi + lo from `_pow_dd` or
    its continuation, within t * 2**-102 * hi of beta**t, with
    2**-968 <= hi and hi = fl(hi + lo).

    Ziv's test: the error bound and |lo| must stay strictly inside the
    half gap to the neighbour on the side of lo, which is half as wide
    below a power of two. Strict, so a value on a midpoint fails. Each
    side is a power of two, so if the rounded sum is below it, so is the
    exact one.
    """
    var bits = bitcast[DType.uint64](hi)
    var half = _mul_rn(
        bitcast[DType.float64](bits & 0x7FF0000000000000), _exp2(-53)
    )
    var quarter = _mul_rn(half, 0.5)
    var err = _mul_rn(t * _exp2(-102), hi)
    var gap = half
    if lo < 0 and bits & 0xFFFFFFFFFFFFF == 0:
        gap = quarter
    return abs(lo) + err < gap and err < quarter


comptime _WIDE_LIMBS = 64
"""The most 32-bit limbs of `_pow_slow`'s bounds: 2048 bits."""

comptime _Limbs = Array[UInt32, _WIDE_LIMBS]
"""A significand of up to `_WIDE_LIMBS` 32-bit limbs, the least
significant first."""


@always_inline
def _wide_mul(
    mut x: _Limbs,
    mut e: Int,
    limbs: Int,
    square: Bool,
    b: UInt64,
    eb: Int,
    up: Bool,
    mut p: Array[UInt32, 2 * _WIDE_LIMBS],
):
    """Replace x * 2**e, a significand of `limbs` limbs with its top bit
    set, by its square if `square`, or else by its product with
    b * 2**eb, a 64-bit significand with its top bit set. The product is
    normalized and truncated to `limbs` limbs, or rounded up if `up`.
    `p` is scratch space."""
    var n = limbs if square else 2
    var total = limbs + n
    for k in range(total):
        p[k] = 0
    for i in range(limbs):
        var xi = UInt64(x[i])
        var carry = UInt64(0)
        for j in range(n):
            var y = (
                UInt64(x[j]) if square else (b >> UInt64(32 * j)) & 0xFFFFFFFF
            )
            var s = UInt64(p[i + j]) + xi * y + carry
            p[i + j] = UInt32(s & 0xFFFFFFFF)
            carry = s >> 32
        p[i + n] = UInt32(carry)
    # Keeping the top `limbs` of `total` limbs drops 32 * n bits.
    e += (e if square else eb) + 32 * n
    # Both factors have their top bit set, so the product's top bit is
    # the top or the next bit of `total` limbs.
    if p[total - 1] < 0x80000000:
        for k in range(total - 1, 0, -1):
            p[k] = (p[k] << 1) | (p[k - 1] >> 31)
        p[0] = p[0] << 1
        e -= 1
    var rest = UInt32(0)
    for k in range(n):
        rest |= p[k]
    var carry = UInt64(1) if up and rest != 0 else UInt64(0)
    for k in range(limbs):
        var s = UInt64(p[k + n]) + carry
        x[k] = UInt32(s & 0xFFFFFFFF)
        carry = s >> 32
    if carry != 0:
        x[limbs - 1] = 0x80000000
        e += 1


@always_inline
def _round_wide(x: _Limbs, e: Int, limbs: Int) -> Float64:
    """x * 2**e rounded to Float64, ties to even, subnormals included,
    for a significand of `limbs` limbs with its top bit set and a value
    below 2."""
    var k = e + 32 * limbs - 1
    var p = 53 if k >= -1022 else k + 1075
    if p < 0:
        return 0
    var top = (UInt64(x[limbs - 1]) << 32) | UInt64(x[limbs - 2])
    var q = UInt64(0) if p == 0 else top >> UInt64(64 - p)
    var round = (top >> UInt64(63 - p)) & 1
    var sticky = top & ((UInt64(1) << UInt64(63 - p)) - 1)
    for i in range(limbs - 2):
        sticky |= UInt64(x[i])
    if round != 0 and (sticky != 0 or q & 1 != 0):
        q += 1
    return Float64(q) * _exp2(k - p + 1)


@always_inline
def _pow_bounds(
    beta: Float64, t: UInt64, limbs: Int
) -> Tuple[Float64, Float64]:
    """The Float64 roundings of a lower and an upper bound of beta**t, for
    0 < beta < 1, 1 <= t < 2**53 and 2 <= limbs <= `_WIDE_LIMBS`.

    Binary powering on significands of `limbs` 32-bit limbs truncates each
    product for the lower bound and rounds it up for the upper one. Each
    such product is within a factor 1 +- 2**(1 - P) of the exact product
    of its factors, with P = 32 * limbs bits. As for `_pow_dd`, beta**t
    carries at most t - 1 of these factors, so the bounds are within a
    factor (1 + 2**(1 - P))**(t - 1) of beta**t, and their ratio is below
    1 + t * 2**(2 - P).
    """
    var bits = bitcast[DType.uint64](beta)
    var mant = bits & 0xFFFFFFFFFFFFF
    var e2 = -1074
    if bits >> 52 != 0:
        mant |= UInt64(1) << 52
        e2 = Int(bits >> 52) - 1075
    var lead = Int(count_leading_zeros(mant))
    var top = mant << UInt64(lead)
    var eb = e2 - lead
    var lo = _Limbs(fill=0)
    var hi = _Limbs(fill=0)
    var p = Array[UInt32, 2 * _WIDE_LIMBS](fill=0)
    lo[limbs - 1] = UInt32(top >> 32)
    lo[limbs - 2] = UInt32(top & 0xFFFFFFFF)
    hi[limbs - 1] = lo[limbs - 1]
    hi[limbs - 2] = lo[limbs - 2]
    var elo = eb - 32 * (limbs - 2)
    var ehi = elo
    var bit = 62 - Int(count_leading_zeros(t))
    while bit >= 0:
        _wide_mul(lo, elo, limbs, True, top, eb, False, p)
        _wide_mul(hi, ehi, limbs, True, top, eb, True, p)
        if (t >> UInt64(bit)) & 1 != 0:
            _wide_mul(lo, elo, limbs, False, top, eb, False, p)
            _wide_mul(hi, ehi, limbs, False, top, eb, True, p)
        # Below 2**-1075 the result is 0, and it only decreases.
        if ehi + 32 * limbs <= -1075:
            return (Float64(0), Float64(0))
        bit -= 1
    return (_round_wide(lo, elo, limbs), _round_wide(hi, ehi, limbs))


@always_inline
def _pow_odd_exact(beta: Float64, t: UInt64) -> Tuple[Bool, Float64]:
    """beta**t correctly rounded, ties to even, if the odd part of its
    significand has at most 64 bits, for 0 < beta < 1 and t >= 1.

    With beta = n * 2**-k and n odd, beta**t = n**t * 2**(-k t). If n**t
    fits in 64 bits, it is computed exactly and rounded once. Every power
    that is a Float64, or a midpoint between two neighbouring Float64
    values (2**-1075 between 0 and the smallest subnormal included), is
    q * 2**f with q odd and q < 2**54, so it takes this path.

    Returns:
        Whether the power took this path, and if so its rounding.
    """
    var bits = bitcast[DType.uint64](beta)
    var mant = bits & 0xFFFFFFFFFFFFF
    var e2 = -1074
    if bits >> 52 != 0:
        mant |= UInt64(1) << 52
        e2 = Int(bits >> 52) - 1075
    var zeros = Int(count_trailing_zeros(mant))
    var n = mant >> UInt64(zeros)
    var k = -(e2 + zeros)
    var odd = UInt64(1)
    if n == 1:
        # beta = 2**-k with k >= 1, so beta**t <= 2**-1076 rounds to 0.
        if t > 1075:
            return (True, Float64(0))
    else:
        # n >= 3, and 3**41 > 2**64.
        if t > 40:
            return (False, Float64(0))
        for _ in range(Int(t)):
            if odd > (~UInt64(0)) // n:
                return (False, Float64(0))
            odd *= n
    var lead = Int(count_leading_zeros(odd))
    var top = odd << UInt64(lead)
    var x = _Limbs(fill=0)
    x[1] = UInt32(top >> 32)
    x[0] = UInt32(top & 0xFFFFFFFF)
    return (True, _round_wide(x, -k * Int(t) - lead, 2))


@no_inline
def _pow_slow[
    start_bits: Int = 256, max_bits: Int = 32 * _WIDE_LIMBS
](beta: Float64, t: UInt64) -> Float64:
    """beta**t correctly rounded, ties to even, for 0 <= beta < 1 and
    1 <= t < 2**53, without the double-double approximation.

    A power whose odd part fits in 64 bits, which includes every Float64
    and every midpoint, is rounded exactly (`_pow_odd_exact`). Every
    other power is neither, so it lies strictly between two midpoints.
    `_pow_bounds` then gives a lower and an upper bound with `start_bits`
    bits, rounded up to whole 32-bit limbs, at least 64. Rounding is
    monotone, so where both round alike, so does beta**t. Otherwise this
    doubles the bits and tries again, up to `max_bits`, 2048 by default.
    The bounds agree once their ratio, below 1 + t * 2**(2 - P) at P
    bits, is less than the distance of beta**t from the nearest midpoint.
    No fixed P bounds that distance below: with beta = n * 2**-k and n
    odd, the only general lower bound is 2**(-k t), so the bits needed
    can grow with t.

    If the bounds still differ at `max_bits`, this returns the rounding
    of the lower bound. The choice is integer arithmetic, so the CPU and
    the GPU make it alike. It is one Float64 step below the correct one
    only if beta**t lies within a factor 1 + t * 2**(2 - max_bits),
    below 1 + 2**-1993 at 2048 bits, above a midpoint. If the bits of
    beta**t beyond the 54th behave as random, that has a chance below
    t * 2**-1993 per (beta, t). No such case is known.

    Parameters:
        start_bits: The bits of the first bounds. Tests start lower to
            make the bounds differ.
        max_bits: The most bits of the bounds. Tests lower it to reach
            the final choice.

    Args:
        beta: The base.
        t: The exponent.

    Returns:
        beta**t correctly rounded.
    """
    if beta == 0:
        return beta
    var exact = _pow_odd_exact(beta, t)
    if exact[0]:
        return exact[1]
    comptime first = min(max((start_bits + 31) // 32, 2), _WIDE_LIMBS)
    comptime last = min(max(max_bits // 32, first), _WIDE_LIMBS)
    var limbs = first
    while True:
        var r = _pow_bounds(beta, t, limbs)
        if r[0] == r[1] or limbs >= last:
            return r[0]
        limbs = min(2 * limbs, last)


def _pow_rn(beta: Float64, t: UInt64) -> Float64:
    """beta**t correctly rounded to Float64, ties to even, for
    0 <= beta < 1 and 1 <= t < 2**53."""
    if t == 1:
        return beta
    var x = _pow_dd(beta, t)
    if x[0] >= _exp2(-899) and _rounds_to_hi(x[0], x[1], Float64(t)):
        return x[0]
    return _pow_slow(beta, t)


@always_inline
def _bias_correction(beta: Float64, t: UInt64) -> Float64:
    """`1 - beta**t` with beta**t correctly rounded first, for
    0 <= beta < 1 and 1 <= t < 2**53.

    Below 2**-58 the double-double bounds beta**t below 2**-54, where
    `1 - beta**t` rounds to 1 whatever beta**t rounds to.
    """
    if t == 1:
        return 1 - beta
    var x = _pow_dd(beta, t)
    if x[0] < _exp2(-58):
        return 1
    if _rounds_to_hi(x[0], x[1], Float64(t)):
        return 1 - x[0]
    return 1 - _pow_slow(beta, t)


@always_inline
def _running_correction(
    beta: Float64,
    t: Float64,
    mut hi: Float64,
    mut lo: Float64,
    mut base: Float64,
) -> Float64:
    """`_bias_correction(beta, t)` from beta**(t - 1) in double-double.

    `hi + lo` holds the power of the previous step for `base`. This step
    multiplies it by beta once, or starts it at beta for t = 1, or
    recomputes it with `_pow_dd` when beta differs from `base` (a changed
    setting, or NaN after a restore). Every way builds a multiplication
    tree for beta**t, so the bound of `_rounds_to_hi` holds. Below 2**-58
    it keeps the power: beta**t only decreases, and the correction is 1.
    """
    if t == 1:
        hi = beta
        lo = 0
        base = beta
    elif base == beta:
        if hi >= _exp2(-58):
            var x = _dd_mul_d((hi, lo), beta)
            hi = x[0]
            lo = x[1]
    else:
        var x = _pow_dd(beta, UInt64(Int(t)))
        hi = x[0]
        lo = x[1]
        base = beta
    if hi < _exp2(-58):
        return 1
    if _rounds_to_hi(hi, lo, t):
        return 1 - hi
    return 1 - _pow_slow(beta, UInt64(Int(t)))
