"""Update loops of the optimizers in `ember.optim`.

Plain SGD uses `axpy` from `ember.kernels.cpu.elementwise`; SGD with
weight decay or momentum and the optimizers with state (Adam, RMSprop)
have a fused loop here that reads each element once.
"""

from std.math import sqrt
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
    beta1: Scalar[sdtype],
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    step_size: Scalar[sdtype],
    bias_correction2_sqrt: Scalar[sdtype],
    lr: Scalar[sdtype] = 0,
    weight_decay: Scalar[sdtype] = 0,
    decoupled: Bool = False,
):
    """One Adam step for `size` contiguous elements, in place.

    The order of the operations follows `torch.optim.Adam`:

    ```text
    g = g + weight_decay * p                   (coupled decay)
    p = p * (1 - lr * weight_decay)            (decoupled decay)
    m = m + (1 - beta1) * (g - m)
    v = beta2 * v + (1 - beta2) * g * g
    p = p - step_size * m / (sqrt(v) / bias_correction2_sqrt + eps)
    ```

    Like torch, it skips the decay when `weight_decay` is 0.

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
        beta1: The decay rate of the first moment.
        beta2: The decay rate of the second moment.
        eps: The term added to the denominator.
        step_size: The learning rate divided by `1 - beta1**t`.
        bias_correction2_sqrt: The square root of `1 - beta2**t`.
        lr: The learning rate of the group, for decoupled decay.
        weight_decay: The weight decay factor.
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
            beta1,
            beta2,
            eps,
            step_size,
            bias_correction2_sqrt,
            0,
        )
    elif decoupled:
        # 1 - lr * weight_decay in Float64, as the GPU kernel computes it.
        _adam_loop[2](
            param,
            master,
            grad,
            m,
            v,
            size,
            beta1,
            beta2,
            eps,
            step_size,
            bias_correction2_sqrt,
            Scalar[sdtype](1 - Float64(lr) * Float64(weight_decay)),
        )
    else:
        _adam_loop[1](
            param,
            master,
            grad,
            m,
            v,
            size,
            beta1,
            beta2,
            eps,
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
    beta1: Scalar[sdtype],
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    step_size: Scalar[sdtype],
    bias_correction2_sqrt: Scalar[sdtype],
    factor: Scalar[sdtype],
):
    """The loop of `adam_update`. `decay` is 0 for none, 1 for coupled
    decay with `factor` the weight decay, 2 for decoupled decay with
    `factor` = 1 - lr * weight_decay."""
    var one_minus_beta1 = 1 - beta1
    var one_minus_beta2 = 1 - beta2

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
        imm step_size,
        imm bias_correction2_sqrt,
        imm one_minus_beta1,
        imm one_minus_beta2,
        imm factor,
    }:
        var g = grad.unsafe_load[width=w](i).cast[sdtype]()
        var p_old = master.unsafe_load[width=w](i)
        comptime if decay == 1:
            g = p_old.fma(factor, g)
        elif decay == 2:
            p_old = p_old * factor
        var m_old = m.unsafe_load[width=w](i)
        var m_new = (g - m_old).fma(one_minus_beta1, m_old)
        var v_new = (g * g).fma(
            one_minus_beta2, v.unsafe_load[width=w](i) * beta2
        )
        var denom = sqrt(v_new) / bias_correction2_sqrt + eps
        m.unsafe_store(i, m_new)
        v.unsafe_store(i, v_new)
        var p = p_old - step_size * m_new / denom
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
