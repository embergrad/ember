"""Small GPU kernels of a training step: the bias add, scaling by a value
that is on the GPU, the optimizer updates and the softmax cross-entropy.

They are memory-bound or tiny. What matters is that none of them needs a
value from the host that changes between steps: a step scales its loss
gradient by the gradient of the loss, which is on the GPU, and Adam counts
the steps of each parameter on the GPU, as SGD counts its momentum
steps and RMSprop its steps. So a captured step (`ember.tensor.capture`)
gives the same results as the same step run eagerly, at every replay.

The launch functions queue the kernel on the context's stream and return
without waiting.
"""

from std.math import ceildiv, inf, nan, sqrt
from std.sys import llvm_intrinsic
from ember.kernels.cpu.activation import exponential, log

from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.warp import shuffle_xor

from ember.kernels.gpu.elementwise import GpuPointer, _aligned
from ember.kernels.cpu.optim import _mul_rn, _running_correction

comptime _BLOCK = 256
"""Threads per block."""


@always_inline
def _blocks(size: Int) -> Int:
    return max(1, ceildiv(size, _BLOCK))


def _add_rows_kernel[
    dtype: DType
](
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    row: GpuPointer[dtype],
    size: Int64,
    cols: Int64,
):
    var i = Int(global_idx.x)
    if i < Int(size):
        dst.unsafe_store(i, a.unsafe_load(i) + row.unsafe_load(i % Int(cols)))


def add_rows[
    dtype: DType, //
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    row: GpuPointer[dtype],
    rows: Int,
    cols: Int,
) raises:
    """Queue dst[i, j] = a[i, j] + row[j] for a contiguous [rows, cols]
    matrix, as for a bias.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a`.
        a: The matrix.
        row: The row added to each row of `a`, `cols` elements.
        rows: The rows of `a`.
        cols: The columns of `a`.

    Raises:
        An error if the launch fails.
    """
    var size = rows * cols
    if size == 0:
        return
    ctx.enqueue_function[_add_rows_kernel[dtype]](
        dst,
        a,
        row,
        Int64(size),
        Int64(cols),
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


def _scale_kernel[
    dtype: DType
](
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    s: GpuPointer[dtype],
    factor: Float64,
    size: Int64,
):
    var i = Int(global_idx.x)
    if i < Int(size):
        var k = Scalar[dtype](Float64(s.unsafe_load(0)) * factor)
        dst.unsafe_store(i, src.unsafe_load(i) * k)


def scale[
    dtype: DType, //
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    s: GpuPointer[dtype],
    factor: Float64,
    size: Int,
) raises:
    """Queue dst[i] = src[i] * (s[0] * factor): the scale `s` is read on the
    GPU when the kernel runs, e.g. the gradient of a loss.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `src`.
        src: The input.
        s: One element on the GPU.
        factor: A constant factor.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    ctx.enqueue_function[_scale_kernel[dtype]](
        dst,
        src,
        s,
        factor,
        Int64(size),
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


def _fill_scaled_kernel[
    dtype: DType
](dst: GpuPointer[dtype], s: GpuPointer[dtype], factor: Float64, size: Int64):
    var i = Int(global_idx.x)
    if i < Int(size):
        dst.unsafe_store(i, Scalar[dtype](Float64(s.unsafe_load(0)) * factor))


def fill_scaled[
    dtype: DType, //
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    s: GpuPointer[dtype],
    factor: Float64,
    size: Int,
) raises:
    """Queue dst[i] = s[0] * factor for every element.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output.
        s: One element on the GPU.
        factor: A constant factor.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    ctx.enqueue_function[_fill_scaled_kernel[dtype]](
        dst, s, factor, Int64(size), grid_dim=_blocks(size), block_dim=_BLOCK
    )


comptime SGD_COUNT_CHUNK = 1024
"""Parameters per launch of `sgd_count`: the bits of its mask."""


def _sgd_count_kernel(
    steps: GpuPointer[DType.int64],
    first: Int64,
    size: Int64,
    mask: SIMD[DType.uint64, SGD_COUNT_CHUNK // 64],
):
    var j = Int(global_idx.x)
    if j >= Int(size):
        return
    if (mask[j // 64] >> UInt64(j % 64)) & 1 == 0:
        return
    var i = Int(first) + j
    steps.unsafe_store(i, steps.unsafe_load(i) + 1)


def sgd_count(
    ctx: DeviceContext,
    steps: GpuPointer[DType.int64],
    first: Int,
    size: Int,
    mask: SIMD[DType.uint64, SGD_COUNT_CHUNK // 64],
) raises:
    """Queue one step of the momentum step counts for up to
    `SGD_COUNT_CHUNK` parameters from `first`, one thread each.

    Parameter `first + j` counts if bit `j` of `mask` is set. A count of 1
    after this launch means that the momentum buffer starts in this step.
    The mask is a kernel argument, so a captured step counts the parameters
    that had a gradient when it was recorded. `sgd_momentum` reads the
    count in a later launch, so no thread reads a count that another block
    of the same launch writes.

    Args:
        ctx: The context of the GPU that holds the memory.
        steps: One int64 step count per parameter.
        first: The first parameter of the chunk.
        size: The parameters in the chunk, at most `SGD_COUNT_CHUNK`.
        mask: The parameters that count, one bit each.

    Raises:
        An error if the launch fails.
    """
    ctx.enqueue_function[_sgd_count_kernel](
        steps,
        Int64(first),
        Int64(size),
        mask,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


def _sgd_momentum_kernel[
    dtype: DType, sdtype: DType, nesterov: Bool
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    buf: GpuPointer[sdtype],
    size: Int64,
    settings: GpuPointer[sdtype],
    step: GpuPointer[DType.int64],
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var lr = settings.unsafe_load(0)
    var momentum = settings.unsafe_load(1)
    var wd = settings.unsafe_load(3)
    var p = master.unsafe_load(i)
    var d = grad.unsafe_load(i).cast[sdtype]()
    if wd != 0:
        d = p.fma(wd, d)
    var b = d
    if step.unsafe_load(0) != 1:
        b = d.fma(settings.unsafe_load(4), buf.unsafe_load(i) * momentum)
    buf.unsafe_store(i, b)
    comptime if nesterov:
        d = b.fma(momentum, d)
    else:
        d = b
    p = d.fma(-lr, p)
    master.unsafe_store(i, p)
    comptime if dtype != sdtype:
        param.unsafe_store(i, p.cast[dtype]())


def sgd_momentum[
    dtype: DType, sdtype: DType, //, nesterov: Bool = False
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    buf: GpuPointer[sdtype],
    size: Int,
    settings: GpuPointer[sdtype],
    step: GpuPointer[DType.int64],
) raises:
    """Queue one SGD update with momentum, with the formula of the CPU loop
    (`ember.kernels.cpu.optim.sgd_update`).

    The kernel reads the group's settings when it runs: lr, momentum and
    weight_decay at offsets 0, 1 and 3 of `settings`, and at offset 4
    1 - dampening, which the host computes. A weight decay of 0 skips the
    decay. `step`, which `sgd_count` advanced for
    this step, is 1 when the buffer starts now: then it becomes the
    gradient, without dampening, as in torch.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the buffer and the master copy.
        nesterov: Whether to use Nesterov momentum.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        buf: The momentum buffer, updated in place.
        size: The number of elements.
        settings: The settings row of the parameter's group.
        step: The parameter's momentum step count from `sgd_count`.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    ctx.enqueue_function[_sgd_momentum_kernel[dtype, sdtype, nesterov]](
        param,
        master,
        grad,
        buf,
        Int64(size),
        settings,
        step,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


comptime _SGD_VECTOR_MIN = 65536
"""Minimum update size for sharing a rate load across four elements.
Small tensors need the thread parallelism of the scalar path.
"""


def _axpy_kernel[
    dtype: DType, width: Int
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    lr: GpuPointer[dtype],
    decay: GpuPointer[dtype],
    size: Int64,
):
    var i = Int(global_idx.x) * width
    var wd = decay.unsafe_load(0)
    comptime if width > 1:
        if i + width <= Int(size):
            var scale = SIMD[dtype, width](-lr.unsafe_load(0))
            var y_old = y.unsafe_load[width=width, alignment=16](i)
            var d = x.unsafe_load[width=width, alignment=16](i)
            if wd != 0:
                d = y_old.fma(wd, d)
            y.unsafe_store[alignment=16](i, d.fma(scale, y_old))
            return
        for j in range(i, Int(size)):
            var d = x.unsafe_load(j)
            if wd != 0:
                d = y.unsafe_load(j).fma(wd, d)
            y.unsafe_store(j, d.fma(-lr.unsafe_load(0), y.unsafe_load(j)))
    else:
        if i < Int(size):
            var d = x.unsafe_load(i)
            if wd != 0:
                d = y.unsafe_load(i).fma(wd, d)
            y.unsafe_store(i, d.fma(-lr.unsafe_load(0), y.unsafe_load(i)))


def axpy[
    dtype: DType, //
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    lr: GpuPointer[dtype],
    decay: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue y[i] = -lr * (x[i] + decay * y[i]) + y[i], as fused
    multiply-adds in the order of the CPU loops: the SGD update without
    momentum. A decay of 0 skips its term, so the update is then one fused
    multiply-add, as in `axpy` on the CPU.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        y: The vector updated in place.
        x: The vector added.
        lr: Device pointer to the group learning rate.
        decay: Device pointer to the group weight decay.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    comptime if dtype == DType.float32:
        if size >= _SGD_VECTOR_MIN and _aligned(y, x):
            ctx.enqueue_function[_axpy_kernel[dtype, 4]](
                y,
                x,
                lr,
                decay,
                Int64(size),
                grid_dim=_blocks(ceildiv(size, 4)),
                block_dim=_BLOCK,
            )
            return
    ctx.enqueue_function[_axpy_kernel[dtype, 1]](
        y, x, lr, decay, Int64(size), grid_dim=_blocks(size), block_dim=_BLOCK
    )


def _sgd_master_kernel[
    dtype: DType, sdtype: DType, width: Int
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    lr: GpuPointer[sdtype],
    decay: GpuPointer[sdtype],
    size: Int64,
):
    var i = Int(global_idx.x) * width
    var wd = decay.unsafe_load(0)
    comptime if width > 1:
        if i + width <= Int(size):
            var scale = SIMD[sdtype, width](-lr.unsafe_load(0))
            var m = master.unsafe_load[width=width, alignment=16](i)
            var d = grad.unsafe_load[width=width, alignment=8](i).cast[sdtype]()
            if wd != 0:
                d = m.fma(wd, d)
            var w = d.fma(scale, m)
            master.unsafe_store[alignment=16](i, w)
            param.unsafe_store[alignment=8](i, w.cast[dtype]())
            return
    for j in range(i, min(i + width, Int(size))):
        var m = master.unsafe_load(j)
        var d = grad.unsafe_load(j).cast[sdtype]()
        if wd != 0:
            d = m.fma(wd, d)
        var w = d.fma(-lr.unsafe_load(0), m)
        master.unsafe_store(j, w)
        param.unsafe_store(j, w.cast[dtype]())


def sgd_master[
    dtype: DType, sdtype: DType, //
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    lr: GpuPointer[sdtype],
    decay: GpuPointer[sdtype],
    size: Int,
) raises:
    """Queue the SGD update without momentum of a 16-bit parameter that
    keeps a wider master copy: master[i] += -lr * (grad[i] + decay *
    master[i]) in `sdtype`, as in `axpy`, then param[i] = master[i] rounded
    to `dtype`.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the master copy.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter, overwritten.
        master: The master copy, updated in place.
        grad: The gradient.
        lr: Device pointer to the group learning rate.
        decay: Device pointer to the group weight decay.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    comptime if dtype == DType.bfloat16 and sdtype == DType.float32:
        if (
            size >= _SGD_VECTOR_MIN
            and _aligned(param, grad)
            and _aligned(master, master)
        ):
            ctx.enqueue_function[_sgd_master_kernel[dtype, sdtype, 4]](
                param,
                master,
                grad,
                lr,
                decay,
                Int64(size),
                grid_dim=_blocks(ceildiv(size, 4)),
                block_dim=_BLOCK,
            )
            return
    ctx.enqueue_function[_sgd_master_kernel[dtype, sdtype, 1]](
        param,
        master,
        grad,
        lr,
        decay,
        Int64(size),
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


comptime ADAM_COUNT_CHUNK = 1024
"""Parameters per launch of `adam_count`: the bits of its mask."""
comptime ADAM_COUNT_BOUNDS = 16
"""Group starts within one chunk that `adam_count` takes by value."""
comptime ADAM_COUNT_COLUMNS = 10
"""Float64 values per parameter that `adam_count` keeps: the step count,
the step size, the square root of the second bias correction and the
decoupled decay factor, then for beta1 and for beta2 the power of the
last counted step in double-double and the beta it is for."""


def _adam_count_kernel[
    sdtype: DType, from_slots: Bool
](
    counts: GpuPointer[DType.float64],
    slots: GpuPointer[DType.int32],
    settings: GpuPointer[sdtype],
    columns: Int64,
    first: Int64,
    size: Int64,
    mask: SIMD[DType.uint64, ADAM_COUNT_CHUNK // 64],
    first_slot: Int32,
    bounds: SIMD[DType.int32, ADAM_COUNT_BOUNDS],
):
    # Adjacent lanes run the two Float64 powers in parallel. The size and
    # mask checks always keep or discard both lanes of a pair together.
    var j = Int(global_idx.x) // 2
    if j >= Int(size):
        return
    # Select the mask word and the group in registers. A dynamic index into
    # a by-value vector, or a load of the group, would delay the loads of
    # the count and the settings that the powers wait for.
    var word = UInt64(0)
    comptime for k in range(ADAM_COUNT_CHUNK // 64):
        if j // 64 == k:
            word = mask[k]
    if (word >> UInt64(j % 64)) & 1 == 0:
        return
    var i = Int(first) + j
    var slot: Int
    comptime if from_slots:
        slot = Int(slots.unsafe_load(i))
    else:
        slot = Int(first_slot) + Int(
            bounds.le(SIMD[DType.int32, ADAM_COUNT_BOUNDS](Int32(j)))
            .cast[DType.int32]()
            .reduce_add()
        )
    var row = slot * Int(columns)
    var out = ADAM_COUNT_COLUMNS * i
    var second = Int(global_idx.x) % 2
    # Issue the settings and power loads before the lanes wait for the
    # shared count. Each lane keeps the power of its beta.
    var lr = Float64(settings.unsafe_load(row))
    var beta = Float64(settings.unsafe_load(row + 1 + second))
    var decay = Float64(settings.unsafe_load(row + 4))
    var power = out + 4 + 3 * second
    var hi = counts.unsafe_load(power)
    var lo = counts.unsafe_load(power + 1)
    var base = counts.unsafe_load(power + 2)
    # Only the even lane reads and writes the counter. Share its new value
    # with the odd lane before either computes the bias correction.
    var t = Float64(0)
    if second == 0:
        t = counts.unsafe_load(out) + 1
    var other = shuffle_xor(t, UInt32(1))
    if second:
        t = other
    var correction = _running_correction(beta, t, hi, lo, base)
    counts.unsafe_store(power, hi)
    counts.unsafe_store(power + 1, lo)
    counts.unsafe_store(power + 2, base)
    if second:
        counts.unsafe_store(out + 2, _sqrt_rn(correction))
    else:
        counts.unsafe_store(out, t)
        counts.unsafe_store(out + 1, lr / correction)
        counts.unsafe_store(out + 3, 1 - _mul_rn(lr, decay))


def adam_count[
    sdtype: DType, //
](
    ctx: DeviceContext,
    counts: GpuPointer[DType.float64],
    slots: GpuPointer[DType.int32],
    settings: GpuPointer[sdtype],
    columns: Int,
    first: Int,
    size: Int,
    mask: SIMD[DType.uint64, ADAM_COUNT_CHUNK // 64],
    first_slot: Int,
    bounds: SIMD[DType.int32, ADAM_COUNT_BOUNDS],
) raises:
    """Queue one step of Adam's counts for up to `ADAM_COUNT_CHUNK`
    parameters from `first`, two threads each.

    Parameter `first + j` counts if bit `j` of `mask` is set: its step
    `t = counts[i, 0]` grows by one, and its bias corrections become
    `counts[i, 1] = lr / (1 - beta1**t)` and
    `counts[i, 2] = sqrt(1 - beta2**t)`, and its decoupled decay factor
    `counts[i, 3] = 1 - lr * weight_decay`, in Float64, with the settings
    of its group when the kernel runs. As in torch, which computes them
    in Python, the product `lr * weight_decay` is rounded before the
    subtraction, and so is `beta**t`, correctly. Each lane advances its
    beta's power by one double-double multiplication and rounds it with
    Ziv's test (`ember.kernels.cpu.optim._running_correction`), which
    gives the CPU's bits. The mask is a kernel argument, so a captured
    step counts the parameters that had a gradient when it was recorded.

    Parameters:
        sdtype: The element type of the settings: Float64, the settings as
            the caller gave them (`_Groups.exact_buffers`).

    Args:
        ctx: The context of the GPU that holds the memory.
        counts: [parameters, `ADAM_COUNT_COLUMNS`] Float64 values.
        slots: The group of each parameter.
        settings: [groups, columns] settings: lr, beta1, beta2, eps,
            weight_decay.
        columns: The settings per group.
        first: The first parameter of the chunk.
        size: The parameters in the chunk, at most `ADAM_COUNT_CHUNK`.
        mask: The parameters that count, one bit each.
        first_slot: The group of parameter `first`, or -1 to read every
            group from `slots` in a second variant of the kernel.
        bounds: The chunk index at which each later group starts, in
            order, with unused entries at least `size`. Groups cover
            consecutive parameters, so parameter `first + j` is in group
            `first_slot` plus the number of bounds at most `j`.

    Raises:
        An error if the launch fails.
    """
    if first_slot < 0:
        ctx.enqueue_function[_adam_count_kernel[sdtype, True]](
            counts,
            slots,
            settings,
            Int64(columns),
            Int64(first),
            Int64(size),
            mask,
            Int32(first_slot),
            bounds,
            grid_dim=_blocks(2 * size),
            block_dim=_BLOCK,
        )
        return
    ctx.enqueue_function[_adam_count_kernel[sdtype, False]](
        counts,
        slots,
        settings,
        Int64(columns),
        Int64(first),
        Int64(size),
        mask,
        Int32(first_slot),
        bounds,
        grid_dim=_blocks(2 * size),
        block_dim=_BLOCK,
    )


def _adam_kernel[
    dtype: DType, sdtype: DType, decoupled: Bool
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    m: GpuPointer[sdtype],
    v: GpuPointer[sdtype],
    size: Int64,
    settings: GpuPointer[sdtype],
    state: GpuPointer[DType.float64],
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var beta2 = settings.unsafe_load(2)
    var eps = settings.unsafe_load(3)
    var decay = settings.unsafe_load(4)
    var keep1 = settings.unsafe_load(5)
    var keep2 = settings.unsafe_load(6)
    var neg_step = -Scalar[sdtype](state.unsafe_load(1))
    var correction2_sqrt = Scalar[sdtype](state.unsafe_load(2))
    var g = grad.unsafe_load(i).cast[sdtype]()
    var w = master.unsafe_load(i)
    if decay != 0:
        comptime if decoupled:
            w = _mul_rn(w, Scalar[sdtype](state.unsafe_load(3)))
        else:
            g = w.fma(decay, g)
    # Rounded as the CPU loop rounds, with a correctly rounded square root.
    var m_old = m.unsafe_load(i)
    var m_new: Scalar[sdtype]
    if abs(keep1) < 0.5:
        m_new = (g - m_old).fma(keep1, m_old)
    else:
        m_new = (g - m_old).fma(keep1 - 1, g)
    var v_new = _mul_rn(keep2, g).fma(g, _mul_rn(v.unsafe_load(i), beta2))
    var denom = _sqrt_rn(v_new) / correction2_sqrt + eps
    m.unsafe_store(i, m_new)
    v.unsafe_store(i, v_new)
    w = w + _mul_rn(neg_step, m_new) / denom
    master.unsafe_store(i, w)
    comptime if dtype != sdtype:
        param.unsafe_store(i, w.cast[dtype]())


def adam_update[
    dtype: DType, sdtype: DType, //, decoupled: Bool = False
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    m: GpuPointer[sdtype],
    v: GpuPointer[sdtype],
    size: Int,
    settings: GpuPointer[sdtype],
    state: GpuPointer[DType.float64],
) raises:
    """Queue one Adam update, with the formula of the CPU loop
    (`ember.kernels.cpu.optim.adam_update`) and the bias corrections that
    `adam_count` left in `state`.

    The kernel reads the group's settings when it runs: beta2, eps and
    weight_decay at offsets 2 to 4 of `settings`, and 1 - beta1 and
    1 - beta2, which the host computes, at offsets 5 and 6. Decoupled
    decay scales the parameter by the factor `1 - lr * weight_decay` that
    `adam_count` computed in Float64. A weight decay of 0 skips the decay,
    as in torch. Each product and sum is rounded as torch rounds it on the
    CPU, with a correctly rounded square root.

    The moments and the update are in `sdtype`. If it differs from
    `dtype` (a 16-bit parameter), `master` is the parameter's wider copy:
    the update goes there and the parameter becomes it rounded to `dtype`.
    Otherwise `master` is the parameter itself.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the moments and the master copy.
        decoupled: Whether weight decay scales the parameter (AdamW)
            instead of adding to the gradient.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        m: The first moment, updated in place.
        v: The second moment, updated in place.
        size: The number of elements.
        settings: The settings row of the parameter's group.
        state: The parameter's row of the `adam_count` output.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    ctx.enqueue_function[_adam_kernel[dtype, sdtype, decoupled]](
        param,
        master,
        grad,
        m,
        v,
        Int64(size),
        settings,
        state,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


@always_inline
def _sqrt_rn[dtype: DType, //](x: Scalar[dtype]) -> Scalar[dtype]:
    """The correctly rounded square root (`sqrt.rn`). `std.math.sqrt` is
    approximate on NVIDIA GPUs for float32 (`sqrt.approx.ftz`)."""
    return llvm_intrinsic["llvm.sqrt", Scalar[dtype], has_side_effect=False](x)


def _rmsprop_kernel[
    dtype: DType, sdtype: DType, centered: Bool, momentum: Bool
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    square_avg: GpuPointer[sdtype],
    grad_avg: GpuPointer[sdtype],
    buf: GpuPointer[sdtype],
    size: Int64,
    settings: GpuPointer[sdtype],
    step: GpuPointer[DType.int64],
):
    var i = Int(global_idx.x)
    # Nothing else in this launch reads the step.
    if i == 0:
        step.unsafe_store(0, step.unsafe_load(0) + 1)
    if i >= Int(size):
        return
    var lr = settings.unsafe_load(0)
    var alpha = settings.unsafe_load(1)
    var eps = settings.unsafe_load(2)
    var wd = settings.unsafe_load(3)
    var keep = settings.unsafe_load(5)
    var p = master.unsafe_load(i)
    var g = grad.unsafe_load(i).cast[sdtype]()
    if wd != 0:
        g = p.fma(wd, g)
    # Rounded as the CPU loop rounds, with a correctly rounded square root.
    var sa = _mul_rn(keep, g).fma(g, _mul_rn(square_avg.unsafe_load(i), alpha))
    square_avg.unsafe_store(i, sa)
    var avg: Scalar[sdtype]
    comptime if centered:
        var ga = grad_avg.unsafe_load(i)
        if abs(keep) < 0.5:
            ga = (g - ga).fma(keep, ga)
        else:
            ga = (g - ga).fma(keep - 1, g)
        grad_avg.unsafe_store(i, ga)
        avg = _sqrt_rn((-ga).fma(ga, sa))
    else:
        avg = _sqrt_rn(sa)
    avg = avg + eps
    comptime if momentum:
        var b = _mul_rn(buf.unsafe_load(i), settings.unsafe_load(4)) + g / avg
        buf.unsafe_store(i, b)
        p = b.fma(-lr, p)
    else:
        p = p + -lr * g / avg
    master.unsafe_store(i, p)
    comptime if dtype != sdtype:
        param.unsafe_store(i, p.cast[dtype]())


def rmsprop_update[
    dtype: DType,
    sdtype: DType,
    //,
    centered: Bool = False,
    momentum: Bool = False,
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    square_avg: GpuPointer[sdtype],
    grad_avg: GpuPointer[sdtype],
    buf: GpuPointer[sdtype],
    size: Int,
    settings: GpuPointer[sdtype],
    step: GpuPointer[DType.int64],
) raises:
    """Queue one RMSprop update and count the step, with the formula of
    the CPU loop (`ember.kernels.cpu.optim.rmsprop_update`).

    The kernel reads the group's settings when it runs: lr, alpha, eps,
    weight_decay and momentum at offsets 0 to 4 of `settings`, and at
    offset 5 1 - alpha, which the host computes. A weight decay of 0
    skips the decay. Thread 0 adds 1 to `step`, which nothing else in the
    launch reads; no RMSprop formula depends on it. A parameter without
    elements thus still counts its step, as in torch.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the buffers and the master copy.
        centered: Whether to divide by the centered variance, which
            updates `grad_avg`.
        momentum: Whether the group has momentum, which updates `buf`.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        square_avg: The mean of the squared gradient, updated in place.
        grad_avg: The mean of the gradient, unused unless centered.
        buf: The momentum buffer, unused without momentum.
        size: The number of elements.
        settings: The settings row of the parameter's group.
        step: The parameter's step count.

    Raises:
        An error if the launch fails.
    """
    ctx.enqueue_function[_rmsprop_kernel[dtype, sdtype, centered, momentum]](
        param,
        master,
        grad,
        square_avg,
        grad_avg,
        buf,
        Int64(size),
        settings,
        step,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


comptime _ROWS_PER_BLOCK = 8
"""Rows of the cross-entropy per block: one warp each."""


def _cross_entropy_kernel[
    dtype: DType
](
    logits: GpuPointer[dtype],
    labels: GpuPointer[DType.int32],
    grad: GpuPointer[dtype],
    row_loss: GpuPointer[dtype],
    rows: Int64,
    cols: Int64,
):
    var lane = Int(thread_idx.x) % 32
    var r = Int(block_idx.x) * _ROWS_PER_BLOCK + Int(thread_idx.x) // 32
    if r >= Int(rows):
        return
    var n = Int(cols)
    var x = logits.unsafe_offset(r * n)
    var g = grad.unsafe_offset(r * n)
    var label = Int(labels.unsafe_load(r))
    # The row's maximum, then the sum of the exponentials, over the lanes.
    var row_max = Float32.MIN
    for j in range(lane, n, 32):
        row_max = max(row_max, Float32(x.unsafe_load(j)))
    comptime for e in range(5):
        row_max = max(row_max, shuffle_xor(row_max, UInt32(1 << e)))
    # Keep a winning target's unit contribution separate. Otherwise a
    # small tail disappears when added to one, erasing loss and gradient.
    var valid = label >= 0 and label < n
    var offset = Float32(x.unsafe_load(label)) - row_max if valid else Float32(
        0
    )
    var winner = valid and offset == 0
    var tail = Float32(0)
    for j in range(lane, n, 32):
        var term = exponential[DType.float32, 1](
            Float32(x.unsafe_load(j)) - row_max
        )
        tail += Float32(0) if winner and j == label else term
    comptime for e in range(5):
        tail += shuffle_xor(tail, UInt32(1 << e))
    var denom = tail + 1 if winner else tail
    var inv_rows = 1 / Float32(rows)
    # grad = (softmax - one_hot) / rows
    for j in range(lane, n, 32):
        var p = (
            exponential[DType.float32, 1](Float32(x.unsafe_load(j)) - row_max)
            / denom
        )
        if j == label:
            p = -tail / denom if winner else p - 1
        g.unsafe_store(j, Scalar[dtype](p * inv_rows))
    if lane == 0:
        var loss = Float32.MAX * 2  # inf for a label out of range
        if valid:
            loss = log[DType.float32, 1](denom) - offset
            if winner and tail < 1:
                # Correct log(1 + tail) for rounding in the addition.
                loss = tail if denom == 1 else loss * (tail / (denom - 1))
        row_loss.unsafe_store(r, Scalar[dtype](loss * inv_rows))


def cross_entropy[
    dtype: DType, //
](
    ctx: DeviceContext,
    logits: GpuPointer[dtype],
    labels: GpuPointer[DType.int32],
    grad: GpuPointer[dtype],
    row_loss: GpuPointer[dtype],
    rows: Int,
    cols: Int,
) raises:
    """Queue the softmax cross-entropy of each row and its gradient: one
    warp per row, in Float32.

    row_loss[i] is the loss of row i divided by `rows`, so their sum is the
    mean loss; a label out of range gives an infinite loss. grad is
    (softmax - one_hot) / rows, as on the CPU.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        logits: The scores, [rows, cols], contiguous.
        labels: The class of each row.
        grad: The gradient, [rows, cols].
        row_loss: The loss of each row over `rows`, `rows` elements.
        rows: The rows.
        cols: The classes.

    Raises:
        An error if the launch fails.
    """
    if rows == 0:
        return
    ctx.enqueue_function[_cross_entropy_kernel[dtype]](
        logits,
        labels,
        grad,
        row_loss,
        Int64(rows),
        Int64(cols),
        grid_dim=ceildiv(rows, _ROWS_PER_BLOCK),
        block_dim=32 * _ROWS_PER_BLOCK,
    )


# New classification paths keep the two numerators separate through
# division: a zero hard numerator over zero must not become +inf when
# smoothing contributes a positive numerator. The fourth sum counts bad
# labels, which take precedence even over an undefined mean.
comptime _CLASS_STATS = 4


@always_inline
def _store_class_row(
    stats: MutPointer[Float32, _],
    r: Int,
    reduced: Bool,
    hard: Float32,
    smooth: Float32,
    weight: Float32,
    invalid: Bool,
    s: Float32,
):
    if reduced:
        var base = r * _CLASS_STATS
        stats.unsafe_store(base, hard)
        stats.unsafe_store(base + 1, smooth)
        stats.unsafe_store(base + 2, weight)
        stats.unsafe_store(base + 3, Float32(Int(invalid)))
    else:
        var loss = (1 - s) * hard + s * smooth
        stats.unsafe_store(r, inf[DType.float32]() if invalid else loss)


@always_inline
def _ce_row[
    d: DType, //, lanes: Int
](
    logits: Pointer[Scalar[d], _],
    weights: Pointer[Float32, _],
    grad: MutPointer[Float32, _],
    stats: MutPointer[Float32, _],
    r: Int,
    n: Int,
    lane: Int,
    label: Int,
    ignored: Bool,
    weighted: Bool,
    reduced: Bool,
    s: Float32,
):
    var g = grad.unsafe_offset(r * n)
    if ignored or label < 0 or label >= n:
        for j in range(lane, n, lanes):
            g.unsafe_store(j, 0)
        if lane == 0:
            _store_class_row(stats, r, reduced, 0, 0, 0, not ignored, s)
        return

    var x = logits.unsafe_offset(r * n)
    var peak = Float32.MIN
    for j in range(lane, n, lanes):
        peak = max(peak, Float32(x.unsafe_load(j)))
    comptime if lanes == 32:
        comptime for e in range(5):
            peak = max(peak, shuffle_xor(peak, UInt32(1 << e)))
    var offset = Float32(x.unsafe_load(label)) - peak
    var winner = offset == 0
    var tail = Float32(0)
    var mass = Float32(0)
    var distance = Float32(0)
    for j in range(lane, n, lanes):
        var z = Float32(x.unsafe_load(j)) - peak
        if not winner or j != label:
            tail += exponential[DType.float32, 1](z)
        if s != 0:
            var w = weights.unsafe_load(j) if weighted else Float32(1)
            mass += w
            distance -= w * z
    comptime if lanes == 32:
        comptime for e in range(5):
            tail += shuffle_xor(tail, UInt32(1 << e))
            mass += shuffle_xor(mass, UInt32(1 << e))
            distance += shuffle_xor(distance, UInt32(1 << e))
    var denom = tail + 1 if winner else tail
    var target = weights.unsafe_load(label) if weighted else Float32(1)
    for j in range(lane, n, lanes):
        var p = (
            exponential[DType.float32, 1](Float32(x.unsafe_load(j)) - peak)
            / denom
        )
        var hard = p
        if j == label:
            hard = -tail / denom if winner else p - 1
        var slope = (1 - s) * target * hard
        if s != 0:
            var w = weights.unsafe_load(j) if weighted else Float32(1)
            slope += (s / Float32(n)) * (p * mass - w)
        g.unsafe_store(j, slope)
    if lane == 0:
        var normalizer = log[DType.float32, 1](denom)
        if winner and tail < 1:
            normalizer = tail if denom == 1 else normalizer * (
                tail / (denom - 1)
            )
        _store_class_row(
            stats,
            r,
            reduced,
            target * (normalizer - offset),
            (mass * normalizer + distance) / Float32(n),
            target,
            False,
            s,
        )


def _ce_rows_kernel[
    d: DType, index: DType
](
    x: GpuPointer[d],
    labels: GpuPointer[index],
    weights: GpuPointer[DType.float32],
    grad: GpuPointer[DType.float32],
    stats: GpuPointer[DType.float32],
    rows: Int64,
    cols: Int64,
    ignore: Int64,
    has_ignore: Int32,
    weighted: Int32,
    reduced: Int32,
    smoothing: Float32,
):
    var r = Int(block_idx.x) * _ROWS_PER_BLOCK + Int(thread_idx.x) // 32
    if r < Int(rows):
        var label = Int64(labels.unsafe_load(r))
        _ce_row[32](
            x,
            weights,
            grad,
            stats,
            r,
            Int(cols),
            Int(thread_idx.x) % 32,
            Int(label),
            has_ignore != 0 and label == ignore,
            weighted != 0,
            reduced != 0,
            smoothing,
        )


@always_inline
def _finish_class[
    d: DType, index: DType, //, nll: Bool
](
    total: Pointer[Float32, _],
    labels: Pointer[Scalar[index], _],
    local: Pointer[Float32, _],
    loss: MutPointer[Scalar[d], _],
    grad: MutPointer[Scalar[d], _],
    i: Int,
    cols: Int,
    ignore: Int64,
    has_ignore: Bool,
    mean: Bool,
    s: Float32,
):
    var divisor = total.unsafe_load(2) if mean else Float32(1)
    if i == 0:
        var value = total.unsafe_load(0) / divisor
        if s != 0:
            value = (1 - s) * value + s * (total.unsafe_load(1) / divisor)
        if total.unsafe_load(3) != 0:
            value = inf[DType.float32]()
        loss.unsafe_store(0, Scalar[d](value))
    var label = Int64(labels.unsafe_load(i // cols))
    var active = (
        label >= 0
        and label < Int64(cols)
        and not (has_ignore and label == ignore)
    )
    var chosen = Int(label) == i % cols
    var slope = Float32(0)
    if active and (not nll or chosen):
        slope = local.unsafe_load(i) / divisor
        # With a zero denominator, log-softmax backward subtracts
        # infinities at the target (at every class when smoothed).
        if not nll and divisor == 0 and (chosen or s != 0):
            slope = nan[DType.float32]()
    grad.unsafe_store(i, Scalar[d](slope))


def _finish_class_kernel[
    d: DType, index: DType, nll: Bool
](
    total: GpuPointer[DType.float32],
    labels: GpuPointer[index],
    local: GpuPointer[DType.float32],
    loss: GpuPointer[d],
    grad: GpuPointer[d],
    size: Int64,
    cols: Int64,
    ignore: Int64,
    has_ignore: Int32,
    mean: Int32,
    smoothing: Float32,
):
    var i = Int(global_idx.x)
    if i < Int(size):
        _finish_class[nll](
            total,
            labels,
            local,
            loss,
            grad,
            i,
            Int(cols),
            ignore,
            has_ignore != 0,
            mean != 0,
            smoothing,
        )
