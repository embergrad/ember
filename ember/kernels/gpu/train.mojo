"""Small GPU kernels of a training step: the bias add, scaling by a value
that is on the GPU, the optimizer updates and the softmax cross-entropy.

They are memory-bound or tiny. What matters is that none of them needs a
value from the host that changes between steps: a step scales its loss
gradient by the gradient of the loss, which is on the GPU, and Adam counts
its steps on the GPU. So a captured step (`ember.tensor.capture`) gives the
same results as the same step run eagerly, at every replay.

The launch functions queue the kernel on the context's stream and return
without waiting.
"""

from std.math import ceildiv, sqrt
from ember.kernels.cpu.activation import exponential, log

from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.warp import shuffle_xor

from ember.kernels.gpu.elementwise import GpuPointer, _aligned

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
    size: Int64,
):
    var i = Int(global_idx.x) * width
    comptime if width > 1:
        if i + width <= Int(size):
            var scale = SIMD[dtype, width](-lr.unsafe_load(0))
            y.unsafe_store[alignment=16](
                i,
                x.unsafe_load[width=width, alignment=16](i).fma(
                    scale, y.unsafe_load[width=width, alignment=16](i)
                ),
            )
            return
        for j in range(i, Int(size)):
            y.unsafe_store(
                j, x.unsafe_load(j).fma(-lr.unsafe_load(0), y.unsafe_load(j))
            )
    else:
        if i < Int(size):
            y.unsafe_store(
                i, x.unsafe_load(i).fma(-lr.unsafe_load(0), y.unsafe_load(i))
            )


def axpy[
    dtype: DType, //
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    lr: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue y[i] = -lr * x[i] + y[i], one fused multiply-add as in the CPU
    loop: the SGD update.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        y: The vector updated in place.
        x: The vector added.
        lr: Device pointer to the group learning rate.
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
                Int64(size),
                grid_dim=_blocks(ceildiv(size, 4)),
                block_dim=_BLOCK,
            )
            return
    ctx.enqueue_function[_axpy_kernel[dtype, 1]](
        y, x, lr, Int64(size), grid_dim=_blocks(size), block_dim=_BLOCK
    )


def _sgd_master_kernel[
    dtype: DType, sdtype: DType, width: Int
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    lr: GpuPointer[sdtype],
    size: Int64,
):
    var i = Int(global_idx.x) * width
    comptime if width > 1:
        if i + width <= Int(size):
            var scale = SIMD[sdtype, width](-lr.unsafe_load(0))
            var w = (
                grad.unsafe_load[width=width, alignment=8](i)
                .cast[sdtype]()
                .fma(scale, master.unsafe_load[width=width, alignment=16](i))
            )
            master.unsafe_store[alignment=16](i, w)
            param.unsafe_store[alignment=8](i, w.cast[dtype]())
            return
    for j in range(i, min(i + width, Int(size))):
        var w = (
            grad.unsafe_load(j)
            .cast[sdtype]()
            .fma(-lr.unsafe_load(0), master.unsafe_load(j))
        )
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
    size: Int,
) raises:
    """Queue the SGD update of a 16-bit parameter that keeps a wider master
    copy: master[i] += -lr * grad[i], one fused multiply-add in `sdtype`
    as in `axpy`, then param[i] = master[i] rounded to `dtype`.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the master copy.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter, overwritten.
        master: The master copy, updated in place.
        grad: The gradient.
        lr: Device pointer to the group learning rate.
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
        Int64(size),
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


def _adam_count_kernel[
    sdtype: DType
](
    state: GpuPointer[DType.float64],
    lr: GpuPointer[sdtype],
    groups: Int64,
    beta1: Float64,
    beta2: Float64,
):
    var t = state.unsafe_load(0) + 1
    state.unsafe_store(0, t)
    var denom = 1 - beta1**t
    var correction = sqrt(1 - beta2**t)
    for i in range(Int(groups)):
        state.unsafe_store(1 + 2 * i, Float64(lr.unsafe_load(i)) / denom)
        state.unsafe_store(2 + 2 * i, correction)


def adam_count[
    sdtype: DType, //
](
    ctx: DeviceContext,
    state: GpuPointer[DType.float64],
    lr: GpuPointer[sdtype],
    groups: Int,
    beta1: Float64,
    beta2: Float64,
) raises:
    """Queue one step of Adam's count: state[0] += 1, then the bias
    corrections for each group in consecutive pairs of Float64 values.

    Parameters:
        sdtype: Group rate storage type.

    Args:
        ctx: The context of the GPU that holds the memory.
        state: Counter followed by two Float64 values per group.
        lr: Device learning rate array.
        groups: Number of rates.
        beta1: The decay rate of the mean of the gradient.
        beta2: The decay rate of the mean of the squared gradient.

    Raises:
        An error if the launch fails.
    """
    ctx.enqueue_function[_adam_count_kernel[sdtype]](
        state, lr, Int64(groups), beta1, beta2, grid_dim=1, block_dim=1
    )


def _adam_kernel[
    dtype: DType, sdtype: DType
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    m: GpuPointer[sdtype],
    v: GpuPointer[sdtype],
    size: Int64,
    beta1: Scalar[sdtype],
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    state: GpuPointer[DType.float64],
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var step_size = Scalar[sdtype](state.unsafe_load(1))
    var correction2_sqrt = Scalar[sdtype](state.unsafe_load(2))
    var g = grad.unsafe_load(i).cast[sdtype]()
    var m_old = m.unsafe_load(i)
    var m_new = (g - m_old).fma(1 - beta1, m_old)
    var v_new = (g * g).fma(1 - beta2, v.unsafe_load(i) * beta2)
    var denom = sqrt(v_new) / correction2_sqrt + eps
    m.unsafe_store(i, m_new)
    v.unsafe_store(i, v_new)
    var w = master.unsafe_load(i) - step_size * (m_new / denom)
    master.unsafe_store(i, w)
    comptime if dtype != sdtype:
        param.unsafe_store(i, w.cast[dtype]())


def adam_update[
    dtype: DType, sdtype: DType, //
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    m: GpuPointer[sdtype],
    v: GpuPointer[sdtype],
    size: Int,
    beta1: Scalar[sdtype],
    beta2: Scalar[sdtype],
    eps: Scalar[sdtype],
    state: GpuPointer[DType.float64],
) raises:
    """Queue one Adam update, with the formula of the CPU loop
    (`ember.kernels.cpu.optim.adam_update`) and the bias corrections that
    `adam_count` left in `state`.

    The moments and the update are in `sdtype`. If it differs from
    `dtype` (a 16-bit parameter), `master` is the parameter's wider copy:
    the update goes there and the parameter becomes it rounded to `dtype`.
    Otherwise `master` is the parameter itself.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the moments and the master copy.

    Args:
        ctx: The context of the GPU that holds the memory.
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
        state: The output of `adam_count` for this step.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    ctx.enqueue_function[_adam_kernel[dtype, sdtype]](
        param,
        master,
        grad,
        m,
        v,
        Int64(size),
        beta1,
        beta2,
        eps,
        state,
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
