"""The GPU kernels of `ember.optim.Adagrad`.

`adagrad_count` counts the steps of the parameters that have a gradient
and computes each one's learning rate for the step in Float64, from the
settings of its group when it runs. `adagrad_update` then updates the
elements of one parameter. Neither needs a value from the host that
changes between steps, so a captured step gives the same results as the
same step run eagerly, at every replay.
"""

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from ember.kernels.cpu.optim import _mul_rn
from ember.kernels.gpu.elementwise import GpuPointer
from ember.kernels.gpu.train import _BLOCK, _blocks, _sqrt_rn

comptime ADAGRAD_COUNT_CHUNK = 256
"""Parameters per launch of `adagrad_count`: the bits of its mask."""
comptime ADAGRAD_COUNT_COLUMNS = 2
"""Float64 values per parameter in the output of `adagrad_count`: the step
count and the learning rate of the step."""


def _adagrad_count_kernel(
    counts: GpuPointer[DType.float64],
    slots: GpuPointer[DType.int32],
    exact: GpuPointer[DType.float64],
    columns: Int64,
    first: Int64,
    size: Int64,
    mask: SIMD[DType.uint64, ADAGRAD_COUNT_CHUNK // 64],
):
    var j = Int(global_idx.x)
    if j >= Int(size):
        return
    var word = UInt64(0)
    comptime for k in range(ADAGRAD_COUNT_CHUNK // 64):
        if j // 64 == k:
            word = mask[k]
    if (word >> UInt64(j % 64)) & 1 == 0:
        return
    var i = Int(first) + j
    var row = Int(slots.unsafe_load(i)) * Int(columns)
    var lr = exact.unsafe_load(row)
    var lr_decay = exact.unsafe_load(row + 1)
    var out = ADAGRAD_COUNT_COLUMNS * i
    var t = counts.unsafe_load(out) + 1
    counts.unsafe_store(out, t)
    # As torch computes it in Python: each operation rounded on its own.
    counts.unsafe_store(out + 1, lr / (1 + _mul_rn(t - 1, lr_decay)))


def adagrad_count(
    ctx: DeviceContext,
    counts: GpuPointer[DType.float64],
    slots: GpuPointer[DType.int32],
    exact: GpuPointer[DType.float64],
    columns: Int,
    first: Int,
    size: Int,
    mask: SIMD[DType.uint64, ADAGRAD_COUNT_CHUNK // 64],
) raises:
    """Queue the step counting of up to `ADAGRAD_COUNT_CHUNK` parameters.

    Parameter `first + j` counts a step where bit `j` of `mask` is set:
    `counts[i, 0]` grows by 1 to t, and `counts[i, 1]` becomes the
    learning rate of the step, `lr / (1 + (t - 1) * lr_decay)`, in
    Float64 with each operation rounded on its own, as torch computes it
    in Python. The group of each parameter comes from `slots`, and its
    lr and lr_decay from the row of `exact` when the kernel runs. The mask
    is a kernel argument, so a captured step counts the parameters that
    had a gradient when it was recorded.

    Args:
        ctx: The context of the GPU that holds the memory.
        counts: [parameters, ADAGRAD_COUNT_COLUMNS] Float64 counts.
        slots: The group of every parameter.
        exact: [groups, columns] Float64 settings, lr and lr_decay first.
        columns: The Float64 settings per group.
        first: The first parameter of the chunk.
        size: The parameters in the chunk, at most `ADAGRAD_COUNT_CHUNK`.
        mask: The parameters of the chunk that count a step.

    Raises:
        An error if the launch fails.
    """
    ctx.enqueue_function[_adagrad_count_kernel](
        counts,
        slots,
        exact,
        Int64(columns),
        Int64(first),
        Int64(size),
        mask,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )


def _adagrad_kernel[
    dtype: DType, sdtype: DType
](
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    sum: GpuPointer[sdtype],
    size: Int64,
    settings: GpuPointer[sdtype],
    count: GpuPointer[DType.float64],
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var decay = settings.unsafe_load(2)
    var eps = settings.unsafe_load(3)
    var neg_clr = -Scalar[sdtype](count.unsafe_load(1))
    var p = master.unsafe_load(i)
    var g = grad.unsafe_load(i).cast[sdtype]()
    if decay != 0:
        g = p.fma(decay, g)
    # Rounded as the CPU loop rounds, with a correctly rounded square root.
    var s = g.fma(g, sum.unsafe_load(i))
    sum.unsafe_store(i, s)
    p = p + _mul_rn(neg_clr, g) / (_sqrt_rn(s) + eps)
    master.unsafe_store(i, p)
    comptime if dtype != sdtype:
        param.unsafe_store(i, p.cast[dtype]())


def adagrad_update[
    dtype: DType, sdtype: DType, //
](
    ctx: DeviceContext,
    param: GpuPointer[dtype],
    master: GpuPointer[sdtype],
    grad: GpuPointer[dtype],
    sum: GpuPointer[sdtype],
    size: Int,
    settings: GpuPointer[sdtype],
    count: GpuPointer[DType.float64],
) raises:
    """Queue one Adagrad update, with the formula of the CPU loop
    (`ember.kernels.cpu.adagrad.adagrad_update`) and the learning rate of
    the step that `adagrad_count` left in `count`.

    The kernel reads the group's weight_decay and eps at offsets 2 and 3
    of `settings` when it runs. A weight decay of 0 skips the decay, as in
    torch.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the sum and the master copy.

    Args:
        ctx: The context of the GPU that holds the memory.
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        sum: The sum of the squared gradients, updated in place.
        size: The number of elements.
        settings: The settings row of the parameter's group.
        count: The parameter's row of `adagrad_count`'s output.

    Raises:
        An error if the launch fails.
    """
    ctx.enqueue_function[_adagrad_kernel[dtype, sdtype]](
        param,
        master,
        grad,
        sum,
        Int64(size),
        settings,
        count,
        grid_dim=_blocks(size),
        block_dim=_BLOCK,
    )
