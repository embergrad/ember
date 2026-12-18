"""Device-side gradient norm and in-place clipping kernels."""

from std.math import sqrt

from max.gpu import block_idx, global_idx, grid_dim, thread_idx
import max.gpu.primitives.block as block

from ember.kernels.gpu.elementwise import GpuPointer

comptime _THREADS = 256


def _partials[
    dtype: DType
](
    dst: GpuPointer[DType.float64],
    src: GpuPointer[dtype],
    start: Int64,
    size: Int64,
):
    """Write one sum of squares per block in a parameter's own range."""
    var i = Int(global_idx.x)
    var acc = Float64(0)
    while i < Int(size):
        var x = Float64(src.unsafe_load(i))
        acc += x * x
        i += Int(grid_dim.x) * _THREADS
    var total = block.sum[block_size=_THREADS, broadcast=False](acc)
    if thread_idx.x == 0:
        dst.unsafe_store(Int(start) + Int(block_idx.x), total)


def _finish[
    dtype: DType
](
    norm: GpuPointer[dtype],
    sums: GpuPointer[DType.float64],
    count: Int64,
    limit: Float64,
):
    """Reduce all parameters and reuse sums[0] for the shared scale."""
    var acc = Float64(0)
    var i = Int(thread_idx.x)
    while i < Int(count):
        acc += sums.unsafe_load(i)
        i += _THREADS
    var total = block.sum[block_size=_THREADS, broadcast=False](acc)
    if thread_idx.x == 0:
        var length = sqrt(total)
        norm.unsafe_store(0, length.cast[dtype]())
        var scale = limit / (length + 1e-6)
        sums.unsafe_store(0, 1 if scale > 1 else scale)


def _scale_grad[
    dtype: DType, accum: DType
](grad: GpuPointer[dtype], scale: GpuPointer[DType.float64], size: Int64):
    var i = Int(global_idx.x)
    if i < Int(size):
        var x = grad.unsafe_load(i).cast[accum]()
        grad.unsafe_store(
            i, (x * scale.unsafe_load(0).cast[accum]()).cast[dtype]()
        )


def _clamp_grad[
    dtype: DType
](grad: GpuPointer[dtype], limit: Scalar[dtype], size: Int64):
    var i = Int(global_idx.x)
    if i < Int(size):
        var x = grad.unsafe_load(i)
        if x > limit:
            grad.unsafe_store(i, limit)
        elif x < -limit:
            grad.unsafe_store(i, -limit)
