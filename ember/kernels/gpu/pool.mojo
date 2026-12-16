"""Max pooling on the GPU, forward and backward, without padding.

When windows do not overlap (stride >= kernel, as in the usual 2x2 pooling
with stride 2), the backward pass runs one thread per window: it finds the
window's first maximum in row-major order, the CPU's and PyTorch's rule for
ties, and writes the window's gradient there and 0 to the rest of the
window. Elements that no window covers are zeroed first. Overlapping
windows instead gather: one thread per input element looks at each window
that covers it. Neither needs atomics, so the result is the same on every
run.
"""

from std.math import ceildiv

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from ember.kernels.gpu.elementwise import GpuPointer

comptime _BLOCK = 256
"""Threads per block."""


struct PoolShape(TrivialRegisterPassable):
    """The sizes of a max pooling, as GPU kernels take them."""

    var planes: Int64
    """Images times channels."""
    var height: Int64
    """The input height."""
    var width: Int64
    """The input width."""
    var kernel: Int64
    """The window size."""
    var stride: Int64
    """The step between windows."""
    var out_h: Int64
    """The output height."""
    var out_w: Int64
    """The output width."""

    def __init__(
        out self,
        planes: Int,
        height: Int,
        width: Int,
        kernel: Int,
        stride: Int,
        out_h: Int,
        out_w: Int,
    ):
        """The sizes.

        Args:
            planes: Images times channels.
            height: The input height.
            width: The input width.
            kernel: The window size.
            stride: The step between windows.
            out_h: The output height.
            out_w: The output width.
        """
        self.planes = Int64(planes)
        self.height = Int64(height)
        self.width = Int64(width)
        self.kernel = Int64(kernel)
        self.stride = Int64(stride)
        self.out_h = Int64(out_h)
        self.out_w = Int64(out_w)


def _forward_kernel[
    dtype: DType
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    planes: Int64,
    height: Int64,
    width: Int64,
    kernel: Int64,
    stride: Int64,
    out_h: Int64,
    out_w: Int64,
):
    var idx = Int(global_idx.x)
    var oh = Int(out_h)
    var ow = Int(out_w)
    if idx >= Int(planes) * oh * ow:
        return
    var plane = idx // (oh * ow)
    var r = idx % (oh * ow)
    var w = Int(width)
    var k = Int(kernel)
    var corner = (
        plane * Int(height) * w
        + (r // ow) * Int(stride) * w
        + (r % ow) * Int(stride)
    )
    var best = x.unsafe_load(corner)
    for ky in range(k):
        for kx in range(k):
            best = max(best, x.unsafe_load(corner + ky * w + kx))
    y.unsafe_store(idx, best)


def _backward_kernel[
    dtype: DType
](
    dx: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    planes: Int64,
    height: Int64,
    width: Int64,
    kernel: Int64,
    stride: Int64,
    out_h: Int64,
    out_w: Int64,
):
    var idx = Int(global_idx.x)
    var h = Int(height)
    var w = Int(width)
    if idx >= Int(planes) * h * w:
        return
    var plane = idx // (h * w)
    var iy = (idx % (h * w)) // w
    var ix = idx % w
    var k = Int(kernel)
    var s = Int(stride)
    var oh = Int(out_h)
    var ow = Int(out_w)
    var base = plane * h * w
    # The windows that cover (iy, ix): oy * s <= iy < oy * s + k.
    var oy0 = max(0, ceildiv(iy - k + 1, s))
    var oy1 = min(oh - 1, iy // s)
    var ox0 = max(0, ceildiv(ix - k + 1, s))
    var ox1 = min(ow - 1, ix // s)
    var acc = Scalar[dtype](0)
    for oy in range(oy0, oy1 + 1):
        for ox in range(ox0, ox1 + 1):
            var corner = base + oy * s * w + ox * s
            var best_at = corner
            var best = x.unsafe_load(corner)
            for ky in range(k):
                for kx in range(k):
                    var at = corner + ky * w + kx
                    var v = x.unsafe_load(at)
                    if v > best:
                        best = v
                        best_at = at
            if best_at == idx:
                acc += dy.unsafe_load(plane * oh * ow + oy * ow + ox)
    dx.unsafe_store(idx, acc)


def _backward_windows_kernel[
    dtype: DType
](
    dx: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    planes: Int64,
    height: Int64,
    width: Int64,
    kernel: Int64,
    stride: Int64,
    out_h: Int64,
    out_w: Int64,
):
    var idx = Int(global_idx.x)
    var oh = Int(out_h)
    var ow = Int(out_w)
    if idx >= Int(planes) * oh * ow:
        return
    var plane = idx // (oh * ow)
    var r = idx % (oh * ow)
    var w = Int(width)
    var k = Int(kernel)
    var corner = (
        plane * Int(height) * w
        + (r // ow) * Int(stride) * w
        + (r % ow) * Int(stride)
    )
    var best_at = corner
    var best = x.unsafe_load(corner)
    for ky in range(k):
        for kx in range(k):
            var at = corner + ky * w + kx
            var v = x.unsafe_load(at)
            if v > best:
                best = v
                best_at = at
    var grad = dy.unsafe_load(idx)
    for ky in range(k):
        for kx in range(k):
            var at = corner + ky * w + kx
            dx.unsafe_store(at, grad if at == best_at else Scalar[dtype](0))


def max_pool[
    dtype: DType, //
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    shape: PoolShape,
) raises:
    """Queue the maximum of each window, one thread per output element.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        y: The output, [planes, out_h, out_w], contiguous.
        x: The input, [planes, height, width], contiguous.
        shape: The sizes.

    Raises:
        An error if the launch fails.
    """
    var count = Int(shape.planes * shape.out_h * shape.out_w)
    if count == 0:
        return
    ctx.enqueue_function[_forward_kernel[dtype]](
        y,
        x,
        shape.planes,
        shape.height,
        shape.width,
        shape.kernel,
        shape.stride,
        shape.out_h,
        shape.out_w,
        grid_dim=ceildiv(count, _BLOCK),
        block_dim=_BLOCK,
    )


def _pool_relu_kernel[
    dtype: DType, power_of_two: Bool
](
    dx: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    width: Int32,
    count: Int32,
):
    """Pool and ReLU backward together for aligned, disjoint BF16 pairs."""
    comptime assert dtype == DType.bfloat16
    var i = Int32(global_idx.x)
    if i >= count:
        return
    # Each row of dy covers exactly two input rows, including at a plane
    # boundary. Preserve the bit mask on the original power-of-two widths.
    var col: Int32
    comptime if power_of_two:
        col = i & ((width >> 1) - 1)
    else:
        col = i % (width >> 1)
    var at = Int(4 * i - 2 * col)
    var below = at + Int(width)
    var top = x.unsafe_load[width=2, alignment=4](at)
    var bottom = x.unsafe_load[width=2, alignment=4](below)
    var best = top[0]
    var winner = 0
    # Keep the same strict row-major comparisons, including ties and
    # unordered values. ReLU zeros a winner that is not positive.
    if top[1] > best:
        best = top[1]
        winner = 1
    if bottom[0] > best:
        best = bottom[0]
        winner = 2
    if bottom[1] > best:
        best = bottom[1]
        winner = 3
    var zero = Scalar[dtype](0)
    var grad = dy.unsafe_load(Int(i)) if best > zero else zero
    var upper = SIMD[dtype, 2](0)
    var lower = SIMD[dtype, 2](0)
    comptime for j in range(2):
        upper[j] = grad if winner == j else zero
        lower[j] = grad if winner == j + 2 else zero
    dx.unsafe_store[alignment=4](at, upper)
    dx.unsafe_store[alignment=4](below, lower)


def _pool_relu_backward[
    dtype: DType
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    width: Int,
    count: Int,
) raises:
    if width & (width - 1) == 0:
        ctx.enqueue_function[_pool_relu_kernel[dtype, True]](
            dx,
            x,
            dy,
            Int32(width),
            Int32(count),
            grid_dim=ceildiv(count, _BLOCK),
            block_dim=_BLOCK,
        )
        return
    ctx.enqueue_function[_pool_relu_kernel[dtype, False]](
        dx,
        x,
        dy,
        Int32(width),
        Int32(count),
        grid_dim=ceildiv(count, _BLOCK),
        block_dim=_BLOCK,
    )


def max_pool_backward[
    dtype: DType, //
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    shape: PoolShape,
) raises:
    """Queue the input gradient of `max_pool`, one thread per input
    element. `dx` is overwritten.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dx: The input gradient, [planes, height, width], contiguous.
        x: The input of the forward pass.
        dy: The output gradient, [planes, out_h, out_w].
        shape: The sizes.

    Raises:
        An error if the launch fails.
    """
    var count = Int(shape.planes * shape.height * shape.width)
    if count == 0:
        return
    if shape.stride >= shape.kernel:
        var covered = (
            shape.stride == shape.kernel
            and shape.out_h * shape.kernel == shape.height
            and shape.out_w * shape.kernel == shape.width
        )
        if not covered:
            ctx.enqueue_memset(
                DeviceBuffer[dtype](ctx, dx, count, owning=False),
                Scalar[dtype](0),
            )
        var windows = Int(shape.planes * shape.out_h * shape.out_w)
        ctx.enqueue_function[_backward_windows_kernel[dtype]](
            dx,
            x,
            dy,
            shape.planes,
            shape.height,
            shape.width,
            shape.kernel,
            shape.stride,
            shape.out_h,
            shape.out_w,
            grid_dim=ceildiv(windows, _BLOCK),
            block_dim=_BLOCK,
        )
        return
    ctx.enqueue_function[_backward_kernel[dtype]](
        dx,
        x,
        dy,
        shape.planes,
        shape.height,
        shape.width,
        shape.kernel,
        shape.stride,
        shape.out_h,
        shape.out_w,
        grid_dim=ceildiv(count, _BLOCK),
        block_dim=_BLOCK,
    )
