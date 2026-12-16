"""2D convolution and max pooling over NCHW images, without a tape.

`conv2d` splits the batch into one range of images per core. Each core
builds the im2col matrix of a few of its images at a time, at most
`CONV_TASK_ELEMENTS` elements with the product, and multiplies it with the
weight on its own thread. The extra memory does not grow with the batch,
and each core's matrices stay in its cache.

An image larger than that is split into bands of output rows, each band
within the limit, so the memory does not grow with the image either. With
fewer images than cores, as at batch 1, the forward pass also runs the
bands of one image on different cores. The backward pass works through an
image's bands one after another on one core: neighboring bands add to the
same rows of the input gradient.
"""

from std.algorithm import vectorize
from std.memory import unsafe_memset_zero
from std.sys import (
    has_accelerator,
    num_logical_cores,
    num_physical_cores,
    simd_width_of,
)
from std.utils.numerics import get_accum_type

import ember._spark as spark
from ember.kernels.cpu.conv import (
    ConvGeometry,
    col2im_add,
    im2col,
    max_pool,
    max_pool_backward,
)
from ember.kernels.cpu.gemm import gemm
from ember.ops.matmul import _gpu_product
from ember.ops.precision import allow_tf32
from ember.tensor._gpu import gpu_context
import ember.kernels.gpu.conv as gpu_conv
import ember.kernels.gpu.pool as gpu_pool
from ember.kernels.gpu.tuning import _policy, _POOL_RELU, _selected
import ember.kernels.gpu.reduce as gpu_reduce
import ember.kernels.gpu.elementwise as gpu_elementwise
from ember.kernels.gpu.elementwise import GpuPointer
from ember.kernels.cpu.parallel import parallel_for, parallelize
from ember.tensor import Device, Tensor, TensorLayout


comptime CONV_TASK_ELEMENTS = 1 << 18
"""The most elements of one core's two buffers, its im2col matrix and its
product: 1 MB as float32."""

comptime CONV_TASK_MACS = 1 << 21
"""The fewest multiply-adds worth a task of their own: about 10 µs on one
core, as long as starting a parallel region takes."""

comptime _SIZE_HINT = 4096


def conv_geometry[
    dtype: DType
](
    x: Tensor[dtype], weight: Tensor[dtype], stride: Int, padding: Int
) raises -> ConvGeometry:
    """Check the shapes of a convolution and return its sizes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width], contiguous.
        weight: The weight, [out_channels, channels, kernel_h, kernel_w],
            contiguous.
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The sizes.

    Raises:
        An error if the shapes do not fit.
    """
    if x.rank() != 4 or weight.rank() != 4:
        raise Error(
            "conv2d: input ",
            x.layout,
            " and weight ",
            weight.layout,
            " must be 4D",
        )
    if x.size == 0 or weight.size == 0 or x.device() != weight.device():
        raise Error(
            "conv2d: expected non-empty input and weight on the same device"
        )
    if not x.is_contiguous() or not weight.is_contiguous():
        raise Error("conv2d: input and weight must be contiguous")
    if weight.layout.shape[1] != x.layout.shape[1]:
        raise Error(
            "conv2d: the input has ",
            x.layout.shape[1],
            " channels, the weight expects ",
            weight.layout.shape[1],
        )
    if stride < 1 or padding < 0:
        raise Error("conv2d: stride must be positive and padding not negative")
    var g = ConvGeometry(
        x.layout.shape[0],
        x.layout.shape[1],
        x.layout.shape[2],
        x.layout.shape[3],
        weight.layout.shape[2],
        weight.layout.shape[3],
        stride,
        padding,
    )
    if g.out_h() < 1 or g.out_w() < 1:
        raise Error("conv2d: the kernel is larger than the padded input ", g)
    return g


@fieldwise_init
struct _Split(ImplicitlyCopyable):
    """How a convolution splits its work.

    Each image is cut into `bands` bands of `band_rows` output rows (the
    last may be shorter). A unit of work is one band of one image, numbered
    image * bands + band. There are `tasks` ranges of `per_task` units; a
    task works through its range `chunk` images at a time if `bands` is 1,
    else one band at a time.
    """

    var tasks: Int
    var per_task: Int
    var chunk: Int
    var bands: Int
    var band_rows: Int

    def units(self, batch: Int) -> Int:
        return batch * self.bands


def _split(g: ConvGeometry, out_channels: Int, split_images: Bool) -> _Split:
    """Split a convolution into tasks.

    Args:
        g: The sizes.
        out_channels: The output channels.
        split_images: If True, the bands of one image may go to different
            tasks, so that a batch smaller than the core count uses all
            cores. Otherwise each task takes whole images.
    """
    var oh = g.out_h()
    var per_image = (g.patch() + out_channels) * g.positions()
    var macs = g.batch * out_channels * g.patch() * g.positions()
    var cores = max(1, min(num_physical_cores(), macs // CONV_TASK_MACS))
    # Enough bands that one band's buffers stay within CONV_TASK_ELEMENTS,
    # and, if allowed, that there is a unit of work for every core.
    var bands = (per_image + CONV_TASK_ELEMENTS - 1) // CONV_TASK_ELEMENTS
    if split_images and g.batch < cores:
        bands = max(bands, (cores + g.batch - 1) // g.batch)
    bands = max(1, min(bands, oh))
    var band_rows = (oh + bands - 1) // bands
    bands = (oh + band_rows - 1) // band_rows
    if not split_images:
        # Whole images per task: the units of one image stay together.
        var tasks = max(1, min(cores, g.batch))
        var per_image_task = (g.batch + tasks - 1) // tasks
        tasks = (g.batch + per_image_task - 1) // per_image_task
        var chunk = 1
        if bands == 1:
            chunk = max(1, min(per_image_task, CONV_TASK_ELEMENTS // per_image))
        return _Split(tasks, per_image_task * bands, chunk, bands, band_rows)
    var units = g.batch * bands
    var tasks = max(1, min(cores, units))
    var per_task = (units + tasks - 1) // tasks
    tasks = (units + per_task - 1) // per_task
    var chunk = 1
    if bands == 1:
        chunk = max(1, min(per_task, CONV_TASK_ELEMENTS // per_image))
    return _Split(tasks, per_task, chunk, bands, band_rows)


@fieldwise_init
struct _Pass(ImplicitlyCopyable):
    """One step of a task: images [first, first + count), output rows
    [oy0, oy1) of each."""

    var first: Int
    var count: Int
    var oy0: Int
    var oy1: Int


def _passes(s: _Split, g: ConvGeometry, t: Int) -> List[_Pass]:
    """The steps of task `t`, in order."""
    var out = List[_Pass]()
    var start = t * s.per_task
    var end = min(s.units(g.batch), start + s.per_task)
    if s.bands == 1:
        for first in range(start, end, s.chunk):
            out.append(_Pass(first, min(s.chunk, end - first), 0, g.out_h()))
        return out^
    for u in range(start, end):
        var oy0 = (u % s.bands) * s.band_rows
        out.append(
            _Pass(u // s.bands, 1, oy0, min(g.out_h(), oy0 + s.band_rows))
        )
    return out^


def _conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    bias: Tensor[dtype],
    has_bias: Bool,
    stride: Int,
    padding: Int,
) raises -> Tensor[dtype]:
    var g = conv_geometry(x, weight, stride, padding)
    if x._on_gpu() or weight._on_gpu() or (has_bias and bias._on_gpu()):
        spark.push[spark.CONV2D]()
        try:
            return _conv2d_gpu(x, weight, bias, has_bias, g)
        finally:
            spark.pop()
    comptime if dtype.is_half_float():
        # In float32, rounded once: in bfloat16 the bias would be added to
        # a rounded product, and the gradients add many rounded parts.
        comptime F32 = DType.float32
        var b32 = bias.cast[F32]() if has_bias else Tensor[F32]([0])
        return _conv2d(
            x.cast[F32](), weight.cast[F32](), b32, has_bias, stride, padding
        ).cast[dtype]()
    var oc = weight.layout.shape[0]
    var p = g.positions()
    var k = g.patch()
    var y = Tensor[dtype].uninitialized([g.batch, oc, g.out_h(), g.out_w()])
    var s = _split(g, oc, split_images=True)
    var ow = g.out_w()
    var band_p = s.chunk * min(g.out_h(), s.band_rows) * ow
    var yp = y.unsafe_ptr()
    var xp = x.unsafe_ptr()
    var wp = weight.unsafe_ptr()
    var bp = bias.unsafe_ptr()

    def task(
        t: Int,
    ) {
        imm yp,
        imm xp,
        imm wp,
        imm bp,
        imm has_bias,
        imm g,
        imm s,
        imm oc,
        imm p,
        imm k,
        imm ow,
        imm band_p,
    }:
        var cols_buf = Tensor[dtype]._allocate(TensorLayout([k * band_p]))
        var out_buf = Tensor[dtype]._allocate(TensorLayout([oc * band_p]))
        var w2 = Tensor[dtype].unsafe_from_pointer(wp, (oc, k))
        for step in _passes(s, g, t):
            var first = step.first
            var count = step.count
            var npos = (step.oy1 - step.oy0) * ow  # positions per image
            var cols = Tensor[dtype].unsafe_from_pointer(
                cols_buf.unsafe_ptr(), (k, count * npos)
            )
            im2col(
                cols.unsafe_ptr(),
                xp,
                g,
                first,
                count,
                oy0=step.oy0,
                oy1=step.oy1,
            )
            var out = Tensor[dtype].unsafe_from_pointer(
                out_buf.unsafe_ptr(), (oc, count * npos)
            )
            gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, serial=True](out, w2, cols)
            # [oc, count * npos] -> images [count, oc, p], adding the bias.
            for img in range(count):
                for c in range(oc):
                    var d = yp.unsafe_offset(
                        ((first + img) * oc + c) * p + step.oy0 * ow
                    )
                    var src = out.unsafe_ptr().unsafe_offset(
                        c * count * npos + img * npos
                    )
                    var shift = bp.unsafe_load(c) if has_bias else Scalar[
                        dtype
                    ](0)

                    def add_bias[w: Int](i: Int) {imm d, imm src, imm shift}:
                        d.unsafe_store(i, src.unsafe_load[width=w](i) + shift)

                    vectorize[simd_width_of[dtype]()](npos, add_bias)
        _ = cols_buf^
        _ = out_buf^

    _parallel(s.tasks, task)
    _ = x
    _ = weight
    _ = bias
    return y^


@always_inline
def _parallel[func: def(Int) -> None, //](tasks: Int, task: func):
    if tasks == 1:
        task(0)
    else:
        parallelize(task, tasks, tasks)


@always_inline
def _gather_dy[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    dy: Pointer[Scalar[dtype], _],
    oc: Int,
    p: Int,
    first: Int,
    count: Int,
    p0: Int,
    bp: Int,
):
    """Positions [p0, p0 + bp) of images [first, first + count) of an NCHW
    gradient with `p` positions per plane, in the chunk layout
    [oc, count * bp]."""
    for img in range(count):
        for c in range(oc):
            var d = dst.unsafe_offset(c * count * bp + img * bp)
            var s = dy.unsafe_offset(((first + img) * oc + c) * p + p0)

            def copy[w: Int](i: Int) {imm d, imm s}:
                d.unsafe_store(i, s.unsafe_load[width=w](i))

            vectorize[simd_width_of[dtype]()](bp, copy)


def conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Tensor[dtype]:
    """2D convolution without a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return _conv2d(x, weight, Tensor[dtype](0), False, stride, padding)


def conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    bias: Tensor[dtype],
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Tensor[dtype]:
    """2D convolution with a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        bias: The bias, [out_channels].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    if (
        weight.rank() != 4
        or bias.rank() != 1
        or not bias.is_contiguous()
        or bias.device() != x.device()
    ):
        raise Error(
            "conv2d: expected a 4D weight and contiguous bias vector on the"
            " input device"
        )
    if bias.size != weight.layout.shape[0]:
        raise Error(
            "conv2d: bias ",
            bias.layout,
            " does not match ",
            weight.layout.shape[0],
            " output channels",
        )
    return _conv2d(x, weight, bias, True, stride, padding)


def channel_sums[dtype: DType](dy: Tensor[dtype]) raises -> Tensor[dtype]:
    """The sum of an NCHW tensor over batch, height and width: the bias
    gradient of a convolution.

    Parameters:
        dtype: The element type.

    Args:
        dy: The gradient, [batch, channels, height, width], contiguous.

    Returns:
        The sums, [channels].

    Raises:
        An error for an invalid input or failed device operation.
    """
    if dy.rank() != 4 or not dy.is_contiguous() or dy.size == 0:
        raise Error("channel_sums: expected a non-empty contiguous NCHW tensor")
    var n = dy.layout.shape[0]
    var oc = dy.layout.shape[1]
    var p = dy.layout.shape[2] * dy.layout.shape[3]
    if dy._on_gpu():
        comptime if not has_accelerator():
            raise Error("channel_sums: Ember was compiled without GPU support")
        else:
            var sums = Tensor[dtype].uninitialized([oc], dy.device())
            gpu_reduce.channel_sums(
                gpu_context(dy.device()),
                sums._gpu_ptr(),
                dy._gpu_ptr(),
                n,
                oc,
                p,
            )
            return sums^
    var db = Tensor[dtype].uninitialized([oc])
    var dst = db.unsafe_ptr()
    var src = dy.unsafe_ptr()

    def sum_channel(c: Int) {imm dst, imm src, imm n, imm oc, imm p}:
        comptime w = simd_width_of[dtype]()
        # 16-bit elements are summed in float32: a bfloat16 sum stops
        # growing at 256 times the size of its elements.
        comptime AT = get_accum_type[dtype]()
        var acc = SIMD[AT, w](0)
        var tail = Scalar[AT](0)
        var main = p // w * w
        for img in range(n):
            var s = src.unsafe_offset((img * oc + c) * p)
            for i in range(0, main, w):
                acc += s.unsafe_load[width=w](i).cast[AT]()
            for i in range(main, p):
                tail += s.unsafe_load(i).cast[AT]()
        dst.unsafe_store(c, (acc.reduce_add() + tail).cast[dtype]())

    parallel_for(oc, n * p, sum_channel)
    return db^


def conv2d_input_grad[
    dtype: DType
](dy: Tensor[dtype], weight: Tensor[dtype], g: ConvGeometry) raises -> Tensor[
    dtype
]:
    """The gradient of a convolution with respect to its input.

    Parameters:
        dtype: The element type.

    Args:
        dy: The output gradient, [batch, oc, out_h, out_w], contiguous.
        weight: The weight, [oc, channels, kernel_h, kernel_w].
        g: The sizes of the forward pass.

    Returns:
        The input gradient, [batch, channels, height, width].

    Raises:
        An error if the gradient does not fit.
    """
    var dw = Tensor[dtype](TensorLayout([0]))
    var db = Tensor[dtype](TensorLayout([0]))
    return _conv2d_grads(
        dy,
        Tensor[dtype](TensorLayout([0])),
        weight,
        g,
        input_grad=True,
        dw=dw,
        db=db,
        accumulate=False,
    )


def conv2d_weight_grad[
    dtype: DType
](
    mut dw: Tensor[dtype],
    x: Tensor[dtype],
    dy: Tensor[dtype],
    g: ConvGeometry,
    *,
    accumulate: Bool,
) raises:
    """Write or add the gradient of a convolution with respect to its
    weight.

    Each core sums the products of its own images into a private partial
    gradient, building the im2col matrix again instead of keeping it from
    the forward pass. The partial gradients are added at the end.

    Parameters:
        dtype: The element type.

    Args:
        dw: The weight gradient, [oc, channels, kernel_h, kernel_w],
            contiguous.
        x: The input of the forward pass.
        dy: The output gradient, [batch, oc, out_h, out_w], contiguous.
        g: The sizes of the forward pass.
        accumulate: If True, add to `dw`; otherwise overwrite it.

    Raises:
        An error if the gradients do not fit.
    """
    var db = Tensor[dtype](TensorLayout([0]))
    _ = _conv2d_grads(
        dy,
        x,
        Tensor[dtype](TensorLayout([0])),
        g,
        input_grad=False,
        dw=dw,
        db=db,
        accumulate=accumulate,
    )


def _conv2d_grads[
    dtype: DType
](
    dy: Tensor[dtype],
    x: Tensor[dtype],
    weight: Tensor[dtype],
    g: ConvGeometry,
    *,
    input_grad: Bool,
    mut dw: Tensor[dtype],
    mut db: Tensor[dtype],
    accumulate: Bool,
) raises -> Tensor[dtype]:
    """The gradients of a convolution in one pass over the batch.

    Each core takes a range of images and works through it a chunk at a
    time: it gathers the chunk's output gradient once, adds `Wᵀ dy` back
    onto the input gradient with col2im, then builds the im2col matrix in
    the same buffer and adds `dy colsᵀ` to its private partial weight
    gradient, and the row sums of `dy` to its partial bias gradient. The
    partial gradients are added at the end.

    Parameters:
        dtype: The element type.

    Args:
        dy: The output gradient, [batch, oc, out_h, out_w], contiguous.
        x: The input of the forward pass; empty if `dw` is.
        weight: The weight; empty if `input_grad` is False.
        g: The sizes of the forward pass.
        input_grad: Whether to return the input gradient.
        dw: The weight gradient to write or add to, [oc, channels, kernel_h,
            kernel_w] and contiguous, or an empty tensor for none.
        db: The bias gradient to write or add to, [oc], or an empty tensor
            for none.
        accumulate: If True, add to `dw` and `db`; otherwise overwrite them.

    Returns:
        The input gradient, or an empty tensor if `input_grad` is False.

    Raises:
        An error if the gradients do not fit.
    """
    var oc = dy.layout.shape[1] if dy.rank() == 4 else 0
    var k = g.patch()
    if (
        dy.layout.shape != [g.batch, oc, g.out_h(), g.out_w()]
        or not dy.is_contiguous()
    ):
        raise Error(
            "conv2d: the output gradient ", dy.layout, " does not fit ", g
        )
    var weight_grad = dw.size > 0
    var bias_grad = db.size > 0
    if weight_grad and (
        dw.layout.shape != [oc, g.channels, g.kernel_h, g.kernel_w]
        or not dw.is_contiguous()
        or dw.device() != dy.device()
        or x.layout.shape != [g.batch, g.channels, g.height, g.width]
        or not x.is_contiguous()
        or x.device() != dy.device()
        or dw._overlaps(x)
        or dw._overlaps(dy)
    ):
        raise Error(
            "conv2d: the weight gradient ", dw.layout, " does not fit ", g
        )
    if bias_grad and (
        db.size != oc
        or not db.is_contiguous()
        or db.device() != dy.device()
        or db._overlaps(dy)
    ):
        raise Error("conv2d: the bias gradient ", db.layout, " does not fit")
    if input_grad and (
        weight.layout.shape != [oc, g.channels, g.kernel_h, g.kernel_w]
        or not weight.is_contiguous()
        or weight.device() != dy.device()
    ):
        raise Error("conv2d: the weight ", weight.layout, " does not fit ", g)
    if dy._on_gpu():
        spark.push[spark.CONV2D_BACKWARD]()
        try:
            return _conv2d_grads_gpu(
                dy,
                x,
                weight,
                g,
                input_grad=input_grad,
                dw=dw,
                db=db,
                accumulate=accumulate,
            )
        finally:
            spark.pop()
    comptime if dtype.is_half_float():
        # In float32, rounded once. In bfloat16 the sums of the tasks and
        # of their steps were rounded at every add, and a bias gradient of
        # 200,704 equal elements came out 10% short.
        comptime F32 = DType.float32
        var x32 = Tensor[F32]([0])
        var dw32 = Tensor[F32]([0])
        if weight_grad:
            x32 = x.cast[F32]()
            dw32 = dw.cast[F32]()
        var db32 = Tensor[F32]([0])
        if bias_grad:
            db32 = db.cast[F32]()
        var w32 = Tensor[F32]([0])
        if input_grad:
            w32 = weight.cast[F32]()
        var dx32 = _conv2d_grads(
            dy.cast[F32](),
            x32,
            w32,
            g,
            input_grad=input_grad,
            dw=dw32,
            db=db32,
            accumulate=accumulate,
        )
        if weight_grad:
            dw.copy_from(dw32.cast[dtype]())
        if bias_grad:
            db.copy_from(db32.cast[dtype]())
        if input_grad:
            return dx32.cast[dtype]()
        return Tensor[dtype].uninitialized([0])
    var p = g.positions()
    var ow = g.out_w()
    var plane = g.channels * g.height * g.width
    # Whole images per task: the bands of an image add to the same rows of
    # the input gradient, so one task does them one after another.
    var s = _split(g, oc, split_images=False)
    var band_p = s.chunk * min(g.out_h(), s.band_rows) * ow
    var dx_shape: List[Int] = [0]
    if input_grad:
        dx_shape = [g.batch, g.channels, g.height, g.width]
    var dx = Tensor[dtype].uninitialized(dx_shape)
    # With fewer patch elements than output channels, as for a first layer
    # on gray images (9 vs 32), the transposed product [k, oc] fills the
    # GEMM's register tiles better.
    var transposed = k < oc
    var part_w = oc * k if weight_grad else 0
    var part_b = oc if bias_grad else 0
    var partials = Tensor[dtype].uninitialized(
        [max(1, s.tasks * (part_w + part_b))]
    )
    var pp = partials.unsafe_ptr()
    var dxp = dx.unsafe_ptr()
    var xp = x.unsafe_ptr()
    var dyp = dy.unsafe_ptr()
    var wp = weight.unsafe_ptr()

    def task(
        t: Int,
    ) {
        imm pp,
        imm dxp,
        imm xp,
        imm dyp,
        imm wp,
        imm g,
        imm s,
        imm oc,
        imm p,
        imm k,
        imm plane,
        imm input_grad,
        imm weight_grad,
        imm bias_grad,
        imm transposed,
        imm part_w,
        imm part_b,
        imm ow,
        imm band_p,
    }:
        var dy_buf = Tensor[dtype]._allocate(TensorLayout([oc * band_p]))
        var cols_buf = Tensor[dtype]._allocate(TensorLayout([k * band_p]))
        var mine = pp.unsafe_offset(t * (part_w + part_b))
        var part = Tensor[dtype].unsafe_from_pointer(mine, (oc, k))
        var part_t = Tensor[dtype].unsafe_from_pointer(mine, (k, oc))
        var bias_part = mine.unsafe_offset(part_w)
        var w2 = Tensor[dtype].unsafe_from_pointer(wp, (oc, k))
        var steps = _passes(s, g, t)
        if len(steps) == 0:
            if weight_grad:
                unsafe_memset_zero(mine, part_w)
            if bias_grad:
                unsafe_memset_zero(bias_part, oc)
            return
        var start = steps[0].first
        var end = steps[len(steps) - 1].first + steps[len(steps) - 1].count
        if input_grad:
            unsafe_memset_zero(
                dxp.unsafe_offset(start * plane), (end - start) * plane
            )
        if bias_grad:
            unsafe_memset_zero(bias_part, oc)
        var fresh = True  # the first product overwrites the partial
        for step in steps:
            var first = step.first
            var count = step.count
            var bp = (step.oy1 - step.oy0) * ow
            var dyc = Tensor[dtype].unsafe_from_pointer(
                dy_buf.unsafe_ptr(), (oc, count * bp)
            )
            _gather_dy(
                dyc.unsafe_ptr(), dyp, oc, p, first, count, step.oy0 * ow, bp
            )
            var cols = Tensor[dtype].unsafe_from_pointer(
                cols_buf.unsafe_ptr(), (k, count * bp)
            )
            if input_grad:
                # dcols = Wᵀ dy, added back onto the images.
                gemm[
                    _SIZE_HINT,
                    _SIZE_HINT,
                    _SIZE_HINT,
                    transpose_a=True,
                    serial=True,
                ](cols, w2, dyc)
                col2im_add(
                    dxp,
                    cols.unsafe_ptr(),
                    g,
                    first,
                    count,
                    oy0=step.oy0,
                    oy1=step.oy1,
                )
            if weight_grad:
                im2col(
                    cols.unsafe_ptr(),
                    xp,
                    g,
                    first,
                    count,
                    oy0=step.oy0,
                    oy1=step.oy1,
                )
                if transposed:
                    # partᵀ (+)= cols dyᵀ
                    if fresh:
                        gemm[
                            _SIZE_HINT,
                            _SIZE_HINT,
                            _SIZE_HINT,
                            transpose_b=True,
                            serial=True,
                        ](part_t, cols, dyc)
                    else:
                        gemm[
                            _SIZE_HINT,
                            _SIZE_HINT,
                            _SIZE_HINT,
                            transpose_b=True,
                            accumulate=True,
                            serial=True,
                        ](part_t, cols, dyc)
                # part (+)= dy colsᵀ
                elif fresh:
                    gemm[
                        _SIZE_HINT,
                        _SIZE_HINT,
                        _SIZE_HINT,
                        transpose_b=True,
                        serial=True,
                    ](part, dyc, cols)
                else:
                    gemm[
                        _SIZE_HINT,
                        _SIZE_HINT,
                        _SIZE_HINT,
                        transpose_b=True,
                        accumulate=True,
                        serial=True,
                    ](part, dyc, cols)
                fresh = False
            if bias_grad:
                var n = count * bp
                for c in range(oc):
                    var row = dyc.unsafe_ptr().unsafe_offset(c * n)
                    bias_part.unsafe_store(
                        c, bias_part.unsafe_load(c) + _row_sum(row, n)
                    )
        _ = dy_buf^
        _ = cols_buf^

    _parallel(s.tasks, task)
    if weight_grad:
        _reduce_weight_grad(
            dw.unsafe_ptr(),
            pp,
            oc,
            k,
            s.tasks,
            part_w + part_b,
            transposed,
            accumulate,
        )
    if bias_grad:
        var dst = db.unsafe_ptr()
        for c in range(oc):
            var acc = dst.unsafe_load(c) if accumulate else Scalar[dtype](0)
            for t in range(s.tasks):
                acc += pp.unsafe_load(t * (part_w + part_b) + part_w + c)
            dst.unsafe_store(c, acc)
    _ = partials^
    _ = x
    _ = dy
    _ = weight
    return dx^


@always_inline
def _row_sum[
    dtype: DType
](row: Pointer[Scalar[dtype], _], n: Int) -> Scalar[dtype]:
    comptime w = simd_width_of[dtype]()
    var acc = SIMD[dtype, w](0)
    var main = n // w * w
    for i in range(0, main, w):
        acc += row.unsafe_load[width=w](i)
    var total = acc.reduce_add()
    for i in range(main, n):
        total += row.unsafe_load(i)
    return total


def _reduce_weight_grad[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    pp: Pointer[Scalar[dtype], _],
    oc: Int,
    k: Int,
    tasks: Int,
    stride: Int,
    transposed: Bool,
    accumulate: Bool,
):
    """dst (+)= the sum of the tasks' partial weight gradients, which start
    `stride` elements apart and are [k, oc] if `transposed`."""
    var size = oc * k
    if transposed:
        for c in range(oc):
            for j in range(k):
                var acc = dst.unsafe_load(c * k + j) if accumulate else Scalar[
                    dtype
                ](0)
                for t in range(tasks):
                    acc += pp.unsafe_load(t * stride + j * oc + c)
                dst.unsafe_store(c * k + j, acc)
        return

    def reduce[
        w: Int
    ](i: Int) {imm dst, imm pp, imm tasks, imm stride, imm accumulate}:
        var acc = dst.unsafe_load[width=w](i) if accumulate else SIMD[dtype, w](
            0
        )
        for t in range(tasks):
            acc += pp.unsafe_load[width=w](t * stride + i)
        dst.unsafe_store(i, acc)

    vectorize[simd_width_of[dtype]()](size, reduce)


def pool_geometry[
    dtype: DType
](x: Tensor[dtype], kernel: Int, stride: Int) raises -> ConvGeometry:
    """Check the input of a max pooling and return its sizes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width], contiguous.
        kernel: The window size.
        stride: The step between windows.

    Returns:
        The sizes.

    Raises:
        An error if the input is not 4D and contiguous or the window does
        not fit.
    """
    if x.rank() != 4 or not x.is_contiguous():
        raise Error(
            "max_pool2d: the input ", x.layout, " must be 4D and contiguous"
        )
    if x.size == 0:
        raise Error("max_pool2d: expected a non-empty input")
    if kernel < 1 or stride < 1:
        raise Error("max_pool2d: kernel and stride must be positive")
    var g = ConvGeometry(
        x.layout.shape[0],
        x.layout.shape[1],
        x.layout.shape[2],
        x.layout.shape[3],
        kernel,
        kernel,
        stride,
        0,
    )
    if g.out_h() < 1 or g.out_w() < 1:
        raise Error("max_pool2d: the window is larger than the input ", g)
    return g


def max_pool2d[
    dtype: DType
](x: Tensor[dtype], kernel: Int, stride: Int = 0) raises -> Tensor[dtype]:
    """Max pooling over square windows, as `torch.nn.functional.max_pool2d`
    without padding.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The output, [batch, channels, out_h, out_w].

    Raises:
        An error if the input does not fit.
    """
    var g = pool_geometry(x, kernel, kernel if stride == 0 else stride)
    var device = x.device()
    var y = Tensor[dtype].uninitialized(
        [g.batch, g.channels, g.out_h(), g.out_w()], device
    )
    if device.is_cpu():
        max_pool(y.unsafe_ptr(), x.unsafe_ptr(), g)
        return y^
    comptime if has_accelerator():
        spark.push[spark.MAX_POOL2D]()
        try:
            gpu_pool.max_pool(
                gpu_context(device), y._gpu_ptr(), x._gpu_ptr(), _pool_shape(g)
            )
        finally:
            spark.pop()
    return y^


def max_pool2d_backward[
    dtype: DType
](
    x: Tensor[dtype], dy: Tensor[dtype], kernel: Int, stride: Int = 0
) raises -> Tensor[dtype]:
    """The input gradient of `max_pool2d`.

    The position of each maximum is found again from `x`; the forward pass
    keeps no indices.

    Parameters:
        dtype: The element type.

    Args:
        x: The input of the forward pass.
        dy: The output gradient.
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The input gradient, with the shape of `x`.

    Raises:
        An error if the shapes do not fit.
    """
    return _pool_backward[False](x, dy, kernel, stride)


def _pool_exact(n: Int, c: Int, h: Int, w: Int) -> Bool:
    return (
        (n == 128 or n == 80)
        and h == w
        and (
            (c == 16 and h == 128)
            or (c == 32 and h == 64)
            or (c == 64 and h == 32)
        )
    )


def _pool_eligible(h: Int, w: Int, size: Int) -> Bool:
    # Paired loads and stores cover the entire image. Keep 4*i, the input
    # offset before subtracting 2*col, representable as a signed Int32.
    return (
        h >= 2 and w >= 2 and h % 2 == 0 and w % 2 == 0 and 0 < size < (1 << 31)
    )


def _pool_measured(h: Int, w: Int, size: Int) -> Bool:
    return 8 <= h <= 224 and 8 <= w <= 224 and (1 << 16) <= size <= (1 << 25)


def _can_pool_relu[dtype: DType](x: Tensor[dtype]) raises -> Bool:
    """Tape callers have already proved an adjacent freeable ReLU and 2/2 pooling.
    """
    comptime if dtype == DType.bfloat16 and has_accelerator():
        ref s = x.layout.shape
        if (
            not x.device().is_gpu()
            or len(s) != 4
            or not _pool_eligible(s[2], s[3], x.size)
            or not x.is_contiguous()
            or Int(x._gpu_ptr()) % 4
        ):
            return False
        var ctx = gpu_context(x.device())
        var policy = _policy(ctx).settings.pool2_relu_backward
        if not policy:
            return False
        if _pool_exact(s[0], s[1], s[2], s[3]):
            return True
        return _selected(
            ctx,
            _POOL_RELU,
            s[0],
            s[1],
            s[2],
            s[3],
            s[1],
            False,
            policy == 2 and _pool_measured(s[2], s[3], x.size),
        )
    else:
        return False


def _pool_backward[
    dtype: DType, //, relu: Bool
](
    x: Tensor[dtype], dy: Tensor[dtype], kernel: Int, stride: Int
) raises -> Tensor[dtype]:
    var g = pool_geometry(x, kernel, kernel if stride == 0 else stride)
    if (
        dy.layout.shape != [g.batch, g.channels, g.out_h(), g.out_w()]
        or not dy.is_contiguous()
    ):
        raise Error(
            "max_pool2d_backward: the gradient ", dy.layout, " does not fit ", g
        )
    var device = x.device()
    if dy.device() != device:
        raise Error(
            "max_pool2d_backward: the input is on ",
            device,
            " and the gradient on ",
            dy.device(),
        )
    var dx = Tensor[dtype].uninitialized(x.layout.shape, device)
    if device.is_cpu():
        max_pool_backward(dx.unsafe_ptr(), x.unsafe_ptr(), dy.unsafe_ptr(), g)
        return dx^
    comptime if has_accelerator():
        spark.push[spark.MAX_POOL2D_BACKWARD]()
        try:
            comptime if relu:
                gpu_pool._pool_relu_backward(
                    gpu_context(device),
                    dx._gpu_ptr(),
                    x._gpu_ptr(),
                    dy._gpu_ptr(),
                    g.width,
                    dy.size,
                )
            else:
                gpu_pool.max_pool_backward(
                    gpu_context(device),
                    dx._gpu_ptr(),
                    x._gpu_ptr(),
                    dy._gpu_ptr(),
                    _pool_shape(g),
                )
        finally:
            spark.pop()
    return dx^


def _pool_shape(g: ConvGeometry) -> gpu_pool.PoolShape:
    return gpu_pool.PoolShape(
        g.batch * g.channels,
        g.height,
        g.width,
        g.kernel_h,
        g.stride,
        g.out_h(),
        g.out_w(),
    )


def _conv_shape(g: ConvGeometry, out_channels: Int) -> gpu_conv.ConvShape:
    return gpu_conv.ConvShape(
        g.batch,
        g.channels,
        g.height,
        g.width,
        g.kernel_h,
        g.kernel_w,
        g.stride,
        g.padding,
        g.out_h(),
        g.out_w(),
        out_channels,
    )


def _same_device[
    dtype: DType
](what: StaticString, device: Device, t: Tensor[dtype]) raises:
    if t.device() != device:
        raise Error(
            "conv2d: ", what, " is on ", t.device(), ", the input on ", device
        )


def _conv2d_gpu[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    bias: Tensor[dtype],
    has_bias: Bool,
    g: ConvGeometry,
) raises -> Tensor[dtype]:
    """The forward pass on the GPU that holds `x`.

    The shape and the device profile select native bfloat16 kernels.
    Other 16-bit operands are widened to float32
    and the float32 pass runs in TF32, which holds every bfloat16 value."""
    var device = x.device()
    _same_device("the weight", device, weight)
    if has_bias:
        _same_device("the bias", device, bias)
        if not bias.is_contiguous():
            raise Error("conv2d: the bias must be contiguous")
    comptime if dtype.is_half_float() and has_accelerator():
        if not gpu_conv._prefer_native[dtype](
            _conv_shape(g, weight.layout.shape[0]), gpu_context(device), False
        ):
            comptime F32 = DType.float32
            var b32 = bias.cast[F32]() if has_bias else Tensor[F32]([0])
            var y32 = _conv2d_gpu_tf32(
                x.cast[F32](), weight.cast[F32](), b32, has_bias, g
            )
            return y32.cast[dtype]()
    comptime if not has_accelerator():
        raise Error("conv2d: Ember was compiled without GPU support")
    else:
        var oc = weight.layout.shape[0]
        var y = Tensor[dtype].uninitialized(
            [g.batch, oc, g.out_h(), g.out_w()], device
        )
        var b = Optional[GpuPointer[dtype]](None)
        if has_bias:
            b = bias._gpu_ptr()
        gpu_conv.conv2d(
            gpu_context(device),
            y._gpu_ptr(),
            x._gpu_ptr(),
            weight._gpu_ptr(),
            b,
            _conv_shape(g, oc),
            allow_tf32(),
        )
        return y^


def _conv2d_gpu_tf32(
    x: Tensor[DType.float32],
    weight: Tensor[DType.float32],
    bias: Tensor[DType.float32],
    has_bias: Bool,
    g: ConvGeometry,
) raises -> Tensor[DType.float32]:
    """The float32 forward pass with TF32 products, for widened 16-bit
    operands."""
    comptime if not has_accelerator():
        raise Error("conv2d: Ember was compiled without GPU support")
    else:
        var oc = weight.layout.shape[0]
        var y = Tensor[DType.float32].uninitialized(
            [g.batch, oc, g.out_h(), g.out_w()], x.device()
        )
        var b = Optional[GpuPointer[DType.float32]](None)
        if has_bias:
            b = bias._gpu_ptr()
        gpu_conv.conv2d(
            gpu_context(x.device()),
            y._gpu_ptr(),
            x._gpu_ptr(),
            weight._gpu_ptr(),
            b,
            _conv_shape(g, oc),
            True,
        )
        return y^


def _conv2d_grads_gpu[
    dtype: DType
](
    dy: Tensor[dtype],
    x: Tensor[dtype],
    weight: Tensor[dtype],
    g: ConvGeometry,
    *,
    input_grad: Bool,
    mut dw: Tensor[dtype],
    mut db: Tensor[dtype],
    accumulate: Bool,
) raises -> Tensor[dtype]:
    """`_conv2d_grads` on the GPU that holds `dy`; the caller has checked
    the shapes. The passes of 16-bit operands that have no 16-bit kernel
    are widened to float32, as in `_conv2d_gpu`."""
    var device = dy.device()
    var weight_grad = dw.size > 0
    var bias_grad = db.size > 0
    comptime if dtype.is_half_float() and has_accelerator():
        comptime F32 = DType.float32
        var s16 = _conv_shape(g, dy.layout.shape[1])
        comptime if dtype == DType.bfloat16:
            if (
                input_grad
                and g.kernel_h == 1
                and g.kernel_w == 1
                and g.stride == 1
                and g.padding == 0
                and g.channels > 4
                and 0 < g.batch <= 65535  # One grid plane per image.
            ):
                # Each image is already a matrix of channels by positions.
                # Broadcast the transposed weight across all images.
                s16.check()
                var plane = g.height * g.width
                var oc = dy.layout.shape[1]
                var dx = Tensor[dtype].uninitialized(
                    [g.batch, g.channels, g.height, g.width], device
                )
                _gpu_product[True, False, False](
                    dx,
                    weight,
                    dy,
                    g.channels,
                    plane,
                    oc,
                    "conv2d_input_grad",
                    g.batch,
                    0,
                    oc * plane,
                )
                if weight_grad or bias_grad:
                    _ = _conv2d_grads_gpu(
                        dy,
                        x,
                        weight,
                        g,
                        input_grad=False,
                        dw=dw,
                        db=db,
                        accumulate=accumulate,
                    )
                return dx^
        var wide_dx = input_grad and not gpu_conv.input_grad_keeps_16_bits[
            dtype
        ](s16)
        var wide_dw = weight_grad and not gpu_conv._prefer_native[dtype](
            s16, gpu_context(device), True
        )
        if wide_dx or wide_dw:
            # These passes run in float32; the others, and the bias
            # gradient, which sums the 16-bit dy, in a second call.
            var dw32 = Tensor[F32]([0])
            if wide_dw:
                dw32 = dw.cast[F32]() if accumulate else Tensor[
                    F32
                ].uninitialized(dw.layout.shape, dw.device())
            var no_db = Tensor[F32]([0])
            var dx32 = _conv2d_grads_gpu(
                dy.cast[F32](),
                x.cast[F32]() if wide_dw else Tensor[F32]([0]),
                weight.cast[F32]() if wide_dx else Tensor[F32]([0]),
                g,
                input_grad=wide_dx,
                dw=dw32,
                db=no_db,
                accumulate=accumulate,
            )
            if wide_dw:
                gpu_elementwise.cast(
                    gpu_context(device), dw._gpu_ptr(), dw32._gpu_ptr(), dw.size
                )
            var rest: Tensor[dtype]
            if wide_dw:
                var no_dw = Tensor[dtype]([0])
                rest = _conv2d_grads_gpu(
                    dy,
                    x,
                    weight,
                    g,
                    input_grad=input_grad and not wide_dx,
                    dw=no_dw,
                    db=db,
                    accumulate=accumulate,
                )
            else:
                rest = _conv2d_grads_gpu(
                    dy,
                    x,
                    weight,
                    g,
                    input_grad=False,
                    dw=dw,
                    db=db,
                    accumulate=accumulate,
                )
            if wide_dx:
                return dx32.cast[dtype]()
            return rest^
    if input_grad:
        _same_device("the weight", device, weight)
    if weight_grad:
        _same_device("the forward input", device, x)
        _same_device("the weight gradient", device, dw)
        if not x.is_contiguous():
            raise Error("conv2d: the forward input must be contiguous")
    if bias_grad:
        _same_device("the bias gradient", device, db)
    comptime if not has_accelerator():
        raise Error("conv2d: Ember was compiled without GPU support")
    else:
        var ctx = gpu_context(device)
        var oc = dy.layout.shape[1]
        var s = _conv_shape(g, oc)
        var dx = Tensor[dtype].uninitialized([0])
        if input_grad:
            dx = Tensor[dtype].uninitialized(
                [g.batch, g.channels, g.height, g.width], device
            )
            gpu_conv.conv2d_input_grad(
                ctx, dx._gpu_ptr(), dy._gpu_ptr(), weight._gpu_ptr(), s
            )
        if weight_grad:
            if accumulate:
                gpu_conv.conv2d_weight_grad[True](
                    ctx, dw._gpu_ptr(), x._gpu_ptr(), dy._gpu_ptr(), s
                )
            else:
                gpu_conv.conv2d_weight_grad[False](
                    ctx, dw._gpu_ptr(), x._gpu_ptr(), dy._gpu_ptr(), s
                )
        if bias_grad:
            var plane = g.out_h() * g.out_w()
            if accumulate:
                gpu_reduce.channel_sums[True](
                    ctx, db._gpu_ptr(), dy._gpu_ptr(), g.batch, oc, plane
                )
            else:
                gpu_reduce.channel_sums[False](
                    ctx, db._gpu_ptr(), dy._gpu_ptr(), g.batch, oc, plane
                )
        return dx^
