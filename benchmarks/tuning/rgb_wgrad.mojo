"""Compare direct and split-K MMA weight gradients for Ember's RGB layer."""

from std.random import seed
from std.sys import argv
from std.time import perf_counter_ns

from ember import Device, Tensor
from ember.kernels.gpu.conv import ConvShape, _weight_grad_small, _rgb3_wgrad
from ember.kernels.gpu.tuning import _policy
from ember.kernels.gpu.conv_tensor_core import (
    GatherTiles,
    _gather_geometry,
    _launch_wgrad,
)
from ember.tensor._gpu import gpu_context
from ember.ops.conv import conv_geometry, conv2d_weight_grad

comptime B = DType.bfloat16


def data(shape: List[Int], scale: Float32 = 0) raises -> Tensor[B]:
    var a = Tensor[DType.float32](shape)
    a.rand()
    for i in range(a.size):
        if scale:
            a.store(i, scale * (2 * a.load(i) - 1))
        else:
            a.store(i, Float32(Int(a.load(i) * 3) - 1))
    return a.cast[B]().gpu()


def check(n: Int, rows: Int = 128, cols: Int = 128, filters: Int = 16) raises:
    var x = data([n, 3, rows, cols], 1)
    var dy = data([n, filters, rows, cols], 1.0 / 2048)
    var dw = data([filters, 3, 3, 3], 0.5)
    var g = conv_geometry(x, dw, 1, 1)
    ref ctx = gpu_context(Device.gpu())
    var s = ConvShape(n, 3, rows, cols, 3, 3, 1, 1, rows, cols, filters)
    var active = _rgb3_wgrad(ctx, s, x._gpu_ptr(), dy._gpu_ptr())
    var mode = _policy(ctx).settings.rgb3_wgrad
    if active != (mode == 2 or (mode == 1 and (n == 128 or n == 80))):
        raise Error("Unexpected RGB gradient dispatch")
    if _rgb3_wgrad(
        ctx, s, x._gpu_ptr().unsafe_offset(1), dy._gpu_ptr()
    ) or _rgb3_wgrad(ctx, s, x._gpu_ptr(), dy._gpu_ptr().unsafe_offset(1)):
        raise Error("Unaligned RGB gradient dispatch")
    var old = dw.cpu()
    var a = x.cpu()
    var b = dy.cpu()
    conv2d_weight_grad(dw, x, dy, g, accumulate=True)
    var added = dw.cpu()
    conv2d_weight_grad(dw, x, dy, g, accumulate=False)
    var result = dw.cpu()
    conv2d_weight_grad(dw, x, dy, g, accumulate=False)
    var again = dw.cpu()
    for i in range(filters * 27):
        if again.load(i) != result.load(i):
            raise Error("Non-deterministic RGB weight gradient")
    # Check every filter offset and input channel with independent FP64
    # sums. Spread the 27 samples over the output channel tiles.
    for k in range(27):
        var f = (k * 7) % filters
        var delta_h = k // 3 % 3 - 1
        var delta_w = k % 3 - 1
        var total = Float64(0)
        for batch in range(n):
            for h in range(max(0, -delta_h), min(rows, rows - delta_h)):
                var src = (
                    (batch * 3 + k // 9) * rows + h + delta_h
                ) * cols + delta_w
                var dst = ((batch * filters + f) * rows + h) * cols
                for w in range(max(0, -delta_w), min(cols, cols - delta_w)):
                    total += Float64(a.load(src + w)) * Float64(b.load(dst + w))
        var i = f * 27 + k
        for add in range(2):
            var actual = Float64(added.load(i) if add else result.load(i))
            var expected = total + Float64(old.load(i)) if add else total
            if not (abs(actual - expected) <= 0.004 * abs(expected) + 0.00005):
                raise Error(
                    "RGB gradient mismatch ",
                    i,
                    " got ",
                    actual,
                    " expected ",
                    expected,
                )
    print(
        "B",
        n,
        "RGB",
        active,
        "FP64 reference and deterministic overwrite passed",
    )


def cancellation(
    n: Int, rows: Int = 128, cols: Int = 128, filters: Int = 16
) raises:
    # All stencil offsets see every interior impulse. The two halves of
    # the batch cancel apart from a single residual in each output plane.
    var a = Tensor[B]([n, 3, rows, cols])
    var b = Tensor[B]([n, filters, rows, cols])
    for i in range(a.size):
        a.store(i, 0.5)
    for i in range(b.size):
        var pixel = i % (rows * cols)
        var v = Float32(0)
        if pixel == cols * 50 + 64:
            v = Float32(1) if i < b.size // 2 else Float32(-1)
        elif pixel == cols * 50 + 65 and i < filters * rows * cols:
            v = 1.0 / 128
        b.store(i, v.cast[B]())
    var x = a.gpu()
    var dy = b.gpu()
    var dw = data([filters, 3, 3, 3], 0.5)
    var g = conv_geometry(x, dw, 1, 1)
    var old = dw.cpu()
    conv2d_weight_grad(dw, x, dy, g, accumulate=True)
    var added = dw.cpu()
    conv2d_weight_grad(dw, x, dy, g, accumulate=False)
    var result = dw.cpu()
    for i in range(filters * 27):
        if (
            Float32(result.load(i)) != 1.0 / 256
            or added.load(i) != (Float32(old.load(i)) + 1.0 / 256).cast[B]()
        ):
            raise Error("Cancellation mismatch at ", i)


def compare(n: Int) raises:
    ref ctx = gpu_context(Device.gpu())
    var x = data([n, 3, 128, 128])
    var dy = data([n, 16, 128, 128])
    var dw = Tensor[B].uninitialized([16, 3, 3, 3], Device.gpu())
    var s = ConvShape(n, 3, 128, 128, 3, 3, 1, 1, 128, 128, 16)
    var g = s.geometry()
    var a = _gather_geometry(n, 3, 128, 128, 3, 1, 1, 128, 128)
    a[14] = 16
    a[15] = Int64(dy.size)

    @always_inline
    @__parameter
    def run(which: Int) raises:
        if which == 0:
            _weight_grad_small[3, False](
                ctx, dw._gpu_ptr(), x._gpu_ptr(), dy._gpu_ptr(), g, s
            )
        else:
            var splits = 144 << ((which - 1) % 4)
            if which < 5:
                _launch_wgrad[
                    3, 1, True, GatherTiles(16, 48, 128, 16, 16), False
                ](
                    ctx,
                    dw._gpu_ptr(),
                    x._gpu_ptr(),
                    dy._gpu_ptr(),
                    a,
                    16,
                    27,
                    n * 128 * 128,
                    splits,
                )
            else:
                _launch_wgrad[
                    3, 1, True, GatherTiles(16, 48, 64, 16, 16), False
                ](
                    ctx,
                    dw._gpu_ptr(),
                    x._gpu_ptr(),
                    dy._gpu_ptr(),
                    a,
                    16,
                    27,
                    n * 128 * 128,
                    splits,
                )

    run(0)
    var expected = dw.cpu()
    comptime CASES = 9
    for which in range(1, CASES):
        run(which)
        var actual = dw.cpu()
        for i in range(432):
            if expected.load(i) != actual.load(i):
                raise Error(
                    "RGB gradient mismatch ",
                    which,
                    " at ",
                    i,
                    " expected ",
                    expected.load(i),
                    " actual ",
                    actual.load(i),
                )
    comptime REPS = 30
    print("B", n, "us original, K128 and K64 with 144 288 576 1152 splits")
    for j in range(10):
        var times = List[Float64](length=CASES, fill=0)
        for k in range(CASES):
            var which = (j + k) % CASES
            ctx.synchronize()
            var start = perf_counter_ns()
            for _ in range(REPS):
                run(which)
            ctx.synchronize()
            times[which] = Float64(perf_counter_ns() - start) / Float64(
                REPS * 1000
            )
        if j:
            print(times)


def main() raises:
    seed(123)
    check(128)
    check(80)
    check(64)
    cancellation(128)
    cancellation(80)
    check(13, 97, 136, 32)
    check(5, 129, 248, 64)
    cancellation(6, 129, 248, 64)
    if len(argv()) > 1:
        return
    compare(128)
    compare(80)
