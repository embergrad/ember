"""Compare generic, general BF16 gather and RGB forward on the OI-20 shapes."""

from std.random import seed
from std.sys import argv
from std.time import perf_counter_ns

from ember import Device, Tensor
from ember.kernels.gpu.conv import (
    ConvShape,
    Planes,
    _Weight,
    _forward,
    _rgb3_forward,
)
from ember.kernels.gpu.conv_tensor_core import forward, _rgb_forward
from ember.kernels.gpu.gemm import Geometry
from ember.kernels.gpu.tuning import _policy
from ember.ops.conv import conv2d
from ember.tensor._gpu import gpu_context

comptime B = DType.bfloat16


def data(shape: List[Int], fractional: Bool = False) raises -> Tensor[B]:
    var a = Tensor[DType.float32](shape)
    a.rand()
    for i in range(a.size):
        if fractional:
            a.store(i, a.load(i) * 2 - 1)
        else:
            a.store(i, Float32(Int(a.load(i) * 7) - 3))
    return a.cast[B]().gpu()


def check(n: Int, offset: Int) raises:
    # Include the four edges, corners and interior. An odd BF16 subview
    # must fall back, since the gather uses aligned 32-bit words.
    ref ctx = gpu_context(Device.gpu())
    var count = n * 3 * 128 * 128
    var buffer = data([count + offset, 1], True)
    var x = buffer.slice(offset, 0, count, 1).view([n, 3, 128, 128])
    if Int(x._gpu_ptr()) != Int(buffer._gpu_ptr()) + 2 * offset:
        raise Error("Expected an offset view")
    var w = data([16, 3, 3, 3], True)
    var bias = data([16], True)
    var a = x.cpu()
    var wt = w.cpu()
    var z = bias.cpu()
    for add in range(2):
        var result = conv2d(x, w, bias, padding=1) if add else conv2d(
            x, w, padding=1
        )
        var s = ConvShape(n, 3, 128, 128, 3, 3, 1, 1, 128, 128, 16)
        var mode = _policy(ctx).settings.rgb3_forward
        var enabled = mode == 2 or (mode == 1 and (n == 128 or n == 80))
        var active = _rgb3_forward(
            ctx, s, x._gpu_ptr(), result._gpu_ptr(), Bool(add)
        )
        if active != (enabled and offset == 0):
            raise Error("Unexpected RGB dispatch")
        var y = result.cpu()
        var worst = Float32(0)
        for i in range(8192):
            var image = i % n
            var f = i // 128 % 16
            var row = (i * 17 + i // 128) % 128
            var col = (i * 39 + i // 16) % 128
            if i < 256:
                row = (i // 2 % 2) * 127
                col = (i % 2) * 127
                f = i // 4 % 16
            var total = Float32(0)
            for k in range(27):
                var h = row + k // 3 % 3 - 1
                var j = col + k % 3 - 1
                if 0 <= h < 128 and 0 <= j < 128:
                    total += Float32(
                        a.load(((image * 3 + k // 9) * 128 + h) * 128 + j)
                    ) * Float32(wt.load(f * 27 + k))
            if add:
                total += Float32(z.load(f))
            var actual = Float32(
                y.load(((image * 16 + f) * 128 + row) * 128 + col)
            )
            var diff = abs(actual - total)
            if not (diff <= 0.004 * abs(total) + 0.00001):
                raise Error(
                    "Float mismatch ", i, " got ", actual, " expected ", total
                )
            worst = max(worst, diff)
        print(
            "checked B",
            n,
            "offset",
            offset,
            "bias",
            add,
            "RGB",
            active,
            "max abs",
            worst,
        )


def compare(n: Int) raises:
    ref ctx = gpu_context(Device.gpu())
    var x = data([n, 3, 128, 128])
    var w = data([16, 3, 3, 3])
    var bias = data([16])
    var out = Tensor[B].uninitialized([n, 16, 128, 128], Device.gpu())
    var s = ConvShape(n, 3, 128, 128, 3, 3, 1, 1, 128, 128, 16)
    var g = s.geometry()
    var gw = Geometry(0)
    gw[0] = 27
    gw[1] = 1
    var gy = Geometry(0)
    gy[0] = 128 * 128
    gy[1] = 16
    gy[2] = Int64(Int(bias._gpu_ptr()))

    @always_inline
    @__parameter
    def run(which: Int) raises:
        if which == 0:
            _forward[_Weight[False], Planes[True, True]](
                ctx,
                out._gpu_ptr(),
                x._gpu_ptr(),
                w._gpu_ptr(),
                g,
                gw,
                gy,
                s,
                False,
            )
        elif which == 1:
            forward[True](
                ctx,
                out._gpu_ptr(),
                x._gpu_ptr(),
                w._gpu_ptr(),
                bias._gpu_ptr(),
                n,
                3,
                128,
                128,
                3,
                1,
                1,
                128,
                128,
                16,
                False,
            )
        else:
            _rgb_forward[True](
                ctx,
                out._gpu_ptr(),
                x._gpu_ptr(),
                w._gpu_ptr(),
                bias._gpu_ptr(),
                n,
            )

    run(0)
    var expected = out.cpu()
    for which in range(1, 3):
        run(which)
        var actual = out.cpu()
        for i in range(expected.size):
            if expected.load(i) != actual.load(i):
                raise Error(
                    "RGB mismatch ",
                    which,
                    " at ",
                    i,
                    " expected ",
                    expected.load(i),
                    " actual ",
                    actual.load(i),
                )
    comptime REPS = 50
    print("B", n, "us generic, gather, RGB")
    for j in range(13):
        var times = List[Float64](length=3, fill=0)
        for k in range(3):
            var which = (j + k) % 3
            ctx.synchronize()
            var start = perf_counter_ns()
            for _ in range(REPS):
                run(which)
            ctx.synchronize()
            times[which] = Float64(perf_counter_ns() - start) / Float64(
                REPS * 1000
            )
        if j:
            print(times[0], times[1], times[2])


def main() raises:
    seed(123)
    check(128, 0)
    check(80, 0)
    check(80, 1)
    check(64, 0)
    if len(argv()) > 1:
        return
    compare(128)
    compare(80)
