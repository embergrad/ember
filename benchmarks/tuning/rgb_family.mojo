"""Verify and time RGB variants independently of the installed profile."""
from std.time import perf_counter_ns
from std.sys import argv
from ember import Device, Tensor
from ember.tensor._gpu import gpu_context
from ember.kernels.gpu.conv import (
    ConvShape,
    _rgb_eligible,
    _rgb_trial,
    _rgb_measured,
    _rgb3_forward,
    _rgb3_wgrad,
)
from ember.kernels.gpu.tuning import _policy
from ember.ops.conv import conv_geometry, conv2d, conv2d_weight_grad

comptime B = DType.bfloat16


def data(shape: List[Int], shift: Int) raises -> Tensor[B]:
    var x = Tensor[B](shape)
    for i in range(x.size):
        x.store(i, Float32(((i + shift) * 1597 % 7919) % 3 - 1).cast[B]())
    return x.gpu()


def check(n: Int, h: Int, w: Int, o: Int) raises:
    ref ctx = gpu_context(Device.gpu())
    var s = ConvShape(n, 3, h, w, 3, 3, 1, 1, h, w, o)
    var x = data([n, 3, h, w], 13)
    var dy = data([n, o, h, w], 42)
    var wt = data([o, 3, 3, 3], 117)
    var bias = data([o], 103)
    for op in range(2):
        if not _rgb_eligible(s, Bool(op)):
            raise Error("Shape not eligible")
        var other = dy._gpu_ptr() if op else wt._gpu_ptr()
        var count = o * 27 if op else n * o * h * w
        var a = data([count], 58)
        var b = data([count], 58)
        for flag in range(2):

            @always_inline
            @__parameter
            def run(choice: Int) raises:
                _rgb_trial(
                    ctx,
                    s,
                    b._gpu_ptr() if choice else a._gpu_ptr(),
                    x._gpu_ptr(),
                    other,
                    bias._gpu_ptr(),
                    Bool(op),
                    Bool(flag),
                    Bool(choice),
                )

            run(0)
            run(1)
            var g = a.cpu()
            var z = b.cpu()
            for i in range(count):
                if g.load(i) != z.load(i):
                    raise Error(
                        "RGB mismatch ",
                        n,
                        h,
                        w,
                        o,
                        op,
                        flag,
                        i,
                        g.load(i),
                        z.load(i),
                    )
            comptime REPS = 20
            for j in range(5):
                var times = List[Float64](length=2, fill=0)
                for k in range(2):
                    var q = (j + k) % 2
                    ctx.synchronize()
                    var start = perf_counter_ns()
                    for _ in range(REPS):
                        run(q)
                    ctx.synchronize()
                    times[q] = Float64(perf_counter_ns() - start) / Float64(
                        REPS * 1000
                    )
                if j:
                    print(n, h, w, o, op, flag, j, times[0], times[1])


def dispatch(
    n: Int,
    c: Int,
    h: Int,
    w: Int,
    o: Int,
    eligible: Bool,
    forward: Bool,
    wgrad: Bool,
) raises:
    # All ones give an independent exact reference, including boundaries.
    ref ctx = gpu_context(Device.gpu())
    var s = ConvShape(n, c, h, w, 3, 3, 1, 1, h, w, o)
    if (
        _rgb_eligible(s, False) != eligible
        or _rgb_eligible(s, True) != eligible
        or _rgb_measured(s, False) != forward
        or _rgb_measured(s, True) != wgrad
    ):
        raise Error("Unexpected RGB shape policy")
    var x = Tensor[B]([n, c, h, w], fill=1).gpu()
    var weight = Tensor[B]([o, c, 3, 3], fill=1).gpu()
    var dy = Tensor[B]([n, o, h, w], fill=1).gpu()
    var y = conv2d(x, weight, padding=1)
    var modes = _policy(ctx).settings
    if _rgb3_forward(ctx, s, x._gpu_ptr(), y._gpu_ptr()) != (
        forward and modes.rgb3_forward == 2
    ) or _rgb3_wgrad(ctx, s, x._gpu_ptr(), dy._gpu_ptr()) != (
        wgrad and modes.rgb3_wgrad == 2
    ):
        raise Error("Unexpected family dispatch")
    if _rgb3_forward(
        ctx, s, x._gpu_ptr(), y._gpu_ptr().unsafe_offset(1)
    ) or _rgb3_wgrad(ctx, s, x._gpu_ptr(), dy._gpu_ptr().unsafe_offset(2)):
        raise Error("Unaligned dispatch")
    var result = y.cpu()
    for i in range(result.size):
        var r = i // w % h
        var j = i % w
        var expected = (
            c
            * (2 if r == 0 or r == h - 1 else 3)
            * (2 if j == 0 or j == w - 1 else 3)
        )
        if result.load(i) != Scalar[B](expected):
            raise Error("Incorrect forward border at ", i)
    var g = conv_geometry(x, weight, 1, 1)
    conv2d_weight_grad(weight, x, dy, g, accumulate=False)
    var dw = weight.cpu()
    for i in range(dw.size):
        var expected = n * (h - Int(i // 3 % 3 != 1)) * (w - Int(i % 3 != 1))
        if dw.load(i) != Float32(expected).cast[B]():
            raise Error("Incorrect weight gradient border at ", i)


def main() raises:
    if len(argv()) > 1 and argv()[1] == "check":
        dispatch(1, 1, 32, 32, 16, False, False, False)
        dispatch(1, 2, 32, 32, 16, False, False, False)
        dispatch(1, 3, 32, 32, 16, True, False, False)
        dispatch(1, 3, 64, 127, 16, False, False, False)
        dispatch(1, 3, 64, 128, 17, False, False, False)
        dispatch(1, 3, 512, 128, 32, True, True, False)
        dispatch(13, 3, 97, 136, 32, True, True, True)
        dispatch(5, 3, 129, 248, 64, True, True, True)
        print("RGB dispatch and border checks passed")
        return
    if len(argv()) > 1 and argv()[1] == "boundary":
        check(32, 64, 64, 32)
        check(1, 512, 256, 32)
        check(16, 64, 136, 32)
        check(1, 256, 512, 32)
        return
    if len(argv()) > 1:
        check(16, 64, 64, 64)
        check(16, 64, 64, 16)
        check(1, 256, 256, 16)
        check(1, 256, 256, 64)
        check(1, 512, 128, 32)
        check(2, 512, 64, 64)
        check(2, 64, 512, 16)
        check(5, 97, 136, 64)
        check(8, 64, 136, 32)
        check(32, 128, 128, 64)
        check(128, 64, 64, 64)
        return
    check(1, 32, 32, 16)
    check(7, 32, 32, 32)
    check(16, 64, 64, 32)
    check(128, 64, 64, 16)
    check(32, 128, 128, 16)
    check(64, 128, 128, 16)
    check(80, 128, 128, 16)
    check(128, 128, 128, 16)
    check(7, 224, 224, 64)
    check(16, 224, 224, 32)
    check(1, 512, 512, 16)
    check(4, 512, 512, 32)
    check(3, 63, 96, 16)
    check(13, 97, 136, 32)
    check(5, 129, 248, 64)
    check(1, 1, 8, 16)
