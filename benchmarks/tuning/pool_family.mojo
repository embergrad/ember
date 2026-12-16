"""Direct BF16 pool/ReLU backward comparison with both launch orders.

Run from the root with mojo run -I . benchmarks/tuning/pool_family.mojo
and repeat with the argument holdout to check the withheld shapes.
"""

from std.sys import argv
from std.time import perf_counter_ns
from ember import Tensor, Device, relu_backward
import ember.autograd as ag
from ember.ops.conv import (
    _pool_backward,
    _pool_eligible,
    _pool_measured,
    _can_pool_relu,
)
from ember.tensor._gpu import gpu_context

comptime B = DType.bfloat16


def _measure(n: Int, c: Int, h: Int, w: Int, tape_mode: Bool = False) raises:
    var count = n * c * h * w
    if not _pool_eligible(h, w, count):
        raise Error("unsafe benchmark shape")
    var a = Tensor[B]([n, c, h, w])
    var d = Tensor[B]([n, c, h // 2, w // 2])
    for i in range(a.size):
        a.unsafe_ptr().unsafe_store(i, Scalar[B]((i * 37 + i // 9) % 7))
    for i in range(d.size):
        d.unsafe_ptr().unsafe_store(i, Scalar[B](i % 5 - 2))
    var x = a.gpu()
    var dy = d.gpu()
    var ctx = gpu_context(Device.gpu())

    @always_inline
    @__parameter
    def run(fused: Bool) raises -> Tensor[B]:
        if tape_mode:
            var tape = ag.Tape[B]()
            var leaf = tape.leaf(x.view())
            var relu = ag.relu(tape, leaf)
            # Keep the actual ReLU backward and its normal gradient lifetime.
            # Only remove the fusion marker for the paired control.
            if not fused:
                tape.nodes[0]._builtin_relu = False
            var y = ag.max_pool2d(tape, relu, 2)
            tape.backward(y, dy.view())
            return tape.grad(leaf).view()
        if fused:
            return _pool_backward[True](x, dy, 2, 2)
        return relu_backward(x, _pool_backward[False](x, dy, 2, 2))

    var reference = relu_backward(x, _pool_backward[False](x, dy, 2, 2)).cpu()
    var actual = run(True).cpu()
    for i in range(count):
        if (
            reference.unsafe_ptr().unsafe_load(i)[0]
            != actual.unsafe_ptr().unsafe_load(i)[0]
        ):
            raise Error("pool gradient mismatch ", i)
    var reps = max(6, min(100, 80000000 // count))
    if tape_mode and not _can_pool_relu(x):
        raise Error("This tape measurement needs an enabled family")
    for r in range(13 if tape_mode else 7):
        var times = List[Float64](length=2, fill=0)
        for j in range(2):
            var k = (j + r) % 2
            ctx.synchronize()
            var start = perf_counter_ns()
            for _ in range(reps):
                _ = run(k == 1)
            ctx.synchronize()
            times[k] = Float64(perf_counter_ns() - start) / Float64(reps * 1000)
        if r:
            print(
                n, c, h, w, r, times[0], times[1], _pool_measured(h, w, count)
            )


def main() raises:
    if len(argv()) > 1 and argv()[1] == "tape":
        _measure(7, 11, 224, 224, True)
        _measure(13, 17, 50, 82, True)
        _measure(1, 63, 32, 34, True)
        _measure(31, 64, 96, 72, True)
        _measure(3, 19, 128, 64, True)
        return
    if len(argv()) > 1:
        _measure(7, 11, 224, 224)
        _measure(13, 17, 50, 82)
        _measure(1, 63, 32, 34)
        _measure(31, 64, 96, 72)
        _measure(3, 19, 128, 64)
        return
    _measure(1, 1, 2, 2)
    _measure(1, 4, 8, 8)
    _measure(1, 16, 64, 64)
    _measure(17, 7, 28, 28)
    _measure(64, 3, 28, 56)
    _measure(3, 23, 96, 160)
    _measure(64, 32, 32, 32)
    _measure(32, 64, 64, 64)
    _measure(8, 16, 192, 192)
    _measure(128, 16, 128, 128)
    _measure(80, 64, 32, 32)
    _measure(128, 32, 64, 64)
    _measure(8, 128, 8, 64)
