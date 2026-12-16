"""Input generation and timing for tune.py. One process per shape and policy."""
from std.sys import argv
from std.time import perf_counter_ns
from std.random import seed
from max.gpu.host import DeviceAttribute, DeviceContext
from ember import Tensor, Device, matmul
import ember.autograd as ag
from ember.ops import matmul_nt, set_float32_matmul_precision
from ember.ops.conv import (
    conv2d,
    conv_geometry,
    conv2d_input_grad,
    conv2d_weight_grad,
)
from ember.tensor._gpu import gpu_context
from ember.tensor import capture

comptime F = DType.float32
comptime B = DType.bfloat16


def data[d: DType](shape: List[Int]) raises -> Tensor[d]:
    # Signed small integers give exact FP32 sums, even with split reductions.
    var a = Tensor[F](shape)
    a.rand()
    for i in range(a.size):
        a.store(i, Float32(Int(a.load(i) * 5) - 2))
    return a.cast[d]()


def matrix[
    d: DType
](m: Int, k: Int, n: Int, nt: Bool, rounds: Int, reps: Int) raises:
    var a = data[d]([m, k])
    var w = data[d]([n if nt else k, k if nt else n])
    var x = a.gpu()
    var y = w.gpu()
    ref ctx = gpu_context(Device.gpu())

    @always_inline
    @__parameter
    def run() raises -> Tensor[d]:
        if nt:
            return matmul_nt(x, y)
        return matmul(x, y)

    var check = run().cpu()
    for i in range(129):
        var idx = i * (m * n - 1) // 128
        var total = Float32(0)
        for t in range(k):
            var j = (idx % n) * k + t if nt else t * n + idx % n
            total += Float32(a.load(idx // n * k + t)) * Float32(w.load(j))
        if check.load(idx) != total.cast[d]():
            raise Error("matmul mismatch at ", idx)
    for r in range(rounds + 1):
        ctx.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps):
            _ = run()
        ctx.synchronize()
        if r:
            print(Float64(perf_counter_ns() - start) / Float64(1000 * reps))


def pool_relu(b: Int, c: Int, h: Int, rounds: Int, reps: Int) raises:
    """Measure the tape step and check the first positive winner per window."""
    var a = data[B]([b, c, h, h])
    var seed_grad = data[B]([b, c, h // 2, h // 2])
    var x = a.gpu()
    var dy = seed_grad.gpu()
    ref ctx = gpu_context(Device.gpu())

    @always_inline
    @__parameter
    def run() raises -> Tensor[B]:
        var tape = ag.Tape[B]()
        var v = tape.leaf(x.view())
        var r = ag.relu(tape, v)
        var y = ag.max_pool2d(tape, r, 2)
        tape.backward(y, dy.view())
        return tape.grad(v).view()

    var actual = run().cpu()
    for j in range(129):
        var i = j * (seed_grad.size - 1) // 128
        var start = (i // (h // 2)) * h * 2 + 2 * (i % (h // 2))
        var best = Float32(0)
        var winner = -1
        for k in range(4):
            var value = Float32(a.load(start + (k // 2) * h + k % 2))
            if value > best:
                winner = k
                best = value
        for k in range(4):
            var expected = seed_grad.load(i) if k == winner else Scalar[B](0)
            if actual.load(start + (k // 2) * h + k % 2) != expected:
                raise Error("pool ReLU gradient mismatch at ", i)
    for r in range(rounds + 1):
        ctx.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps):
            _ = run()
        ctx.synchronize()
        if r:
            print(Float64(perf_counter_ns() - start) / Float64(reps * 1000))


def conv(
    b: Int,
    c: Int,
    h: Int,
    o: Int,
    k: Int,
    s: Int,
    pad: Int,
    op: Int,
    rounds: Int,
    reps: Int,
    graph_mode: Bool,
) raises:
    if op == 3:
        if o != c or k != 2 or s != 2 or pad != 0 or graph_mode:
            raise Error("Expected ReLU with 2x2 pooling and stride 2")
        pool_relu(b, c, h, rounds, reps)
        return
    var a = data[B]([b, c, h, h])
    var w = data[B]([o, c, k, k])
    var bias = data[B]([o])
    var g = conv_geometry(a, w, s, pad)
    var oh = g.out_h()
    var grad = data[B]([b, o, oh, oh])
    var x = a.gpu()
    var wt = w.gpu()
    var z = bias.gpu()
    var dy = grad.gpu()
    var dw = Tensor[B].uninitialized([o, c, k, k], Device.gpu())
    ref ctx = gpu_context(Device.gpu())
    var check: Tensor[B]
    if op == 0:
        check = conv2d(x, wt, z, stride=s, padding=pad).cpu()
    elif op == 1:
        check = conv2d_input_grad(dy, wt, g).cpu()
    else:
        conv2d_weight_grad(dw, x, dy, g, accumulate=False)
        check = dw.cpu()
    for i in range(129):
        var idx = i * (check.size - 1) // 128
        var total = Float32(0)
        if op == 2:
            var f = idx // (c * k * k)
            var ch = idx // (k * k) % c
            for j in range(b * oh * oh):
                var row = j // oh % oh * s + idx // k % k - pad
                var col = j % oh * s + idx % k - pad
                if 0 <= row < h and 0 <= col < h:
                    var im = j // (oh * oh)
                    total += Float32(
                        a.load(((im * c + ch) * h + row) * h + col)
                    ) * Float32(
                        grad.load((im * o + f) * oh * oh + j % (oh * oh))
                    )
        else:
            var size = oh if op == 0 else h
            var im = idx // (size * size) // (o if op == 0 else c)
            if op == 0:
                total = Float32(bias.load(idx // (oh * oh) % o))
            for t in range((c if op == 0 else o) * k * k):
                var ch = t // (k * k)
                var row = idx // size % size
                var col = idx % size
                if op == 0:
                    row = row * s + t // k % k - pad
                    col = col * s + t % k - pad
                    if 0 <= row < h and 0 <= col < h:
                        total += Float32(
                            a.load(((im * c + ch) * h + row) * h + col)
                        ) * Float32(
                            w.load((idx // (oh * oh) % o) * c * k * k + t)
                        )
                else:
                    row += pad - t // k % k
                    col += pad - t % k
                    if (
                        0 <= row < oh * s
                        and 0 <= col < oh * s
                        and row % s == 0
                        and col % s == 0
                    ):
                        total += Float32(
                            grad.load(
                                ((im * o + ch) * oh + row // s) * oh + col // s
                            )
                        ) * Float32(
                            w.load(
                                (ch * c + idx // (h * h) % c) * k * k
                                + t % (k * k)
                            )
                        )
        if check.load(idx) != total.cast[B]():
            raise Error(
                "convolution mismatch at ",
                idx,
                " got ",
                check.load(idx),
                " expected ",
                total.cast[B](),
            )
    if graph_mode:
        if op != 2 or reps < 1:
            raise Error(
                "graph timing requires weight gradients and positive replays"
            )

        # Reuse the same destination. Each call overwrites the previous result.
        comptime CALLS = 100

        def block() raises {mut dw, imm x, imm dy, imm g}:
            for _ in range(CALLS):
                conv2d_weight_grad(dw, x, dy, g, accumulate=False)

        var graph = capture(Device.gpu(), block)
        print("wgrad-graph", CALLS)
        for r in range(rounds + 1):
            ctx.synchronize()
            var start = perf_counter_ns()
            for _ in range(reps):
                graph.replay()
            ctx.synchronize()
            if r:
                print(
                    Float64(perf_counter_ns() - start)
                    / Float64(1000 * reps * CALLS)
                )
        return
    for r in range(rounds + 1):
        ctx.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps):
            if op == 0:
                _ = conv2d(x, wt, z, stride=s, padding=pad)
            elif op == 1:
                _ = conv2d_input_grad(dy, wt, g)
            else:
                conv2d_weight_grad(dw, x, dy, g, accumulate=False)
        ctx.synchronize()
        if r:
            print(Float64(perf_counter_ns() - start) / Float64(1000 * reps))


def main() raises:
    var args = argv()
    if args[1] == "device":
        var ctx = DeviceContext()
        print(ctx.name())
        print(
            ctx.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MAJOR),
            ctx.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MINOR),
            ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT),
            ctx.get_attribute(
                DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            ),
            ctx.get_attribute(
                DeviceAttribute.MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
            ),
            ctx.get_attribute(DeviceAttribute.MAX_REGISTERS_PER_MULTIPROCESSOR),
        )
        return
    seed(123)
    var rounds = Int(args[2])
    var reps = Int(args[3])
    if args[1] == "conv" or args[1] == "wgrad-graph":
        conv(
            Int(args[4]),
            Int(args[5]),
            Int(args[6]),
            Int(args[7]),
            Int(args[8]),
            Int(args[9]),
            Int(args[10]),
            Int(args[11]),
            rounds,
            reps,
            args[1] == "wgrad-graph",
        )
    elif args[1] == "bf16":
        matrix[B](
            Int(args[4]),
            Int(args[5]),
            Int(args[6]),
            Int(args[7]) == 1,
            rounds,
            reps,
        )
    else:
        if args[1] == "tf32":
            set_float32_matmul_precision("high")
        matrix[F](
            Int(args[4]),
            Int(args[5]),
            Int(args[6]),
            Int(args[7]) == 1,
            rounds,
            reps,
        )
