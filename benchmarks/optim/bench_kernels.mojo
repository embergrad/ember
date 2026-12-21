"""Two BF16 suite shapes for compiler attribution, with exact output checks.

Rows (or image channels) are constant signed integers. Every product sums
exactly in FP32, including split reductions. Check every BF16 output after
rounding once. Use the same eager and graph windows as optimizer pairs.
"""

from std.ffi import external_call
from std.memory import bitcast
from std.sys import argv

from ember import Device, Tensor, matmul_nt_into
from ember.ops.conv import conv2d_weight_grad, conv_geometry

from bench import TRACE, Plan, run_steps, spark

comptime B = DType.bfloat16


def data(shape: List[Int], channels: Int, width: Int) raises -> Tensor[B]:
    var a = Tensor[B](shape)
    for i in range(a.size):
        a.store(i, Scalar[B](i // width % channels % 5 - 2))
    return a.gpu()


def gemm(index: Int, plan: Plan) raises -> Tensor[B]:
    var a = data([256, 4096], 256, 4096)
    var b = data([4096, 4096], 4096, 4096)
    var c = Tensor[B].uninitialized([256, 4096], Device.gpu())

    def step() raises {mut c, imm a, imm b}:
        matmul_nt_into(c, a, b)

    _ = run_steps(step, index, plan)
    var result = c.cpu()
    for i in range(result.size):
        var want = (i // 4096 % 5 - 2) * (i % 4096 % 5 - 2) * 4096
        if result.load(i) != Scalar[B](want):
            raise Error("GEMM mismatch at ", i)
    return result^


def conv(index: Int, plan: Plan) raises -> Tensor[B]:
    var x = data([64, 32, 14, 14], 32, 196)
    var dy = data([64, 64, 14, 14], 64, 196)
    var dw = Tensor[B].uninitialized([64, 32, 3, 3], Device.gpu())
    var geometry = conv_geometry(x, dw, 1, 1)

    def step() raises {mut dw, imm x, imm dy, imm geometry}:
        conv2d_weight_grad(dw, x, dy, geometry, accumulate=False)

    _ = run_steps(step, index, plan)
    var result = dw.cpu()
    for i in range(result.size):
        var product = (i // 9 % 32 % 5 - 2) * (i // (9 * 32) % 5 - 2)
        # The padded row or column contributes zero for off-center taps.
        var rows = 14 - abs(i // 3 % 3 - 1)
        var cols = 14 - abs(i % 3 - 1)
        if result.load(i) != Scalar[B](product * 64 * rows * cols):
            raise Error("convolution weight gradient mismatch at ", i)
    return result^


def main() raises:
    var args = argv()
    var plan = Plan.parse()
    comptime if TRACE:
        spark(external_call["spark_start", Int32]())
    for index in range((len(args) - 5) // 2):
        var name = args[5 + 2 * index]
        var result: Tensor[B]
        if name == "gemm":
            result = gemm(index, plan)
        elif name == "conv_wgrad":
            result = conv(index, plan)
        else:
            raise Error("unknown kernel ", name)
        var steps = plan.warmup + max(1, plan.rounds) * plan.updates
        var first = bitcast[DType.uint32](Float32(result.load(0)))
        print("verified", index, plan.mode, steps, result.size, 0, first)
    comptime if TRACE:
        spark(external_call["spark_stop", Int32]())
