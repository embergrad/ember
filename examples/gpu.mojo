# Tensors and operations on the GPU. Needs a GPU to run; it builds without
# one.
from std.time import perf_counter_ns

from ember import (
    Device,
    Tensor,
    gpu_count,
    matmul,
    matmul_nt,
    relu,
    set_float32_matmul_precision,
)
from ember.kernels.cpu import activation
from ember.ops import map, sum

comptime F32 = DType.float32


# --8<-- [start:formula]
def gelu[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """GELU in its tanh form, for vectors of any width."""
    var inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1 + activation.tanh(inner))


# --8<-- [end:formula]


def main() raises:
    # --8<-- [start:device]
    print(gpu_count(), "GPU(s)")
    if gpu_count() == 0:
        return
    var gpu = Device.gpu()  # the first GPU; Device.gpu(1) is the second
    print(gpu, Device.cpu())  # gpu:0 cpu
    # --8<-- [end:device]

    # --8<-- [start:move]
    var host = Tensor[F32](64, 128)  # in host memory
    host.rand()
    var a = host.gpu()  # a copy on gpu:0, the same as host.to(gpu)
    var z = Tensor[F32].zeros([128, 32], gpu)  # created on the GPU
    z.fill(0.5)
    print(a.device(), z.device(), host.device())  # gpu:0 gpu:0 cpu

    var back = a.cpu()  # a copy in host memory
    print(back[0, 0] == host[0, 0])  # read elements on the host only
    # --8<-- [end:move]

    # --8<-- [start:ops]
    var b = a + a * 2.0  # operators run on the device of their tensors
    var r = relu(b)
    var g = map[gelu](a)  # the formula as one GPU kernel
    var total = sum(g)  # a tensor with one element, on the GPU
    print(r.device(), total.cpu().item())
    # --8<-- [end:ops]

    # --8<-- [start:matmul]
    var c = matmul(a, z)  # [64, 128] @ [128, 32] -> [64, 32], on the GPU
    var w = Tensor[F32](10, 128)
    w.rand()
    var d = matmul_nt(a, w.gpu())  # a @ w.T -> [64, 10]
    print(c.shape(), d.shape(), c.device())
    # --8<-- [end:matmul]

    # --8<-- [start:tf32]
    var big_a = Tensor[F32](2048, 2048)
    var big_b = Tensor[F32](2048, 2048)
    big_a.rand()
    big_b.rand()
    var ga = big_a.gpu()
    var gb = big_b.gpu()
    var exact = matmul(ga, gb)  # float32

    set_float32_matmul_precision("high")  # for the whole process
    var fast = matmul(ga, gb)  # TF32 on the tensor cores
    set_float32_matmul_precision("highest")  # float32 again, the default
    print(exact.cpu()[0, 0], fast.cpu()[0, 0])
    # --8<-- [end:tf32]

    # --8<-- [start:bf16]
    var ha = ga.cast[DType.bfloat16]()  # a cast kernel on the GPU
    var hb = gb.cast[DType.bfloat16]()
    var half = matmul(ha, hb)  # bfloat16 on the tensor cores
    print(half.cast[F32]().cpu()[0, 0])
    # --8<-- [end:bf16]

    # --8<-- [start:timing]
    var t0 = perf_counter_ns()
    var p = matmul(ga, gb)  # returns when the kernel is queued
    var queued = perf_counter_ns() - t0
    _ = sum(p).cpu()  # a copy to the host waits for the GPU
    var done = perf_counter_ns() - t0
    print("queued after", queued // 1000, "µs, done after", done // 1000, "µs")
    # --8<-- [end:timing]
