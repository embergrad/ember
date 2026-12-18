"""The built-in Adam against the same step written as one `map_` formula.

One parameter of n elements with a gradient. `Adam.step()` runs Ember's own
update: one loop on the CPU, and a kernel for the step count and one for the
update on the GPU. The formula has the same operations and writes the
parameter and both averages in one pass, with the bias corrections computed
on the host.

    mojo build -I . benchmarks/fused/adam.mojo -o adam && ./adam
    ./adam 1048576          # one size
    ./adam --check          # deterministic states for adam_compile.py

Each row is the best of 8 rounds of about 20 ms after 0.5 s of steps that do
not count, measured twice in turn, and the largest difference between the two
parameters after three steps.
"""

from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns

from ember import Device, Tensor, gpu_count
from ember.nn import Parameter, ParamRef
from ember.ops import map_
from ember.optim import Adam
from ember.tensor._gpu import gpu_context

comptime F32 = DType.float32
comptime ROUNDS = 8
comptime ROUND_NS = 20_000_000
comptime WARM_NS = 500_000_000


# --8<-- [start:formula]
comptime V[w: Int] = SIMD[F32, w]


def adam_step[
    w: Int
](
    p: V[w],
    m: V[w],
    v: V[w],
    g: V[w],
    one_minus_beta1: V[w],
    beta2: V[w],
    one_minus_beta2: V[w],
    eps: V[w],
    step_size: V[w],
    correction2_sqrt: V[w],
) -> Tuple[V[w], V[w], V[w]]:
    var m_new = (g - m).fma(one_minus_beta1, m)
    var v_new = (g * g).fma(one_minus_beta2, v * beta2)
    var denom = sqrt(v_new) / correction2_sqrt + eps
    return (p - step_size * (m_new / denom), m_new, v_new)


# --8<-- [end:formula]


def _uniform(n: Int, low: Float32, high: Float32) raises -> Tensor[F32]:
    var t = Tensor[F32]([n])
    t.rand()
    return t * (high - low) + low


def _wait(device: Device) raises:
    if not device.is_cpu():
        gpu_context(device).synchronize()


struct Written(Movable):
    """Adam as a user writes it: three tensors and a step count."""

    var p: Tensor[F32]
    var m: Tensor[F32]
    var v: Tensor[F32]
    var g: Tensor[F32]
    var steps: Int

    def __init__(
        out self, p: Tensor[F32], g: Tensor[F32], device: Device
    ) raises:
        self.p = p.copy().to(device)
        self.g = g.copy().to(device)
        self.m = Tensor[F32].zeros([p.size], device)
        self.v = Tensor[F32].zeros([p.size], device)
        self.steps = 0

    # --8<-- [start:step]
    def step(mut self) raises:
        self.steps += 1
        var t = Float64(self.steps)
        var lr = 1e-3
        var beta1 = Float32(0.9)
        var beta2 = Float32(0.999)
        var step_size = Float32(lr / (1 - Float64(beta1) ** t))
        var correction2_sqrt = Float32(sqrt(1 - Float64(beta2) ** t))
        map_[adam_step](
            self.p,
            self.m,
            self.v,
            self.g,
            1 - beta1,
            beta2,
            1 - beta2,
            Float32(1e-8),
            step_size,
            correction2_sqrt,
        )

    # --8<-- [end:step]


def _microseconds(
    mut opt: Adam[F32], mut written: Written, device: Device, builtin: Bool
) raises -> Float64:
    """The time of one step of one of the two forms."""
    var reps = 1
    var best = 1e30
    var warm = 0
    var rounds = 0
    while rounds < ROUNDS:
        var start = perf_counter_ns()
        for _ in range(reps):
            if builtin:
                opt.step()
            else:
                written.step()
        _wait(device)
        var ns = Int(perf_counter_ns() - start)
        if warm < WARM_NS:
            warm += ns
            reps = max(1, min(5000, ROUND_NS * reps // max(ns, 1)))
        else:
            best = min(best, Float64(ns) / Float64(reps) / 1000)
            rounds += 1
    return best


def _largest_difference(a: Tensor[F32], b: Tensor[F32]) raises -> Float64:
    var x = a.cpu()
    var y = b.cpu()
    var worst = 0.0
    var stride = max(1, x.size // 65536)
    for i in range(0, x.size, stride):
        worst = max(worst, abs(Float64(x.load(i)) - Float64(y.load(i))))
    return worst


def run(n: Int, device: Device) raises:
    var p0 = _uniform(n, -1, 1)
    var g0 = _uniform(n, -0.1, 0.1)
    var param = Parameter[F32](p0.copy().to(device))
    var ref_ = ParamRef[F32](param)
    var grad = ref_.grad_tensor()
    grad.copy_from(g0.to(device))
    ref_.set_has_grad(True)
    var params = List[ParamRef[F32]]()
    params.append(ref_.copy())
    var opt = Adam[F32](params^, lr=1e-3)
    var written = Written(p0, g0, device)
    # Three steps in both forms, then the largest difference of the values.
    for _ in range(3):
        opt.step()
        written.step()
    var difference = _largest_difference(param.value, written.p)
    var builtin = _microseconds(opt, written, device, True)
    var formula = _microseconds(opt, written, device, False)
    var builtin2 = _microseconds(opt, written, device, True)
    var formula2 = _microseconds(opt, written, device, False)
    print(
        "|",
        device,
        "|",
        n,
        "|",
        round(min(builtin, builtin2), 1),
        "|",
        round(min(formula, formula2), 1),
        "|",
        round(min(formula, formula2) / min(builtin, builtin2), 3),
        "|",
        difference,
        "|",
    )


def check(device: Device) raises:
    """Emit every FP32 lane for comparison after three bias corrections."""
    var p = Tensor[F32]([257])
    var g = Tensor[F32]([257])
    for i in range(257):
        p.store(i, Float32(i - 128) / 128)
        g.store(i, Float32(i % 31 - 15) / 256)
    var written = Written(p, g, device)
    for _ in range(3):
        written.step()
    var params = written.p.cpu()
    var m = written.m.cpu()
    var v = written.v.cpu()
    for i in range(257):
        print(device, params.load(i), m.load(i), v.load(i))


def main() raises:
    var sizes: List[Int] = [65536, 1048576, 16777216]
    var args = argv()
    if len(args) > 1:
        if args[1] == "--check":
            check(Device.cpu())
            if gpu_count() > 0:
                check(Device.gpu())
            return
        sizes = [Int(args[1])]
    print(
        "| Device | Elements | Adam.step(), µs | Formula, µs | Ratio |"
        " Largest difference |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for n in sizes:
        run(n, Device.cpu())
    if gpu_count() > 0:
        for n in sizes:
            run(n, Device.gpu())
