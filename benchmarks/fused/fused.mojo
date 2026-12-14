# Long elementwise formulas with `map`: one pass instead of one per operator.
#
#   uv run mojo run -I . benchmarks/fused/fused.mojo
#
# Each entry is a formula that a model or a training loop computes for every
# element: activations, loss terms, a normalization and an optimizer step.
# The program times it twice, as tensor operators where Ember has them (one
# loop and one temporary tensor per operator) and as one `map` call (one
# loop, no temporary), on the CPU and on the GPU if there is one, and checks
# the `map` result against the formula in float64.
#
# Set one size with -D N=n (default: 65,536, 1,048,576 and 16,777,216
# elements). benchmarks/fused/fused_torch.py times the same formulas in
# PyTorch: as operators, as the built-in function where there is one, and
# through torch.compile.

import std.math as math
from std.math import exp, log, log1p, sqrt
from std.sys.defines import get_defined_int
from std.time import perf_counter_ns

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
import ember.autograd as ag
from ember.kernels.cpu import activation
from ember.ops import map, map_, sigmoid, tanh

# Ember has no public call that waits for the GPU; a timing needs one.
from ember.tensor._gpu import gpu_context

comptime F32 = DType.float32
comptime N = get_defined_int["N", 0]()
comptime ROUNDS = 8
comptime ROUND_NS = 20_000_000
"""Each round repeats a call for about this long; the best round counts."""
comptime WARM_NS = 500_000_000
"""How long each form runs before its rounds are timed."""
comptime SAMPLES = 4096
"""How many elements the float64 check reads."""

# --- The formulas: functions of SIMD vectors, for any width w. -------------


def gelu[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """GELU, tanh form: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))."""
    return (
        0.5
        * x
        * (1 + activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    )


def gelu_grad[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """The derivative of `gelu`."""
    var t = activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (
        1 + 0.134145 * x * x
    )


def silu[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """SiLU, or swish: x sigmoid(x)."""
    return x * activation.sigmoid(x)


def mish[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """Mish: x tanh(log(1 + e^x)), as x u / (u + 2) with u = e^x (e^x + 2),
    which needs no logarithm. From x = 20 the quotient is 1 in float32."""
    var e = exp(min(x, 20))
    var u = e * (e + 2)
    return x * (u / (u + 2))


def squareplus[w: Int](x: SIMD[F32, w], b: SIMD[F32, w]) -> SIMD[F32, w]:
    """Squareplus, a ReLU with a round corner: (x + sqrt(x^2 + b)) / 2."""
    return 0.5 * (x + sqrt(x * x + b))


def huber[
    w: Int
](p: SIMD[F32, w], t: SIMD[F32, w], delta: SIMD[F32, w]) -> SIMD[F32, w]:
    """The Huber loss of each element: quadratic up to delta, then linear."""
    var d = abs(p - t)
    return d.lt(delta).select(0.5 * d * d, delta * (d - 0.5 * delta))


def focal[
    w: Int
](z: SIMD[F32, w], t: SIMD[F32, w], alpha: SIMD[F32, w]) -> SIMD[F32, w]:
    """The binary focal loss of each logit z with target t, gamma = 2:
    alpha_t (1 - p_t)^2 times the cross-entropy."""
    var p = activation.sigmoid(z)
    var ce = max(z, 0) - z * t + activation.log(1 + exp(-abs(z)))
    var q = 1 - (p * t + (1 - p) * (1 - t))
    return (alpha * t + (1 - alpha) * (1 - t)) * q * q * ce


def normalize[
    w: Int
](
    x: SIMD[F32, w],
    mean: SIMD[F32, w],
    variance: SIMD[F32, w],
    gamma: SIMD[F32, w],
    beta: SIMD[F32, w],
    eps: SIMD[F32, w],
) -> SIMD[F32, w]:
    """A normalization layer at inference, with statistics per element."""
    return (x - mean) / sqrt(variance + eps) * gamma + beta


def adamw_step[
    w: Int
](
    p: SIMD[F32, w],
    m: SIMD[F32, w],
    v: SIMD[F32, w],
    g: SIMD[F32, w],
    beta1: SIMD[F32, w],
    beta2: SIMD[F32, w],
    shrink: SIMD[F32, w],
    step: SIMD[F32, w],
    eps: SIMD[F32, w],
) -> Tuple[SIMD[F32, w], SIMD[F32, w], SIMD[F32, w]]:
    """One AdamW step: the new parameter and both new moments. The bias
    corrections are folded into `step` and `eps` and the weight decay into
    `shrink`."""
    var m2 = beta1 * m + (1 - beta1) * g
    var v2 = beta2 * v + (1 - beta2) * g * g
    return (shrink * p - step * m2 / (sqrt(v2) + eps), m2, v2)


# --- The cases. ------------------------------------------------------------


def _uniform(n: Int, low: Float32, high: Float32) raises -> Tensor[F32]:
    """n random elements between low and high, on the CPU."""
    var t = Tensor[F32]([n])
    t.rand()
    return t * (high - low) + low


trait Case(Deinitable, Movable):
    """One formula: its inputs on a device and its two forms."""

    @staticmethod
    def name() -> String:
        """The name of the formula."""
        ...

    @staticmethod
    def values() -> String:
        """What the formula reads."""
        ...

    comptime OPERATORS: Bool
    """Whether Ember's tensor operators can express it."""

    def __init__(out self, n: Int, device: Device) raises:
        """Random inputs of n elements on the device."""
        ...

    def operators(mut self) raises:
        """The formula as tensor operators."""
        ...

    def fused(mut self) raises:
        """The formula as `map` calls."""
        ...

    def result(mut self) raises -> Tensor[F32]:
        """The fused result for the inputs as they were made."""
        ...

    def reference(self, i: Int) raises -> Float64:
        """Element i of that result, computed in float64."""
        ...


struct Gelu(Case):
    comptime OPERATORS = True

    @staticmethod
    def name() -> String:
        return "GELU (tanh form)"

    @staticmethod
    def values() -> String:
        return "1 tensor"

    var x: Tensor[F32]
    var host: Tensor[F32]

    def __init__(out self, n: Int, device: Device) raises:
        self.host = _uniform(n, -4, 4)
        self.x = self.host.to(device)

    def operators(mut self) raises:
        ref x = self.x
        _ = x * 0.5 * (tanh((x + x * x * x * 0.044715) * 0.7978845608) + 1)

    def fused(mut self) raises:
        _ = map[gelu](self.x)

    def result(mut self) raises -> Tensor[F32]:
        return map[gelu](self.x)

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host.load(i))
        return (
            0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
        )


struct Silu(Case):
    comptime OPERATORS = True

    @staticmethod
    def name() -> String:
        return "SiLU"

    @staticmethod
    def values() -> String:
        return "1 tensor"

    var x: Tensor[F32]
    var host: Tensor[F32]

    def __init__(out self, n: Int, device: Device) raises:
        self.host = _uniform(n, -4, 4)
        self.x = self.host.to(device)

    def operators(mut self) raises:
        _ = self.x * sigmoid(self.x)

    def fused(mut self) raises:
        _ = map[silu](self.x)

    def result(mut self) raises -> Tensor[F32]:
        return map[silu](self.x)

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host.load(i))
        return x / (1 + exp(-x))


struct Mish(Case):
    comptime OPERATORS = False

    @staticmethod
    def name() -> String:
        return "Mish"

    @staticmethod
    def values() -> String:
        return "1 tensor"

    var x: Tensor[F32]
    var host: Tensor[F32]

    def __init__(out self, n: Int, device: Device) raises:
        self.host = _uniform(n, -4, 4)
        self.x = self.host.to(device)

    def operators(mut self) raises:
        pass

    def fused(mut self) raises:
        _ = map[mish](self.x)

    def result(mut self) raises -> Tensor[F32]:
        return map[mish](self.x)

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host.load(i))
        return x * math.tanh(log1p(exp(x)))


struct Squareplus(Case):
    comptime OPERATORS = True

    @staticmethod
    def name() -> String:
        return "Squareplus"

    @staticmethod
    def values() -> String:
        return "1 tensor, 1 scalar"

    var x: Tensor[F32]
    var host: Tensor[F32]
    var b: Float32

    def __init__(out self, n: Int, device: Device) raises:
        self.host = _uniform(n, -4, 4)
        self.x = self.host.to(device)
        self.b = 4

    def operators(mut self) raises:
        # Ember has no square root as an operator: a power stands in.
        _ = (self.x + (self.x * self.x + self.b) ** 0.5) * 0.5

    def fused(mut self) raises:
        _ = map[squareplus](self.x, self.b)

    def result(mut self) raises -> Tensor[F32]:
        return map[squareplus](self.x, self.b)

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host.load(i))
        return 0.5 * (x + sqrt(x * x + Float64(self.b)))


struct Huber(Case):
    comptime OPERATORS = False

    @staticmethod
    def name() -> String:
        return "Huber loss terms"

    @staticmethod
    def values() -> String:
        return "2 tensors, 1 scalar"

    var p: Tensor[F32]
    var t: Tensor[F32]
    var host_p: Tensor[F32]
    var host_t: Tensor[F32]
    var delta: Float32

    def __init__(out self, n: Int, device: Device) raises:
        self.host_p = _uniform(n, -4, 4)
        self.host_t = _uniform(n, -4, 4)
        self.p = self.host_p.to(device)
        self.t = self.host_t.to(device)
        self.delta = 1.5

    def operators(mut self) raises:
        pass

    def fused(mut self) raises:
        _ = map[huber](self.p, self.t, self.delta)

    def result(mut self) raises -> Tensor[F32]:
        return map[huber](self.p, self.t, self.delta)

    def reference(self, i: Int) raises -> Float64:
        var d = abs(Float64(self.host_p.load(i)) - Float64(self.host_t.load(i)))
        var delta = Float64(self.delta)
        return 0.5 * d * d if d < delta else delta * (d - 0.5 * delta)


struct Focal(Case):
    comptime OPERATORS = False

    @staticmethod
    def name() -> String:
        return "Focal loss terms"

    @staticmethod
    def values() -> String:
        return "2 tensors, 1 scalar"

    var z: Tensor[F32]
    var t: Tensor[F32]
    var host_z: Tensor[F32]
    var host_t: Tensor[F32]
    var alpha: Float32

    def __init__(out self, n: Int, device: Device) raises:
        self.host_z = _uniform(n, -6, 6)
        self.host_t = _uniform(n, 0, 1)
        self.z = self.host_z.to(device)
        self.t = self.host_t.to(device)
        self.alpha = 0.25

    def operators(mut self) raises:
        pass

    def fused(mut self) raises:
        _ = map[focal](self.z, self.t, self.alpha)

    def result(mut self) raises -> Tensor[F32]:
        return map[focal](self.z, self.t, self.alpha)

    def reference(self, i: Int) raises -> Float64:
        var z = Float64(self.host_z.load(i))
        var t = Float64(self.host_t.load(i))
        var alpha = Float64(self.alpha)
        var p = 1 / (1 + exp(-z))
        var ce = max(z, 0) - z * t + log1p(exp(-abs(z)))
        var q = 1 - (p * t + (1 - p) * (1 - t))
        return (alpha * t + (1 - alpha) * (1 - t)) * q * q * ce


struct Normalize(Case):
    comptime OPERATORS = True

    @staticmethod
    def name() -> String:
        return "Normalization"

    @staticmethod
    def values() -> String:
        return "5 tensors, 1 scalar"

    var x: Tensor[F32]
    var mean: Tensor[F32]
    var variance: Tensor[F32]
    var gamma: Tensor[F32]
    var beta: Tensor[F32]
    var host: List[Tensor[F32]]
    var eps: Float32

    def __init__(out self, n: Int, device: Device) raises:
        self.host = List[Tensor[F32]]()
        self.host.append(_uniform(n, -4, 4))
        self.host.append(_uniform(n, -1, 1))
        self.host.append(_uniform(n, 0.5, 2))
        self.host.append(_uniform(n, 0.5, 1.5))
        self.host.append(_uniform(n, -1, 1))
        self.x = self.host[0].to(device)
        self.mean = self.host[1].to(device)
        self.variance = self.host[2].to(device)
        self.gamma = self.host[3].to(device)
        self.beta = self.host[4].to(device)
        self.eps = 1e-5

    def operators(mut self) raises:
        _ = (self.x - self.mean) / (
            (self.variance + self.eps) ** 0.5
        ) * self.gamma + self.beta

    def fused(mut self) raises:
        _ = map[normalize](
            self.x, self.mean, self.variance, self.gamma, self.beta, self.eps
        )

    def result(mut self) raises -> Tensor[F32]:
        return map[normalize](
            self.x, self.mean, self.variance, self.gamma, self.beta, self.eps
        )

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host[0].load(i))
        var mean = Float64(self.host[1].load(i))
        var variance = Float64(self.host[2].load(i))
        var gamma = Float64(self.host[3].load(i))
        var beta = Float64(self.host[4].load(i))
        return (x - mean) / sqrt(variance + Float64(self.eps)) * gamma + beta


struct AdamW(Case):
    """One AdamW step: both moments and the parameters, in place."""

    comptime OPERATORS = True

    @staticmethod
    def name() -> String:
        return "AdamW step, in place"

    @staticmethod
    def values() -> String:
        return "4 tensors, 5 scalars"

    var p: Tensor[F32]
    var m: Tensor[F32]
    var v: Tensor[F32]
    var g: Tensor[F32]
    var host: List[Tensor[F32]]
    var beta1: Float32
    var beta2: Float32
    var shrink: Float32
    var step: Float32
    var eps: Float32

    def __init__(out self, n: Int, device: Device) raises:
        self.host = List[Tensor[F32]]()
        self.host.append(_uniform(n, -1, 1))
        self.host.append(_uniform(n, -0.1, 0.1))
        self.host.append(_uniform(n, 0, 0.01))
        self.host.append(_uniform(n, -0.1, 0.1))
        # Copies: on the CPU, `to` returns the same memory, and the step
        # would overwrite what the float64 check reads.
        self.p = self.host[0].copy().to(device)
        self.m = self.host[1].copy().to(device)
        self.v = self.host[2].copy().to(device)
        self.g = self.host[3].to(device)
        # Step 10 with lr 0.001, betas 0.9 and 0.999, eps 1e-8 and weight
        # decay 0.01: p = p (1 - lr decay) - lr / c1 m / (sqrt(v / c2) + eps)
        # with c = 1 - beta^10, written with one division.
        var lr: Float32 = 0.001
        self.beta1 = 0.9
        self.beta2 = 0.999
        var c1 = 1 - Float32(0.9) ** 10
        var root_c2 = sqrt(1 - Float32(0.999) ** 10)
        self.shrink = 1 - lr * 0.01
        self.step = lr / c1 * root_c2
        self.eps = 1e-8 * root_c2

    def operators(mut self) raises:
        self.m = self.m * self.beta1 + self.g * (1 - self.beta1)
        self.v = self.v * self.beta2 + self.g * self.g * (1 - self.beta2)
        self.p = (
            self.p * self.shrink
            - self.m / (self.v**0.5 + self.eps) * self.step
        )

    def fused(mut self) raises:
        map_[adamw_step](
            self.p,
            self.m,
            self.v,
            self.g,
            self.beta1,
            self.beta2,
            self.shrink,
            self.step,
            self.eps,
        )

    def result(mut self) raises -> Tensor[F32]:
        self.fused()
        return self.p.copy()

    def reference(self, i: Int) raises -> Float64:
        var p = Float64(self.host[0].load(i))
        var g = Float64(self.host[3].load(i))
        var beta1 = Float64(self.beta1)
        var beta2 = Float64(self.beta2)
        var m = beta1 * Float64(self.host[1].load(i)) + (1 - beta1) * g
        var v = beta2 * Float64(self.host[2].load(i)) + (1 - beta2) * g * g
        return Float64(self.shrink) * p - Float64(self.step) * m / (
            sqrt(v) + Float64(self.eps)
        )


struct GeluTape(Case):
    """GELU on the tape: the forward and the backward pass of sum(gelu(x))."""

    comptime OPERATORS = False

    @staticmethod
    def name() -> String:
        return "GELU with gradient"

    @staticmethod
    def values() -> String:
        return "1 tensor"

    var x: Tensor[F32]
    var host: Tensor[F32]
    var tape: Tape[F32]

    def __init__(out self, n: Int, device: Device) raises:
        self.host = _uniform(n, -4, 4)
        self.x = self.host.to(device)
        self.tape = Tape[F32]()

    def operators(mut self) raises:
        pass

    def fused(mut self) raises:
        var x = self.tape.leaf(self.x.view(), name="x")
        var y = ag.map[gelu, gelu_grad](self.tape, x, name="gelu")
        self.tape.backward(ag.sum(self.tape, y))
        self.tape.reset()

    def result(mut self) raises -> Tensor[F32]:
        var x = self.tape.leaf(self.x.view(), name="x")
        var y = ag.map[gelu, gelu_grad](self.tape, x, name="gelu")
        self.tape.backward(ag.sum(self.tape, y))
        var grad = self.tape.grad(x).copy()
        self.tape.reset()
        return grad^

    def reference(self, i: Int) raises -> Float64:
        var x = Float64(self.host.load(i))
        var t = math.tanh(0.7978845608 * (x + 0.044715 * x * x * x))
        return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (
            1 + 0.134145 * x * x
        )


# --- Timing. ---------------------------------------------------------------


def _wait(device: Device) raises:
    """Wait until the GPU has run what was queued."""
    if not device.is_cpu():
        gpu_context(device).synchronize()


def _microseconds[
    C: Case
](mut entry: C, device: Device, fused: Bool) raises -> Float64:
    """The time of one call: the best of ROUNDS rounds of about ROUND_NS,
    after WARM_NS of rounds that do not count."""
    var reps = 1
    var best = 1e30
    var warm = 0
    var rounds = 0
    while rounds < ROUNDS:
        var start = perf_counter_ns()
        for _ in range(reps):
            if fused:
                entry.fused()
            else:
                entry.operators()
        _wait(device)
        var ns = Int(perf_counter_ns() - start)
        if warm < WARM_NS:
            # These rounds compile the GPU kernels and set the count. They
            # also bring the GPU back to its full clock: it slows down
            # while the CPU makes the inputs, and the first 0.3 s after
            # that ran up to twice as long.
            warm += ns
            reps = max(1, min(5000, ROUND_NS * reps // max(ns, 1)))
        else:
            best = min(best, Float64(ns) / Float64(reps) / 1000)
            rounds += 1
    return best


def run[C: Case](n: Int, device: Device) raises:
    """Check one entry against float64, time it, and print a table row."""
    var entry = C(n, device)
    var result = entry.result().cpu()
    var worst = 0.0
    var stride = max(1, n // SAMPLES)
    for i in range(0, n, stride):
        var want = entry.reference(i)
        worst = max(
            worst, abs(Float64(result.load(i)) - want) / max(1.0, abs(want))
        )
    entry = C(n, device)
    var fused = _microseconds(entry, device, True)
    comptime if C.OPERATORS:
        var operators = _microseconds(entry, device, False)
        print(
            "|",
            C.name(),
            "|",
            C.values(),
            "|",
            device,
            "|",
            n,
            "|",
            round(operators, 1),
            "|",
            round(fused, 1),
            "|",
            round(operators / fused, 1),
            "|",
            round(worst * 1e7, 1),
            "|",
        )
    else:
        print(
            "|",
            C.name(),
            "|",
            C.values(),
            "|",
            device,
            "|",
            n,
            "|",
            "",
            "|",
            round(fused, 1),
            "|",
            "",
            "|",
            round(worst * 1e7, 1),
            "|",
        )


def main() raises:
    var sizes: List[Int] = [65536, 1048576, 16777216]
    comptime if N > 0:
        sizes = [N]
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    print(
        "| Formula | Reads | Device | Elements | Operators, µs | map, µs |"
        " Speedup | Largest error, 1e-7 |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for device in devices:
        for n in sizes:
            run[Gelu](n, device)
            run[Silu](n, device)
            run[Mish](n, device)
            run[Squareplus](n, device)
            run[Huber](n, device)
            run[Focal](n, device)
            run[Normalize](n, device)
            run[AdamW](n, device)
            run[GeluTape](n, device)
