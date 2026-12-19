"""Time and check Adam with decoupled weight decay (AdamW) on the GPU.

Takes the arguments of `bench.mojo` with OPTIMIZER adamw, and needs an Ember
with `decoupled_weight_decay` (0.5.3 and later), so it is a separate file.
The weight decay is 2^-4, so `1 - lr * weight_decay` is exact in float32.
With a constant gradient of one, every value follows the same recurrence
p <- p * (1 - lr * wd) - lr, up to Adam's epsilon. The check requires all
values to be equal and reports the distance from that recurrence in float64.
"""

from std.ffi import external_call
from std.sys import argv

from ember import Device
from ember.nn.param import ParamRef
from ember.optim import Adam

from bench import (
    LR,
    TRACE,
    Plan,
    first_count,
    gradient_of_one,
    spark,
    time_mode,
    warm_up,
)

comptime WEIGHT_DECAY = 0.0625
comptime TOLERANCE = 1e-2


def run_adamw(index: Int, n: Int, plan: Plan) raises:
    comptime F = DType.float32
    var gpu = Device.gpu()
    var p = gradient_of_one[F](n, gpu)
    var param = ParamRef[F](p)
    param.set_has_grad(True)
    var opt = Adam[F](
        [param.copy()],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        decoupled_weight_decay=True,
    )
    var graph = warm_up(opt, gpu, plan)
    var steps = plan.warmup
    var mode = plan.mode
    steps += time_mode(opt, graph, gpu, index, mode, plan)
    if first_count(opt.state_dict().steps) != steps:
        raise Error("bad step counter ", index)
    var want = Float64(0)
    for _ in range(steps):
        want = want * (1 - Float64(LR) * WEIGHT_DECAY) - Float64(LR) / (1 + 1e-8)
    var actual = p.value.cpu()
    var first = actual.load(0)
    for i in range(n):
        if actual.load(i) != first:
            raise Error("values differ ", index, " ", i)
    var err = abs(Float64(first) - want)
    if not (err <= TOLERANCE):
        raise Error("mismatch ", index, " ", first, " ", want)
    print("verified", index, mode, steps, n, Float32(err), first)


def main() raises:
    var args = argv()
    if len(args) < 7 or len(args) % 2 == 0:
        raise Error(
            "usage: bench_decay WARMUP UPDATES ROUNDS MODE adamw SIZE [adamw SIZE]..."
        )
    var mode = String(args[4])
    if mode != "eager" and mode != "graph":
        raise Error("MODE must be eager or graph")
    var plan = Plan(
        atol(args[1]), atol(args[2]), atol(args[3]), 0 if mode == "eager" else 1
    )
    if plan.warmup < 1 or plan.updates < 1 or plan.rounds < 1:
        raise Error("WARMUP, UPDATES and ROUNDS must be positive")
    comptime if TRACE:
        spark(external_call["spark_start", Int32]())
    for index in range((len(args) - 5) // 2):
        if String(args[5 + 2 * index]) != "adamw":
            raise Error("unknown optimizer ", args[5 + 2 * index])
        run_adamw(index, atol(args[6 + 2 * index]), plan)
    comptime if TRACE:
        spark(external_call["spark_stop", Int32]())
