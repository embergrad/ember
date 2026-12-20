"""Time and check Adam with decoupled weight decay (AdamW) on the GPU.

Takes the arguments of `bench.mojo` with OPTIMIZER adamw, and needs an Ember
with `decoupled_weight_decay` (0.5.3 and later), so it is a separate file.
The weight decay is 2^-4, so `1 - lr * weight_decay` is exact in float32.
With a constant gradient of one, every value follows the same recurrence
p <- p * (1 - lr * wd) - lr, up to Adam's epsilon. The check requires all
values to be equal and reports the distance from that recurrence in float64.
"""

from std.ffi import external_call
from std.memory import bitcast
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
    run_steps,
    spark,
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

    def step() raises {mut opt}:
        opt.step()

    var steps = run_steps(step, index, plan)
    if first_count(opt.state_dict().steps) != steps:
        raise Error("bad step counter ", index)
    var want = Float64(0)
    for _ in range(steps):
        want = want * (1 - Float64(LR) * WEIGHT_DECAY) - Float64(LR) / (
            1 + 1e-8
        )
    var actual = p.value.cpu()
    var first = actual.load(0)
    for i in range(n):
        if actual.load(i) != first:
            raise Error("values differ ", index, " ", i)
    var err = abs(Float64(first) - want)
    if not (err <= TOLERANCE):
        raise Error("mismatch ", index, " ", first, " ", want)
    print(
        "verified",
        index,
        plan.mode,
        steps,
        n,
        Float32(err),
        bitcast[DType.uint32](first),
    )


def main() raises:
    var args = argv()
    var plan = Plan.parse()
    comptime if TRACE:
        spark(external_call["spark_start", Int32]())
    for index in range((len(args) - 5) // 2):
        if String(args[5 + 2 * index]) != "adamw":
            raise Error("unknown optimizer ", args[5 + 2 * index])
        run_adamw(index, Int(args[6 + 2 * index]), plan)
    comptime if TRACE:
        spark(external_call["spark_stop", Int32]())
