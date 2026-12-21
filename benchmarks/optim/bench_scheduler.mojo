"""Compare StepLR with matched exact group writes on the same binary.

Append `manual INTERVAL` or `step INTERVAL` to bench.mojo's arguments.
Record one host rate before each update and print its bits only after timing.
Only the optimizer update is captured. Every real update consumes one tick.
"""

from std.ffi import external_call
from std.memory import bitcast
from std.sys import argv
from std.time import perf_counter_ns

from ember import Device
from ember.nn.param import ParamRef
from ember.optim import SGD, Adam, StepLR
from ember.optim.state import _Schedulable
from ember.tensor import capture
from ember.tensor._gpu import gpu_context

from bench import LR, TRACE, Plan, gradient_of_one, spark

# Decay by 1/4096: every change moves the narrow row and the final updates
# are still well above a float32 ulp of the accumulated parameter.
comptime GAMMA = 0.999755859375


def run_steps(
    mut opt: Some[_Schedulable],
    index: Int,
    plan: Plan,
    scheduled: Bool,
    interval: Int,
) raises -> List[Float64]:
    var gpu = Device.gpu()
    var scheduler = StepLR(opt, step_size=interval, gamma=GAMMA)
    var rounds = max(plan.rounds, 1)
    var steps = plan.warmup + rounds * plan.updates
    var rates = List[Float64](capacity=steps)

    def record() raises {mut opt}:
        opt.step()

    rates.append(opt.group_lr_exact(0))
    opt.step()
    gpu_context(gpu).synchronize()
    var graph = capture(gpu, record)

    def tick() raises {
        mut opt, mut scheduler, imm rates, imm scheduled, imm interval
    }:
        if scheduled:
            scheduler.step(opt)
        elif len(rates) % interval == 0:
            opt.set_group_lr_exact(0, rates[len(rates) - 1] * GAMMA)

    tick()
    var mode = plan.mode
    for r in range(-1, rounds):
        var count = plan.warmup - 1 if r < 0 else plan.updates
        comptime if TRACE:
            if r == 0:
                spark(
                    external_call["spark_step_push", Int32](
                        UInt64(2 * index + mode + 1)
                    )
                )
        var timed = r >= 0 and plan.rounds > 0
        var start = perf_counter_ns() if timed else 0
        for _ in range(count):
            rates.append(opt.group_lr_exact(0))
            if mode == 0:
                opt.step()
            else:
                graph.replay()
            tick()
        gpu_context(gpu).synchronize()
        if timed:
            print("run", index, mode, r, perf_counter_ns() - start)
    comptime if TRACE:
        spark(external_call["spark_step_pop", Int32]())
    return rates^


def run(
    name: String, index: Int, n: Int, plan: Plan, scheduled: Bool, interval: Int
) raises:
    comptime F = DType.float32
    var p = gradient_of_one[F](n, Device.gpu())
    var param = ParamRef[F](p)
    param.set_has_grad(True)
    var rates: List[Float64]
    if name == "adam":
        var opt = Adam[F]([param.copy()], lr=LR)
        rates = run_steps(opt, index, plan, scheduled, interval)
        if opt.state_dict().steps[0] != len(rates):
            raise Error("bad step counter ", index)
    elif name == "sgd":
        var opt = SGD[F]([param.copy()], lr=LR)
        rates = run_steps(opt, index, plan, scheduled, interval)
    else:
        raise Error("unknown optimizer ", name)
    var want = Float32(0)
    print("rates", index, end="")
    for rate in rates:
        print("", bitcast[DType.uint64](rate), end="")
        want -= Float32(rate)
    print()
    var actual = p.value.cpu()
    var first = actual.load(0)
    for i in range(n):
        if actual.load(i) != first:
            raise Error("values differ ", index, " ", i)
    # Adam's bias correction and epsilon perturb the unit-gradient update.
    # pairs.py additionally requires identical final bits across both arms.
    var err = abs(first - want)
    var tolerance = Float32(1e-4) if name == "adam" else Float32(0)
    if not (err <= tolerance):
        raise Error("mismatch ", index, " ", first, " ", want)
    print(
        "verified",
        index,
        plan.mode,
        len(rates),
        n,
        err,
        bitcast[DType.uint32](first),
    )


def main() raises:
    var args = argv()
    var plan = Plan.parse()
    var strategy = String(args[len(args) - 2])
    var interval = Int(args[len(args) - 1])
    if (
        len(args) < 9
        or (strategy != "manual" and strategy != "step")
        or interval <= 0
    ):
        raise Error("append manual or step and a positive interval")
    comptime if TRACE:
        spark(external_call["spark_start", Int32]())
    for index in range((len(args) - 7) // 2):
        var name = String(args[5 + 2 * index])
        var n = Int(args[6 + 2 * index])
        run(name, index, n, plan, strategy == "step", interval)
    comptime if TRACE:
        spark(external_call["spark_stop", Int32]())
