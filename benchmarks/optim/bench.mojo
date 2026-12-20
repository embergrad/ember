"""Time and check single-parameter SGD and Adam steps on the GPU.

`pairs.py` builds this file against each Ember revision and runs it. The
arguments are WARMUP UPDATES ROUNDS MODE, then OPTIMIZER SIZE for each case,
where MODE is eager or graph and OPTIMIZER is sgd, adam or sgd_bf16. Every
gradient is one and the learning rate is 2^-8, so the parameters have exact
expected values.

Each case takes WARMUP updates, the first eager and the rest in the selected
mode. It then times eager steps (mode 0) or graph replays (mode 1) and
prints ROUNDS lines `run CASE MODE ROUND NANOSECONDS`, each for
UPDATES updates followed by a device synchronization. It then checks every
parameter, the Adam step counter and the bf16 master copy, and prints
`verified CASE MODE STEPS SIZE MAX_ABS_ERROR FIRST_BITS`. Zero rounds runs
one untimed batch for the cross-build check before measurements.

Built with -D EMBER_SPARK=1 and Spark's collector linked, it records a Spark
trace in SPARK_TRACE, with step 2 * CASE + MODE + 1 for each case.
"""

from std.ffi import external_call
from std.memory import bitcast
from std.sys import argv
from std.sys.defines import get_defined_int
from std.time import perf_counter_ns

from ember import Device, Tensor
from ember.nn.param import Parameter, ParamRef
from ember.optim import SGD, Adam
from ember.tensor import capture
from ember.tensor._gpu import gpu_context

comptime TRACE = get_defined_int["EMBER_SPARK", 0]() == 1
comptime LR = 0.00390625


@fieldwise_init
struct Plan(Copyable):
    var warmup: Int
    var updates: Int
    var rounds: Int
    var mode: Int

    @staticmethod
    def parse() raises -> Plan:
        var args = argv()
        if len(args) < 7 or len(args) % 2 == 0:
            raise Error(
                "expected WARMUP UPDATES ROUNDS MODE CASE SIZE [CASE SIZE]..."
            )
        if args[4] != "eager" and args[4] != "graph":
            raise Error("MODE must be eager or graph")
        var plan = Plan(
            Int(args[1]),
            Int(args[2]),
            Int(args[3]),
            0 if args[4] == "eager" else 1,
        )
        if plan.warmup < 1 or plan.updates < 1 or plan.rounds < 0:
            raise Error(
                "expected positive WARMUP and UPDATES, nonnegative ROUNDS"
            )
        return plan^


def spark(status: Int32) raises:
    if status != 0:
        raise Error("Spark failure ", status)


def gradient_of_one[
    dtype: DType
](n: Int, gpu: Device) raises -> Parameter[dtype]:
    var p = Parameter[dtype](Tensor[dtype].zeros([n], gpu))
    p.grad.fill(1)
    return p^


def run_steps(step: Some[def() raises], index: Int, plan: Plan) raises -> Int:
    var gpu = Device.gpu()
    step()
    gpu_context(gpu).synchronize()
    var graph = capture(gpu, step)
    var mode = plan.mode
    for _ in range(plan.warmup - 1):
        if mode == 0:
            step()
        else:
            graph.replay()
    gpu_context(gpu).synchronize()
    comptime if TRACE:
        spark(
            external_call["spark_step_push", Int32](
                UInt64(2 * index + mode + 1)
            )
        )
    var rounds = max(plan.rounds, 1)
    for r in range(rounds):
        var start = perf_counter_ns() if plan.rounds else 0
        if mode == 0:
            for _ in range(plan.updates):
                step()
        else:
            for _ in range(plan.updates):
                graph.replay()
        gpu_context(gpu).synchronize()
        if plan.rounds:
            print("run", index, mode, r, perf_counter_ns() - start)
    comptime if TRACE:
        spark(external_call["spark_step_pop", Int32]())
    return plan.warmup + rounds * plan.updates


def verify[
    dtype: DType
](
    p: Parameter[dtype],
    n: Int,
    steps: Int,
    index: Int,
    mode: Int,
    tolerance: Float32,
) raises:
    var want = Float32(steps) * Float32(-LR)
    # A bf16 parameter holds its float32 master value rounded to bf16.
    var rounded = want.cast[dtype]().cast[DType.float32]()
    var actual = p.value.cpu()
    var first = actual.load(0).cast[DType.float32]()
    var err = Float32(0)
    for i in range(n):
        var value = actual.load(i).cast[DType.float32]()
        if value != first or not (abs(value - rounded) <= tolerance):
            raise Error("mismatch ", index, " ", i, " ", value, " ", rounded)
        err = max(err, abs(value - want))
    print("verified", index, mode, steps, n, err, bitcast[DType.uint32](first))


def run_sgd[dtype: DType](index: Int, n: Int, plan: Plan) raises:
    var gpu = Device.gpu()
    var p = gradient_of_one[dtype](n, gpu)
    var param = ParamRef[dtype](p)
    param.set_has_grad(True)
    var opt = SGD[dtype]([param.copy()], lr=LR)

    def step() raises {mut opt}:
        opt.step()

    var steps = run_steps(step, index, plan)
    comptime if dtype != DType.float32:
        var master = opt.state_dict().master[0].cpu()
        var want = Float32(steps) * Float32(-LR)
        for i in range(n):
            if master.load(i).cast[DType.float32]() != want:
                raise Error("master mismatch ", index, " ", i)
    verify(p, n, steps, index, plan.mode, 0)


def first_count(steps: Int) -> Int:
    """The Adam step count of Ember 0.5.2 and earlier."""
    return steps


def first_count(steps: List[Int]) -> Int:
    """The first parameter's Adam step count, from Ember 0.5.3 on."""
    return steps[0]


def run_adam(index: Int, n: Int, plan: Plan) raises:
    comptime F = DType.float32
    var gpu = Device.gpu()
    var p = gradient_of_one[F](n, gpu)
    var param = ParamRef[F](p)
    param.set_has_grad(True)
    var opt = Adam[F]([param.copy()], lr=LR)

    def step() raises {mut opt}:
        opt.step()

    var steps = run_steps(step, index, plan)
    # A constant gradient gives the same update at every step, so only
    # the counter shows whether graph replays advance the bias correction.
    if first_count(opt.state_dict().steps) != steps:
        raise Error("bad step counter ", index)
    verify(p, n, steps, index, plan.mode, 1e-5)


def main() raises:
    var args = argv()
    var plan = Plan.parse()
    comptime if TRACE:
        spark(external_call["spark_start", Int32]())
    for index in range((len(args) - 5) // 2):
        var name = String(args[5 + 2 * index])
        var n = Int(args[6 + 2 * index])
        if name == "sgd":
            run_sgd[DType.float32](index, n, plan)
        elif name == "adam":
            run_adam(index, n, plan)
        elif name == "sgd_bf16":
            run_sgd[DType.bfloat16](index, n, plan)
        else:
            raise Error("unknown optimizer ", name)
    comptime if TRACE:
        spark(external_call["spark_stop", Int32]())
