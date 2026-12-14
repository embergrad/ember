# Inference latency of the MNIST and SD19 CNNs of experiments/, layer by
# layer, against PyTorch (benchmarks/inference/pytorch.py).
#
#     mojo run -I . benchmarks/inference/cnn.mojo            # batch 1
#     mojo run -I . -D BATCH=64 benchmarks/inference/cnn.mojo
#
# Each time is the median of RUNS calls after WARMUP calls, in microseconds.

from std.python import Python, PythonObject
from std.sys import get_defined_int, num_physical_cores
from std.time import perf_counter_ns

from ember import Tensor
from ember.nn import (
    Conv2d,
    Flatten,
    Layer,
    Linear,
    MaxPool2d,
    ReLU,
    Sequential,
    seed,
)

comptime F32 = DType.float32
comptime BATCH = get_defined_int["BATCH", 1]()
comptime WARMUP = 20
comptime RUNS = 200


def _model(name: String) raises -> List[Tuple[String, Sequential[F32]]]:
    """The layers of a CNN, each as a one-layer Sequential, with its name."""
    var convs: List[Tuple[Int, Int]]
    var fc: Int
    if name == "mnist":
        convs = [(1, 32), (32, 64)]
        fc = 64 * 7 * 7
    else:
        convs = [(1, 16), (16, 32), (32, 64)]
        fc = 64 * 16 * 16
    var out = List[Tuple[String, Sequential[F32]]]()

    def one(var layer: Layer[F32]) -> Sequential[F32]:
        var s = Sequential[F32]()
        s.append(layer^)
        return s^

    for i in range(len(convs)):
        var n = String(i + 1)
        out.append(
            (
                "conv" + n,
                one(Conv2d[F32](convs[i][0], convs[i][1], 3, padding=1)),
            )
        )
        out.append(("relu" + n, one(ReLU[F32]())))
        out.append(("pool" + n, one(MaxPool2d[F32](2))))
    out.append(("flatten", one(Flatten[F32]())))
    out.append(("fc1", one(Linear[F32](fc, 128))))
    out.append(("relu", one(ReLU[F32]())))
    out.append(("fc2", one(Linear[F32](128, 10))))
    return out^


def _median_us(stage: Sequential[F32], x: Tensor[F32]) raises -> Float64:
    for _ in range(WARMUP):
        _ = stage.forward(x)
    var times = List[Int](capacity=RUNS)
    for _ in range(RUNS):
        var start = perf_counter_ns()
        var y = stage.forward(x)
        times.append(Int(perf_counter_ns() - start))
        _ = y^
    sort(times)
    return Float64(times[RUNS // 2]) / 1000


def _whole_us(
    layers: List[Tuple[String, Sequential[F32]]], x: Tensor[F32]
) raises -> Float64:
    def run() raises {imm layers, imm x}:
        var h = x.view()
        for i in range(len(layers)):
            h = layers[i][1].forward(h)

    for _ in range(WARMUP):
        run()
    var times = List[Int](capacity=RUNS)
    for _ in range(RUNS):
        var start = perf_counter_ns()
        run()
        times.append(Int(perf_counter_ns() - start))
    sort(times)
    return Float64(times[RUNS // 2]) / 1000


def bench(name: String, bench_py: PythonObject) raises:
    seed(0)
    var layers = _model(name)
    var side = 28 if name == "mnist" else 128
    var x = Tensor[F32]([BATCH, 1, side, side])
    x.rand()
    var reference = bench_py.torch_times(name, BATCH)
    var row = Python.evaluate(
        "lambda n, a, b: f'  {n:8} {a:9.1f} {b:9.1f} {a / b:11.2f}'"
    )

    print("\n" + name + ", batch", BATCH, "(median µs)")
    print("  layer       ember    torch   ember/torch")
    var h = x.copy()
    for i in range(len(layers)):
        var us = _median_us(layers[i][1], h)
        var ref_us = Float64(py=reference[i][1])
        print(row(layers[i][0], us, ref_us))
        h = layers[i][1].forward(h)
    var total = _whole_us(layers, x)
    var ref_total = Float64(py=reference[len(layers)][1])
    print(row("total", total, ref_total))


def main() raises:
    Python.add_to_path(".")
    var bench_py = Python.import_module("benchmarks.inference.pytorch")
    print(
        "Ember on",
        num_physical_cores(),
        "physical cores; torch with",
        bench_py.threads(),
        "threads",
    )
    bench("mnist", bench_py)
    bench("sd19", bench_py)
