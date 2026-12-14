# GFLOP/s benchmark of the matrix product on the GPU against PyTorch (cuBLAS).
# The GPU form of benchmarks/matmul/cpu.mojo, with the same sizes.

from std.python import Python, PythonObject
from std.time import perf_counter

from ember import Tensor
from ember.ops import matmul, set_float32_matmul_precision
from ember.tensor import Device
from ember.tensor._gpu import gpu_context

comptime MIN_SIZE = 200
comptime MAX_SIZE = 4000
comptime NUMPTS = 50
comptime STEP = (MAX_SIZE - MIN_SIZE) // (NUMPTS - 1)
comptime ROWS = 10
"""Timed rows of products for each size and each precision."""
comptime ROW_SECONDS = 0.03
"""The time that one row of products takes, approximately."""
comptime MIN_CALLS = 4
comptime MAX_CALLS = 2000
comptime F32 = DType.float32

# PyTorch's side, in Python: the timer starts and stops there, so that the
# call from Mojo into Python does not count.
comptime TORCH = """
import builtins
import time

import torch

# A module that `Python.evaluate` makes has no builtins of its own.
__builtins__ = builtins

base = []
reference = []
clock = {"best": float("inf"), "low": 0}


def available():
    return torch.cuda.is_available()


def name():
    return torch.cuda.get_device_name(0)


def version():
    return torch.__version__


def tf32(on):
    torch.set_float32_matmul_precision("high" if on else "highest")


def prepare(size):
    base[:] = [
        torch.rand(size, size, device="cuda"),
        torch.rand(size, size, device="cuda"),
    ]


def seconds(row, calls):
    factor = 1.0 + 0.001 * row
    a = base[0] * factor
    b = base[1] * factor
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def _reference():
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        c = torch.matmul(reference[0], reference[1])
    torch.cuda.synchronize()
    return time.perf_counter() - start


def _load(duration):
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        for _ in range(20):
            c = torch.matmul(reference[2], reference[3])
        torch.cuda.synchronize()


def full_clock():
    # Bring the card to its full clock. It lowers the clock in about 0.3 s
    # when it has pauses between the kernels, and it needs 1 to 2 s of
    # work without pauses to get the clock back. The time of a reference
    # product shows which clock the card has.
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    if not reference:
        reference[:] = [
            torch.rand(size, size, device="cuda")
            for size in (1024, 1024, 2048, 2048)
        ]
        _load(3.0)
    end = time.perf_counter() + 5.0
    while True:
        duration = _reference()
        clock["best"] = min(clock["best"], duration)
        if duration < 1.2 * clock["best"]:
            break
        if time.perf_counter() > end:
            clock["low"] += 1
            break
        _load(0.2)
    torch.set_float32_matmul_precision(before)


def low_clock_rows():
    return clock["low"]
"""


def gflops(size: Int, seconds: Float64) -> Float64:
    return 2.0 * Float64(size) ** 3 / (seconds * 1e9)


struct Series(Copyable):
    """The time of all products and of the best row, for each matrix size."""

    var name: String
    var total: List[Float64]
    var calls: List[Int]
    var best: List[Float64]

    def __init__(out self, name: String, sizes: Int):
        self.name = name
        self.total = List[Float64](length=sizes, fill=0.0)
        self.calls = List[Int](length=sizes, fill=0)
        self.best = List[Float64](length=sizes, fill=Float64.MAX)

    def add(mut self, index: Int, seconds: Float64, calls: Int):
        self.total[index] += seconds
        self.calls[index] += calls
        self.best[index] = min(self.best[index], seconds / Float64(calls))

    def mean(self, index: Int, size: Int) -> Float64:
        return gflops(size, self.total[index] / Float64(self.calls[index]))

    def peak(self, index: Int, size: Int) -> Float64:
        return gflops(size, self.best[index])


struct Inputs(Movable):
    """Two matrices on the GPU, from which each row makes new inputs."""

    var a: Tensor[F32]
    var b: Tensor[F32]
    var device: Device

    def __init__(out self, size: Int, device: Device) raises:
        var host_a = Tensor[F32](size, size)
        var host_b = Tensor[F32](size, size)
        host_a.rand()
        host_b.rand()
        self.a = host_a.to(device)
        self.b = host_b.to(device)
        self.device = device

    def seconds(self, row: Int, calls: Int) raises -> Float64:
        """The time of `calls` products in a row, with one synchronization
        at the end."""
        # New inputs for each row, made on the GPU as PyTorch's are.
        var factor = Float32(1.0 + 0.001 * Float64(row))
        var a = self.a * factor
        var b = self.b * factor
        var elements = 0
        gpu_context(self.device).synchronize()
        var start = perf_counter()
        for _ in range(calls):
            var c = matmul(a, b)
            elements += c.size
        gpu_context(self.device).synchronize()
        var elapsed = perf_counter() - start
        return elapsed if elements > 0 else 0.0


def main() raises:
    var torch = Python.evaluate(TORCH, file=True, name="benchmark_torch")
    var plt = Python.import_module("matplotlib.pyplot")
    if not Bool(py=torch.available()):
        raise Error("benchmark_matmul_gpu: this PyTorch cannot use a GPU")
    var device = Device.gpu()
    print("GPU:", torch.name(), "and PyTorch", torch.version())

    var sizes = List[Int]()
    for size in range(MIN_SIZE, MAX_SIZE, STEP):
        sizes.append(size)
    var series: List[Series] = [
        Series("Ember float32", len(sizes)),
        Series("PyTorch float32", len(sizes)),
        Series("Ember TF32", len(sizes)),
        Series("PyTorch TF32", len(sizes)),
    ]
    var modes: List[String] = ["highest", "high"]
    # The products in one row, for each size.
    var calls = List[Int](length=len(sizes), fill=MIN_CALLS)

    # The timer runs over a row of products that follow each other, with
    # one synchronization at the end. Before each row, `full_clock` brings
    # the card to its full clock: the card has two clocks, and the speed
    # differs by a factor of 1.6 between them. Ember and PyTorch take
    # turns row by row.
    for index in range(len(sizes)):
        var size = sizes[index]
        var inputs = Inputs(size, device)
        _ = torch.prepare(size)
        for m in range(2):
            set_float32_matmul_precision(modes[m])
            _ = torch.tf32(m == 1)
            # Not timed: the first call of a kernel compiles it.
            _ = inputs.seconds(0, MIN_CALLS)
            _ = torch.seconds(0, MIN_CALLS)
            if m == 0:
                _ = torch.full_clock()
                var first = inputs.seconds(0, MIN_CALLS)
                var fit = Int(ROW_SECONDS * Float64(MIN_CALLS) / first)
                calls[index] = max(MIN_CALLS, min(MAX_CALLS, fit))
            for row in range(ROWS):
                _ = torch.full_clock()
                var ours = inputs.seconds(row, calls[index])
                series[2 * m].add(index, ours, calls[index])
                _ = torch.full_clock()
                var theirs = Float64(py=torch.seconds(row, calls[index]))
                series[2 * m + 1].add(index, theirs, calls[index])
        print("  size", size, "done")
    set_float32_matmul_precision("highest")

    print("\nGFLOP/s, mean of all rows and the best row:")
    for index in range(len(sizes)):
        var line = String("  size ") + String(sizes[index])
        line += " calls " + String(calls[index])
        for ref s in series:
            line += " | " + s.name + " "
            line += String(Int(s.mean(index, sizes[index]))) + " "
            line += String(Int(s.peak(index, sizes[index])))
        print(line)

    print(
        "\nRows that did not start at the full clock:",
        torch.low_clock_rows(),
        "of",
        len(sizes) * 4 * ROWS,
    )
    print("\nMean GFLOP/s in each size range:")
    print("| Series | 200-1000 | 1000-2400 | 2400-4000 |")
    for ref s in series:
        var sums: List[Float64] = [0.0, 0.0, 0.0]
        var counts: List[Int] = [0, 0, 0]
        for index in range(len(sizes)):
            var size = sizes[index]
            var group = 0 if size < 1000 else (1 if size < 2400 else 2)
            sums[group] += s.mean(index, size)
            counts[group] += 1
        var line = String("| ") + s.name
        for group in range(3):
            line += " | " + String(Int(sums[group] / Float64(counts[group])))
        print(line, "|")

    # One colour for each library, and the line style for the precision.
    var x = Python.list()
    for size in sizes:
        x.append(size)
    var fig_ax = plt.subplots(figsize=Python.tuple(10, 6))
    var ax = fig_ax[1]
    var colors: List[String] = ["#257de0", "#f47230"]
    var styles: List[String] = ["-", "--"]
    for i in range(4):
        var y = Python.list()
        for index in range(len(sizes)):
            y.append(series[i].mean(index, sizes[index]))
        ax.plot(
            x,
            y,
            color=colors[i % 2],
            linestyle=styles[i // 2],
            linewidth=2,
            label=series[i].name,
        )
    ax.set_xlabel("Matrix size")
    ax.set_ylabel("GFLOP/s")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=12, loc="lower right", frameon=False)
    ax.grid(color="#e6e6e6", linewidth=1)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_title("Matrix multiplication on the GPU")
    fig_ax[0].savefig("build/benchmarks/matmul_gpu.svg")
    print("Saved build/benchmarks/matmul_gpu.svg")
