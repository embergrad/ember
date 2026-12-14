# GFLOP/s benchmark of the blocked GEMM kernel against NumPy and PyTorch.
# Adapted from https://github.com/YichengDWu/matmul.mojo

from std.python import Python, PythonObject
from std.sys import num_logical_cores, num_physical_cores
from std.time import perf_counter

from ember import Tensor
from ember.kernels.cpu import gemm

comptime MIN_SIZE = 200
comptime MAX_SIZE = 4000
comptime NUMPTS = 50
comptime STEP = (MAX_SIZE - MIN_SIZE) // (NUMPTS - 1)
comptime NUM_ITER = 30
comptime WARMUP = 20
comptime F32 = DType.float32


def gflops(size: Int, seconds: Float64) -> Float64:
    return 2.0 * Float64(size) ** 3 / (seconds * 1e9)


struct Series(Copyable):
    """Mean and peak GFLOP/s per matrix size."""

    var mean: PythonObject
    var peak: PythonObject

    def __init__(out self) raises:
        self.mean = Python.list()
        self.peak = Python.list()

    def add(mut self, size: Int, total: Float64, best: Float64) raises:
        var mean = gflops(size, total / NUM_ITER)
        var peak = gflops(size, best)
        print("  size", size, "mean", Int(mean), "peak", Int(peak), "GFLOP/s")
        self.mean.append(mean)
        self.peak.append(peak)


def benchmark_mojo() raises -> Series:
    print("Benchmarking ember")
    for _ in range(WARMUP):
        var a = Tensor[F32](MAX_SIZE, MAX_SIZE)
        var b = Tensor[F32](MAX_SIZE, MAX_SIZE)
        var c = Tensor[F32](MAX_SIZE, MAX_SIZE)
        gemm[MAX_SIZE, MAX_SIZE, MAX_SIZE](c, a, b)

    var series = Series()
    # `size` is a compile-time parameter so the kernel's block sizes are
    # specialized per problem size, as in the original benchmark.
    comptime for size in range(MIN_SIZE, MAX_SIZE, STEP):
        var total = 0.0
        var best = Float64.MAX
        for _ in range(NUM_ITER):
            var a = Tensor[F32](size, size)
            var b = Tensor[F32](size, size)
            a.rand()
            b.rand()
            var start = perf_counter()
            # Uninitialized output, as `matmul` uses (and numpy/torch).
            var c = Tensor[F32].uninitialized([size, size])
            gemm[size, size, size](c, a, b)
            var elapsed = perf_counter() - start
            total += elapsed
            best = min(best, elapsed)
        series.add(size, total, best)
    return series^


def benchmark_python(
    name: String,
    randn: PythonObject,
    matmul: PythonObject,
    set_threads: PythonObject,
    thread_options: List[Int],
) raises -> Series:
    """Time `matmul` per size with each thread count; keep the best mean.

    Library defaults are not always their best setting: OpenBLAS uses one
    thread per hardware thread, which is much slower than one per physical
    core for small and mid sizes, and the reverse for large ones.
    """
    print("Benchmarking", name, "with threads", thread_options)
    for threads in thread_options:
        _ = set_threads(threads)
        for _ in range(WARMUP // len(thread_options)):
            _ = matmul(randn(MAX_SIZE, MAX_SIZE), randn(MAX_SIZE, MAX_SIZE))

    var series = Series()
    for size in range(MIN_SIZE, MAX_SIZE, STEP):
        var best_total = Float64.MAX
        var best_time = Float64.MAX
        var best_threads = 0
        for threads in thread_options:
            _ = set_threads(threads)
            var total = 0.0
            var best = Float64.MAX
            for _ in range(NUM_ITER):
                var a = randn(size, size)
                var b = randn(size, size)
                var start = perf_counter()
                _ = matmul(a, b)
                var elapsed = perf_counter() - start
                total += elapsed
                best = min(best, elapsed)
            if total < best_total:
                best_total = total
                best_time = best
                best_threads = threads
        print("  threads", best_threads, end="")
        series.add(size, best_total, best_time)
    return series^


def main() raises:
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var plt = Python.import_module("matplotlib.pyplot")
    var builtins = Python.import_module("builtins")

    var sizes = builtins.list(builtins.range(MIN_SIZE, MAX_SIZE, STEP))
    var fig_ax = plt.subplots(figsize=Python.tuple(10, 8))
    var ax = fig_ax[1]

    # Float32 random matrices for the Python libraries.
    var np_randn = Python.evaluate(
        "lambda *s: __import__('numpy').random.randn(*s).astype('float32')"
    )
    # Thread-count setters; each call replaces the previous limit.
    var np_threads = Python.evaluate(
        "lambda n: __import__('threadpoolctl').threadpool_limits(n,"
        " user_api='blas')"
    )
    var thread_options: List[Int] = [num_physical_cores()]
    if num_logical_cores() != num_physical_cores():
        thread_options.append(num_logical_cores())

    var results: List[Tuple[String, Series]] = [
        ("ember", benchmark_mojo()),
        (
            "numpy (best of threads)",
            benchmark_python(
                "numpy", np_randn, np.matmul, np_threads, thread_options
            ),
        ),
        (
            "torch CPU (best of threads)",
            benchmark_python(
                "torch",
                torch.randn,
                torch.matmul,
                torch.set_num_threads,
                thread_options,
            ),
        ),
    ]
    for ref entry in results:
        ax.plot(sizes, entry[1].mean, "-*", label=entry[0] + " mean")
        ax.plot(sizes, entry[1].peak, "-*", label=entry[0] + " peak")

    ax.set_xlabel("Matrix size")
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=12, loc="lower right")
    ax.grid()
    ax.set_title("Matrix multiplication benchmark")
    fig_ax[0].savefig("build/benchmarks/matmul_cpu.svg")
    print("Saved build/benchmarks/matmul_cpu.svg")
