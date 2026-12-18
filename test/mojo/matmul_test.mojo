from std.python import Python, PythonObject
from std.utils.numerics import nan

from ember import Tensor, matmul, matmul_nt, matmul_into, matmul_nt_into
from ember.ops import matmul_tn, matmul_tn_into, sum_rows
from ember.kernels.cpu import gemm
from ember.kernels.cpu.gemm import _matmul_impl
from ember.kernels.cpu.tuning import matmul_params
from ember.interop import from_numpy
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _shape_of(array: PythonObject) raises -> List[Int]:
    var shape = List[Int]()
    for i in range(Int(py=array.ndim)):
        shape.append(Int(py=array.shape[i]))
    return shape^


def _random(np: PythonObject, shape: List[Int]) raises -> PythonObject:
    var py_shape = Python.list()
    for dim in shape:
        py_shape.append(dim)
    return np.random.standard_normal(py_shape).astype(np.float32)


def check_matmul(
    mut results: TensorTestResults,
    name: String,
    a_shape: List[Int],
    b_shape: List[Int],
) raises:
    """Compare `matmul` against `torch.matmul` on random inputs."""
    print("\nTest:", name, a_shape, "@", b_shape)
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")

    var a_np = _random(np, a_shape)
    var b_np = _random(np, b_shape)
    var result = matmul(from_numpy[F32](a_np), from_numpy[F32](b_np))
    var expected = torch.matmul(
        torch.from_numpy(a_np), torch.from_numpy(b_np)
    ).numpy()

    results.assert_shape_equal(
        result.layout.shape, _shape_of(expected), name + " shape"
    )
    if result.size != Int(py=expected.size):
        return

    # Summation order differs from torch, so scale the tolerance with K.
    var k = a_shape[len(a_shape) - 1]
    var flat = expected.flatten()
    var mismatches = 0
    for i in range(result.size):
        var want = Float64(py=flat[i])
        var got = Float64(result.load(i))
        if abs(got - want) > 1e-5 * Float64(k) + 1e-5 * abs(want):
            mismatches += 1
            if mismatches <= 3:
                results.assert_close(got, want, name + " [" + String(i) + "]")
    if mismatches == 0:
        results.assert_close(0, 0, name + " values")
    else:
        print("  ", mismatches, "of", result.size, "elements differ")


def check_mismatch_raises(mut results: TensorTestResults) raises:
    print("\nTest: inner dimension mismatch raises")
    var raised = False
    try:
        _ = matmul(Tensor[F32](2, 3), Tensor[F32](4, 2))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "mismatch raises")


def check_overwrites_output(mut results: TensorTestResults) raises:
    """`_matmul` must overwrite C, never read it: fill C with NaN first.

    K = 300 spans several K-blocks and 67 x 129 has partial edge tiles.
    """
    print("\nTest: _matmul overwrites a NaN-filled output")
    var a = Tensor[F32](67, 300)
    var b = Tensor[F32](300, 129)
    a.rand()
    b.rand()
    var want = matmul(a, b)
    var c = Tensor[F32]([67, 129], fill=nan[F32]())
    gemm[67, 129, 300](c, a, b)
    var bad = 0
    for i in range(c.size):
        var got = c.load(i)
        if got != want.load(i):  # NaN != anything
            bad += 1
    results.assert_close(Float64(bad), 0, "NaN-filled output overwritten")

    print("\nTest: K = 0 gives zeros")
    var z = matmul(Tensor[F32](4, 0), Tensor[F32](0, 3))
    var nonzero = 0
    for i in range(z.size):
        if z.load(i) != 0:
            nonzero += 1
    results.assert_shape_equal(z.layout.shape, [4, 3], "K = 0 shape")
    results.assert_close(Float64(nonzero), 0, "K = 0 values")


def check_matmul_nt(
    mut results: TensorTestResults, m: Int, n: Int, k: Int
) raises:
    """`matmul_nt(a, b)` must equal `matmul(a, b.T())` exactly.

    Both run the same kernel on the same packed values, so they match
    bit for bit.
    """
    print("\nTest: matmul_nt", m, "x", k, "@ (", n, "x", k, ").T")
    var a = Tensor[F32](m, k)
    var b = Tensor[F32](n, k)
    a.rand()
    b.rand()
    var want = matmul(a, b.T())
    var got = matmul_nt(a, b)
    results.assert_shape_equal(got.layout.shape, [m, n], "matmul_nt shape")
    var bad = 0
    for i in range(min(got.size, want.size)):
        if got.load(i) != want.load(i):
            bad += 1
    results.assert_close(Float64(bad), 0, "matmul_nt values")


def _count_differences(got: Tensor[F32], want: Tensor[F32]) raises -> Int:
    var bad = 0
    for i in range(got.size):
        if got.load(i) != want.load(i):
            bad += 1
    return bad


def check_into(mut results: TensorTestResults) raises:
    """`matmul_into` and `matmul_nt_into` must equal the allocating versions
    exactly, overwrite old values in the output, and reject bad shapes."""
    print("\nTest: matmul_into / matmul_nt_into")
    var a = Tensor[F32](67, 129)
    var b = Tensor[F32](129, 45)
    var bt = Tensor[F32](45, 129)
    a.rand()
    b.rand()
    bt.rand()
    var c = Tensor[F32]([67, 45], fill=7.0)  # old values must be overwritten
    matmul_into(c, a, b)
    results.assert_close(
        Float64(_count_differences(c, matmul(a, b))), 0, "matmul_into values"
    )
    c.fill(7.0)
    matmul_nt_into(c, a, bt)
    results.assert_close(
        Float64(_count_differences(c, matmul_nt(a, bt))),
        0,
        "matmul_nt_into values",
    )
    var raised = 0
    var wrong = Tensor[F32](67, 46)
    try:
        matmul_into(wrong, a, b)
    except:
        raised += 1
    try:
        matmul_nt_into(wrong, a, bt)
    except:
        raised += 1
    results.assert_close(Float64(raised), 2, "into: wrong output shape raises")


def check_matmul_tn(
    mut results: TensorTestResults, m: Int, n: Int, k: Int
) raises:
    """`matmul_tn(a, b)` must equal `matmul(a.T(), b)` exactly.

    Packing A from A^T gives the same panel values in the same order, so
    the results match bit for bit.
    """
    print("\nTest: matmul_tn (", k, "x", m, ").T @", k, "x", n)
    var a = Tensor[F32](k, m)
    var b = Tensor[F32](k, n)
    a.rand()
    b.rand()
    var got = matmul_tn(a, b)
    results.assert_shape_equal(got.layout.shape, [m, n], "matmul_tn shape")
    results.assert_close(
        Float64(_count_differences(got, matmul(a.T(), b))),
        0,
        "matmul_tn values",
    )


def _count_not_close(got: Tensor[F32], want: Tensor[F32]) raises -> Int:
    var bad = 0
    for i in range(got.size):
        var g = Float64(got.load(i))
        var w = Float64(want.load(i))
        if abs(g - w) > 1e-5 * (1 + abs(w)):
            bad += 1
    return bad


def check_accumulate(mut results: TensorTestResults) raises:
    """With `accumulate=True`, the `_into` forms add the product to C."""
    print("\nTest: matmul _into with accumulate")
    var a = Tensor[F32](67, 300)
    var b = Tensor[F32](300, 45)
    var bt = Tensor[F32](45, 300)
    var at = Tensor[F32](300, 67)
    a.rand()
    b.rand()
    bt.rand()
    at.rand()
    var c = Tensor[F32]([67, 45], fill=7.0)
    matmul_into(c, a, b, accumulate=True)
    results.assert_close(
        Float64(_count_not_close(c, matmul(a, b) + 7.0)),
        0,
        "matmul_into accumulate",
    )
    c.fill(7.0)
    matmul_nt_into(c, a, bt, accumulate=True)
    results.assert_close(
        Float64(_count_not_close(c, matmul_nt(a, bt) + 7.0)),
        0,
        "matmul_nt_into accumulate",
    )
    c.fill(7.0)
    matmul_tn_into(c, at, b, accumulate=True)
    results.assert_close(
        Float64(_count_not_close(c, matmul_tn(at, b) + 7.0)),
        0,
        "matmul_tn_into accumulate",
    )
    # K = 0: the product is zero, so C keeps its values.
    var z = Tensor[F32]([4, 3], fill=7.0)
    matmul_into(z, Tensor[F32](4, 0), Tensor[F32](0, 3), accumulate=True)
    results.assert_close(
        Float64(_count_differences(z, Tensor[F32]([4, 3], fill=7.0))),
        0,
        "K = 0 accumulate keeps C",
    )
    var raised = False
    try:
        matmul_tn_into(c, at, bt)
    except:
        raised = True
    results.assert_close(
        Float64(raised), 1, "matmul_tn_into wrong shape raises"
    )


def check_skinny_nt(
    mut results: TensorTestResults, m: Int, n: Int, k: Int
) raises:
    """`matmul_nt` with 1 to `SKINNY_ROWS` rows runs dot products instead of
    the blocked GEMM; compare it with a float64 reference, with and without
    `accumulate`."""
    print("\nTest: skinny matmul_nt", m, "x", k, "@ (", n, "x", k, ").T")
    var a = Tensor[F32](m, k)
    var b = Tensor[F32](n, k)
    a.rand()
    b.rand()
    var want = Tensor[F32](m, n)
    for i in range(m):
        for j in range(n):
            var s = 0.0
            for q in range(k):
                s += Float64(a[i, q]) * Float64(b[j, q])
            want[i, j] = Float32(s)
    var got = matmul_nt(a, b)
    results.assert_close(
        Float64(_count_not_close(got, want)), 0, "skinny matmul_nt values"
    )
    var c = Tensor[F32]([m, n], fill=7.0)
    matmul_nt_into(c, a, b, accumulate=True)
    results.assert_close(
        Float64(_count_not_close(c, want + 7.0)),
        0,
        "skinny matmul_nt accumulate",
    )


def _filled(shape: List[Int], value: Float32) raises -> Tensor[F32]:
    var t = Tensor[F32](shape)
    for i in range(t.size):
        t.store(i, value)
    return t^


def _worst_error(got: Tensor[F32], want: Float64) raises -> Float64:
    """The largest |got - want| / want over the elements; 1 for a NaN."""
    var worst = 0.0
    for i in range(got.size):
        var d = abs(Float64(got.load(i)) - want) / want
        if not (d <= 1):
            return 1
        worst = max(worst, d)
    return worst


def check_long_sums(mut results: TensorTestResults) raises:
    print("\nTest: long sums in float32")
    # Equal elements round the same way at every add, so one sum over a
    # long K drifts: these products were off by 1.1e-4 and 5e-5, the dot
    # product by 9e-5. Even adding panel totals can drift for some widths.
    var e = Float32(77) / 256
    var square = Float64(e) * Float64(e)

    def close(
        mut results: TensorTestResults, d: Float64, tol: Float64, name: String
    ):
        results.assert_close(
            Float64(Int(d <= tol)), 1, name + " (" + String(d) + ")"
        )

    close(
        results,
        _worst_error(
            matmul(_filled([64, 65536], e), _filled([65536, 64], e)),
            65536 * square,
        ),
        1e-6,
        "matmul with K = 65536",
    )
    close(
        results,
        _worst_error(
            matmul_tn(_filled([4096, 128], e), _filled([4096, 784], e)),
            4096 * square,
        ),
        1e-6,
        "matmul_tn with K = 4096",
    )
    var c = _filled([64, 64], 1)
    matmul_into(
        c, _filled([64, 20000], e), _filled([20000, 64], e), accumulate=True
    )
    close(
        results,
        _worst_error(c, 20000 * square + 1),
        1e-6,
        "matmul_into, added, with K = 20000",
    )
    close(
        results,
        _worst_error(
            matmul(_filled([100000], e), _filled([100000], e)), 100000 * square
        ),
        5e-6,
        "dot product of 100000",
    )
    # Row by row, and above 4M elements through the blocked product.
    close(
        results,
        _worst_error(
            matmul(_filled([512, 1000], e), _filled([1000], e)), 1000 * square
        ),
        1e-6,
        "matrix-vector product, 512 x 1000",
    )
    close(
        results,
        _worst_error(
            matmul(_filled([64, 100000], e), _filled([100000], e)),
            100000 * square,
        ),
        1e-6,
        "matrix-vector product, 64 x 100000",
    )
    # Reproduce the 76-wide panel reduction regardless of the host cache.
    # Vary rows, columns and adjacent products, including a partial K panel.
    comptime tile = matmul_params[F32]()
    comptime k = 20003
    var left = Tensor[F32](7, k)
    var right = Tensor[F32](k, 3)
    for q in range(k):
        for i in range(7):
            left[i, q] = Float32(76 + i + 2 * (q % 2)) / 256
        for j in range(3):
            right[q, j] = Float32(77 + j) / 256
    var product = _filled([7, 3], 1)
    _matmul_impl[tile[0], tile[1], accumulate=True, serial=True](
        product, left, right, tile[0], 76
    )
    var error = Float64(0)
    for i in range(7):
        for j in range(3):
            var expected = Float64(1)
            for q in range(k):
                expected += Float64(left[i, q]) * Float64(right[q, j])
            var relative = abs(Float64(product[i, j]) - expected) / expected
            if not (relative <= 1):
                relative = 1
            error = max(error, relative)
    close(results, error, 1e-6, "accumulated GEMM with KC = 76 and a tail")

    # Cross both scratch-tile boundaries on one worker. A narrow K panel
    # reaches the long path without requiring a huge matrix product.
    var wide = _filled([513, 521], 1)
    _matmul_impl[tile[0], tile[1], accumulate=True, serial=True](
        wide, _filled([513, 521], e), _filled([521, 521], e), 8 * tile[0], 8
    )
    close(
        results, _worst_error(wide, 521 * square + 1), 1e-6, "tiled long GEMM"
    )

    # Random rows against sums in Float64: one sum over 100,000 rows was
    # off by 5e-6.
    var rows = Tensor[F32]([100000, 10])
    rows.rand()
    var sums = sum_rows(rows)
    var worst = 0.0
    for j in range(10):
        var exact = 0.0
        for i in range(100000):
            exact += Float64(rows.load(i * 10 + j))
        worst = max(worst, abs(Float64(sums.load(j)) - exact) / exact)
    close(results, worst, 2e-6, "sum_rows of 100000 rows")


def matmul_test() raises:
    var results = TensorTestResults()

    check_matmul(results, "1D x 1D (dot)", [3], [3])
    check_matmul(results, "2D x 2D", [2, 3], [3, 2])
    check_matmul(results, "1D x 2D", [3], [3, 2])
    check_matmul(results, "2D x 1D", [2, 3], [3])
    check_matmul(results, "3D x 2D (batched)", [2, 3, 4], [4, 2])
    check_matmul(results, "2D x 3D (batched)", [3, 4], [2, 4, 5])
    check_matmul(results, "3D x 1D (batched)", [2, 3, 4], [4])
    check_matmul(results, "4D x 3D (broadcast)", [2, 1, 3, 4], [5, 4, 6])
    # Sizes that are not multiples of the kernel blocks exercise the padding
    # paths of the blocked GEMM.
    check_matmul(results, "2D x 2D odd sizes", [67, 129], [129, 45])
    check_matmul(results, "2D x 2D large", [256, 300], [300, 520])
    # Skinny shapes exercise the per-worker grid split.
    check_matmul(results, "2D x 2D tall-skinny", [1000, 64], [64, 7])
    check_matmul(results, "2D x 2D short-wide", [3, 500], [500, 900])
    # Vectors with whole SIMD blocks and a tail.
    check_matmul(results, "1D x 1D long", [1037], [1037])
    check_matmul(results, "2D x 1D long", [37, 259], [259])
    check_long_sums(results)
    check_mismatch_raises(results)
    check_overwrites_output(results)
    # Partial tiles, several K-blocks, and a size that runs in parallel.
    check_matmul_nt(results, 1, 1, 1)
    check_skinny_nt(results, 1, 10, 3)
    check_skinny_nt(results, 1, 128, 3136)
    check_skinny_nt(results, 2, 33, 70)
    check_skinny_nt(results, 3, 17, 129)
    check_skinny_nt(results, 4, 128, 16384)  # split across cores
    check_skinny_nt(results, 1, 10, 128)
    check_matmul_nt(results, 67, 129, 300)
    check_matmul_nt(results, 256, 530, 700)
    check_matmul_nt(results, 128, 1024, 2048)
    # Tile edges: K and N not multiples of the SIMD width or of nr.
    check_matmul_nt(results, 7, 37, 21)
    check_matmul_nt(results, 33, 95, 131)
    check_into(results)
    # Partial tiles, several K-blocks, a parallel size, and the shape of the
    # SD19 weight gradient (K = batch is small, M and N are large).
    check_matmul_tn(results, 1, 1, 1)
    check_matmul_tn(results, 7, 37, 21)
    check_matmul_tn(results, 67, 129, 300)
    check_matmul_tn(results, 33, 95, 1500)
    check_matmul_tn(results, 1024, 2048, 128)
    check_accumulate(results)
    print("\nTest: matmul_nt shape mismatch raises")
    var nt_raised = False
    try:
        _ = matmul_nt(Tensor[F32](2, 3), Tensor[F32](4, 5))
    except:
        nt_raised = True
    results.assert_close(Float64(nt_raised), 1, "matmul_nt mismatch raises")

    # Transpose against torch.
    print("\nTest: 2D x 2D^T")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var c_np = _random(np, [2, 3])
    var d_np = _random(np, [2, 3])
    var result = matmul(from_numpy[F32](c_np), from_numpy[F32](d_np).T())
    var expected = torch.matmul(
        torch.from_numpy(c_np), torch.from_numpy(d_np).T
    ).numpy()
    var flat = expected.flatten()
    for i in range(result.size):
        results.assert_close(
            Float64(result.load(i)),
            Float64(py=flat[i]),
            "2D x 2D^T [" + String(i) + "]",
            rtol=1e-5,
            atol=1e-5,
        )

    results.print_summary()
    if results.failed > 0:
        raise Error(
            "Test suite failed: ",
            results.failed,
            " out of ",
            results.total,
            " tests failed",
        )
