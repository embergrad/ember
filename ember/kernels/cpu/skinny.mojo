"""Products with few rows: `C = A @ B.T` for an A of at most `SKINNY_ROWS`
rows, as a linear layer computes at batch 1.

The blocked GEMM packs B before it multiplies. With one row of A, the
packing reads and writes all of B to use each element once, so it costs more
than the product. Here each output is a dot product of a row of A and a row
of B, both contiguous: B is read once, straight from memory, for all rows of
A together.
"""

from std.sys import num_physical_cores, simd_width_of
from std.utils.numerics import get_accum_type


from ember.kernels.cpu.parallel import PARALLEL_GRAIN, parallelize

comptime SKINNY_ROWS = 4
"""The most rows of A that `skinny_nt` handles; larger products use the
blocked GEMM."""


@always_inline
def _dots[
    dtype: DType, rows: Int, accumulate: Bool
](
    c: MutPointer[Scalar[dtype], _],
    ldc: Int,
    a: Pointer[Scalar[dtype], _],
    b: Pointer[Scalar[dtype], _],
    k: Int,
    j0: Int,
    j1: Int,
):
    """C[r, j] (+)= dot(A[r, :], B[j, :]) for r < rows and j in [j0, j1)."""
    # One accumulator of `step` lanes per row of A: the compiler keeps it in
    # `unroll` vector registers, so the adds of one row do not wait on each
    # other.
    comptime step = simd_width_of[dtype]() * 4
    # 16-bit elements are multiplied and summed in float32.
    comptime AT = get_accum_type[dtype]()
    var main = k // step * step
    var a1 = a.unsafe_offset(k * min(1, rows - 1))
    var a2 = a.unsafe_offset(k * min(2, rows - 1))
    var a3 = a.unsafe_offset(k * min(3, rows - 1))
    for j in range(j0, j1):
        var brow = b.unsafe_offset(j * k)
        var acc0 = SIMD[AT, step](0)
        var acc1 = SIMD[AT, step](0)
        var acc2 = SIMD[AT, step](0)
        var acc3 = SIMD[AT, step](0)
        for i in range(0, main, step):
            var bv = brow.unsafe_load[width=step](i).cast[AT]()
            acc0 += a.unsafe_load[width=step](i).cast[AT]() * bv
            comptime if rows > 1:
                acc1 += a1.unsafe_load[width=step](i).cast[AT]() * bv
            comptime if rows > 2:
                acc2 += a2.unsafe_load[width=step](i).cast[AT]() * bv
            comptime if rows > 3:
                acc3 += a3.unsafe_load[width=step](i).cast[AT]() * bv
        var sums = SIMD[AT, 4](
            acc0.reduce_add(),
            acc1.reduce_add(),
            acc2.reduce_add(),
            acc3.reduce_add(),
        )
        for i in range(main, k):
            var bv = brow.unsafe_load(i).cast[AT]()
            sums[0] += a.unsafe_load(i).cast[AT]() * bv
            comptime if rows > 1:
                sums[1] += a1.unsafe_load(i).cast[AT]() * bv
            comptime if rows > 2:
                sums[2] += a2.unsafe_load(i).cast[AT]() * bv
            comptime if rows > 3:
                sums[3] += a3.unsafe_load(i).cast[AT]() * bv
        comptime for r in range(rows):
            var dst = c.unsafe_offset(r * ldc + j)
            comptime if accumulate:
                dst.unsafe_store(dst.unsafe_load() + sums[r].cast[dtype]())
            else:
                dst.unsafe_store(sums[r].cast[dtype]())


def skinny_nt[
    dtype: DType, accumulate: Bool = False
](
    c: MutPointer[Scalar[dtype], _],
    a: Pointer[Scalar[dtype], _],
    b: Pointer[Scalar[dtype], _],
    m: Int,
    n: Int,
    k: Int,
):
    """C[m, n] (+)= A[m, k] @ B[n, k].T for m <= `SKINNY_ROWS`.

    All three are contiguous and row-major. With more than `PARALLEL_GRAIN`
    elements of B, the columns of C are split across the physical cores.

    Parameters:
        dtype: The element type.
        accumulate: If True, add the product to C.

    Args:
        c: The output, [m, n].
        a: The left operand, [m, k].
        b: The right operand before the transpose, [n, k].
        m: The rows of A and C, 1 to `SKINNY_ROWS`.
        n: The rows of B, the columns of C.
        k: The shared dimension.
    """

    def columns(j0: Int, j1: Int) {imm c, imm a, imm b, imm m, imm n, imm k}:
        if m == 1:
            _dots[dtype, 1, accumulate](c, n, a, b, k, j0, j1)
        elif m == 2:
            _dots[dtype, 2, accumulate](c, n, a, b, k, j0, j1)
        elif m == 3:
            _dots[dtype, 3, accumulate](c, n, a, b, k, j0, j1)
        else:
            _dots[dtype, 4, accumulate](c, n, a, b, k, j0, j1)

    var tasks = min(num_physical_cores(), n, n * k // PARALLEL_GRAIN)
    if tasks <= 1:
        columns(0, n)
        return
    var per_task = (n + tasks - 1) // tasks

    def task(t: Int) {imm columns, imm per_task, imm n}:
        var j0 = t * per_task
        if j0 < n:
            columns(j0, min(n, j0 + per_task))

    parallelize(task, tasks, tasks)
