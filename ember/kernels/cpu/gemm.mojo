# The blocked GEMM kernel is adapted from
# https://github.com/YichengDWu/matmul.mojo (Apache-2.0).

"""The blocked GEMM kernel (BLIS design).

A register-blocked micro kernel calculates C in `mr x nr` tiles over packed
blocks of A and B. Block sizes come from the cache sizes that the OS
reports. One parallel region calculates each product.
"""

from std.algorithm import vectorize
from std.memory import unsafe_stack_allocation
from std.memory.alloc import unsafe_alloc
from std.sys import (
    num_logical_cores,
    simd_width_of,
    size_of,
)
from std.sys.defines import get_defined_int
from ember.kernels.cpu.parallel import parallelize
from ember.tensor import Tensor, TensorLayout
from ember.tensor._pointer import DataPointer
from ember.kernels.cpu.intmath import _roundup
from ember.kernels.cpu.pack import (
    _pack_A,
    _pack_A_transposed,
    _pack_B,
    _pack_B_transposed,
)
from ember.kernels.cpu.schedule import (
    _choose_workers,
    _split_grid,
)
from ember.kernels.cpu.tuning import (
    cache_block_sizes,
    matmul_params,
)


@always_inline
def _matmul_impl[
    dtype: DType,
    //,
    mr: Int,
    nr: Int,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    accumulate: Bool = False,
    serial: Bool = False,
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype], mc: Int, kc: Int,):
    """Parallel blocked GEMM with a single parallel region.

    With `transpose_a`, `A` holds A^T ([K, M]); with `transpose_b`, `B` holds
    B^T ([N, K]). Both are read transposed while packing. With `accumulate`,
    the product is added to C; otherwise C is overwritten.

    C is split into 2D blocks, normally one per worker. Workers run the BLIS loop
    nest (pc -> ic -> macro kernel) on its block with private packing buffers,
    so there is one `parallelize` barrier per matmul. A few rows of A / columns
    of B are packed by more than one worker, which is cheap compared to the
    O(M*N*K) compute and far cheaper than per-K-block barriers.

    Large products use one worker per logical CPU, not per physical core.
    With one per core, the OS (or a hypervisor such as WSL2's) can place two
    workers on the same core while another sits idle, and every worker then
    waits for the slow pair; measured 25-80% faster at n >= 1024 on Zen 5.
    """
    var M = C.layout.shape[0]
    var N = C.layout.shape[1]
    var K = A.layout.shape[0] if transpose_a else A.layout.shape[1]
    if K == 0:
        comptime if accumulate:
            return  # C + 0 = C
        # Empty sum: no K-block runs, so write the zeros here.
        for i in range(M):
            for j in range(N):
                C.unsafe_ptr().unsafe_store(
                    i * C.layout.strides[0] + j * C.layout.strides[1], 0
                )
        return
    var workers = 1 if serial else _choose_workers(M, N, K, num_logical_cores())

    var grid = _split_grid(M, N, workers, mr, nr)
    var grid_rows = grid[0]
    var grid_cols = grid[1]
    # The grid can leave workers idle; do not wake them.
    workers = min(workers, grid_rows * grid_cols)
    # Whole panels per block, spread as evenly as the panel counts allow.
    var block_m = ((M + mr - 1) // mr + grid_rows - 1) // grid_rows * mr
    var block_n = ((N + nr - 1) // nr + grid_cols - 1) // grid_cols * nr

    # Hundreds of sequential FP32 panel additions can lose even identical
    # terms. Merge short groups into private FP64 totals, capping scratch
    # at 2 MiB per active worker even for a serial, very large output.
    comptime panel_limit = 32
    comptime group_size = 8
    comptime scratch_side = 512
    var wide = dtype == DType.float32 and K > panel_limit * kc
    if wide and block_m * block_n > scratch_side * scratch_side:
        block_m = min(block_m, scratch_side // mr * mr)
        block_n = min(block_n, scratch_side // nr * nr)
        grid_rows = (M + block_m - 1) // block_m
        grid_cols = (N + block_n - 1) // block_n

    def block(idx: Int) {imm}:
        var i0 = (idx // grid_cols) * block_m
        var j0 = (idx % grid_cols) * block_n
        if i0 >= M or j0 >= N:
            return
        var m = min(M - i0, block_m)
        var n = min(N - j0, block_n)

        # Reuse the packing allocation. Each FP64 total occupies two FP32
        # slots after the aligned end of A. The normal path needs no extra space.
        var capacity = _roundup(mc * kc, 16) if wide else mc * kc
        var Ac_buffer = unsafe_alloc[Scalar[dtype]](
            capacity + (2 * m * n if wide else 0), alignment=64
        )
        var totals = Ac_buffer.unsafe_offset(
            capacity if wide else 0
        ).unsafe_bitcast[Float64]()
        var stride = C.layout.strides[0]
        comptime if accumulate:
            if wide:
                for i in range(m):
                    for j in range(n):
                        totals.unsafe_store(
                            i * n + j,
                            Float64(
                                C._data.unsafe_load((i0 + i) * stride + j0 + j)
                            ),
                        )
        var group = 0
        var Bc_buffer = unsafe_alloc[Scalar[dtype]](
            kc * _roundup(n, nr), alignment=64
        )
        for pc in range(0, K, kc):
            var k = min(K - pc, kc)
            var Bc: Tensor[dtype]
            comptime if transpose_b:
                Bc = _pack_B_transposed[nr](
                    Bc_buffer, B._unsafe_slice(j0, pc, n, k)
                )
            else:
                Bc = _pack_B[nr](Bc_buffer, B._unsafe_slice(pc, j0, k, n))
            for ic in range(i0, i0 + m, mc):
                var mcur = min(i0 + m - ic, mc)
                var Ac: Tensor[dtype]
                comptime if transpose_a:
                    Ac = _pack_A_transposed[mr](
                        Ac_buffer, A._unsafe_slice(pc, ic, k, mcur)
                    )
                else:
                    Ac = _pack_A[mr](
                        Ac_buffer, A._unsafe_slice(ic, pc, mcur, k)
                    )
                var Cc = C._unsafe_slice(ic, j0, mcur, n)
                # On long reductions C holds only the current group.
                var add = group != 0 if wide else (accumulate or pc != 0)
                _macro_kernel[mr, nr](Cc, Ac, Bc, add)
            if wide:
                group += 1
                if group == group_size or pc + k == K:
                    for i in range(m):

                        def merge[width: Int](j: Int) {imm}:
                            var pos = (i0 + i) * stride + j0 + j
                            var total = C._data.unsafe_load[width=width](
                                pos
                            ).cast[DType.float64]()
                            if accumulate or pc >= group_size * kc:
                                total += totals.unsafe_load[width=width](
                                    i * n + j
                                )
                            if pc + k == K:
                                C._data.unsafe_store(pos, total.cast[dtype]())
                            else:
                                totals.unsafe_store(i * n + j, total)

                        vectorize[simd_width_of[DType.float64]()](n, merge)
                    group = 0
        Ac_buffer.unsafe_free()
        Bc_buffer.unsafe_free()

    if workers == 1:
        for idx in range(grid_rows * grid_cols):
            block(idx)
    else:
        parallelize(block, grid_rows * grid_cols, workers)


@always_inline
def _macro_kernel[
    dtype: DType,
    //,
    mr: Int,
    nr: Int,
](
    mut Cc: Tensor[dtype],
    Ac: Tensor[dtype],
    Bc: Tensor[dtype],
    accumulate: Bool,
):
    """Run the micro kernel over every (mr x nr) tile of `Cc`.

    Tiles are visited column-panel-major so many A panels stream against the
    same packed B panel, which stays hot in L1.
    """
    var rows = Cc.layout.shape[0]
    var cols = Cc.layout.shape[1]
    var kc = Ac.layout.shape[1]
    var c_stride = Cc.layout.strides[0]
    var row_tiles = (rows + mr - 1) // mr
    var col_tiles = (cols + nr - 1) // nr

    def tile(idx: Int) {imm}:
        var ir = (idx % row_tiles) * mr
        var jr = (idx // row_tiles) * nr
        var c_rows = min(rows - ir, mr)
        var c_cols = min(cols - jr, nr)
        # `Cc` is an argument, so it outlives the call: the untracked
        # pointer is safe here.
        var c_ptr = Cc._data.unsafe_offset(ir * c_stride + jr)
        var a_panel = Ac.unsafe_ptr().unsafe_offset(ir * kc)
        var b_panel = Bc.unsafe_ptr().unsafe_offset(jr * kc)
        var full = c_rows == mr and c_cols == nr
        if full and accumulate:
            _micro_kernel[mr, nr, False, True](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        elif full:
            _micro_kernel[mr, nr, False, False](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        elif accumulate:
            _micro_kernel[mr, nr, True, True](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        else:
            _micro_kernel[mr, nr, True, False](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )

    for idx in range(row_tiles * col_tiles):
        tile(idx)


@always_inline
def _micro_kernel[
    dtype: DType, //, mr: Int, nr: Int, padding: Bool, accumulate: Bool
](
    Cr_ptr: MutPointer[Scalar[dtype], _],
    c_stride: Int,
    c_rows: Int,
    c_cols: Int,
    a_panel: Pointer[Scalar[dtype], _],
    b_panel: Pointer[Scalar[dtype], _],
    k: Int,
):
    """C[c_rows, c_cols] (+)= A_panel[mr, k] @ B_panel[k, nr].

    `a_panel` is a packed row-major mr x k panel, `b_panel` a packed row-major
    k x nr panel; C is row-major with `c_stride`.
    With `accumulate` the product is added to C, otherwise it overwrites C
    (which is then never read, so it may be uninitialized). With `padding`,
    only the valid `c_rows x c_cols` part of the tile is read and written.

    The product is summed from zero and C added at the end, so a long K,
    which comes in blocks of `kc`, is a sum of block sums. Continuing from
    C, one sum over all of K, a float32 product of 65536 equal terms was
    off by 1.1e-4, and one of random terms by 36 times what a blocked sum
    loses.
    """
    comptime simd_width = simd_width_of[dtype]()
    comptime alignment = size_of[dtype]() * simd_width
    comptime assert nr % simd_width == 0, "nr must be a multiple of simd_width"

    var Ar_ptr = a_panel
    var Br_ptr = b_panel

    var br = Array[SIMD[dtype, simd_width], nr // simd_width](
        fill=SIMD[dtype, simd_width](0)
    )
    var cr_ptr = unsafe_stack_allocation[mr * nr, dtype, alignment=64]()

    comptime for i in range(mr):
        comptime for j in range(0, nr, simd_width):
            cr_ptr.unsafe_store(i * nr + j, SIMD[dtype, simd_width](0))

    # Rank-1 updates over the K dimension.
    for _ in range(k):
        comptime for j in range(0, nr, simd_width):
            br[j // simd_width] = Br_ptr.unsafe_load[
                width=simd_width, alignment=alignment
            ](j)

        comptime for i in range(mr):
            var ar = SIMD[dtype, simd_width](Ar_ptr.unsafe_load(i * k))
            comptime for j in range(0, nr, simd_width):
                var c = cr_ptr.unsafe_offset(i * nr + j)
                c.unsafe_store(
                    0,
                    ar.fma(
                        br[j // simd_width], c.unsafe_load[width=simd_width]()
                    ),
                )

        Ar_ptr = Ar_ptr.unsafe_offset(1)
        Br_ptr = Br_ptr.unsafe_offset(nr)

    # Write the sums to C, or add them to it.
    comptime if padding:
        comptime for i in range(mr):
            if i < c_rows:

                def store_row[width: Int](j: Int) {imm}:
                    var sums = cr_ptr.unsafe_load[width=width](i * nr + j)
                    comptime if accumulate:
                        sums += Cr_ptr.unsafe_load[width=width](
                            i * c_stride + j
                        )
                    Cr_ptr.unsafe_store(i * c_stride + j, sums)

                vectorize[simd_width](c_cols, store_row)
    else:
        comptime for i in range(mr):
            comptime for j in range(0, nr, simd_width):
                var sums = cr_ptr.unsafe_load[width=simd_width](i * nr + j)
                comptime if accumulate:
                    sums += Cr_ptr.unsafe_load[width=simd_width](
                        i * c_stride + j
                    )
                Cr_ptr.unsafe_store(i * c_stride + j, sums)


def _widen[dtype: DType](x: Tensor[dtype]) -> Tensor[DType.float32]:
    """A row-major float32 copy of a 2D tensor."""
    var r = Tensor[DType.float32]._allocate(TensorLayout(x.layout.shape))
    for i in range(x.layout.shape[0]):
        for j in range(x.layout.shape[1]):
            r.unsafe_ptr().unsafe_store(
                i * r.layout.strides[0] + j,
                x.unsafe_ptr()
                .unsafe_load(i * x.layout.strides[0] + j * x.layout.strides[1])
                .cast[DType.float32](),
            )
    return r^


def gemm[
    dtype: DType,
    //,
    m: Int,
    n: Int,
    k: Int,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    accumulate: Bool = False,
    serial: Bool = False,
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    """Blocked GEMM: C = op(A) @ op(B), or C += op(A) @ op(B).

    op(X) is X, or X^T if the matching `transpose_` parameter is set. Without
    `accumulate`, C is overwritten without being read, so it may be
    uninitialized. All three tensors are 2D with unit column stride, and
    their shapes fit; the callers in `ember.ops` check this.

    Parameters:
        dtype: The element type.
        m: A size hint for the rows of C; it caps the `mc` block size.
        n: A size hint for the columns of C (not used yet).
        k: A size hint for the inner dimension (not used yet).
        transpose_a: If True, `A` is given as A^T, shape [K, M].
        transpose_b: If True, `B` is given as B^T, shape [N, K].
        accumulate: If True, add the product to C instead of overwriting it.
        serial: If True, run on the calling thread, e.g. inside a task of
            an outer parallel loop.

    Args:
        C: The output, shape [M, N].
        A: The left operand, shape [M, K], or [K, M] with `transpose_a`.
        B: The right operand, shape [K, N], or [N, K] with `transpose_b`.
    """
    comptime if dtype.is_half_float():
        # 16-bit products run in float32, as on the GPU: widened copies of
        # the operands, the product, and C rounded back. Slow, but exact up
        # to the final rounding.
        var a32 = _widen(A)
        var b32 = _widen(B)
        var c32: Tensor[DType.float32]
        comptime if accumulate:
            c32 = _widen(C)
        else:
            c32 = Tensor[DType.float32]._allocate(TensorLayout(C.layout.shape))
        gemm[m, n, k, transpose_a, transpose_b, accumulate, serial](
            c32, a32, b32
        )
        for i in range(C.layout.shape[0]):
            for j in range(C.layout.shape[1]):
                C.unsafe_ptr().unsafe_store(
                    i * C.layout.strides[0] + j * C.layout.strides[1],
                    c32.unsafe_ptr()
                    .unsafe_load(i * c32.layout.strides[0] + j)
                    .cast[dtype](),
                )
        return
    comptime params = matmul_params[dtype]()
    comptime mr = params[0]
    comptime nr = params[1]
    var blocks = cache_block_sizes[dtype, mr, nr]()
    # Build-time overrides for experiments: -D EMBER_MC=... -D EMBER_KC=...
    comptime forced_mc = get_defined_int["EMBER_MC", 0]()
    comptime forced_kc = get_defined_int["EMBER_KC", 0]()
    var mc = forced_mc if forced_mc > 0 else blocks[0]
    var kc = forced_kc if forced_kc > 0 else blocks[1]
    _matmul_impl[mr, nr, transpose_a, transpose_b, accumulate, serial](
        C, A, B, _roundup(min(mc, m), mr), kc
    )
