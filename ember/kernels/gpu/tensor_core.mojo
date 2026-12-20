"""Matrix products on tensor cores, in TF32.

The kernel has the shape of `gemm.mojo`'s `cp.async` kernel: the same
`Operand` and `Output` types read A and B and write C, a ring of
`stages` shared tiles is filled with `cp.async` copies, and a split K is
added by `_add_partials` in a fixed order. Instead of each thread
multiplying a block of results with FMAs, each warp multiplies a
`wm` x `wn` part of the tile with `mma.sync.m16n8k8` instructions in TF32:
each input is rounded to nearest (`_tf32x`, which keeps NaN and infinity)
as its fragment is loaded, and the products are summed in
float32.

Fragments. One m16n8k8 instruction takes, per lane (`g = lane / 4`,
`q = lane % 4`), A at rows g and g + 8 and k q and q + 4, and B at k q and
q + 4 and column g; it returns C at rows g and g + 8 and columns 2q and
2q + 1. The shared layout depends on which axis of an operand is
contiguous in memory:

- k contiguous (A not transposed, B transposed): rows of `bk + 4`
  elements, copied 16 bytes at a time when rows allow it, and read with
  `ldmatrix`, which hands each lane exactly its A fragment (or B's for two
  n8 tiles) with no bank conflicts, as rows 4 elements longer than a
  multiple of 32 start 4 banks apart.
- k-major: rows of `outer + 8` elements, one per k. The order of the rows
  of a warp tile does not change the product as long as C is written in
  the same order, so lane g of an A fragment takes rows 2g and 2g + 1 (one
  8-byte load per k) and C's row 16 mi + g + 8h becomes 16 mi + 2g + h.
  Rows 8 elements longer than a multiple of 32 put k q and q + 1 8 banks
  apart, so the 8-byte loads of a warp do not conflict.

The accumulators are kept as scalars, copied into a vector only around
each `mma`: as vectors they took 3.5 times the moves and 50 more
registers.
"""

from std.collections import Array
from std.math import ceildiv
from std.memory import bitcast
from std.sys import inlined_assembly, size_of
from std.sys.info import _is_sm_9x_or_newer
from std.utils.static_tuple import StaticTuple

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    barrier,
    block_idx,
    thread_idx,
)
from max.gpu.compute.mma import ld_matrix, mma
from max.gpu.host import DeviceContext, FuncAttribute
from max.gpu.memory import (
    AddressSpace,
    async_copy,
    async_copy_commit_group,
    async_copy_wait_group,
    external_memory,
)

from ember.kernels.gpu.elementwise import GpuPointer
from ember.kernels.gpu.tuning import _policy
from ember.kernels.gpu.gemm import (
    Geometry,
    Operand,
    Output,
    PipeState,
    StridedOutput,
    _GROUP,
    _Global,
    _Shared,
    _add_partials,
    _affine_start,
    _issue_tile,
    _issue_whole,
)


struct MmaTiles(ImplicitlyCopyable):
    """A tile configuration of the tensor-core kernel: the block tile and
    each warp's part of it."""

    var bm: Int
    """Rows of C per block."""
    var bn: Int
    """Columns of C per block."""
    var bk: Int
    """Depth of one k step, a multiple of 8."""
    var wm: Int
    """Rows of C per warp, a multiple of 16."""
    var wn: Int
    """Columns of C per warp, a multiple of 8."""
    var stages: Int
    """Tiles of A and B in shared memory at once."""
    var min_blocks: Int
    """Blocks per SM to keep room for, as in `Tiles`."""

    def __init__(
        out self,
        bm: Int,
        bn: Int,
        bk: Int,
        wm: Int,
        wn: Int,
        stages: Int,
        min_blocks: Int,
    ):
        """Set every field.

        Args:
            bm: Rows of C per block.
            bn: Columns of C per block.
            bk: Depth of one k step.
            wm: Rows of C per warp.
            wn: Columns of C per warp.
            stages: Tiles in shared memory at once.
            min_blocks: Blocks per SM to keep room for.
        """
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.wm = wm
        self.wn = wn
        self.stages = stages
        self.min_blocks = min_blocks

    def threads(self) -> Int:
        """Threads per block.

        Returns:
            32 per warp tile.
        """
        return 32 * (self.bm // self.wm) * (self.bn // self.wn)


comptime MMA_LARGE = MmaTiles(128, 128, 16, 64, 32, 4, 1)
"""128 x 128 tiles, 8 warps of 64 x 32, 4 stages of k 16: for products
that give every multiprocessor a block. k 32 with 3 stages, as cuBLAS's
`s1688gemm_128x128_32x3`, needs more shared memory than a block may have
with padded rows; 64 x 64 warp tiles ran out of registers."""

comptime MMA_64 = MmaTiles(64, 64, 16, 32, 32, 4, 1)
"""64 x 64 tiles, 4 warps of 32 x 32."""

comptime MMA_64x32 = MmaTiles(64, 32, 16, 32, 16, 4, 1)
"""64 x 32 tiles, 4 warps of 32 x 16."""

comptime MMA_32x64 = MmaTiles(32, 64, 16, 16, 32, 4, 1)
"""32 x 64 tiles, 4 warps of 16 x 32."""

comptime MMA_32 = MmaTiles(32, 32, 16, 16, 16, 4, 1)
"""32 x 32 tiles, 4 warps of 16 x 16."""


comptime _SharedF32 = Pointer[
    Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED
]

comptime _KPAD = 8
"""Padding of a k-major tile's rows (`outer + _KPAD` long): with `outer` a
multiple of 32 they start 8 banks apart, so the fragment reads of lanes
t = 0..3 (k rows t) fall in different banks."""

comptime _RPAD = 4
"""Padding of a row-major tile's rows (`bk + _RPAD` long, `bk` a multiple
of 8): the 8 rows that one `ldmatrix` matrix reads then start 4 banks
apart, so its 8 x 16 bytes fall in all 32 banks."""


@always_inline
def _stage[X: Operand, outer: Int, bk: Int]() -> Int:
    """The floats of one stage of X's tiles: row-major (`outer` rows of
    `bk + _RPAD`) for a K_CONTIGUOUS, AFFINE operand, k-major (`bk` rows
    of `outer + _KPAD`) for the others: PIPELINED operands (convolutions'
    gathers) copy k-major tiles."""
    comptime if X.K_CONTIGUOUS and X.AFFINE:
        return outer * (bk + _RPAD)
    else:
        return bk * (outer + _KPAD)


def shared_bytes[
    A: Operand, B: Operand, tiles: MmaTiles, dtype: DType = DType.float32
]() -> Int:
    """The dynamic shared memory of a block of the tensor-core kernel.

    Parameters:
        A: How A is read.
        B: How B is read.
        tiles: The tile configuration.
        dtype: The element type of A and B.

    Returns:
        `tiles.stages` tiles of A and of B.
    """
    comptime if size_of[dtype]() == 2:
        comptime bk = _bk[dtype, tiles]()
        return (
            tiles.stages
            * (_stage16[A, tiles.bm, bk]() + _stage16[B, tiles.bn, bk]())
            * 2
        )
    return (
        tiles.stages
        * (_stage[A, tiles.bm, tiles.bk]() + _stage[B, tiles.bn, tiles.bk]())
        * size_of[DType.float32]()
    )


@always_inline
def _row_groups[outer_tile: Int, bk: Int, threads: Int]() -> Int:
    """Groups of 4 k each thread copies of a row-major tile."""
    comptime assert (
        outer_tile * bk // 4 % threads == 0
    ), "each thread copies whole groups of 4 k of the tile"
    comptime assert (
        threads % (bk // 4) == 0
    ), "threads: a multiple of the groups of 4 in a row"
    return outer_tile * bk // 4 // threads


@always_inline
def _row_place[bk: Int, threads: Int](t: Int, q: Int) -> Tuple[Int, Int]:
    """The row and first k of thread t's q-th group of 4 k in a row-major
    tile: consecutive threads read consecutive groups of a row, and a
    thread's groups lie `threads / (bk / 4)` rows apart."""
    comptime per_row = bk // 4
    return (t // per_row + q * (threads // per_row), 4 * (t % per_row))


@always_inline
def _row_start[
    X: Operand, outer_tile: Int, bk: Int, threads: Int
](g: Geometry, batch: Int, outer0: Int, k0: Int, outer_size: Int) -> Tuple[
    SIMD[DType.int64, _row_groups[outer_tile, bk, threads]()],
    SIMD[DType.int32, _row_groups[outer_tile, bk, threads]()],
]:
    """For an AFFINE, K_CONTIGUOUS operand: where this thread's groups of
    the tile at `k0` start, and how many bytes they copy. A row outside
    the matrix takes the offset of the last row inside it and copies 0
    bytes, so every read stays inside the matrix."""
    comptime L = _row_groups[outer_tile, bk, threads]()
    var t = Int(thread_idx.x)
    var offs = SIMD[DType.int64, L](0)
    var sizes = SIMD[DType.int32, L](0)
    comptime for q in range(L):
        var place = _row_place[bk, threads](t, q)
        var o = outer0 + place[0]
        var inside = o < outer_size
        if not inside:
            o = outer_size - 1
        var v = X.offsets[1](
            g, X.cursor(g, batch, o), o, k0 + place[1], outer_size, 1 << 62
        )
        offs[q] = v[0]
        sizes[q] = Int32(16) if inside else Int32(0)
    return (offs, sizes)


@always_inline
def _row_issue[
    X: Operand, outer_tile: Int, bk: Int, threads: Int
](
    p: _Global[DType.float32],
    offs: SIMD[DType.int64, _row_groups[outer_tile, bk, threads]()],
    sizes: SIMD[DType.int32, _row_groups[outer_tile, bk, threads]()],
    s: _SharedF32,
):
    """Start copying this thread's groups of a whole row-major tile, from
    `_row_start`'s offsets (moved along k): one 16-byte copy each if
    `X.RUNS`, otherwise 4 of 4 bytes."""
    comptime row = bk + _RPAD
    var t = Int(thread_idx.x)
    comptime for q in range(_row_groups[outer_tile, bk, threads]()):
        var place = _row_place[bk, threads](t, q)
        var dst = s.unsafe_offset(place[0] * row + place[1])
        comptime if X.RUNS:
            async_copy[16, fill=Float32(0)](
                p.unsafe_offset(Int(offs[q])), dst, src_size=sizes[q]
            )
        else:
            comptime for i in range(4):
                async_copy[4, fill=Float32(0)](
                    p.unsafe_offset(Int(offs[q]) + i),
                    dst.unsafe_offset(i),
                    src_size=sizes[q] // 4,
                )


@always_inline
def _row_issue_tile[
    X: Operand, outer_tile: Int, bk: Int, threads: Int
](
    p: _Global[DType.float32],
    g: Geometry,
    batch: Int,
    outer0: Int,
    k0: Int,
    outer_size: Int,
    depth: Int,
    s: _SharedF32,
):
    """Start copying this thread's groups of a row-major tile that may end
    inside a group: elements outside the matrix or past `depth` are 0."""
    comptime row = bk + _RPAD
    var t = Int(thread_idx.x)
    comptime for q in range(_row_groups[outer_tile, bk, threads]()):
        var place = _row_place[bk, threads](t, q)
        var o = outer0 + place[0]
        var offs = X.offsets[4](
            g, X.cursor(g, batch, o), o, k0 + place[1], outer_size, depth
        )
        var dst = s.unsafe_offset(place[0] * row + place[1])
        comptime if X.RUNS:
            var count = 0
            comptime for i in range(4):
                if offs[i] >= 0:
                    count += 1
            async_copy[16, fill=Float32(0)](
                p.unsafe_offset(Int(offs[0]) if count > 0 else 0),
                dst,
                src_size=Int32(4 * count),
            )
        else:
            comptime for i in range(4):
                var ok = offs[i] >= 0
                async_copy[4, fill=Float32(0)](
                    p.unsafe_offset(Int(offs[i]) if ok else 0),
                    dst.unsafe_offset(i),
                    src_size=Int32(4) if ok else Int32(0),
                )


@always_inline
def _tf32x[w: Int](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`v` rounded to TF32, to nearest; the instruction itself would drop
    the low 13 bits, which makes every product a little smaller in
    magnitude. Both conversions keep infinities and NaNs.

    From sm_90 on, `cvt.rn` (ties to even) is one instruction (`F2FP`), as
    in cuBLAS's kernels; `cvt.rna` (ties away from zero), the only rounding
    before sm_90, takes 4 there (a compare, an add, a mask, and a select of
    the infinities), which made a 64 x 64 tile issue 1.75 times cuBLAS's
    instructions. Adding half of the last TF32 place to the bits and letting
    the instruction truncate turns the GPU's NaNs (full mantissa) into 0.
    """
    comptime cvt = (
        "cvt.rn.tf32.f32 $0, $1;" if _is_sm_9x_or_newer() else (
            "cvt.rna.tf32.f32 $0, $1;"
        )
    )
    var r = SIMD[DType.uint32, w](0)
    comptime for i in range(w):
        r[i] = inlined_assembly[
            cvt,
            UInt32,
            constraints="=r,f",
            has_side_effect=False,
        ](v[i])
    return bitcast[DType.float32, w](r)


@always_inline
def _lane_a[A: Operand, BM: Int, BK: Int](lane: Int, wm0: Int) -> Int:
    """This lane's first element of A in a stage. Row-major: the row and k
    group whose address this lane gives `ldmatrix` (lanes 8j to 8j + 7
    give the rows of matrix j: rows 0-7 and 8-15 at k 0-3, then at k 4-7).
    K-major: k row t, rows 2g and 2g + 1, which hold the fragment's rows g
    and g + 8 (see `_gemm_mma_kernel`)."""
    comptime if A.K_CONTIGUOUS and A.AFFINE:
        var j = lane // 8
        return (wm0 + lane % 8 + 8 * (j % 2)) * (BK + _RPAD) + 4 * (j // 2)
    else:
        return (lane % 4) * (BM + _KPAD) + wm0 + 2 * (lane // 4)


@always_inline
def _lane_b[B: Operand, BN: Int, BK: Int](lane: Int, wn0: Int) -> Int:
    """This lane's first element of B in a stage. Row-major: as `_lane_a`,
    for 2 n8 tiles at once (matrices: columns 0-7 at k 0-3 and 4-7, then
    columns 8-15). K-major: k row t, column g."""
    comptime if B.K_CONTIGUOUS and B.AFFINE:
        var j = lane // 8
        return (wn0 + lane % 8 + 8 * (j // 2)) * (BK + _RPAD) + 4 * (j % 2)
    else:
        return (lane % 4) * (BN + _KPAD) + wn0 + lane // 4


@always_inline
def _load_a[
    A: Operand, MI: Int, BM: Int, BK: Int, kb: Int
](pa: _SharedF32) -> Array[SIMD[DType.float32, 4], MI]:
    """This lane's A fragments of k step `kb`, rounded to TF32."""
    var fa = Array[SIMD[DType.float32, 4], MI](fill=0)
    comptime for mi in range(MI):
        comptime if A.K_CONTIGUOUS and A.AFFINE:
            comptime R = BK + _RPAD
            fa[mi] = _tf32x[4](ld_matrix[4](pa.unsafe_offset(16 * mi * R + kb)))
        else:
            # Rows g and g + 8 lie next to each other, so each k row is
            # one 8-byte load into the register pair the instruction takes.
            comptime R = BM + _KPAD
            var lo = pa.unsafe_load[width=2, alignment=8](kb * R + 16 * mi)
            var hi = pa.unsafe_load[width=2, alignment=8](
                (kb + 4) * R + 16 * mi
            )
            fa[mi] = _tf32x[4](lo.join(hi))
    return fa^


@always_inline
def _load_b[
    B: Operand, NI: Int, BN: Int, BK: Int, kb: Int
](pb: _SharedF32) -> Array[SIMD[DType.float32, 2], NI]:
    """This lane's B fragments of k step `kb`, rounded to TF32."""
    var fb = Array[SIMD[DType.float32, 2], NI](fill=0)
    comptime if B.K_CONTIGUOUS and B.AFFINE:
        comptime R = BK + _RPAD
        comptime assert NI % 2 == 0, "pairs of n8 tiles"
        comptime for p in range(NI // 2):
            var v = _tf32x[4](ld_matrix[4](pb.unsafe_offset(16 * p * R + kb)))
            fb[2 * p] = SIMD[DType.float32, 2](v[0], v[1])
            fb[2 * p + 1] = SIMD[DType.float32, 2](v[2], v[3])
    else:
        comptime R = BN + _KPAD
        comptime for ni in range(NI):
            fb[ni] = _tf32x[2](
                SIMD[DType.float32, 2](
                    pb.unsafe_load(kb * R + 8 * ni),
                    pb.unsafe_load((kb + 4) * R + 8 * ni),
                )
            )
    return fb^


@always_inline
def _mma_step[
    MI: Int, NI: Int
](
    fa: Array[SIMD[DType.float32, 4], MI],
    fb: Array[SIMD[DType.float32, 2], NI],
    mut acc: Array[Array[Float32, 4], MI * NI],
):
    """The MI x NI instructions of one k step of 8."""
    comptime for mi in range(MI):
        comptime for ni in range(NI):
            # Scalars, not one vector, between the instructions: as in
            # gemm.mojo, LLVM otherwise moves the vectors' halves between
            # registers at every turn of the loop.
            ref x = acc[mi * NI + ni]
            var c = SIMD[DType.float32, 4](x[0], x[1], x[2], x[3])
            var d = c
            mma(d, fa[mi], fb[ni], c)
            x[0] = d[0]
            x[1] = d[1]
            x[2] = d[2]
            x[3] = d[3]


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(tiles.threads() * tiles.min_blocks)
    )
)
def _gemm_mma_kernel[
    A: Operand,
    B: Operand,
    C: Output,
    tiles: MmaTiles,
    accumulate: Bool,
](
    c: GpuPointer[DType.float32],
    a: GpuPointer[DType.float32],
    b: GpuPointer[DType.float32],
    ga: Geometry,
    gb: Geometry,
    gc: Geometry,
    m: Int64,
    n: Int64,
    k: Int64,
    splits: Int64,
    k_chunk: Int64,
):
    """The product of float32 operands on tensor cores in TF32, with a
    `tiles.stages`-deep pipeline of `cp.async` copies."""
    comptime dtype = DType.float32
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime BK = tiles.bk
    comptime WM = tiles.wm
    comptime WN = tiles.wn
    comptime MI = WM // 16
    comptime NI = WN // 8
    comptime WARPS_N = BN // WN
    comptime THREADS = tiles.threads()
    comptime S = tiles.stages
    comptime SA = _stage[A, BM, BK]()
    comptime SB = _stage[B, BN, BK]()
    comptime assert (A.AFFINE or A.PIPELINED) and (
        B.AFFINE or B.PIPELINED
    ), "operands that move by a step or copy whole tiles themselves"
    comptime assert S >= 2, "at least two stages"
    comptime assert BK % 8 == 0, "bk: a multiple of 8"
    comptime assert WM % 16 == 0 and WN % 16 == 0, "whole m16 and n16 tiles"
    comptime assert (
        BM % 32 == 0 and BN % 32 == 0
    ), "bm and bn: multiples of 32, for conflict-free fragment reads"

    var M = Int(m)
    var N = Int(n)
    # Dynamic shared memory: S stages of A, then S of B.
    var As = external_memory[
        Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
    ]()
    var Bs = As.unsafe_offset(S * SA)
    var ag = a.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var bg = b.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var g = lane // 4
    var q = lane % 4
    var wm0 = (warp // WARPS_N) * WM
    var wn0 = (warp % WARPS_N) * WN

    var tiles_n = ceildiv(N, BN)
    var tiles_m = ceildiv(M, BM)
    var bid = Int(block_idx.x)
    var first = bid // (_GROUP * tiles_n) * _GROUP
    var group_rows = min(tiles_m - first, _GROUP)
    var in_group = bid % (_GROUP * tiles_n)
    var row0 = (first + in_group % group_rows) * BM
    var col0 = (in_group // group_rows) * BN

    var z = Int(block_idx.z)
    var batch = z // Int(splits)
    var k_begin = (z % Int(splits)) * Int(k_chunk)
    var k_end = min(Int(k), k_begin + Int(k_chunk))

    var acc = Array[Array[Float32, 4], MI * NI](fill=Array[Float32, 4](fill=0))
    var lane_a = _lane_a[A, BM, BK](lane, wm0)
    var lane_b = _lane_b[B, BN, BK](lane, wn0)
    if k_begin < k_end:
        # Whole tiles, then the rest of the chunk as a last, partial tile,
        # which takes the next stage in the ring like a whole one.
        var n_full = (k_end - k_begin) // BK
        var k_tail = k_begin + n_full * BK
        var n_tiles = n_full + (1 if k_tail < k_end else 0)
        # Copy state: per group for a row-major tile, one offset and the
        # distance between copies for a k-major one.
        comptime LA = BM * BK // THREADS
        comptime LB = BN * BK // THREADS
        comptime GA = (
            _row_groups[BM, BK, THREADS]() if A.K_CONTIGUOUS and A.AFFINE else 1
        )
        comptime GB = (
            _row_groups[BN, BK, THREADS]() if B.K_CONTIGUOUS and B.AFFINE else 1
        )
        var oa = SIMD[DType.int64, LA](0)
        var apart_a = 0
        var size_a = SIMD[DType.int32, LA](0)
        var ra = SIMD[DType.int64, GA](0)
        var rsa = SIMD[DType.int32, GA](0)
        comptime if A.K_CONTIGUOUS and A.AFFINE:
            var r = _row_start[A, BM, BK, THREADS](ga, batch, row0, k_begin, M)
            ra = rebind[SIMD[DType.int64, GA]](r[0])
            rsa = rebind[SIMD[DType.int32, GA]](r[1])
        elif A.AFFINE:
            var r = _affine_start[A, BM, BK, THREADS, size_of[dtype]()](
                ga, batch, row0, k_begin, M
            )
            oa = r[0]
            apart_a = r[1]
            size_a = r[2]
        var sta = PipeState(0)
        comptime if A.PIPELINED:
            sta = A.start[BM, BK, THREADS](ga, batch, row0, M)
        var ob = SIMD[DType.int64, LB](0)
        var apart_b = 0
        var size_b = SIMD[DType.int32, LB](0)
        var rb = SIMD[DType.int64, GB](0)
        var rsb = SIMD[DType.int32, GB](0)
        comptime if B.K_CONTIGUOUS and B.AFFINE:
            var r = _row_start[B, BN, BK, THREADS](gb, batch, col0, k_begin, N)
            rb = rebind[SIMD[DType.int64, GB]](r[0])
            rsb = rebind[SIMD[DType.int32, GB]](r[1])
        elif B.AFFINE:
            var r = _affine_start[B, BN, BK, THREADS, size_of[dtype]()](
                gb, batch, col0, k_begin, N
            )
            ob = r[0]
            apart_b = r[1]
            size_b = r[2]
        var stb = PipeState(0)
        comptime if B.PIPELINED:
            stb = B.start[BN, BK, THREADS](gb, batch, col0, N)
        var step_a = Int64(BK * A.k_step(ga))
        var step_b = Int64(BK * B.k_step(gb))

        @always_inline
        def issue(i: Int) {imm, mut ra, mut rb, mut oa, mut ob}:
            """Start the copies of tile i into its stage, if it exists. Tiles
            are issued in order, so the offsets move one tile per call."""
            var st = i % S
            var sa = As.unsafe_offset(st * SA)
            var sb = Bs.unsafe_offset(st * SB)
            if i < n_full:
                comptime if A.K_CONTIGUOUS and A.AFFINE:
                    _row_issue[A, BM, BK, THREADS](
                        ag,
                        rebind[
                            SIMD[DType.int64, _row_groups[BM, BK, THREADS]()]
                        ](ra),
                        rebind[
                            SIMD[DType.int32, _row_groups[BM, BK, THREADS]()]
                        ](rsa),
                        sa,
                    )
                    ra += step_a
                else:
                    _issue_whole[dtype, A, BM, BK, THREADS, _KPAD](
                        ag,
                        ga,
                        oa,
                        apart_a,
                        size_a,
                        step_a,
                        sta,
                        k_begin + i * BK,
                        sa,
                    )
                comptime if B.K_CONTIGUOUS and B.AFFINE:
                    _row_issue[B, BN, BK, THREADS](
                        bg,
                        rebind[
                            SIMD[DType.int64, _row_groups[BN, BK, THREADS]()]
                        ](rb),
                        rebind[
                            SIMD[DType.int32, _row_groups[BN, BK, THREADS]()]
                        ](rsb),
                        sb,
                    )
                    rb += step_b
                else:
                    _issue_whole[dtype, B, BN, BK, THREADS, _KPAD](
                        bg,
                        gb,
                        ob,
                        apart_b,
                        size_b,
                        step_b,
                        stb,
                        k_begin + i * BK,
                        sb,
                    )
            elif i < n_tiles:
                comptime if A.K_CONTIGUOUS and A.AFFINE:
                    _row_issue_tile[A, BM, BK, THREADS](
                        ag, ga, batch, row0, k_tail, M, k_end, sa
                    )
                else:
                    _issue_tile[dtype, A, BM, BK, THREADS, _KPAD](
                        ag, ga, batch, row0, k_tail, M, k_end, sa
                    )
                comptime if B.K_CONTIGUOUS and B.AFFINE:
                    _row_issue_tile[B, BN, BK, THREADS](
                        bg, gb, batch, col0, k_tail, N, k_end, sb
                    )
                else:
                    _issue_tile[dtype, B, BN, BK, THREADS, _KPAD](
                        bg, gb, batch, col0, k_tail, N, k_end, sb
                    )

        # One commit group per tile, empty ones too, so that "all but the
        # newest S - 2 groups done" means "tile j + 1 done".
        comptime for s in range(S - 1):
            issue(s)
            async_copy_commit_group()

        # CUTLASS's order: the copies of tile j + S - 1 start at the first
        # k step of tile j, into the stage tile j - 1 left; every k step
        # loads the fragments of the next one before its instructions run,
        # and at the last k step the block waits for tile j + 1 and loads
        # its first fragments, so the instructions never wait on a barrier
        # or a fresh shared load.
        async_copy_wait_group(Int32(S - 2))
        barrier()
        var pa = As.unsafe_offset(lane_a)
        var pb = Bs.unsafe_offset(lane_b)
        var fa = _load_a[A, MI, BM, BK, 0](pa)
        var fb = _load_b[B, NI, BN, BK, 0](pb)
        for j in range(n_tiles):
            comptime for kb in range(0, BK, 8):
                comptime if kb == 0:
                    issue(j + S - 1)
                    async_copy_commit_group()
                var na: Array[SIMD[DType.float32, 4], MI]
                var nb: Array[SIMD[DType.float32, 2], NI]
                comptime if kb == BK - 8:
                    # After the last tile this reads a stage that holds
                    # nothing useful, harmlessly.
                    async_copy_wait_group(Int32(S - 2))
                    barrier()
                    var stage = (j + 1) % S
                    pa = As.unsafe_offset(stage * SA + lane_a)
                    pb = Bs.unsafe_offset(stage * SB + lane_b)
                    na = _load_a[A, MI, BM, BK, 0](pa)
                    nb = _load_b[B, NI, BN, BK, 0](pb)
                else:
                    na = _load_a[A, MI, BM, BK, kb + 8](pa)
                    nb = _load_b[B, NI, BN, BK, kb + 8](pb)
                _mma_step[MI, NI](fa, fb, acc)
                fa = na^
                fb = nb^

    # Row h of m16 tile mi (h = 0: g, 1: g + 8) is row 16 mi + g + 8h of
    # the warp tile, or 16 mi + 2g + h if A is k-major; columns 2q and
    # 2q + 1 of n8 tile ni are columns 8 ni + 2q and 8 ni + 2q + 1.
    comptime for mi in range(MI):
        comptime for h in range(2):
            var r: Int
            comptime if A.K_CONTIGUOUS and A.AFFINE:
                r = row0 + wm0 + 16 * mi + g + 8 * h
            else:
                r = row0 + wm0 + 16 * mi + 2 * g + h
            if r < M:
                comptime for ni in range(NI):
                    ref v = acc[mi * NI + ni]
                    C.store[dtype, dtype, 2, accumulate](
                        c,
                        gc,
                        z,
                        r,
                        col0 + wn0 + 8 * ni + 2 * q,
                        SIMD[dtype, 2](v[2 * h], v[2 * h + 1]),
                        M,
                        N,
                    )


# ===----------------------------------------------------------------------=== #
# bfloat16
# ===----------------------------------------------------------------------=== #


@always_inline
def _swz[row_elems: Int](row: Int, chunk: Int) -> Int:
    """The element offset of 16-byte chunk `chunk` of row `row` in a 16-bit
    tile with rows `row_elems` long and no padding.

    The chunks of a row are permuted by XOR with bits of the row, so that
    the 8 rows that one `ldmatrix` matrix reads (8 consecutive rows, one
    chunk column) fall in all 32 banks: with 8 or more chunks per row the
    low 3 bits of the row, with 4 (64-byte rows, two to a 128-byte line)
    bits 1 and 2. Without padding, 6 stages of 64 x 64 tiles take 48 KB, and
    two blocks fit on a multiprocessor, as in cuBLAS; padded rows took 60 KB.
    Moving 16 rows (or a multiple of 16) keeps the permutation."""
    comptime cpr = row_elems // 8
    comptime assert cpr >= 4, "rows of at least 4 chunks"
    comptime if cpr >= 8:
        return row * row_elems + 8 * (chunk ^ (row & 7))
    else:
        return row * row_elems + 8 * (chunk ^ ((row >> 1) & 3))


@always_inline
def _bk[dtype: DType, tiles: MmaTiles]() -> Int:
    """The depth of a k step of `tiles` for `dtype`: `bk` counts float32
    elements, so a 16-bit tile goes twice as deep in the same bytes."""
    return tiles.bk * 4 // size_of[dtype]()


@always_inline
def _stage16[X: Operand, outer: Int, bk: Int]() -> Int:
    """The elements of one stage of X's 16-bit tiles: `outer` rows of `bk`
    if k is contiguous, else `bk` rows of `outer`, swizzled (`_swz`)."""
    return outer * bk


@always_inline
def _groups16[outer: Int, bk: Int, threads: Int]() -> Int:
    """The 16-byte groups of 8 elements that each thread copies of a tile."""
    comptime assert (
        outer * bk // 8 % threads == 0
    ), "each thread copies whole groups of 8 of the tile"
    return outer * bk // 8 // threads


@always_inline
def _place16[
    X: Operand, outer: Int, bk: Int, threads: Int
](t: Int, q: Int) -> Tuple[Int, Int, Int]:
    """The `outer` index, the k and the shared offset of thread t's q-th
    group: consecutive threads take consecutive groups along the contiguous
    axis, so a warp reads whole lines."""
    var idx = t + q * threads
    comptime if X.K_CONTIGUOUS:
        comptime per_row = bk // 8
        var o = idx // per_row
        var c = idx % per_row
        return (o, 8 * c, _swz[bk](o, c))
    else:
        comptime per_row = outer // 8
        var kk = idx // per_row
        var c = idx % per_row
        return (8 * c, kk, _swz[outer](kk, c))


@always_inline
def _start16[
    X: Operand, outer: Int, bk: Int, threads: Int
](g: Geometry, batch: Int, outer0: Int, k0: Int, outer_size: Int) -> Tuple[
    SIMD[DType.int64, _groups16[outer, bk, threads]()],
    SIMD[DType.int32, _groups16[outer, bk, threads]()],
]:
    """Where this thread's groups of the tile at `k0` start, and how many
    bytes each copies (0 to 16). A group outside the matrix reads at the
    last row (or group) inside it and copies nothing, so every address
    stays inside the matrix. For paired loads, clip the last group of
    a k-major operand here and a k-contiguous one in `_issue16_tail`."""
    comptime L = _groups16[outer, bk, threads]()
    var t = Int(thread_idx.x)
    var offs = SIMD[DType.int64, L](0)
    var sizes = SIMD[DType.int32, L](0)
    comptime for q in range(L):
        var place = _place16[X, outer, bk, threads](t, q)
        var o = outer0 + place[0]
        var inside = o < outer_size
        if not inside:
            o = outer_size - 1
            comptime if not X.K_CONTIGUOUS:
                o = o // 8 * 8
        var v = X.offsets[1](
            g, X.cursor(g, batch, o), o, k0 + place[1], outer_size, 1 << 62
        )
        offs[q] = v[0]
        sizes[q] = Int32(16) if inside else Int32(0)
        comptime if not X.RUNS and not X.K_CONTIGUOUS:
            if inside:
                sizes[q] = Int32(2 * min(8, outer_size - o))
    return (offs, sizes)


@always_inline
def _copy16[
    dtype: DType, runs: Bool
](p: _Global[dtype], off: Int, s: _Shared[dtype], size: Int32):
    """Zero-fill a group of eight. Each valid pair starts on four bytes."""
    comptime if runs:
        async_copy[16, fill=Scalar[dtype](0)](
            p.unsafe_offset(off if size > 0 else 0), s, src_size=size
        )
    else:
        comptime for j in range(4):
            var valid = size >= Int32(4 * (j + 1))
            async_copy[4, fill=Scalar[dtype](0)](
                p.unsafe_offset(off + 2 * j if valid else 0),
                s.unsafe_offset(2 * j),
                src_size=Int32(4) if valid else Int32(0),
            )


@always_inline
def _issue16[
    dtype: DType, X: Operand, outer: Int, bk: Int, threads: Int
](
    p: _Global[dtype],
    offs: SIMD[DType.int64, _groups16[outer, bk, threads]()],
    sizes: SIMD[DType.int32, _groups16[outer, bk, threads]()],
    s: _Shared[dtype],
):
    """Start this thread's 16-byte copies of a whole tile from the running
    offsets."""
    var t = Int(thread_idx.x)
    comptime for q in range(_groups16[outer, bk, threads]()):
        var place = _place16[X, outer, bk, threads](t, q)
        _copy16[dtype, X.RUNS](
            p, Int(offs[q]), s.unsafe_offset(place[2]), sizes[q]
        )


@always_inline
def _issue16_tail[
    dtype: DType, X: Operand, outer: Int, bk: Int, threads: Int
](
    p: _Global[dtype],
    offs: SIMD[DType.int64, _groups16[outer, bk, threads]()],
    sizes: SIMD[DType.int32, _groups16[outer, bk, threads]()],
    s: _Shared[dtype],
    k0: Int,
    k_end: Int,
):
    """Copy the last tile, filling positions from `k_end` on with zero."""
    var t = Int(thread_idx.x)
    comptime for q in range(_groups16[outer, bk, threads]()):
        var place = _place16[X, outer, bk, threads](t, q)
        var size = sizes[q] if k0 + place[1] < k_end else Int32(0)
        comptime if X.K_CONTIGUOUS and not X.RUNS:
            size = min(size, Int32(2 * max(0, k_end - k0 - place[1])))
        _copy16[dtype, X.RUNS](p, Int(offs[q]), s.unsafe_offset(place[2]), size)


@always_inline
def _lanes16[
    X: Operand, outer: Int, BK: Int, count: Int, a: Bool
](lane: Int, w0: Int) -> Array[Int, count]:
    """This lane's `ldmatrix` addresses in a stage of X, for the fragments
    of the warp tile at `w0`: per k step of 16 if k is contiguous (moving
    16 rows of the tile adds `16 * BK`), otherwise per m16 (A) or pair of
    n8 tiles (B) (moving 16 k adds `16 * outer`).

    Lanes 8j to 8j + 7 address the rows of matrix j. For A it holds rows
    0-7 (j even) or 8-15 of k 0-7 (j < 2) or 8-15; for B, columns 0-7
    (j < 2) or 8-15 of k 0-7 (j even) or 8-15. Rows of a k-major tile are
    k, read transposed."""
    var j = lane // 8
    var r = lane % 8
    # Which 8 of the 16 rows (outer) and which 8 of the 16 k.
    var o8 = j % 2 if a else j // 2
    var k8 = j // 2 if a else j % 2
    var offs = Array[Int, count](fill=0)
    comptime for i in range(count):
        comptime if X.K_CONTIGUOUS:
            offs[i] = _swz[BK](w0 + r + 8 * o8, 2 * i + k8)
        else:
            offs[i] = _swz[outer](r + 8 * k8, (w0 + 16 * i) // 8 + o8)
    return offs^


@always_inline
def _load16_a[
    dtype: DType, A: Operand, MI: Int, BM: Int, BK: Int, step: Int, LA: Int
](st: _Shared[dtype], la: Array[Int, LA]) -> Array[SIMD[dtype, 8], MI]:
    """This lane's A fragments of k step `step` (of 16) in the stage at
    `st`."""
    var fa = Array[SIMD[dtype, 8], MI](fill=0)
    comptime for mi in range(MI):
        comptime if A.K_CONTIGUOUS:
            fa[mi] = ld_matrix[8](st.unsafe_offset(la[step] + 16 * mi * BK))
        else:
            fa[mi] = ld_matrix[8, transpose=True](
                st.unsafe_offset(la[mi] + 16 * step * BM)
            )
    return fa^


@always_inline
def _load16_b[
    dtype: DType, B: Operand, NI: Int, BN: Int, BK: Int, step: Int, LB: Int
](st: _Shared[dtype], lb: Array[Int, LB]) -> Array[SIMD[dtype, 4], NI]:
    """This lane's B fragments of k step `step`, two n8 tiles per load."""
    comptime assert NI % 2 == 0, "pairs of n8 tiles"
    var fb = Array[SIMD[dtype, 4], NI](fill=0)
    comptime for p in range(NI // 2):
        var v: SIMD[dtype, 8]
        comptime if B.K_CONTIGUOUS:
            v = ld_matrix[8](st.unsafe_offset(lb[step] + 16 * p * BK))
        else:
            v = ld_matrix[8, transpose=True](
                st.unsafe_offset(lb[p] + 16 * step * BN)
            )
        fb[2 * p] = v.slice[4, offset=0]()
        fb[2 * p + 1] = v.slice[4, offset=4]()
    return fb^


@always_inline
def _mma16_step[
    dtype: DType, MI: Int, NI: Int
](
    fa: Array[SIMD[dtype, 8], MI],
    fb: Array[SIMD[dtype, 4], NI],
    mut acc: Array[Array[Float32, 4], MI * NI],
):
    """The MI x NI instructions of one k step of 16."""
    comptime for mi in range(MI):
        comptime for ni in range(NI):
            ref x = acc[mi * NI + ni]
            var c = SIMD[DType.float32, 4](x[0], x[1], x[2], x[3])
            var d = c
            mma(d, fa[mi], fb[ni], c)
            x[0] = d[0]
            x[1] = d[1]
            x[2] = d[2]
            x[3] = d[3]


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(tiles.threads() * tiles.min_blocks)
    )
)
def _gemm_mma16_kernel[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: MmaTiles,
    accumulate: Bool,
    cdtype: DType,
](
    c: GpuPointer[cdtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    ga: Geometry,
    gb: Geometry,
    gc: Geometry,
    m: Int64,
    n: Int64,
    k: Int64,
    splits: Int64,
    k_chunk: Int64,
):
    """The product of 16-bit operands on tensor cores
    (`mma.sync.m16n8k16`, float32 sums), with the pipeline of
    `_gemm_mma_kernel`. Both operands are AFFINE with at least 4-byte runs, copied
    in groups of 8 along their contiguous axis into swizzled tiles
    (`_swz`); every fragment comes from `ldmatrix`, transposed for a
    k-major tile, so C's rows keep their order."""
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime BK = _bk[dtype, tiles]()
    comptime WM = tiles.wm
    comptime WN = tiles.wn
    comptime MI = WM // 16
    comptime NI = WN // 8
    comptime WARPS_N = BN // WN
    comptime THREADS = tiles.threads()
    comptime S = tiles.stages
    comptime SA = _stage16[A, BM, BK]()
    comptime SB = _stage16[B, BN, BK]()
    comptime LA = _groups16[BM, BK, THREADS]()
    comptime LB = _groups16[BN, BK, THREADS]()
    comptime assert size_of[dtype]() == 2, "16-bit elements"
    comptime assert A.AFFINE and B.AFFINE, "operands that move by a step"
    comptime assert B.RUNS, "B requires 16-byte aligned runs of 8"
    comptime assert S >= 2, "at least two stages"
    comptime assert BK % 16 == 0, "bk: a multiple of 16"
    comptime assert WM % 16 == 0 and WN % 16 == 0, "whole m16 and n16 tiles"

    var M = Int(m)
    var N = Int(n)
    var As = external_memory[
        Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
    ]()
    var Bs = As.unsafe_offset(S * SA)
    var ag = a.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var bg = b.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var g = lane // 4
    var q = lane % 4
    var wm0 = (warp // WARPS_N) * WM
    var wn0 = (warp % WARPS_N) * WN

    var tiles_n = ceildiv(N, BN)
    var tiles_m = ceildiv(M, BM)
    var bid = Int(block_idx.x)
    var first = bid // (_GROUP * tiles_n) * _GROUP
    var group_rows = min(tiles_m - first, _GROUP)
    var in_group = bid % (_GROUP * tiles_n)
    var row0 = (first + in_group % group_rows) * BM
    var col0 = (in_group // group_rows) * BN

    var z = Int(block_idx.z)
    var batch = z // Int(splits)
    var k_begin = (z % Int(splits)) * Int(k_chunk)
    var k_end = min(Int(k), k_begin + Int(k_chunk))

    var acc = Array[Array[Float32, 4], MI * NI](fill=Array[Float32, 4](fill=0))
    if k_begin < k_end:
        var n_full = (k_end - k_begin) // BK
        var n_tiles = ceildiv(k_end - k_begin, BK)
        var ra = _start16[A, BM, BK, THREADS](ga, batch, row0, k_begin, M)
        var oa = ra[0]
        var rb = _start16[B, BN, BK, THREADS](gb, batch, col0, k_begin, N)
        var ob = rb[0]
        var step_a = Int64(BK * A.k_step(ga))
        var step_b = Int64(BK * B.k_step(gb))

        @always_inline
        def issue(i: Int) {imm, mut oa, mut ob}:
            """Start the copies of tile i into its stage, if it exists. Tiles
            are issued in order, so the offsets move one tile per call."""
            var st = i % S
            if i < n_full:
                _issue16[dtype, A, BM, BK, THREADS](
                    ag, oa, ra[1], As.unsafe_offset(st * SA)
                )
                _issue16[dtype, B, BN, BK, THREADS](
                    bg, ob, rb[1], Bs.unsafe_offset(st * SB)
                )
                oa += step_a
                ob += step_b
            elif i < n_tiles:
                var k0 = k_begin + i * BK
                _issue16_tail[dtype, A, BM, BK, THREADS](
                    ag, oa, ra[1], As.unsafe_offset(st * SA), k0, k_end
                )
                _issue16_tail[dtype, B, BN, BK, THREADS](
                    bg, ob, rb[1], Bs.unsafe_offset(st * SB), k0, k_end
                )

        comptime for s in range(S - 1):
            issue(s)
            async_copy_commit_group()

        async_copy_wait_group(Int32(S - 2))
        barrier()
        comptime NA = BK // 16 if A.K_CONTIGUOUS else MI
        comptime NB = BK // 16 if B.K_CONTIGUOUS else NI // 2
        var la = _lanes16[A, BM, BK, NA, True](lane, wm0)
        var lb = _lanes16[B, BN, BK, NB, False](lane, wn0)
        var pa = As
        var pb = Bs
        var fa = _load16_a[dtype, A, MI, BM, BK, 0](pa, la)
        var fb = _load16_b[dtype, B, NI, BN, BK, 0](pb, lb)
        for j in range(n_tiles):
            comptime for step in range(BK // 16):
                comptime if step == 0:
                    issue(j + S - 1)
                    async_copy_commit_group()
                var na: Array[SIMD[dtype, 8], MI]
                var nb: Array[SIMD[dtype, 4], NI]
                comptime if step == BK // 16 - 1:
                    async_copy_wait_group(Int32(S - 2))
                    barrier()
                    var stage = (j + 1) % S
                    pa = As.unsafe_offset(stage * SA)
                    pb = Bs.unsafe_offset(stage * SB)
                    na = _load16_a[dtype, A, MI, BM, BK, 0](pa, la)
                    nb = _load16_b[dtype, B, NI, BN, BK, 0](pb, lb)
                else:
                    na = _load16_a[dtype, A, MI, BM, BK, step + 1](pa, la)
                    nb = _load16_b[dtype, B, NI, BN, BK, step + 1](pb, lb)
                _mma16_step[dtype, MI, NI](fa, fb, acc)
                fa = na^
                fb = nb^

    # Row h of m16 tile mi is row 16 mi + g + 8h of the warp tile; columns
    # 2q and 2q + 1 of n8 tile ni are columns 8 ni + 2q and 8 ni + 2q + 1.
    comptime for mi in range(MI):
        comptime for h in range(2):
            var r = row0 + wm0 + 16 * mi + g + 8 * h
            if r < M:
                comptime for ni in range(NI):
                    ref v = acc[mi * NI + ni]
                    C.store[cdtype, DType.float32, 2, accumulate](
                        c,
                        gc,
                        z,
                        r,
                        col0 + wn0 + 8 * ni + 2 * q,
                        SIMD[DType.float32, 2](v[2 * h], v[2 * h + 1]),
                        M,
                        N,
                    )


def launch_mma[
    dtype: DType,
    //,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: MmaTiles,
    accumulate: Bool,
](
    ctx: DeviceContext,
    c: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    ga: Geometry,
    gb: Geometry,
    gc: Geometry,
    m: Int,
    n: Int,
    k: Int,
    batches: Int,
    splits: Int,
) raises:
    """Queue the tensor-core product with K split `splits` times: in TF32
    for float32, with `_gemm_mma16_kernel` for 16-bit types.

    Parameters:
        dtype: The element type.
        A: How A is read.
        B: How B is read.
        C: How C is written.
        tiles: The tile configuration.
        accumulate: Add to C instead of overwriting it.

    Args:
        ctx: The GPU's context.
        c: C.
        a: A.
        b: B.
        ga: A's geometry.
        gb: B's geometry.
        gc: C's geometry.
        m: Rows of C.
        n: Columns of C.
        k: The inner dimension.
        batches: Independent products.
        splits: Chunks of K, each a partial product.

    Raises:
        An error if a launch fails.
    """
    var grid = ceildiv(m, tiles.bm) * ceildiv(n, tiles.bn)
    comptime smem = shared_bytes[A, B, tiles, dtype]()
    comptime if size_of[dtype]() == 2:
        _launch_mma16[A, B, C, tiles, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches, splits
        )
        return
    var cf = rebind[GpuPointer[DType.float32]](c)
    var af = rebind[GpuPointer[DType.float32]](a)
    var bf = rebind[GpuPointer[DType.float32]](b)
    if splits == 1:
        ctx.enqueue_function[_gemm_mma_kernel[A, B, C, tiles, accumulate]](
            cf,
            af,
            bf,
            ga,
            gb,
            gc,
            Int64(m),
            Int64(n),
            Int64(k),
            Int64(1),
            Int64(k),
            grid_dim=(grid, 1, batches),
            block_dim=tiles.threads(),
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
        )
        return
    # The partial products, then a kernel that adds them in a fixed order.
    var chunk = ceildiv(ceildiv(k, splits), tiles.bk) * tiles.bk
    var parts = ctx.enqueue_create_buffer[DType.float32](
        batches * splits * m * n
    )
    var p = GpuPointer[DType.float32](
        unsafe_from_address=Int(parts.unsafe_ptr())
    )
    var gp = Geometry(0)
    gp[0] = Int64(n)
    gp[1] = Int64(m * n)
    ctx.enqueue_function[
        _gemm_mma_kernel[A, B, StridedOutput[False], tiles, False]
    ](
        p,
        af,
        bf,
        ga,
        gb,
        gp,
        Int64(m),
        Int64(n),
        Int64(k),
        Int64(splits),
        Int64(chunk),
        grid_dim=(grid, 1, batches * splits),
        block_dim=tiles.threads(),
        shared_mem_bytes=smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(smem)
        ),
    )
    _add_partials[C, accumulate](ctx, cf, gc, p, m, n, batches, splits)


def _launch_mma16[
    dtype: DType,
    //,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: MmaTiles,
    accumulate: Bool,
](
    ctx: DeviceContext,
    c: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    ga: Geometry,
    gb: Geometry,
    gc: Geometry,
    m: Int,
    n: Int,
    k: Int,
    batches: Int,
    splits: Int,
) raises:
    """`launch_mma` for 16-bit operands: a split K adds float32 partials."""
    var grid = ceildiv(m, tiles.bm) * ceildiv(n, tiles.bn)
    comptime smem = shared_bytes[A, B, tiles, dtype]()
    comptime bk = _bk[dtype, tiles]()
    if splits == 1:
        ctx.enqueue_function[
            _gemm_mma16_kernel[dtype, A, B, C, tiles, accumulate, dtype]
        ](
            c,
            a,
            b,
            ga,
            gb,
            gc,
            Int64(m),
            Int64(n),
            Int64(k),
            Int64(1),
            Int64(k),
            grid_dim=(grid, 1, batches),
            block_dim=tiles.threads(),
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
        )
        return
    var chunk = ceildiv(ceildiv(k, splits), bk) * bk
    var parts = ctx.enqueue_create_buffer[DType.float32](
        batches * splits * m * n
    )
    var p = GpuPointer[DType.float32](
        unsafe_from_address=Int(parts.unsafe_ptr())
    )
    var gp = Geometry(0)
    gp[0] = Int64(n)
    gp[1] = Int64(m * n)
    ctx.enqueue_function[
        _gemm_mma16_kernel[
            dtype, A, B, StridedOutput[False], tiles, False, DType.float32
        ]
    ](
        p,
        a,
        b,
        ga,
        gb,
        gp,
        Int64(m),
        Int64(n),
        Int64(k),
        Int64(splits),
        Int64(chunk),
        grid_dim=(grid, 1, batches * splits),
        block_dim=tiles.threads(),
        shared_mem_bytes=smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(smem)
        ),
    )
    _add_partials[C, accumulate](ctx, c, gc, p, m, n, batches, splits)


def _mma_blocks(t: MmaTiles, m: Int, n: Int, batches: Int) -> Int:
    return ceildiv(m, t.bm) * ceildiv(n, t.bn) * batches


def _pow2_floor(x: Int) -> Int:
    var p = 1
    while 2 * p <= x:
        p *= 2
    return p


def _pow2_nearest(num: Int, den: Int) -> Int:
    """The power of 2 nearest to num / den in ratio, at least 1."""
    var p = _pow2_floor(max(1, num // den))
    if num * num >= 2 * p * p * den * den:
        p *= 2
    return p


def choose_mma[
    dtype: DType,
    //,
    A: Operand,
    B: Operand,
    C: Output,
    accumulate: Bool,
](
    ctx: DeviceContext,
    c: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    ga: Geometry,
    gb: Geometry,
    gc: Geometry,
    m: Int,
    n: Int,
    k: Int,
    batches: Int,
) raises:
    """Launch the tensor-core product with the tile and K split for the
    shape.

    The rules come from a sweep of 6 tiles and 1 to 64 splits over 26
    shapes (the 24 of `_choose_async` and the 4096 squares with A or B
    transposed), measured in cycles with the kernel that adds the partial
    products. A second sweep of aligned TF32 products compares the cost
    of a partial wave in rule 1. The 16-bit types skip rule 1 and follow
    rule 2, then their own rules below, based on a sweep of 7 tiles and
    1 to 32 splits over the 20 shapes whose sizes are multiples of 8.

    Tiles taller than the product are skipped: 128 x 128 needs more than 64
    rows, 64-row tiles more than 32.

    1. For TF32 with K at least 512, use 128 x 128 tiles if every
       multiprocessor gets a block. For dimensions divisible by four,
       prefer 64 x 64 if they save over 1/8 of the area after rounding
       the large grid up to whole waves. Smaller blocks can share an SM.
    2. 64 x 64, 32 x 64 or 64 x 32 tiles, the first that gives every
       multiprocessor 1.5 blocks: with short K, more blocks hide the
       latency of the few tiles each one copies.
    3. 32 x 32 tiles, if K is below 256: a split would cost more than the
       product (the partial sums take a second kernel).
    4. 64 x 64 tiles with K split in powers of 2 (at most 32), if chunks of
       at least 192 make the blocks fill the GPU: about 1.8 blocks per
       multiprocessor in all.
    5. With at least two full 32 x 32 tiles in each direction and at most
       a quarter wave, use eight slices if they fill the GPU with about
       256 to 512 terms each.
       Otherwise 32 x 32 tiles, K split for about 0.9 blocks per
       multiprocessor with chunks of at least 64; 32 x 64 tiles if the
       chunks would be longer than 1024 (long K, few rows).

    16-bit types replace rules 3 to 5: a tile of the same bytes is twice
    as deep, so a product takes half as long and the kernel that adds the
    partial sums weighs twice as much. From a sweep of the four tiles
    above and 1 to 32 splits over 49 shapes that no tile fills (K from 320
    to 65536, 1 to 91 blocks of 32 x 32), cold and warm; the picks are
    1.1% (cold) and 1.6% (warm) slower than the best of the sweep on
    average, leaving out 64 x 64 x 65536 warm, where 16 splits took twice
    as long as 32:

    3. 32 x 32 tiles without a split, if K is below 768 plus 48 per block
       of 32 x 32 (on 36 multiprocessors; at most 64 blocks count): the
       fewer multiprocessors a product leaves idle, the longer K must be
       for a split to pay.
    4. Else, from 16 blocks of 32 x 32 on (0.44 per multiprocessor),
       64 x 32 tiles if they cover at most 4/3 of the rows: K split for
       about 2.2 blocks per multiprocessor.
    5. Else 32 x 32 tiles, K split for about 1.8 blocks per
       multiprocessor.

    The splits of rules 4 and 5 are the power of 2 nearest to that
    target, at most 32, with chunks of at least 256.

    Parameters:
        dtype: The element type: float32 (in TF32) or a 16-bit type.
        A: How A is read.
        B: How B is read.
        C: How C is written.
        accumulate: Add to C instead of overwriting it.

    Args:
        ctx: The GPU's context.
        c: C.
        a: A.
        b: B.
        ga: A's geometry.
        gb: B's geometry.
        gc: C's geometry.
        m: Rows of C.
        n: Columns of C.
        k: The inner dimension.
        batches: Independent products.

    Raises:
        An error if a launch fails.
    """
    var policy = _policy(ctx)
    var sms = policy.sms

    @always_inline
    def run[T: MmaTiles](splits: Int) raises {imm}:
        launch_mma[A, B, C, T, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches, splits
        )

    comptime half = size_of[dtype]() == 2
    comptime if not half:
        var large = _mma_blocks(MMA_LARGE, m, n, batches)
        if m > 64 and large >= sms and k >= 512:
            # One large block occupies a multiprocessor for a whole wave.
            # Compare the padded area of all waves to the smaller grid.
            var slots = ceildiv(large, sms) * sms
            if (m | n | k) % 4 == 0 and 2 * _mma_blocks(
                MMA_64, m, n, batches
            ) < policy.settings.tf32_wave_eighths * slots:
                run[MMA_64](1)
            else:
                run[MMA_LARGE](1)
            return
    var fill = 3 * sms // 2
    comptime if half:
        fill = policy.settings.bf16_fill_percent * sms // 100
    if m > 32 and _mma_blocks(MMA_64, m, n, batches) >= fill:
        run[MMA_64](1)
        return
    if _mma_blocks(MMA_32x64, m, n, batches) >= fill:
        run[MMA_32x64](1)
        return
    if m > 32 and _mma_blocks(MMA_64x32, m, n, batches) >= fill:
        run[MMA_64x32](1)
        return
    comptime if half:
        var b32 = _mma_blocks(MMA_32, m, n, batches)
        if k * sms < 768 * sms + 1728 * min(b32, 16 * sms // 9):
            run[MMA_32](1)
            return
        var most = min(_pow2_floor(k // 256), 32)
        if 9 * b32 >= 4 * sms and m > 32 and 192 * ceildiv(m, 64) <= 4 * m:
            run[MMA_64x32](
                min(
                    most,
                    _pow2_nearest(
                        20 * sms, 9 * _mma_blocks(MMA_64x32, m, n, batches)
                    ),
                )
            )
        else:
            run[MMA_32](min(most, _pow2_nearest(16 * sms, 9 * b32)))
        return
    if k < 256:
        run[MMA_32](1)
        return
    var b64 = _mma_blocks(MMA_64, m, n, batches)
    var s64 = _pow2_floor(max(1, min(16 * sms // 9 // b64, k // 192, 32)))
    if m > 32 and s64 >= 2 and b64 * s64 >= sms:
        run[MMA_64](s64)
        return
    var small = 8 * sms // 9
    var blocks = _mma_blocks(MMA_32, m, n, batches)
    if (
        batches == 1
        and min(m, n) >= 64
        and (m | n) % 32 == 0
        and 4 * blocks <= sms
        and 8 * blocks >= sms
        and 2048 <= k <= 4096
        and k % 64 == 0
    ):
        run[MMA_32](policy.settings.tf32_projection_splits)
        return
    var s = _pow2_floor(max(1, min(small // blocks, k // 64)))
    if k // s <= 1024:
        run[MMA_32](s)
    else:
        run[MMA_32x64](
            _pow2_floor(
                max(
                    1,
                    min(
                        small // _mma_blocks(MMA_32x64, m, n, batches),
                        k // 64,
                    ),
                )
            )
        )
