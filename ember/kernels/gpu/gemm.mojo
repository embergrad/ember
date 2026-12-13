"""Matrix products on the GPU: one tiled kernel for matmul and convolution.

The kernel computes C = A B (or C += A B) for each batch, where A is
[M, K] and B is [K, N]. It does not read memory itself: it asks an
`Operand` type for A and B and an `Output` type for C. A plain matrix
operand reads with strides; a convolution operand computes the im2col
address of each element while it loads, so the im2col matrix is never
written to memory. The same kernel then serves `matmul`, `matmul_nt`,
`matmul_tn`, batched products and the three products of a convolution.

How a thread block works, for a tile of `BM` rows and `BN` columns of C:

1. The tiles of A ([BM, BK]) and B ([BK, BN]) go from global memory to
   shared memory, stored k-major so that a thread reads 4 consecutive rows
   of A or columns of B with one 16-byte load. While the block computes on
   one pair of tiles, each thread already holds its part of the next pair
   in registers (double buffering), so one barrier per step is enough.
2. Each thread computes a `TM` x `TN` part of the tile in registers. Its
   rows and columns come in groups of 4 that lie `4 * threads per row`
   apart, so the fragment reads and the stores of C are 16-byte accesses.
   It loads the fragments of the next k step before it uses the current
   ones, so the FMAs do not wait for shared memory.
3. Thread blocks run in groups of 8 block rows, so blocks that run at the
   same time share tiles of A and B in the L2 cache.

With split-K, the grid also splits K into slices, and the result is the
same on every run. The slices either write one partial product each, which
a second kernel adds in a fixed order, or add their sums to C from their
own blocks, one slice after the other (the ordered split, as CUTLASS's
serial split-K). `_choose_async` picks the form: ordered slices for a long
K on 64 x 64 tiles when the product has many tiles, partial products
otherwise, and always for convolutions.
"""

from std.collections import Array
from std.math import ceildiv
from std.memory import bitcast, stack_allocation
from std.sys import size_of
from std.sys.intrinsics import llvm_intrinsic
from std.utils.numerics import get_accum_type
from std.utils.static_tuple import StaticTuple

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    barrier,
    block_idx,
    global_idx,
    thread_idx,
)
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
from ember.kernels.gpu.tensor_core import choose_mma

comptime Geometry = SIMD[DType.int64, 16]
"""The sizes and strides an operand needs, passed to the kernel as one
vector; each `Operand` and `Output` type gives its entries a meaning."""

comptime _Shared[dtype: DType] = Pointer[
    Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED
]
"""A pointer to a tile in shared memory."""

comptime _Global[dtype: DType] = Pointer[
    Scalar[dtype], MutAnyOrigin, address_space=AddressSpace.GLOBAL
]
"""A pointer to global memory, as `cp.async` takes its source."""

comptime _GROUP = 8
"""Block rows in one group of the launch order."""

comptime _PAD = 4
"""Extra elements per k row of a shared tile, against bank conflicts."""


def reciprocal_bits(d: Int) -> Int64:
    """The bits of the Float32 1 / d, to pass to `divmod32` in a
    `Geometry`.

    Args:
        d: The divisor (at least 1; 0 is taken as 1).

    Returns:
        The bits, widened to Int64.
    """
    return Int64(bitcast[DType.uint32](Float32(1) / Float32(max(d, 1))))


@always_inline
def divmod32(a: Int32, d: Int32, rcp: Int64) -> Tuple[Int32, Int32]:
    """(a // d, a % d) for 0 <= a and 0 < d, with `rcp` from
    `reciprocal_bits(d)`.

    A float reciprocal gives the quotient to within a few units, and the
    loops correct it exactly; for a below 2^24 one step at most. The
    convolution loaders divide on every load: an integer division by a value
    known only at run time costs about 25 instructions on a GPU, 64-bit
    index math twice as many as 32-bit, and a float division about 10. With
    the reciprocal computed once on the host this is about 6.

    Args:
        a: The dividend.
        d: The divisor.
        rcp: `reciprocal_bits(d)`.

    Returns:
        The quotient and the remainder.
    """
    var q = Int32(Float32(a) * bitcast[DType.float32](UInt32(rcp)))
    var r = a - q * d
    while r < 0:
        q -= 1
        r += d
    while r >= d:
        q += 1
        r -= d
    return (q, r)


comptime Cursor = SIMD[DType.int64, 4]
"""What an operand computes once per thread about the rows or columns
(`outer`) that the thread loads, so each load only works out the k part."""

comptime PipeState = SIMD[DType.int64, 16]
"""What a PIPELINED operand keeps per thread between tiles (`start`)."""


trait Operand:
    """How the kernel reads one operand, as X(outer, k).

    For A, `outer` is the row m; for B it is the column n. A thread loads
    the same `outer` positions at every k step: the kernel asks for their
    `cursor` once, before the K loop, and passes it to every `load`.
    """

    comptime K_CONTIGUOUS: Bool
    """Whether consecutive k are adjacent in memory; otherwise consecutive
    `outer` are, and the kernel loads vectors along that axis."""

    comptime AFFINE: Bool
    """Whether moving k by d moves every element's offset by
    `d * k_step(g)`, and the 4 elements of a group (4 k of one row if
    K_CONTIGUOUS, otherwise 4 rows from a multiple of 4) are adjacent:
    then the kernel finds a tile's offsets by adding to the last tile's
    instead of calling `offsets`."""

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """The offset between consecutive k, for an AFFINE operand.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        ...

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """The offset between consecutive rows (along `outer`), for an
        AFFINE operand.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        ...

    comptime PIPELINED: Bool
    """Whether the operand copies whole tiles itself in the `cp.async`
    kernel (`start`, `copy`), from state that each thread computes once
    per block: for gathers, such as a convolution's, whose addresses are
    not one step apart along k but can be made a per-thread constant plus
    one value per tile."""

    @staticmethod
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """For a PIPELINED operand: this thread's state for the tiles of
        the rows (or columns) from `outer0` on.

        Parameters:
            outer_tile: The rows (or columns) of a tile along `outer`.
            bk: The depth of a tile.
            threads: The threads of a block.

        Args:
            g: The geometry of the operand.
            batch: The product of the batch.
            outer0: The first row (or column) of the tile.
            outer_size: The rows (or columns) of the matrix.

        Returns:
            The state.
        """
        ...

    @staticmethod
    def copy[
        dtype: DType, outer_tile: Int, bk: Int, threads: Int, pad: Int
    ](
        p: _Global[dtype],
        g: Geometry,
        state: PipeState,
        k0: Int,
        s: _Shared[dtype],
    ):
        """For a PIPELINED operand: start copying this thread's part of
        the whole tile at `k0` (a multiple of `bk`) into the k-major shared
        tile `s`, rows `outer_tile + pad` long, in `_issue_tile`'s layout,
        with `cp.async`.

        Parameters:
            dtype: The element type.
            outer_tile: The rows (or columns) of a tile along `outer`.
            bk: The depth of a tile.
            threads: The threads of a block.
            pad: How much longer than `outer_tile` a row of `s` is.

        Args:
            p: The operand.
            g: The geometry of the operand.
            state: What `start` returned.
            k0: The first k of the tile.
            s: The shared tile.
        """
        ...

    comptime RUNS: Bool
    """Whether, along the contiguous axis (k if K_CONTIGUOUS, otherwise
    `outer`), 4 elements from a multiple of 4 on are adjacent in memory
    with the first 16-byte aligned, and the ones `offsets` marks -1 come
    last: then one 16-byte copy moves them. (The tensor-core kernel copies
    K_CONTIGUOUS operands that way; the others copy them element by
    element.)"""

    @staticmethod
    def cursor(g: Geometry, batch: Int, outer: Int) -> Cursor:
        """The per-thread state for `outer` in `batch`.

        Args:
            g: The geometry of the operand.
            batch: The product of the batch.
            outer: The row (for A) or column (for B).

        Returns:
            The cursor.
        """
        ...

    @staticmethod
    def load[
        dtype: DType, width: Int
    ](
        p: GpuPointer[dtype],
        g: Geometry,
        cur: Cursor,
        outer: Int,
        k: Int,
        outer_size: Int,
        depth: Int,
    ) -> SIMD[dtype, width]:
        """`width` consecutive elements along the contiguous axis, from
        X(outer, k), with `cur` the cursor of `outer`; elements outside
        [outer_size, depth] are 0.

        Parameters:
            dtype: The element type.
            width: How many consecutive elements.

        Args:
            p: The operand.
            g: The geometry of the operand.
            cur: The cursor of `outer`.
            outer: The row (for A) or column (for B).
            k: The first k.
            outer_size: The rows (or columns) of the matrix.
            depth: K: elements from it on are 0.

        Returns:
            The elements.
        """
        ...

    @staticmethod
    def offsets[
        width: Int
    ](
        g: Geometry,
        cur: Cursor,
        outer: Int,
        k: Int,
        outer_size: Int,
        depth: Int,
    ) -> SIMD[DType.int64, width]:
        """Where the elements that `load` returns are, as offsets from the
        operand's pointer; -1 for an element that is 0 (outside the matrix
        or in the padding of a convolution).

        Parameters:
            width: How many consecutive elements.

        Args:
            g: The geometry of the operand.
            cur: The cursor of `outer`.
            outer: The row (for A) or column (for B).
            k: The first k.
            outer_size: The rows (or columns) of the matrix.
            depth: K: elements from it on are 0.

        Returns:
            The offsets.
        """
        ...


trait Output:
    """How the kernel writes C."""

    comptime SLICES: Bool
    """Whether the slices of a split K may add their sums to C one after
    the other: a `store` with `accumulate` then adds exactly `v`, nothing
    else (no bias)."""

    @staticmethod
    def store[
        dtype: DType,
        vdtype: DType,
        width: Int,
        accumulate: Bool,
        fresh: Bool = False,
    ](
        c: GpuPointer[dtype],
        g: Geometry,
        batch: Int,
        m: Int,
        n: Int,
        v: SIMD[vdtype, width],
        rows: Int,
        cols: Int,
    ):
        """Write (or add) C[m, n .. n + width]; columns from `cols` on are
        skipped. `m` is below `rows`.

        The values may be wider than C (float32 sums of a 16-bit product).
        They are rounded to `dtype` once: an add is done in `vdtype`, C + v,
        and its result rounded.

        Parameters:
            dtype: The element type of C.
            vdtype: The element type of the values.
            width: How many consecutive elements.
            accumulate: Whether to add to C instead of overwriting it.
            fresh: With `accumulate`, whether another block of this launch
                wrote C: the load then bypasses the L1 cache, which may
                hold what C was before (L1 is not coherent between
                multiprocessors).

        Args:
            c: The output.
            g: The geometry of C.
            batch: The product of the batch.
            m: The row.
            n: The first column.
            v: The values.
            rows: The rows of C.
            cols: The columns of C.
        """
        ...


struct Strided[k_contiguous: Bool, vector: Bool](Operand):
    """A matrix in memory with strides.

    Geometry: [0] the stride of `outer`, [1] the stride of k, [2] the
    stride between batches.

    Parameters:
        k_contiguous: Whether the k stride is 1; otherwise the `outer`
            stride is.
        vector: Whether the start of every row along the contiguous axis is
            16-byte aligned, so full vectors use 16-byte loads.
    """

    comptime K_CONTIGUOUS = Self.k_contiguous
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = Self.vector
    """See `Operand.RUNS`."""
    comptime AFFINE = True
    """See `Operand.AFFINE`."""

    comptime PIPELINED = False
    """See `Operand.PIPELINED`."""

    @staticmethod
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """See `Operand.start`.

        Parameters:
            outer_tile: The rows (or columns) of a tile along `outer`.
            bk: The depth of a tile.
            threads: The threads of a block.

        Args:
            g: The geometry of the operand.
            batch: The product of the batch.
            outer0: The first row (or column) of the tile.
            outer_size: The rows (or columns) of the matrix.

        Returns:
            The state.
        """
        return PipeState(0)

    @staticmethod
    def copy[
        dtype: DType, outer_tile: Int, bk: Int, threads: Int, pad: Int
    ](
        p: _Global[dtype],
        g: Geometry,
        state: PipeState,
        k0: Int,
        s: _Shared[dtype],
    ):
        """See `Operand.copy`.

        Parameters:
            dtype: The element type.
            outer_tile: The rows (or columns) of a tile along `outer`.
            bk: The depth of a tile.
            threads: The threads of a block.
            pad: How much longer than `outer_tile` a row of `s` is.

        Args:
            p: The operand.
            g: The geometry of the operand.
            state: What `start` returned.
            k0: The first k of the tile.
            s: The shared tile.
        """
        pass

    @staticmethod
    @always_inline
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        comptime if Self.k_contiguous:
            return 1
        else:
            return Int(g[1])

    @staticmethod
    @always_inline
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        comptime if Self.k_contiguous:
            return Int(g[0])
        else:
            return 1

    @staticmethod
    @always_inline
    def cursor(g: Geometry, batch: Int, outer: Int) -> Cursor:
        """See `Operand.cursor`.

        Args:
            g: The geometry of the operand.
            batch: The product of the batch.
            outer: The row (for A) or column (for B).

        Returns:
            The cursor.
        """
        # [0]: the offset of (outer, k = 0).
        return Cursor(Int64(batch * Int(g[2]) + outer * Int(g[0])), 0, 0, 0)

    @staticmethod
    @always_inline
    def load[
        dtype: DType, width: Int
    ](
        p: GpuPointer[dtype],
        g: Geometry,
        cur: Cursor,
        outer: Int,
        k: Int,
        outer_size: Int,
        depth: Int,
    ) -> SIMD[dtype, width]:
        """See `Operand.load`.

        Parameters:
            dtype: The element type.
            width: How many consecutive elements.

        Args:
            p: The operand.
            g: The geometry of the operand.
            cur: The cursor of `outer`.
            outer: The row (for A) or column (for B).
            k: The first k.
            outer_size: The rows (or columns) of the matrix.
            depth: K: elements from it on are 0.

        Returns:
            The elements.
        """
        var sk = Int(g[1])
        var v = SIMD[dtype, width](0)
        comptime if Self.k_contiguous:
            if outer >= outer_size:
                return v
            var at = Int(cur[0]) + k
            comptime if Self.vector:
                if k + width <= depth:
                    return p.unsafe_load[
                        width=width, alignment=width * size_of[dtype]()
                    ](at)
            comptime for i in range(width):
                if k + i < depth:
                    v[i] = p.unsafe_load(at + i)
        else:
            if k >= depth:
                return v
            var at = Int(cur[0]) + k * sk
            comptime if Self.vector:
                if outer + width <= outer_size:
                    return p.unsafe_load[
                        width=width, alignment=width * size_of[dtype]()
                    ](at)
            comptime for i in range(width):
                if outer + i < outer_size:
                    v[i] = p.unsafe_load(at + i)
        return v

    @staticmethod
    @always_inline
    def offsets[
        width: Int
    ](
        g: Geometry,
        cur: Cursor,
        outer: Int,
        k: Int,
        outer_size: Int,
        depth: Int,
    ) -> SIMD[DType.int64, width]:
        """See `Operand.offsets`.

        Parameters:
            width: How many consecutive elements.

        Args:
            g: The geometry of the operand.
            cur: The cursor of `outer`.
            outer: The row (for A) or column (for B).
            k: The first k.
            outer_size: The rows (or columns) of the matrix.
            depth: K: elements from it on are 0.

        Returns:
            The offsets.
        """
        var v = SIMD[DType.int64, width](-1)
        comptime if Self.k_contiguous:
            if outer < outer_size:
                var at = Int(cur[0]) + k
                comptime for i in range(width):
                    if k + i < depth:
                        v[i] = Int64(at + i)
        else:
            if k < depth:
                var at = Int(cur[0]) + k * Int(g[1])
                comptime for i in range(width):
                    if outer + i < outer_size:
                        v[i] = Int64(at + i)
        return v


struct StridedOutput[vector: Bool](Output):
    """C as a matrix in memory with unit column stride.

    Geometry: [0] the row stride, [1] the stride between batches.

    Parameters:
        vector: Whether every row starts 16-byte aligned.
    """

    comptime SLICES = True
    """See `Output.SLICES`."""

    @staticmethod
    @always_inline
    def store[
        dtype: DType,
        vdtype: DType,
        width: Int,
        accumulate: Bool,
        fresh: Bool = False,
    ](
        c: GpuPointer[dtype],
        g: Geometry,
        batch: Int,
        m: Int,
        n: Int,
        v: SIMD[vdtype, width],
        rows: Int,
        cols: Int,
    ):
        """See `Output.store`.

        Parameters:
            dtype: The element type of C.
            vdtype: The element type of the values.
            width: How many consecutive elements.
            accumulate: Whether to add to C instead of overwriting it.
            fresh: With `accumulate`, whether another block of this launch
                wrote C: the load then bypasses the L1 cache, which may
                hold what C was before (L1 is not coherent between
                multiprocessors).

        Args:
            c: The output.
            g: The geometry of C.
            batch: The product of the batch.
            m: The row.
            n: The first column.
            v: The values.
            rows: The rows of C.
            cols: The columns of C.
        """
        var at = batch * Int(g[1]) + m * Int(g[0]) + n
        comptime align = width * size_of[dtype]()
        comptime if Self.vector:
            if n + width <= cols:
                comptime if accumulate:
                    c.unsafe_store[alignment=align](
                        at,
                        (
                            c.unsafe_load[
                                width=width, alignment=align, volatile=fresh
                            ](at).cast[vdtype]()
                            + v
                        ).cast[dtype](),
                    )
                else:
                    c.unsafe_store[alignment=align](at, v.cast[dtype]())
                return
        comptime for i in range(width):
            if n + i < cols:
                comptime if accumulate:
                    c.unsafe_store(
                        at + i,
                        (
                            c.unsafe_load[volatile=fresh](at + i).cast[vdtype]()
                            + v[i]
                        ).cast[dtype](),
                    )
                else:
                    c.unsafe_store(at + i, v[i].cast[dtype]())


@fieldwise_init
struct Tiles(ImplicitlyCopyable):
    """A tile configuration: the block tile and each thread's part.

    `tm` and `tn` are multiples of 4, and each tile of A ([bm, bk]) and of B
    ([bk, bn]) has a whole number of 4-element vectors per thread.
    """

    var bm: Int
    """Rows of C per block."""
    var bn: Int
    """Columns of C per block."""
    var bk: Int
    """Depth of one k step."""
    var tm: Int
    """Rows of C per thread."""
    var tn: Int
    """Columns of C per thread."""
    var min_blocks: Int
    """Blocks per SM to keep room for: the compiler limits each thread to
    65536 / (threads * min_blocks) registers. 1 leaves it free."""
    var unroll: Int
    """K rows per step of the inner loop. More rows save address and loop
    instructions but keep more fragments in registers."""
    var stages: Int
    """Tiles of A and B in shared memory at once: while the block computes
    on one, the copies of the next `stages - 1` are in flight."""

    def threads(self) -> Int:
        """Threads per block.

        Returns:
            (bm / tm) x (bn / tn).
        """
        return (self.bm // self.tm) * (self.bn // self.tn)


def _dynamic_bytes[dtype: DType, tiles: Tiles, pipelined: Bool]() -> Int:
    # Static allocations above 48 KiB fail at assembly on SM80. Keep the
    # same tile layout and opt in to a larger dynamic allocation only then.
    comptime rows = (
        tiles.stages + 1
    ) * tiles.bk if pipelined else 2 * tiles.bk + 1
    comptime total = rows * (tiles.bm + tiles.bn + 2 * _PAD) * size_of[dtype]()
    return total if total > 48 * 1024 else 0


@always_inline
def _shared_attribute[smem: Int]() -> Optional[FuncAttribute]:
    comptime if smem > 0:
        return FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(UInt32(smem))
    else:
        return None


comptime LARGE = Tiles(128, 128, 8, 8, 16, 2, 8, 4)
"""For products with many tiles, in the `cp.async` kernel: 128 threads,
8 x 16 results each, like cuBLAS's 128 x 128 SIMT kernel."""

comptime MEDIUM = Tiles(64, 64, 32, 4, 4, 1, 4, 3)
"""For products too small to fill the GPU with large tiles, and with K
split, for long K (one block per multiprocessor kept the memory busiest)."""

comptime SMALL = Tiles(32, 32, 16, 4, 4, 4, 4, 4)
"""For products too small to fill the GPU with 64 x 64 tiles, and with K
split, for K up to a few thousand: 64 threads, 4 x 4 results each."""

comptime TILE_64 = Tiles(64, 64, 8, 8, 4, 4, 8, 4)
"""For products that 64 x 64 tiles fill but 128 x 128 tiles do not, or
whose K is short: 128 threads, 8 x 4 results each."""

comptime ROWS_32 = Tiles(32, 64, 8, 8, 4, 4, 8, 3)
"""For products with at most 32 rows and many columns."""

comptime SPLIT_64 = Tiles(64, 64, 16, 8, 4, 2, 8, 4)
"""For few tiles of C and K between about 2000 and 16000, split: larger
tiles than `SMALL` read A and B half as often, which pays over long
chunks of K."""


comptime GATHER_64 = Tiles(64, 64, 8, 8, 4, 4, 8, 4)
"""Tiles for PIPELINED operands (convolutions), whose copies compute each
element's address, so that the thread count per block, not the reads per
FMA, decides: all of them 128 threads, 8 deep. This one for 33 to 96 rows
gathered along n (forward pass, input gradient): with 64 x 128 tiles of 8
x 8 per thread, a 64-channel layer took 30% longer."""

comptime GATHER_32 = Tiles(32, 128, 8, 8, 4, 2, 8, 2)
"""17 to 32 rows gathered along n. Two stages: three or four took 3 to 10%
longer, as did 32 x 256 tiles or 4 x 8 per thread."""

comptime GATHER_16 = Tiles(16, 128, 8, 4, 4, 4, 8, 4)
"""Up to 16 rows gathered along n."""

comptime GATHER_K64 = Tiles(64, 128, 8, 8, 8, 2, 8, 6)
"""More than 32 rows, for operands gathered along k (weight gradient):
both K-contiguous, so the copies cost less, and 8 x 8 per thread wins."""

comptime GATHER_K32 = Tiles(32, 64, 8, 8, 4, 4, 8, 3)
"""Up to 32 rows gathered along k."""

comptime STAGED_LARGE = Tiles(128, 128, 8, 8, 8, 1, 0, 2)
"""The tiles of the kernel that stages the next tile in registers (for
convolutions): 256 threads, 8 x 8 results each."""

comptime STAGED_MEDIUM = Tiles(64, 64, 16, 4, 4, 1, 4, 2)
"""For products too small to fill the GPU with large tiles."""

comptime STAGED_SKINNY = Tiles(32, 128, 16, 4, 8, 4, 4, 2)
"""For products with few rows, such as convolutions with few channels."""

comptime STAGED_WIDE = Tiles(128, 32, 16, 8, 4, 1, 4, 2)
"""For products with few columns."""

comptime STAGED_SMALL = Tiles(32, 32, 32, 4, 4, 1, 4, 2)
"""For weight gradients of small convolutions, usually with K split."""


@always_inline
def _k_contiguous_row[outer_tile: Int, bk: Int](idx: Int) -> Int:
    """The row of load `idx` of a K-contiguous operand's tile.

    Each load is 4 consecutive k of one row. 16 consecutive loads take 16
    rows, the next 16 the next 4 k of the same rows, and so on along k. A
    shared row is a multiple of 32 elements plus `_PAD` = 4 long, so a
    warp's k-major stores then hit 32 different banks (16 rows times 2 k
    groups), and in global memory each row's 2 loads fill one 32-byte
    sector. One load per row per warp had no conflicts but half-used
    sectors (10% slower); 8 loads per row had 4-way store conflicts.
    """
    comptime groups = bk // 4
    return (idx // (16 * groups)) * 16 + idx % 16


@always_inline
def _k_contiguous_k[outer_tile: Int, bk: Int](idx: Int) -> Int:
    """The first k of load `idx`, as `_k_contiguous_row` lays them out."""
    comptime groups = bk // 4
    return ((idx // 16) % groups) * 4


@always_inline
def _load_tile[
    dtype: DType,
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
](
    p: GpuPointer[dtype],
    g: Geometry,
    cursors: SIMD[DType.int64, outer_tile * bk // threads],
    outer0: Int,
    k0: Int,
    outer_size: Int,
    depth: Int,
) -> SIMD[dtype, outer_tile * bk // threads]:
    """This thread's part of a tile, from global memory; `cursors` holds
    the cursor of each of its loads, from `_cursors`."""
    comptime per = outer_tile * bk // 4 // threads
    var t = Int(thread_idx.x)
    var r = SIMD[dtype, outer_tile * bk // threads](0)
    comptime for q in range(per):
        var idx = t + q * threads
        comptime if X.K_CONTIGUOUS:
            var o = _k_contiguous_row[outer_tile, bk](idx)
            var kk = _k_contiguous_k[outer_tile, bk](idx)
            r = r.insert[offset=4 * q](
                X.load[dtype, 4](
                    p,
                    g,
                    cursors.slice[4, offset=4 * q](),
                    outer0 + o,
                    k0 + kk,
                    outer_size,
                    depth,
                )
            )
        else:
            var kk = idx // (outer_tile // 4)
            var o = (idx % (outer_tile // 4)) * 4
            r = r.insert[offset=4 * q](
                X.load[dtype, 4](
                    p,
                    g,
                    cursors.slice[4, offset=4 * q](),
                    outer0 + o,
                    k0 + kk,
                    outer_size,
                    depth,
                )
            )
    return r


@always_inline
def _cursors[
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
](g: Geometry, batch: Int, outer0: Int) -> SIMD[
    DType.int64, outer_tile * bk // threads
]:
    """The cursors of this thread's loads of a tile, 4 values each, in the
    order of `_load_tile`."""
    comptime per = outer_tile * bk // 4 // threads
    var t = Int(thread_idx.x)
    var r = SIMD[DType.int64, outer_tile * bk // threads](0)
    comptime for q in range(per):
        var idx = t + q * threads
        comptime if X.K_CONTIGUOUS:
            r = r.insert[offset=4 * q](
                X.cursor(
                    g, batch, outer0 + _k_contiguous_row[outer_tile, bk](idx)
                )
            )
        else:
            r = r.insert[offset=4 * q](
                X.cursor(g, batch, outer0 + (idx % (outer_tile // 4)) * 4)
            )
    return r


@always_inline
def _store_tile[
    dtype: DType,
    k_contiguous: Bool,
    outer_tile: Int,
    bk: Int,
    threads: Int,
](s: _Shared[dtype], r: SIMD[dtype, outer_tile * bk // threads],):
    """Write this thread's part of a tile to shared memory, k-major."""
    comptime per = outer_tile * bk // 4 // threads
    comptime row = outer_tile + _PAD
    var t = Int(thread_idx.x)
    comptime for q in range(per):
        var idx = t + q * threads
        var v = r.slice[4, offset=4 * q]()
        comptime if k_contiguous:
            var o = _k_contiguous_row[outer_tile, bk](idx)
            var kk = _k_contiguous_k[outer_tile, bk](idx)
            comptime for i in range(4):
                s.unsafe_store((kk + i) * row + o, v[i])
        else:
            var kk = idx // (outer_tile // 4)
            var o = (idx % (outer_tile // 4)) * 4
            s.unsafe_store[alignment=4 * size_of[dtype]()](kk * row + o, v)


@always_inline
def _fragment[
    dtype: DType, count: Int, outer_tile: Int, per_row: Int
](s: _Shared[dtype], kk: Int, lane: Int) -> SIMD[dtype, count]:
    """A thread's `count` values of k row `kk` of a shared tile: groups of
    4 starting at `4 * lane`, `4 * per_row` apart."""
    comptime row = outer_tile + _PAD
    var f = SIMD[dtype, count](0)
    comptime for gi in range(count // 4):
        f = f.insert[offset=4 * gi](
            s.unsafe_load[width=4, alignment=4 * size_of[dtype]()](
                kk * row + gi * 4 * per_row + 4 * lane
            )
        )
    return f


@always_inline
def _fragment_at[
    dtype: DType, count: Int, per_row: Int, offset: Int
](s: _Shared[dtype]) -> SIMD[dtype, count]:
    """A thread's `count` values of one k row of a shared tile, from a
    pointer at the thread's lane: groups of 4, `4 * per_row` apart, at
    constant offsets that the loads encode."""
    var f = SIMD[dtype, count](0)
    comptime for gi in range(count // 4):
        f = f.insert[offset=4 * gi](
            s.unsafe_load[width=4, alignment=4 * size_of[dtype]()](
                offset + gi * 4 * per_row
            )
        )
    return f


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(tiles.threads() * tiles.min_blocks)
    )
)
def _gemm_kernel[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: Tiles,
    accumulate: Bool,
    cdtype: DType = dtype,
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
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime BK = tiles.bk
    comptime TM = tiles.tm
    comptime TN = tiles.tn
    comptime TY = BM // TM
    comptime TX = BN // TN
    comptime THREADS = TY * TX
    comptime LA = BM * BK // THREADS
    comptime LB = BN * BK // THREADS
    comptime SA = BK * (BM + _PAD)
    comptime SB = BK * (BN + _PAD)
    comptime assert TM % 4 == 0 and TN % 4 == 0, "tm and tn: multiples of 4"
    comptime assert (
        BM % 16 == 0 and BN % 16 == 0
    ), "bm and bn: multiples of 16 (see _k_contiguous_row)"
    comptime assert (
        BM * BK % (4 * THREADS) == 0 and BN * BK % (4 * THREADS) == 0
    ), "each thread loads whole 4-element vectors of each tile"

    var M = Int(m)
    var N = Int(n)
    comptime RA = BM + _PAD
    comptime RB = BN + _PAD
    comptime U = tiles.unroll
    comptime assert U == 0 or BK % U == 0, "bk: a multiple of the unroll"
    # One row more than the two buffers: the loop prefetches the row after
    # the last, which it never uses.
    var As: _Shared[dtype]
    var Bs: _Shared[dtype]
    comptime if _dynamic_bytes[dtype, tiles, False]() > 0:
        As = external_memory[
            Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
        ]()
        Bs = As.unsafe_offset(2 * SA + RA)
    else:
        As = stack_allocation[
            2 * SA + RA, Scalar[dtype], address_space=AddressSpace.SHARED
        ]()
        Bs = stack_allocation[
            2 * SB + RB, Scalar[dtype], address_space=AddressSpace.SHARED
        ]()
    var t = Int(thread_idx.x)
    var tx = t % TX
    var ty = t // TX

    # The launch order: groups of `_GROUP` block rows, column by column.
    var tiles_n = ceildiv(N, BN)
    var tiles_m = ceildiv(M, BM)
    var bid = Int(block_idx.x)
    var first = bid // (_GROUP * tiles_n) * _GROUP
    var group_rows = min(tiles_m - first, _GROUP)
    var in_group = bid % (_GROUP * tiles_n)
    var row0 = (first + in_group % group_rows) * BM
    var col0 = (in_group // group_rows) * BN

    # The batch, and the K chunk of this block.
    var z = Int(block_idx.z)
    var batch = z // Int(splits)
    var k_begin = (z % Int(splits)) * Int(k_chunk)
    var k_end = min(Int(k), k_begin + Int(k_chunk))

    # 16-bit elements are multiplied and summed in float32.
    comptime AT = get_accum_type[dtype]()
    var acc = SIMD[AT, TM * TN](0)
    if k_begin < k_end:
        var ca = _cursors[A, BM, BK, THREADS](ga, batch, row0)
        var cb = _cursors[B, BN, BK, THREADS](gb, batch, col0)
        _store_tile[dtype, A.K_CONTIGUOUS, BM, BK, THREADS](
            As,
            _load_tile[dtype, A, BM, BK, THREADS](
                a, ga, ca, row0, k_begin, M, k_end
            ),
        )
        _store_tile[dtype, B.K_CONTIGUOUS, BN, BK, THREADS](
            Bs,
            _load_tile[dtype, B, BN, BK, THREADS](
                b, gb, cb, col0, k_begin, N, k_end
            ),
        )
        barrier()
        var buf = 0
        for k0 in range(k_begin, k_end, BK):
            var has_next = k0 + BK < k_end
            var na = SIMD[dtype, LA](0)
            var nb = SIMD[dtype, LB](0)
            if has_next:
                na = _load_tile[dtype, A, BM, BK, THREADS](
                    a, ga, ca, row0, k0 + BK, M, k_end
                )
                nb = _load_tile[dtype, B, BN, BK, THREADS](
                    b, gb, cb, col0, k0 + BK, N, k_end
                )
            comptime if U == 0:
                # One k row per step, its fragments found by index.
                var sa = As.unsafe_offset(buf * SA)
                var sb = Bs.unsafe_offset(buf * SB)
                var fa = _fragment[dtype, TM, BM, TY](sa, 0, ty)
                var fb = _fragment[dtype, TN, BN, TX](sb, 0, tx)
                for kk in range(BK):
                    var next_k = kk + 1 if kk + 1 < BK else kk
                    var na_f = _fragment[dtype, TM, BM, TY](sa, next_k, ty)
                    var nb_f = _fragment[dtype, TN, BN, TX](sb, next_k, tx)
                    var fa32 = fa.cast[AT]()
                    var fb32 = fb.cast[AT]()
                    comptime for i in range(TM):
                        acc = acc.insert[offset=i * TN](
                            SIMD[AT, TN](fa32[i]).fma(
                                fb32, acc.slice[TN, offset=i * TN]()
                            )
                        )
                    fa = na_f
                    fb = nb_f
            else:
                # Pointers at this thread's lanes, moved U rows per step;
                # inside a step the rows are constant offsets.
                var sa = As.unsafe_offset(buf * SA + 4 * ty)
                var sb = Bs.unsafe_offset(buf * SB + 4 * tx)
                var fa = _fragment_at[dtype, TM, TY, 0](sa)
                var fb = _fragment_at[dtype, TN, TX, 0](sb)
                for _ in range(BK // U):
                    comptime for u in range(U):
                        # The next k row's fragments load while these FMAs run.
                        var na_f = _fragment_at[dtype, TM, TY, (u + 1) * RA](sa)
                        var nb_f = _fragment_at[dtype, TN, TX, (u + 1) * RB](sb)
                        var fa32 = fa.cast[AT]()
                        var fb32 = fb.cast[AT]()
                        comptime for i in range(TM):
                            acc = acc.insert[offset=i * TN](
                                SIMD[AT, TN](fa32[i]).fma(
                                    fb32, acc.slice[TN, offset=i * TN]()
                                )
                            )
                        fa = na_f
                        fb = nb_f
                    sa = sa.unsafe_offset(U * RA)
                    sb = sb.unsafe_offset(U * RB)
            if has_next:
                _store_tile[dtype, A.K_CONTIGUOUS, BM, BK, THREADS](
                    As.unsafe_offset((1 - buf) * SA), na
                )
                _store_tile[dtype, B.K_CONTIGUOUS, BN, BK, THREADS](
                    Bs.unsafe_offset((1 - buf) * SB), nb
                )
                barrier()
                buf = 1 - buf

    comptime for i in range(TM):
        var r = row0 + (i // 4) * 4 * TY + ty * 4 + i % 4
        if r < M:
            comptime for h in range(TN // 4):
                var col = col0 + h * 4 * TX + tx * 4
                C.store[cdtype, AT, 4, accumulate](
                    c,
                    gc,
                    z,
                    r,
                    col,
                    acc.slice[4, offset=i * TN + h * 4](),
                    M,
                    N,
                )


@always_inline
def _async_position[
    outer_tile: Int, bk: Int, threads: Int
](t: Int, q: Int) -> Tuple[Int, Int]:
    """The row and k of element `t + q * threads` of a K-contiguous
    operand's tile, which thread `t` copies, one element per copy, in the
    `cp.async` kernel: a warp takes 8
    consecutive k of 4 rows (CUTLASS's align1 thread map). In global
    memory that is 4 whole 32-byte sectors per copy instruction, and in
    shared memory, k-major with rows `outer_tile + _PAD` long, 32 different
    banks (4 k + row)."""
    comptime k_octets = bk // 8
    comptime assert threads % 32 == 0, "whole warps"
    # Written so that the copies of one thread differ by constants, which
    # the copies encode as immediate offsets.
    var idx = t + q * threads
    var lane = idx % 32
    var w = idx // 32
    var k = (w % k_octets) * 8 + lane % 8
    var row = (w // k_octets) * 4 + lane // 8
    return (row, k)


@always_inline
def _issue_tile[
    dtype: DType,
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
    pad: Int = _PAD,
](
    p: _Global[dtype],
    g: Geometry,
    batch: Int,
    outer0: Int,
    k0: Int,
    outer_size: Int,
    depth: Int,
    s: _Shared[dtype],
):
    """Start copying this thread's part of a tile from global memory to the
    k-major shared tile `s`, with `cp.async`: the data does not pass through
    registers, and elements that `offsets` marks -1 are filled with 0.

    A K-contiguous operand goes element by element (`_async_position`);
    otherwise each thread copies groups of 4 consecutive rows of one k, as
    one 16-byte copy if `X.RUNS`. This general form serves the first tiles
    and the last, partial one; `_issue_affine` the others."""
    comptime row = outer_tile + pad
    comptime size = size_of[dtype]()
    var t = Int(thread_idx.x)
    comptime if X.K_CONTIGUOUS:
        comptime assert bk % 8 == 0, "bk: a multiple of 8"
        comptime per = outer_tile * bk // threads
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](t, q)
            var o = outer0 + pos[0]
            var v = X.offsets[1](
                g, X.cursor(g, batch, o), o, k0 + pos[1], outer_size, depth
            )
            var ok = v[0] >= 0
            async_copy[size, fill=Scalar[dtype](0)](
                p.unsafe_offset(Int(v[0]) if ok else 0),
                s.unsafe_offset(pos[1] * row + pos[0]),
                src_size=Int32(size) if ok else Int32(0),
            )
    else:
        comptime per = outer_tile * bk // 4 // threads
        comptime for q in range(per):
            var idx = t + q * threads
            var kk = idx // (outer_tile // 4)
            var o = (idx % (outer_tile // 4)) * 4
            var offs = X.offsets[4](
                g,
                X.cursor(g, batch, outer0 + o),
                outer0 + o,
                k0 + kk,
                outer_size,
                depth,
            )
            comptime if X.RUNS:
                var count = 0
                comptime for i in range(4):
                    if offs[i] >= 0:
                        count += 1
                async_copy[4 * size, fill=Scalar[dtype](0)](
                    p.unsafe_offset(Int(offs[0]) if count > 0 else 0),
                    s.unsafe_offset(kk * row + o),
                    src_size=Int32(count * size),
                )
            else:
                comptime for i in range(4):
                    var ok = offs[i] >= 0
                    async_copy[size, fill=Scalar[dtype](0)](
                        p.unsafe_offset(Int(offs[i]) if ok else 0),
                        s.unsafe_offset(kk * row + o + i),
                        src_size=Int32(size) if ok else Int32(0),
                    )


@always_inline
def _copy_stride[
    X: Operand, outer_tile: Int, bk: Int, threads: Int
]() -> Tuple[Int, Int]:
    """How far apart a thread's consecutive copies of an AFFINE operand's
    tile are, as (rows, k): constant, so that one pointer per thread and a
    stride place them all."""
    comptime if X.K_CONTIGUOUS:
        comptime k_octets = bk // 8
        comptime warps = threads // 32
        comptime assert (
            warps % k_octets == 0
        ), "warps: a multiple of bk / 8, for evenly spaced copies"
        return (warps // k_octets * 4, 0)
    else:
        comptime groups = outer_tile // 4
        comptime assert (
            threads % groups == 0
        ), "threads: a multiple of the groups of 4 in a k row of the tile"
        return (0, threads // groups)


@always_inline
def _affine_start[
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
    size: Int,
](g: Geometry, batch: Int, outer0: Int, k0: Int, outer_size: Int) -> Tuple[
    SIMD[DType.int64, outer_tile * bk // threads],
    Int,
    SIMD[DType.int32, outer_tile * bk // threads],
]:
    """For an AFFINE operand: where this thread's copies of the tile at
    `k0` read, and how many bytes, in `_issue_tile`'s order.

    A K-contiguous operand gets an offset per copy: its copies are rows
    apart, and a row outside the matrix takes the offset of the last row
    inside it (and copies 0 bytes), so that every read stays inside the
    matrix. An operand that is not gets one offset, in the first lane, and
    the distance between its copies, which are k apart (`_copy_stride`);
    its groups of 4 columns past the matrix read the last group inside it.
    (One pointer and a stride for the K-contiguous operand as well took no
    fewer registers and ran 7% slower on 4096 x 4096.)"""
    comptime L = outer_tile * bk // threads
    comptime stride = _copy_stride[X, outer_tile, bk, threads]()
    var t = Int(thread_idx.x)
    var offs = SIMD[DType.int64, L](0)
    var sizes = SIMD[DType.int32, L](0)
    comptime if X.K_CONTIGUOUS:
        comptime for q in range(L):
            var pos = _async_position[outer_tile, bk, threads](t, q)
            var o = outer0 + pos[0]
            var inside = o < outer_size
            if not inside:
                o = outer_size - 1
            var v = X.offsets[1](
                g, X.cursor(g, batch, o), o, k0 + pos[1], outer_size, 1 << 62
            )
            offs[q] = v[0]
            sizes[q] = Int32(size) if inside else Int32(0)
        return (offs, 0, sizes)
    else:
        var kk = t // (outer_tile // 4)
        var o = outer0 + (t % (outer_tile // 4)) * 4
        var count = max(0, min(4, outer_size - o))
        if count == 0:
            o = (outer_size - 1) // 4 * 4
        comptime for q in range(L // 4):
            sizes[q] = Int32(count * size)
        var v = X.offsets[1](
            g, X.cursor(g, batch, o), o, k0 + kk, outer_size, 1 << 62
        )
        offs[0] = v[0]
        return (offs, stride[1] * X.k_step(g), sizes)


@always_inline
def _issue_affine[
    dtype: DType,
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
    pad: Int = _PAD,
](
    p: _Global[dtype],
    offs: SIMD[DType.int64, outer_tile * bk // threads],
    apart: Int,
    sizes: SIMD[DType.int32, outer_tile * bk // threads],
    s: _Shared[dtype],
):
    """`_issue_tile` for an AFFINE operand, from `_affine_start`'s offsets
    (moved along k), distance and sizes."""
    comptime row = outer_tile + pad
    comptime size = size_of[dtype]()
    var t = Int(thread_idx.x)
    comptime if X.K_CONTIGUOUS:
        comptime for q in range(outer_tile * bk // threads):
            var pos = _async_position[outer_tile, bk, threads](t, q)
            async_copy[size, fill=Scalar[dtype](0)](
                p.unsafe_offset(Int(offs[q])),
                s.unsafe_offset(pos[1] * row + pos[0]),
                src_size=sizes[q],
            )
    else:
        var src = p.unsafe_offset(Int(offs[0]))
        comptime for q in range(outer_tile * bk // 4 // threads):
            var idx = t + q * threads
            var kk = idx // (outer_tile // 4)
            var o = (idx % (outer_tile // 4)) * 4
            comptime if X.RUNS:
                async_copy[4 * size, fill=Scalar[dtype](0)](
                    src.unsafe_offset(q * apart),
                    s.unsafe_offset(kk * row + o),
                    src_size=sizes[q],
                )
            else:
                comptime for i in range(4):
                    async_copy[size, fill=Scalar[dtype](0)](
                        src.unsafe_offset(q * apart + i),
                        s.unsafe_offset(kk * row + o + i),
                        src_size=Int32(size) if Int32(i * size)
                        < sizes[q] else Int32(0),
                    )


@always_inline
def _issue_whole[
    dtype: DType,
    X: Operand,
    outer_tile: Int,
    bk: Int,
    threads: Int,
    pad: Int = _PAD,
](
    p: _Global[dtype],
    g: Geometry,
    mut offs: SIMD[DType.int64, outer_tile * bk // threads],
    apart: Int,
    sizes: SIMD[DType.int32, outer_tile * bk // threads],
    step: Int64,
    state: PipeState,
    k0: Int,
    s: _Shared[dtype],
):
    """Start copying the whole tile at `k0`: an AFFINE operand from its
    running offsets, which move on to the next tile; a PIPELINED one from
    its state (`offs`) and `k0`."""
    comptime if X.AFFINE:
        _issue_affine[dtype, X, outer_tile, bk, threads, pad](
            p, offs, apart, sizes, s
        )
        offs += step
    else:
        X.copy[dtype, outer_tile, bk, threads, pad](p, g, state, k0, s)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(tiles.threads() * tiles.min_blocks)
    )
)
def _gemm_async_kernel[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: Tiles,
    accumulate: Bool,
    ordered: Bool = False,
](
    c: GpuPointer[dtype],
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
    locks: GpuPointer[DType.int32],
):
    """The product with a `tiles.stages`-deep pipeline of `cp.async`
    copies; otherwise as `_gemm_kernel`.

    With `ordered`, the slices of a split K write C themselves: `c` is the
    output, not a buffer of partial products, and `locks` holds one zero
    per tile of C and batch. The block of slice s waits until the lock of
    its tile shows s, adds its sums to C (slice 0 writes them, or adds
    them for C += A B) and sets the lock to s + 1; the last slice sets it
    to 0. So every element is the sum of its slices in their order, as
    with partial products, without the buffer and the second kernel.

    A block can only wait for a slice that has started: blocks start in
    the order of their index, and the slice is its slowest part.
    """
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime BK = tiles.bk
    comptime TM = tiles.tm
    comptime TN = tiles.tn
    comptime TY = BM // TM
    comptime TX = BN // TN
    comptime THREADS = TY * TX
    comptime S = tiles.stages
    comptime RA = BM + _PAD
    comptime RB = BN + _PAD
    comptime SA = BK * RA
    comptime SB = BK * RB
    comptime U = tiles.unroll
    comptime assert size_of[dtype]() == 4, "cp.async of 4-byte elements"
    comptime assert (A.AFFINE or A.PIPELINED) and (
        B.AFFINE or B.PIPELINED
    ), "operands that move by a step or copy whole tiles themselves"
    comptime assert S >= 2, "at least two stages"
    comptime assert TM % 4 == 0 and TN % 4 == 0, "tm and tn: multiples of 4"
    comptime assert (
        BM % 16 == 0 and BN % 16 == 0
    ), "bm and bn: multiples of 16 (see _k_contiguous_row)"
    comptime assert (
        BM * BK % ((1 if A.K_CONTIGUOUS else 4) * THREADS) == 0
        and BN * BK % ((1 if B.K_CONTIGUOUS else 4) * THREADS) == 0
    ), (
        "each thread copies whole elements (K-contiguous) or groups of 4 of"
        " each tile"
    )
    comptime assert U == 0 or BK % U == 0, "bk: a multiple of the unroll"

    var M = Int(m)
    var N = Int(n)
    # The S stages, then the last tile when K is not a multiple of BK.
    var As: _Shared[dtype]
    var Bs: _Shared[dtype]
    comptime if _dynamic_bytes[dtype, tiles, True]() > 0:
        As = external_memory[
            Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
        ]()
        Bs = As.unsafe_offset((S + 1) * SA)
    else:
        As = stack_allocation[
            (S + 1) * SA, Scalar[dtype], address_space=AddressSpace.SHARED
        ]()
        Bs = stack_allocation[
            (S + 1) * SB, Scalar[dtype], address_space=AddressSpace.SHARED
        ]()
    var ag = a.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var bg = b.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var t = Int(thread_idx.x)
    var tx = t % TX
    var ty = t // TX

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

    # Rows of scalars: with one long vector, LLVM shuffled its halves at
    # every turn of the pipelined loop (30 to 64 register swaps per tile,
    # also with one vector per row), and a flat array of 128 scalars stayed
    # in local memory.
    var acc = Array[Array[Scalar[dtype], TN], TM](
        fill=Array[Scalar[dtype], TN](fill=0)
    )
    if k_begin < k_end:
        # Whole tiles, then the rest of the chunk as a last, partial tile.
        # Like CUTLASS, the partial tile stays out of the main loop: it is
        # copied first, into a stage of its own, and computed last, so the
        # loop only ever copies whole tiles and needs neither bounds along k
        # nor cursors.
        var n_full = (k_end - k_begin) // BK
        var k_tail = k_begin + n_full * BK
        if k_tail < k_end:
            _issue_tile[dtype, A, BM, BK, THREADS](
                ag, ga, batch, row0, k_tail, M, k_end, As.unsafe_offset(S * SA)
            )
            _issue_tile[dtype, B, BN, BK, THREADS](
                bg, gb, batch, col0, k_tail, N, k_end, Bs.unsafe_offset(S * SB)
            )
        # Every whole tile's copies come from offsets that move by a
        # constant per tile (AFFINE operands), or from state that a
        # PIPELINED operand computes once.
        comptime LA = BM * BK // THREADS
        comptime LB = BN * BK // THREADS
        var oa = SIMD[DType.int64, LA](0)
        var apart_a = 0
        var size_a = SIMD[DType.int32, LA](0)
        comptime if A.AFFINE:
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
        comptime if B.AFFINE:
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
        # The first S - 1 tiles; one commit group per tile, empty ones too,
        # so that "all but the newest S - 2 groups done" means "tile j done".
        comptime for s in range(S - 1):
            if s < n_full:
                _issue_whole[dtype, A, BM, BK, THREADS](
                    ag,
                    ga,
                    oa,
                    apart_a,
                    size_a,
                    step_a,
                    sta,
                    k_begin + s * BK,
                    As.unsafe_offset(s * SA),
                )
                _issue_whole[dtype, B, BN, BK, THREADS](
                    bg,
                    gb,
                    ob,
                    apart_b,
                    size_b,
                    step_b,
                    stb,
                    k_begin + s * BK,
                    Bs.unsafe_offset(s * SB),
                )
            async_copy_commit_group()

        # The order of CUTLASS's pipelined main loop: the copies of tile
        # j + S - 1 start at the first k row of tile j, into the stage that
        # tile j - 1 left; at the last k row, the block waits for tile j + 1
        # and loads its first fragments while that row's FMAs run, so no
        # FMA waits on the barrier or on a fresh shared load.
        async_copy_wait_group(Int32(S - 2))
        barrier()
        var pa = As.unsafe_offset(4 * ty)
        var pb = Bs.unsafe_offset(4 * tx)
        var fa = _fragment_at[dtype, TM, TY, 0](pa)
        var fb = _fragment_at[dtype, TN, TX, 0](pb)
        for j in range(n_full):
            comptime for kk in range(BK):
                comptime if kk == 0:
                    var nxt = j + S - 1
                    if nxt < n_full:
                        var st = nxt % S
                        _issue_whole[dtype, A, BM, BK, THREADS](
                            ag,
                            ga,
                            oa,
                            apart_a,
                            size_a,
                            step_a,
                            sta,
                            k_begin + nxt * BK,
                            As.unsafe_offset(st * SA),
                        )
                        _issue_whole[dtype, B, BN, BK, THREADS](
                            bg,
                            gb,
                            ob,
                            apart_b,
                            size_b,
                            step_b,
                            stb,
                            k_begin + nxt * BK,
                            Bs.unsafe_offset(st * SB),
                        )
                    async_copy_commit_group()
                var na_f: SIMD[dtype, TM]
                var nb_f: SIMD[dtype, TN]
                comptime if kk == BK - 1:
                    # Tile j + 1 is in shared memory for every thread, and
                    # every thread has its last fragments of tile j. After
                    # the last whole tile this reads a stage that holds
                    # nothing useful, harmlessly.
                    async_copy_wait_group(Int32(S - 2))
                    barrier()
                    var stage = (j + 1) % S
                    pa = As.unsafe_offset(stage * SA + 4 * ty)
                    pb = Bs.unsafe_offset(stage * SB + 4 * tx)
                    na_f = _fragment_at[dtype, TM, TY, 0](pa)
                    nb_f = _fragment_at[dtype, TN, TX, 0](pb)
                else:
                    na_f = _fragment_at[dtype, TM, TY, (kk + 1) * RA](pa)
                    nb_f = _fragment_at[dtype, TN, TX, (kk + 1) * RB](pb)
                comptime for i in range(TM):
                    comptime for jn in range(TN):
                        acc[i][jn] = fa[i].fma(fb[jn], acc[i][jn])
                fa = na_f
                fb = nb_f

        if k_tail < k_end:
            async_copy_wait_group(0)
            barrier()
            var qa = As.unsafe_offset(S * SA + 4 * ty)
            var qb = Bs.unsafe_offset(S * SB + 4 * tx)
            comptime for kk in range(BK):
                var ta = _fragment_at[dtype, TM, TY, kk * RA](qa)
                var tb = _fragment_at[dtype, TN, TX, kk * RB](qb)
                comptime for i in range(TM):
                    comptime for jn in range(TN):
                        acc[i][jn] = ta[i].fma(tb[jn], acc[i][jn])

    # Where C is: the plane of a partial product, or the batch.
    var plane = z
    var slice = 0
    comptime if ordered:
        plane = batch
        slice = z % Int(splits)
        # One thread watches the lock; the others wait for it at the
        # barrier.
        if t == 0:
            var lock = locks.unsafe_offset(batch * tiles_m * tiles_n + bid)
            while Int(lock.unsafe_load[volatile=True](0)) != slice:
                pass
        barrier()
    # The slices after the first add to what the slices before wrote.
    comptime for later in range(2 if ordered else 1):
        if (slice != 0) == (later == 1):
            comptime for i in range(TM):
                var r = row0 + (i // 4) * 4 * TY + ty * 4 + i % 4
                if r < M:
                    comptime for h in range(TN // 4):
                        var col = col0 + h * 4 * TX + tx * 4
                        C.store[
                            dtype,
                            dtype,
                            4,
                            accumulate or later == 1,
                            later == 1,
                        ](
                            c,
                            gc,
                            plane,
                            r,
                            col,
                            SIMD[dtype, 4](
                                acc[i][h * 4],
                                acc[i][h * 4 + 1],
                                acc[i][h * 4 + 2],
                                acc[i][h * 4 + 3],
                            ),
                            M,
                            N,
                        )
    comptime if ordered:
        # Every thread's stores are visible to the other blocks before
        # the lock moves on.
        llvm_intrinsic["llvm.nvvm.membar.gl", NoneType]()
        barrier()
        if t == 0:
            var lock = locks.unsafe_offset(batch * tiles_m * tiles_n + bid)
            lock.unsafe_store[volatile=True](
                0, Int32(slice + 1 if slice + 1 < Int(splits) else 0)
            )


def _add_partials_kernel[
    dtype: DType, pdtype: DType, C: Output, accumulate: Bool
](
    c: GpuPointer[dtype],
    gc: Geometry,
    partials: GpuPointer[pdtype],
    m: Int64,
    n: Int64,
    batches: Int64,
    splits: Int64,
):
    """C = the sum of the split-K partial products: four running sums,
    over splits j, j + 4, ..., so that four loads are in flight, then
    added in a fixed order, so the result is the same at every run.
    (Two to eight lanes per element, adding their sums with shuffles,
    took as long.)"""
    var i = Int(global_idx.x)
    var M = Int(m)
    var N = Int(n)
    var size = M * N
    if i >= size * Int(batches):
        return
    var batch = i // size
    var at = i % size
    var p = partials.unsafe_offset(batch * Int(splits) * size + at)
    var S = Int(splits)
    var s = SIMD[pdtype, 4](0)
    var j = 0
    while j + 4 <= S:
        comptime for q in range(4):
            s[q] += p.unsafe_load((j + q) * size)
        j += 4
    while j < S:
        s[0] += p.unsafe_load(j * size)
        j += 1
    var total = (s[0] + s[1]) + (s[2] + s[3])
    C.store[dtype, pdtype, 1, accumulate](
        c, gc, batch, at // N, at % N, SIMD[pdtype, 1](total), M, N
    )


def _add_partials[
    dtype: DType, pdtype: DType, //, C: Output, accumulate: Bool
](
    ctx: DeviceContext,
    c: GpuPointer[dtype],
    gc: Geometry,
    p: GpuPointer[pdtype],
    m: Int,
    n: Int,
    batches: Int,
    splits: Int,
) raises:
    """Queue C = (or +=) the sum of the split-K partials `p`, which may be
    wider than C (float32 partials of 16-bit products)."""
    ctx.enqueue_function[_add_partials_kernel[dtype, pdtype, C, accumulate]](
        c,
        gc,
        p,
        Int64(m),
        Int64(n),
        Int64(batches),
        Int64(splits),
        grid_dim=ceildiv(batches * m * n, 256),
        block_dim=256,
    )


def _launch[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: Tiles,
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
    ordered: Bool = False,
) raises:
    comptime smem = _dynamic_bytes[dtype, tiles, False]()
    var grid = ceildiv(m, tiles.bm) * ceildiv(n, tiles.bn)
    # The cp.async pipeline for 4-byte elements of AFFINE operands; the
    # others (convolutions) stage the next tile in registers, which costs
    # them less than computing each element's offset for its own copy.
    comptime if size_of[dtype]() == 4 and (A.AFFINE or A.PIPELINED) and (
        B.AFFINE or B.PIPELINED
    ):
        _launch_async[dtype, A, B, C, tiles, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches, splits, ordered
        )
    else:
        if splits == 1:
            ctx.enqueue_function[
                _gemm_kernel[dtype, A, B, C, tiles, accumulate],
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
                func_attribute=_shared_attribute[smem](),
            )
            return
        # Split-K: partial products of each K chunk, then their sum.
        # The partials keep float32 sums of 16-bit products.
        comptime AT = get_accum_type[dtype]()
        var chunk = ceildiv(ceildiv(k, splits), tiles.bk) * tiles.bk
        var parts = ctx.enqueue_create_buffer[AT](batches * splits * m * n)
        var p = parts.unsafe_ptr()
        var gp = Geometry(0)
        gp[0] = Int64(n)
        gp[1] = Int64(m * n)
        ctx.enqueue_function[
            _gemm_kernel[dtype, A, B, StridedOutput[False], tiles, False, AT],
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
            func_attribute=_shared_attribute[smem](),
        )
        _add_partials[C, accumulate](
            ctx,
            c,
            gc,
            GpuPointer[AT](unsafe_from_address=Int(p)),
            m,
            n,
            batches,
            splits,
        )


def _zero_slice_locks(locks: GpuPointer[DType.int32], count: Int64):
    var i = Int(global_idx.x)
    if i < Int(count):
        locks.unsafe_store(i, Int32(0))


def _launch_async[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    tiles: Tiles,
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
    ordered: Bool,
) raises:
    comptime smem = _dynamic_bytes[dtype, tiles, True]()
    var grid = ceildiv(m, tiles.bm) * ceildiv(n, tiles.bn)
    if splits == 1:
        ctx.enqueue_function[
            _gemm_async_kernel[dtype, A, B, C, tiles, accumulate],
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
            GpuPointer[DType.int32](unsafe_from_address=Int(c)),
            grid_dim=(grid, 1, batches),
            block_dim=tiles.threads(),
            shared_mem_bytes=smem,
            func_attribute=_shared_attribute[smem](),
        )
        return
    var chunk = ceildiv(ceildiv(k, splits), tiles.bk) * tiles.bk
    comptime if C.SLICES:
        if ordered:
            # Split-K, ordered: the slices add their sums to C themselves,
            # in their order, each tile behind a lock that starts at 0.
            var locks = ctx.enqueue_create_buffer[DType.int32](batches * grid)
            # Record an explicit reset on every graph replay. Later graph
            # allocations can reuse this storage between products.
            ctx.enqueue_function[_zero_slice_locks](
                locks.unsafe_ptr(),
                Int64(batches * grid),
                grid_dim=ceildiv(batches * grid, 128),
                block_dim=128,
            )
            ctx.enqueue_function[
                _gemm_async_kernel[dtype, A, B, C, tiles, accumulate, True],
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
                Int64(splits),
                Int64(chunk),
                locks.unsafe_ptr(),
                grid_dim=(grid, 1, batches * splits),
                block_dim=tiles.threads(),
                shared_mem_bytes=smem,
                func_attribute=_shared_attribute[smem](),
            )
            return
    # Split-K: partial products of each K chunk, then their sum.
    var parts = ctx.enqueue_create_buffer[dtype](batches * splits * m * n)
    var p = parts.unsafe_ptr()
    var gp = Geometry(0)
    gp[0] = Int64(n)
    gp[1] = Int64(m * n)
    ctx.enqueue_function[
        _gemm_async_kernel[dtype, A, B, StridedOutput[False], tiles, False],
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
        GpuPointer[DType.int32](unsafe_from_address=Int(p)),
        grid_dim=(grid, 1, batches * splits),
        block_dim=tiles.threads(),
        shared_mem_bytes=smem,
        func_attribute=_shared_attribute[smem](),
    )
    _add_partials[C, accumulate](
        ctx,
        c,
        gc,
        GpuPointer[dtype](unsafe_from_address=Int(p)),
        m,
        n,
        batches,
        splits,
    )


def _blocks(t: Tiles, m: Int, n: Int, batches: Int) -> Int:
    return ceildiv(m, t.bm) * ceildiv(n, t.bn) * batches


def _waste(t: Tiles, m: Int, n: Int) -> Float64:
    """The tile area a launch of the register-staged kernel computes per
    element of C, times a penalty for small tiles, which read A and B more
    often: 1.1 for a quarter of the large tile (64 x 64, 32 x 128,
    128 x 32), 1.3 for 32 x 32."""
    var area = Float64(ceildiv(m, t.bm) * t.bm * ceildiv(n, t.bn) * t.bn)
    var penalty = 1.0 + min(
        0.1 * Float64(16384 // (t.bm * t.bn) - 1) / 3.0, 0.3
    )
    return area / Float64(m * n) * penalty


def _splits[
    pipelined: Bool
](t: Tiles, m: Int, n: Int, k: Int, batches: Int, sms: Int) -> Int:
    """K chunks when the tiles of C are fewer than the `sms`
    multiprocessors. With enough tiles, the partial sums would only add
    memory traffic (60 us on a 1024 x 1024 product split in 3).

    The `cp.async` kernel (`pipelined`) wants about 256 threads on each
    multiprocessor, with chunks of at least 4 tiles: a long-K product ran
    fastest with one 256-thread block per multiprocessor, and more blocks
    only added partial sums. The kernel that stages tiles in registers
    wants about 1024 threads, with chunks of at least 16 tiles."""
    var blocks = _blocks(t, m, n, batches)
    if blocks >= sms:
        return 1
    comptime per_sm = 256 if pipelined else 1024
    comptime min_tiles = 4 if pipelined else 16
    var want = ceildiv(sms * per_sm, blocks * t.threads())
    return max(1, min(want, k // (min_tiles * t.bk)))


def _choose[
    dtype: DType,
    A: Operand,
    B: Operand,
    C: Output,
    accumulate: Bool,
    large: Tiles,
    medium: Tiles,
    skinny: Tiles,
    wide: Tiles,
    small: Tiles,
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
    """Launch the register-staged kernel with the tile that computes the
    least area per element of C (on a tie, the larger one), K split as
    `_splits` says."""
    var policy = _policy(ctx)
    var sms = policy.sms
    var tiles = [large, medium, skinny, wide, small]
    var choice = 0
    var best = Float64(1e300)
    for i in range(len(tiles)):
        var w = _waste(tiles[i], m, n)
        if w < best:
            best = w
            choice = i
    if choice == 0:
        _launch[dtype, A, B, C, large, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[False](large, m, n, k, batches, sms),
        )
    elif choice == 1:
        _launch[dtype, A, B, C, medium, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[False](medium, m, n, k, batches, sms),
        )
    elif choice == 2:
        _launch[dtype, A, B, C, skinny, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[False](skinny, m, n, k, batches, sms),
        )
    elif choice == 3:
        _launch[dtype, A, B, C, wide, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[False](wide, m, n, k, batches, sms),
        )
    else:
        _launch[dtype, A, B, C, small, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[False](small, m, n, k, batches, sms),
        )


def _padding(t: Tiles, m: Int, n: Int) -> Float64:
    """The area of the tiles that cover C, over the area of C."""
    return Float64(ceildiv(m, t.bm) * t.bm * ceildiv(n, t.bn) * t.bn) / Float64(
        m * n
    )


def _fills(t: Tiles, m: Int, n: Int, batches: Int, sms: Int) -> Bool:
    """Whether tiles `t` give each multiprocessor a block, without covering
    more than a quarter beyond C."""
    return _blocks(t, m, n, batches) >= sms and _padding(t, m, n) <= 1.25


def _choose_async[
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
    """Launch the `cp.async` kernel with the tile and K split for the shape.

    The rules come from two sweeps, measured in cycles: 17 tiles and 1 to
    16 splits over 24 shapes (squares, linear layers at batch 64 and 256
    forward and backward, long K, few rows), and 6 tiles in 1 to 16 slices
    over 27 shapes with K from 1024 to 16384. A long K runs in slices where
    that costs no time: one sum per thread over K = 4096 is off by 9 times
    as much as slices of 512. In order:

    1. 128 x 128 tiles, if they give every multiprocessor two blocks, or
       one block and K is at least 512: they read A and B least often.
       Never in slices: their arithmetic bounds the time, and slices took
       16 to 34% longer.
    2. With at most 32 rows, 32 x 64 tiles if they fill the GPU; with K
       from 4096 in 2 ordered slices, which cost nothing (4 took 11%
       longer).
    3. 64 x 64, then 32 x 32 tiles, the first that fills the GPU. A larger
       tile with fewer blocks lost: on the [128 x 3136] weight gradient of
       a linear layer with K = 256, 128 x 64 tiles took 21% longer than
       64 x 64. With a long K, 64 x 64 tiles in slices replace both:
       - 64 x 64 fills the GPU and K is at least 4096: ordered slices of
         512, at most 16. From 2048 to 4095, eight equal slices when both
         the output tiles and their K steps are full.
       - Only 32 x 32 fills it and K is at least 1024: with fewer than 16
         tiles of 64 x 64, partial products as in rule 5 (the slices of a
         tile all run at once, and ordered ones would wait for each
         other); else ordered slices of 256 to 512, at least 3 blocks per
         multiprocessor. If 64 x 64 tiles cover more than a quarter beyond
         C, only from K = 4096.
    4. Otherwise the tiles cannot fill the GPU. With K below 192, 32 x 32
       tiles without a split: the sums of a split need a second kernel,
       which costs more than it saves. Else K is split so that about 1.8
       blocks of 32 x 32 run per multiprocessor, with chunks of at least
       64. A [256 x 128] product with K = 784 ran 2.2 times faster this
       way than with 128 x 128 tiles and K split 24 times.
    5. If such chunks would be longer than 1024, 64 x 64 tiles with K in
       chunks of at least 128 (K up to 16384), or the 256-thread 64 x 64
       tiles split for one block per multiprocessor (longer K)."""
    var policy = _policy(ctx)
    var sms = policy.sms

    @always_inline
    @__parameter
    def run[T: Tiles](splits: Int) raises:
        _launch[dtype, A, B, C, T, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches, splits
        )

    @always_inline
    @__parameter
    def ordered[T: Tiles](slices: Int) raises:
        _launch[dtype, A, B, C, T, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches, slices, True
        )

    var large = _blocks(LARGE, m, n, batches)
    if _padding(LARGE, m, n) <= 1.25 and (
        large >= 2 * sms or (large >= sms and k >= 512)
    ):
        run[LARGE](1)
    elif m <= 32 and _blocks(ROWS_32, m, n, batches) >= sms:
        if k >= 4096:
            ordered[ROWS_32](2)
        else:
            run[ROWS_32](1)
    elif _fills(TILE_64, m, n, batches, sms):
        if k >= 4096:
            ordered[TILE_64](min(k // 512, 16))
        elif (
            C.SLICES
            and batches == 1
            and k >= policy.settings.fp32_ordered_min_k
            and k % (8 * TILE_64.bk) == 0
            and m % TILE_64.bm == 0
            and n % TILE_64.bn == 0
        ):
            # Spread the last partial wave across eight shorter sums.
            # Partial tiles can cost more to revisit than this saves.
            ordered[TILE_64](8)
        else:
            run[TILE_64](1)
    elif _fills(SMALL, m, n, batches, sms) or k < 192:
        var blocks = _blocks(TILE_64, m, n, batches)
        if k < 1024:
            run[SMALL](1)
        elif blocks < 16:
            run[SPLIT_64](max(1, min(ceildiv(16 * sms, 9 * blocks), k // 128)))
        elif _padding(TILE_64, m, n) <= 1.25:
            ordered[TILE_64](
                min(max(ceildiv(3 * sms, blocks), k // 512), k // 256, 16)
            )
        elif k >= 4096:
            ordered[TILE_64](min(k // 512, 16))
        else:
            run[SMALL](1)
    else:
        var target = 16 * sms
        var splits = max(
            1, min(ceildiv(target, 9 * _blocks(SMALL, m, n, batches)), k // 64)
        )
        if k // splits <= 1024:
            run[SMALL](splits)
        elif k <= 16384:
            run[SPLIT_64](
                max(
                    1,
                    min(
                        ceildiv(target, 9 * _blocks(SPLIT_64, m, n, batches)),
                        k // 128,
                    ),
                )
            )
        else:
            run[MEDIUM](_splits[True](MEDIUM, m, n, k, batches, sms))


def _gather[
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
    """Launch a product of PIPELINED operands with the tile for its rows:
    the tile areas of `_choose` do not rank these, which a sweep over the
    convolutions of the benchmarks did."""
    var policy = _policy(ctx)
    var sms = policy.sms

    @always_inline
    @__parameter
    def run[T: Tiles]() raises:
        _launch[dtype, A, B, C, T, accumulate](
            ctx,
            c,
            a,
            b,
            ga,
            gb,
            gc,
            m,
            n,
            k,
            batches,
            _splits[True](T, m, n, k, batches, sms),
        )

    comptime if B.K_CONTIGUOUS:
        if m > 32:
            run[GATHER_K64]()
        else:
            run[GATHER_K32]()
    else:
        if m > 96:
            run[LARGE]()
        elif m > 32:
            run[GATHER_64]()
        elif m > 16:
            run[GATHER_32]()
        else:
            run[GATHER_16]()


def gemm[
    dtype: DType,
    //,
    A: Operand,
    B: Operand,
    C: Output,
    accumulate: Bool = False,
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
    batches: Int = 1,
    tf32: Bool = False,
) raises:
    """Queue C = A B (or C += A B) for each batch.

    It picks the tile size from the shape, and splits K when the tiles
    alone cannot fill the GPU but K is long. With `tf32`, float32 operands
    that move by a step along K (not a convolution's gathers) go to the
    tensor cores (`tensor_core.mojo`).

    Parameters:
        dtype: The element type.
        A: How to read A, [m, k].
        B: How to read B, [k, n].
        C: How to write C, [m, n].
        accumulate: Whether to add to C instead of overwriting it.

    Args:
        ctx: The context of the GPU that holds the memory.
        c: The output.
        a: The first operand.
        b: The second operand.
        ga: The geometry of A, as `A` reads it.
        gb: The geometry of B, as `B` reads it.
        gc: The geometry of C, as `C` writes it.
        m: Rows of A and C.
        n: Columns of B and C.
        k: Columns of A and rows of B.
        batches: The number of products.
        tf32: Whether float32 products may round their inputs to TF32 on
            tensor cores.

    Raises:
        An error if a launch fails.
    """
    if m == 0 or n == 0:
        return
    if k == 0:
        # An empty sum: C = 0, or C unchanged.
        comptime if not accumulate:
            var zero = Geometry(0)
            _launch[dtype, A, B, C, MEDIUM, False](
                ctx, c, a, b, zero, zero, gc, m, n, 0, batches, 1
            )
        return

    comptime if (
        dtype == DType.bfloat16 and A.AFFINE and B.AFFINE and A.RUNS and B.RUNS
    ):
        # bfloat16 on tensor cores, float32 sums.
        choose_mma[A, B, C, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches
        )
    elif (
        size_of[dtype]() == 4
        and (A.AFFINE or A.PIPELINED)
        and (B.AFFINE or B.PIPELINED)
        and (A.PIPELINED or B.PIPELINED)
    ):
        comptime if dtype == DType.float32:
            if tf32:
                choose_mma[A, B, C, accumulate](
                    ctx,
                    rebind[GpuPointer[DType.float32]](c),
                    rebind[GpuPointer[DType.float32]](a),
                    rebind[GpuPointer[DType.float32]](b),
                    ga,
                    gb,
                    gc,
                    m,
                    n,
                    k,
                    batches,
                )
                return
        _gather[A, B, C, accumulate](ctx, c, a, b, ga, gb, gc, m, n, k, batches)
    elif size_of[dtype]() == 4 and A.AFFINE and B.AFFINE:
        comptime if dtype == DType.float32:
            if tf32:
                choose_mma[A, B, C, accumulate](
                    ctx,
                    rebind[GpuPointer[DType.float32]](c),
                    rebind[GpuPointer[DType.float32]](a),
                    rebind[GpuPointer[DType.float32]](b),
                    ga,
                    gb,
                    gc,
                    m,
                    n,
                    k,
                    batches,
                )
                return
        _choose_async[A, B, C, accumulate](
            ctx, c, a, b, ga, gb, gc, m, n, k, batches
        )
    else:
        _choose[
            dtype,
            A,
            B,
            C,
            accumulate,
            STAGED_LARGE,
            STAGED_MEDIUM,
            STAGED_SKINNY,
            STAGED_WIDE,
            STAGED_SMALL,
        ](ctx, c, a, b, ga, gb, gc, m, n, k, batches)
