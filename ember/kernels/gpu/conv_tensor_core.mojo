"""2D convolution of bfloat16 tensors on tensor cores.

All three passes of 3-wide and 5 x 5 convolutions use stride-1 gathers
with `mma.sync.m16n8k16` on swizzled 16-bit tiles as in `tensor_core.mojo`. The
gathered operand does not come through `cp.async`, which has no 2-byte copy
and needs aligned sources. Each thread loads it into registers and stores it
in shared memory 16 bytes at a time, while the tensor cores work on the tile
before (two stages).

A gather is cheap because of what a row of the image holds. For one input
channel and one kernel row, the three kernel columns of 8 neighbouring
output positions read the same 10 input elements, shifted by 0, 1 and 2. A
thread loads those 10 elements once, as the 6 aligned 4-byte words that
hold them, and shifts three 16-byte chunks out of them (`_fetch`,
`_chunks`): 6 loads for 24 elements of the tile. Each 5x5 gather
uses 7 words covering 12 elements to form 5 chunks. So that 8 neighbouring
positions always lie in one row of the image, the product counts the
positions of a row up to a multiple of 8; the columns past the row are
computed and not stored.

A 1 x 1 gather treats each image plane as one row and processes 32
channels per tile. At stride two, eight 3-wide windows span 17 input
elements. Nine words cover either alignment. The gather separates the
even and odd halves of adjacent words.

At stride one with overlapping windows a tile holds 16 kernel rows.
It is 48 deep for three columns and 80 deep for five.

| Product | A | B |
| ------- | - | - |
| forward | weight, `cp.async` | input, gathered, one row of the tile per k |
| input gradient | weight, transposed and flipped (`_pack_kernel`) | output gradient, gathered |
| weight gradient | output gradient, rows of positions | input, gathered, one row per (channel, kernel row, kernel column) |

The input gradient of a stride-1 convolution is the forward pass of the
output gradient with the transposed, flipped weight and padding
`kernel - 1 - padding`, so it runs on the forward kernel.

Geometry of the kernels: [0] images, [1] channels of the gathered tensor,
[2] its height, [3] its width, [4] kernel height, [5] padding above,
[6] padding left, [7] rows of positions per image, [8] positions per row,
[9] positions per row up to a multiple of 8, the reciprocals for `divmod32`
of [10] entry 9, [11] entry 7 and [12] entry 4, [13] the elements of the
gathered tensor. The forward kernel reads [14] the row length of the weight
and [15] K; the weight-gradient kernel [14] the output channels and [15]
the elements of the output gradient.
"""

from std.collections import Array
from std.math import ceildiv
from std.sys import inlined_assembly, size_of
from std.utils.static_tuple import StaticTuple

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    barrier,
    block_idx,
    global_idx,
    thread_idx,
)
from max.gpu.host import DeviceBuffer, DeviceContext, FuncAttribute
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
    Output,
    Strided,
    StridedOutput,
    _add_partials,
    divmod32,
    reciprocal_bits,
)
from ember.kernels.gpu.tensor_core import (
    MMA_32x64,
    _gemm_mma16_kernel,
    shared_bytes,
    _lanes16,
    _load16_a,
    _load16_b,
    _mma16_step,
    _swz,
)


comptime KERNEL_W = 3
"""Default kernel width for the stride-1 gathers."""

comptime _PAIRS = 16
"""(channel, kernel row) pairs in one tile of the forward kernel."""

comptime _FK = _PAIRS * KERNEL_W
"""Depth of a tile of the forward kernel: 48, three k steps of 16."""

comptime _KC = Strided[True, True]
"""Marks a shared tile whose rows run along k, for `_lanes16`."""

comptime _KM = Strided[False, True]
"""Marks a shared tile with one row per k."""

comptime _U32 = DType.uint32
comptime _Raw[stride: Int] = SIMD[_U32, 8 * stride]
"""Stride two needs nine words to span eight 3-wide windows."""

comptime _Words = _Raw[1]
"""What `_fetch` returns: up to seven words and the bit shift in lane 7."""


@fieldwise_init
struct GatherTiles(ImplicitlyCopyable):
    """A tile configuration of the convolution kernels."""

    var bm: Int
    """Rows of C per block."""
    var bn: Int
    """Columns of C per block."""
    var bk: Int
    """Depth of a tile, in elements."""
    var wm: Int
    """Rows of C per warp, a multiple of 16."""
    var wn: Int
    """Columns of C per warp, a multiple of 16."""

    def _weight_row(self) -> Int:
        """Forward weight row padded for the shared-memory swizzle,
        which permutes groups of eight 8-element chunks."""
        return ceildiv(self.bk, 64) * 64

    def threads(self) -> Int:
        """Threads per block.

        Returns:
            32 per warp tile.
        """
        return 32 * (self.bm // self.wm) * (self.bn // self.wn)


comptime FWD_5 = GatherTiles(32, 64, _PAIRS * 5, 16, 32)
"""Five k steps cover sixteen 5-wide kernel rows."""


comptime FWD_64 = GatherTiles(64, 64, _FK, 32, 32)
"""Forward pass and input gradient with more than 32 rows."""

comptime FWD_32 = GatherTiles(32, 64, _FK, 16, 32)
"""17 to 32 rows."""

comptime FWD_32_WIDE = GatherTiles(32, 128, _FK, 32, 32)
"""17 to 32 rows with a short K and many columns."""

comptime FWD_16 = GatherTiles(16, 128, _FK, 16, 32)
"""Up to 16 rows."""

comptime WGRAD_64 = GatherTiles(64, 96, 64, 32, 48)
"""Weight gradient with more than 32 rows: 96 columns are 32 pairs of
(channel, kernel row)."""

comptime WGRAD_64_WINDOWS = GatherTiles(64, 96, 64, 16, 48)
"""The same when the output gradient goes through registers: 8 warps
share its windows."""

comptime WGRAD_32 = GatherTiles(32, 144, 64, 16, 48)
"""Up to 32 rows."""


comptime WGRAD_5 = GatherTiles(64, 80, 64, 16, 80)
"""For 5 x 5 weights, 80 columns hold 16 whole kernel rows."""


@always_inline
def _shf(lo: UInt32, hi: UInt32, sh: UInt32) -> UInt32:
    """The low 32 bits of (hi:lo) >> sh, for sh from 0 to 32: one
    instruction."""
    return inlined_assembly[
        "shf.r.clamp.b32 $0, $1, $2, $3;",
        UInt32,
        constraints="=r,r,r,r",
        has_side_effect=False,
    ](lo, hi, sh)


@always_inline
def _fetch[
    dtype: DType, //, kw: Int = KERNEL_W, stride: Int = 1
](p: GpuPointer[dtype], e: Int, lo4: Int, hi4: Int) -> _Raw[stride]:
    """The aligned words for eight windows of width `kw`. The last lane holds
    the bit at which element e starts in the first word (0 or 16).

    `e` may be before the tensor or its last elements past it (the padding
    of a convolution, masked later). A word with no byte of the tensor is
    not read and is 0: `lo4` and `hi4` are the addresses of the first and
    the last word that hold one. A word that holds one lies in the same
    page as that byte, so the loads never leave mapped memory."""
    comptime assert (stride == 1 and (kw == 1 or kw == 3 or kw == 5)) or (
        stride == 2 and kw == 3
    )
    comptime words = (7 * stride + kw) // 2 + 1
    var a = Int(p) + 2 * e
    var a4 = a & ~3
    var w = _Raw[stride](0)
    if a4 >= lo4 and a4 + 4 * (words - 1) <= hi4:
        var wp = GpuPointer[_U32](unsafe_from_address=a4)
        comptime for j in range(words):
            w[j] = wp.unsafe_load(j)
    else:
        comptime for j in range(words):
            var aj = a4 + 4 * j
            if aj >= lo4 and aj <= hi4:
                w[j] = GpuPointer[_U32](unsafe_from_address=aj).unsafe_load(0)
    w[8 * stride - 1] = UInt32((a & 2) * 8)
    return w


@always_inline
def _shr(x: UInt32, n: UInt32) -> UInt32:
    """x >> n, and 0 for n of 32 or more (a shift in LLVM is undefined
    there, the instruction is not)."""
    return inlined_assembly[
        "shr.u32 $0, $1, $2;",
        UInt32,
        constraints="=r,r,r",
        has_side_effect=False,
    ](x, n)


@always_inline
def _shl(x: UInt32, n: UInt32) -> UInt32:
    """x << n, and 0 for n of 32 or more."""
    return inlined_assembly[
        "shl.b32 $0, $1, $2;",
        UInt32,
        constraints="=r,r,r",
        has_side_effect=False,
    ](x, n)


@always_inline
def _tail_mask[words: Int, stride: Int = 1](n: Int32) -> _Raw[stride]:
    """A mask of `words` words of two 16-bit elements each: all bits of
    the first `n` elements (none for n <= 0). Three instructions a word."""
    var bits = 16 * min(n, Int32(2 * words))
    var m = _Raw[stride](0)
    comptime for j in range(words):
        m[j] = _shr(
            UInt32(0xFFFFFFFF), UInt32(max(Int32(32 * j + 32) - bits, 0))
        )
    return m


@always_inline
def _window_mask[
    kw: Int = KERNEL_W, stride: Int = 1
](col: Int32, width: Int32) -> _Raw[stride]:
    """Mask the 7 * stride + kw elements starting at col (at least 1 - kw)."""
    var m = _tail_mask[(7 * stride + kw + 1) // 2, stride](width - col)
    # Flipping a 5-wide kernel can put four elements before the row.
    comptime for j in range(kw // 2):
        m[j] &= _shl(
            UInt32(0xFFFFFFFF), UInt32(16 * max(-col - Int32(2 * j), 0))
        )
    return m


@always_inline
def _window[
    kw: Int = KERNEL_W, stride: Int = 1
](w: _Raw[stride], m: _Raw[stride]) -> _Raw[stride]:
    """Align the first element to bit zero and mask the padding."""
    var x = _Raw[stride](0)
    comptime for j in range((7 * stride + kw + 1) // 2):
        x[j] = _shf(w[j], w[j + 1], w[8 * stride - 1]) & m[j]
    return x


@always_inline
def _chunks[
    kw: Int = KERNEL_W, stride: Int = 1
](x: _Raw[stride]) -> Array[SIMD[_U32, 4], kw]:
    """One eight-element chunk for each horizontal kernel offset."""
    var out = Array[SIMD[_U32, 4], kw](fill=SIMD[_U32, 4](0))
    comptime for d in range(kw):
        comptime for j in range(4):
            comptime i = d // 2 + j
            comptime if stride == 2:
                # The two halves of each word are consecutive positions.
                # Select even or odd halves from adjacent words.
                comptime t = 2 * j + d // 2
                comptime if d % 2 == 0:
                    out[d][j] = (x[t] & UInt32(65535)) | (x[t + 1] << 16)
                else:
                    out[d][j] = (x[t] >> 16) | (x[t + 1] & UInt32(0xFFFF0000))
            elif d % 2 == 0:
                out[d][j] = x[i]
            else:
                out[d][j] = _shf(x[i], x[i + 1], 16)
    return out^


comptime _SharedOf[dtype: DType] = Pointer[
    Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED
]


@always_inline
def _put[dtype: DType](s: _SharedOf[dtype], at: Int, v: SIMD[_U32, 4]):
    """Store a chunk of 8 elements at element `at` of a shared tile."""
    s.unsafe_offset(at).unsafe_bitcast[Scalar[_U32]]().unsafe_store[
        alignment=16
    ](0, v)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tiles.threads()))
)
def _conv16_kernel[
    dtype: DType,
    vector: Bool,
    has_bias: Bool,
    tiles: GatherTiles,
    stride: Int,
    KW: Int,
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    g: Geometry,
    m: Int64,
):
    """y(m, n) = the sum over k of weight(m, k) x(n, k): the forward pass
    of a convolution, with n = (image, row, column up to
    a multiple of 8) and k = (channel, kernel row, kernel column).

    `weight` has rows of g[14] elements that start on 16-byte boundaries,
    with zeros from K on. Each thread copies chunks of it with `cp.async`,
    and gathers the chunks of `x` of one (channel, kernel row) pair at 8
    positions (`_fetch`). The loads of tile j + 1 start before the k steps
    of tile j and are stored to the other stage after them.

    Block (x, y) computes tile y of the rows and tile x of the columns.
    `y` is [images, m, rows, positions per row]: a column past its row is
    not stored. With `vector` a row holds an even number of elements and
    `y` is 4-byte aligned, so a lane stores its two neighbours at once.
    With `has_bias`, bias[m] is added to every element."""
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime WM = tiles.wm
    comptime WN = tiles.wn
    comptime MI = WM // 16
    comptime NI = WN // 8
    comptime WARPS_N = BN // WN
    comptime THREADS = tiles.threads()
    comptime NC = BN // 8
    comptime BK = tiles.bk
    comptime PAIRS = BK // KW
    comptime ROW = tiles._weight_row()
    comptime KC = BK // 8
    comptime UA = ceildiv(BM * KC, THREADS)
    comptime UB = ceildiv(PAIRS * NC, THREADS)
    comptime SA = BM * ROW
    comptime SB = BK * BN
    comptime assert size_of[dtype]() == 2, "16-bit elements"
    comptime assert BK == KW * PAIRS, "whole kernel rows"
    comptime assert WM % 16 == 0 and WN % 16 == 0, "whole m16 and n16 tiles"

    var M = Int(m)
    var images = Int(g[0])
    var planes = Int32(g[1])
    var hs = Int32(g[2])
    var ws = Int32(g[3])
    var kh = Int32(g[4])
    var rows = Int32(g[7])
    var o8 = Int32(g[9])
    var k8 = Int(g[14])
    var K = Int(g[15])
    var N = images * Int(rows) * Int(o8)
    var plane = Int(hs) * Int(ws)
    var lo4 = Int(x) & ~3
    var hi4 = (Int(x) + 2 * Int(g[13]) - 2) & ~3

    var As = external_memory[
        Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
    ]()
    var Bs = As.unsafe_offset(2 * SA)
    var wg = weight.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var wm0 = (warp // WARPS_N) * WM
    var wn0 = (warp % WARPS_N) * WN
    var row0 = Int(block_idx.y) * BM
    var col0 = Int(block_idx.x) * BN

    # A: where this thread's chunks of tile 0 start, and their sizes.
    var oa = Array[Int64, UA](fill=0)
    var size_a = Array[Int32, UA](fill=0)
    comptime for q in range(UA):
        var u = t + q * THREADS
        var r = row0 + u // KC
        if u < BM * KC and r < M:
            oa[q] = Int64(r * k8 + 8 * (u % KC))
            size_a[q] = 16

    # B: per unit (8 positions, one pair per tile), the image row of kernel
    # row 0 and the mask of the window's columns; and for its pair of the
    # next tile to load, the channel, the kernel row and the element where
    # the window starts. A unit past the matrix never loads.
    var row_b = Array[Int32, UB](fill=Int32(-(1 << 30)))
    var mask = Array[_Raw[stride], UB](fill=_Raw[stride](0))
    var ch = Array[Int32, UB](fill=0)
    var ky = Array[Int32, UB](fill=0)
    var at = Array[Int64, UB](fill=0)
    comptime for q in range(UB):
        var u = t + q * THREADS
        var n0 = col0 + 8 * (u % NC)
        if u < PAIRS * NC and n0 < N:
            var row_col = divmod32(Int32(n0), o8, g[10])
            var img_row = divmod32(row_col[0], rows, g[11])
            var r = img_row[1] * Int32(stride) - Int32(g[5])
            var c = row_col[1] * Int32(stride) - Int32(g[6])
            var ch_ky = divmod32(Int32(u // NC), kh, g[12])
            ch[q] = ch_ky[0]
            ky[q] = ch_ky[1]
            at[q] = Int64(
                (Int(img_row[0]) * Int(planes) + Int(ch_ky[0])) * plane
                + (Int(r) + Int(ch_ky[1])) * Int(ws)
                + Int(c)
            )
            row_b[q] = r
            mask[q] = _window_mask[KW, stride](c, ws)
    # A tile later a unit's pair is PAIRS further. The steps are the same
    # for every thread, so no thread divides in the tile loop.
    var pair_step = divmod32(Int32(PAIRS), kh, g[12])
    var at_step = Int64(Int(pair_step[0]) * plane + Int(pair_step[1]) * Int(ws))
    var at_wrap = Int64(plane - Int(kh) * Int(ws))

    @always_inline
    @__parameter
    def issue(j: Int, stage: Int):
        """Start the copies of tile j of the weight."""
        comptime for q in range(UA):
            var u = t + q * THREADS
            if u < BM * KC:
                var kc = u % KC
                var size = size_a[q] if BK * j + 8 * kc < k8 else Int32(0)
                async_copy[16, fill=Scalar[dtype](0)](
                    wg.unsafe_offset(Int(oa[q]) + BK * j if size > 0 else 0),
                    As.unsafe_offset(stage * SA + _swz[ROW](u // KC, kc)),
                    src_size=size,
                )

    @always_inline
    @__parameter
    def fetch() -> Array[_Raw[stride], UB]:
        """Load this thread's windows of the next tile of the input, and
        step to the tile after it."""
        var out = Array[_Raw[stride], UB](fill=_Raw[stride](0))
        comptime for q in range(UB):
            if ch[q] < planes and UInt32(row_b[q] + ky[q]) < UInt32(hs):
                out[q] = _fetch[KW, stride](x, Int(at[q]), lo4, hi4)
            ch[q] += pair_step[0]
            ky[q] += pair_step[1]
            at[q] += at_step
            if ky[q] >= kh:
                ky[q] -= kh
                ch[q] += 1
                at[q] += at_wrap
        return out^

    @always_inline
    @__parameter
    def put(raw: Array[_Raw[stride], UB], stage: Int):
        """Shift the chunks out of the windows and store them."""
        comptime for q in range(UB):
            var u = t + q * THREADS
            if u < PAIRS * NC:
                var ch = _chunks[KW, stride](
                    _window[KW, stride](raw[q], mask[q])
                )
                comptime for d in range(KW):
                    _put(
                        Bs,
                        stage * SB + _swz[BN](KW * (u // NC) + d, u % NC),
                        ch[d],
                    )

    var acc = Array[Array[Float32, 4], MI * NI](fill=Array[Float32, 4](fill=0))
    var n_tiles = ceildiv(K, BK)
    issue(0, 0)
    async_copy_commit_group()
    put(fetch(), 0)
    async_copy_wait_group(0)
    barrier()
    # Tile 1 loads while the k steps of tile 0 run.
    var raw = Array[_Raw[stride], UB](fill=_Raw[stride](0))
    if n_tiles > 1:
        issue(1, 1)
        async_copy_commit_group()
        raw = fetch()
    var la = _lanes16[_KC, BM, ROW, BK // 16, True](lane, wm0)
    var lb = _lanes16[_KM, BN, BK, NI // 2, False](lane, wn0)
    var pa = As
    var pb = Bs
    var fa = _load16_a[dtype, _KC, MI, BM, ROW, 0](pa, la)
    var fb = _load16_b[dtype, _KM, NI, BN, BK, 0](pb, lb)
    for j in range(n_tiles):
        var nxt = (j + 1) % 2
        comptime for step in range(BK // 16):
            var na: Array[SIMD[dtype, 8], MI]
            var nb: Array[SIMD[dtype, 4], NI]
            comptime if step == BK // 16 - 1:
                # Branches keep these stores after the k steps before
                # them. Without a branch the shifts of `put` are scheduled
                # next to the loads of `fetch`, and every warp waits for
                # global memory.
                if j + 1 < n_tiles:
                    put(raw, nxt)
                    async_copy_wait_group(0)
                    barrier()
                    # Every thread has loaded its last fragments of tile
                    # j, so its stage is free: tile j + 2 loads during
                    # the k steps until the next barrier.
                    if j + 2 < n_tiles:
                        issue(j + 2, j % 2)
                        async_copy_commit_group()
                        raw = fetch()
                pa = As.unsafe_offset(nxt * SA)
                pb = Bs.unsafe_offset(nxt * SB)
                na = _load16_a[dtype, _KC, MI, BM, ROW, 0](pa, la)
                nb = _load16_b[dtype, _KM, NI, BN, BK, 0](pb, lb)
            else:
                na = _load16_a[dtype, _KC, MI, BM, ROW, step + 1](pa, la)
                nb = _load16_b[dtype, _KM, NI, BN, BK, step + 1](pb, lb)
            _mma16_step[dtype, MI, NI](fa, fb, acc)
            fa = na^
            fb = nb^

    # Results: a lane holds rows gq and gq + 8 of each m16 tile, and of
    # each n8 tile the columns 2 q4 and 2 q4 + 1. The 8 columns of an n8
    # tile lie in one row of one image, so one division serves them.
    var gq = lane // 4
    var q4 = lane % 4
    var valid = Int(g[8])
    var out_plane = Int(rows) * valid
    var shift = Array[Float32, 2 * MI](fill=0)
    comptime if has_bias:
        comptime for i in range(2 * MI):
            var r = row0 + wm0 + 16 * (i // 2) + gq + 8 * (i % 2)
            if r < M:
                shift[i] = bias.unsafe_load(r).cast[DType.float32]()
    comptime for ni in range(NI):
        var n8 = col0 + wn0 + 8 * ni
        if n8 < N:
            var row_col = divmod32(Int32(n8), o8, g[10])
            var img_row = divmod32(row_col[0], rows, g[11])
            var col = Int(row_col[1]) + 2 * q4
            var at = (
                Int(img_row[0]) * M * out_plane + Int(img_row[1]) * valid + col
            )
            comptime for i in range(2 * MI):
                var r = row0 + wm0 + 16 * (i // 2) + gq + 8 * (i % 2)
                if r < M and col < valid:
                    ref v = acc[(i // 2) * NI + ni]
                    var value = (
                        SIMD[DType.float32, 2](
                            v[2 * (i % 2)], v[2 * (i % 2) + 1]
                        )
                        + shift[i]
                    ).cast[dtype]()
                    comptime if vector:
                        y.unsafe_store[alignment=4](at + r * out_plane, value)
                    else:
                        y.unsafe_store(at + r * out_plane, value[0])
                        if col + 1 < valid:
                            y.unsafe_store(at + r * out_plane + 1, value[1])


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tiles.threads()))
)
def _conv16_wgrad_kernel[
    dtype: DType,
    kw: Int,
    stride: Int,
    aligned: Bool,
    C: Output,
    tiles: GatherTiles,
    accumulate: Bool,
    cdtype: DType,
](
    dw: GpuPointer[cdtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    g: Geometry,
    gc: Geometry,
    k_chunk: Int64,
):
    """dw(m, n) = the sum over k of dy(m, k) x(n, k): the weight gradient
    of a convolution, with m the output channel,
    n = (channel, kernel row, kernel column) and k = (image, row, column
    up to a multiple of 8).

    Both tiles have rows along k. A chunk of A is 8 positions of one row
    of the output gradient: one `cp.async` if `aligned` (rows of a multiple
    of 8, 16-byte aligned), otherwise a window through registers, masked
    past the row. A unit of B is the window of the input under 8 positions
    for one (channel, kernel row): its chunks go to the rows of the
    kernel columns. Block (x, y, z) computes tile y of the rows and
    tile x of the columns over chunk z of K."""
    comptime BM = tiles.bm
    comptime BN = tiles.bn
    comptime BK = tiles.bk
    comptime WM = tiles.wm
    comptime WN = tiles.wn
    comptime MI = WM // 16
    comptime NI = WN // 8
    comptime WARPS_N = BN // WN
    comptime THREADS = tiles.threads()
    comptime KC = BK // 8
    comptime PB = BN // kw
    comptime STEPS = BK // 16
    comptime UA = ceildiv(BM * KC, THREADS)
    comptime UB = ceildiv(PB * KC, THREADS)
    comptime SA = BM * BK
    comptime SB = BN * BK
    comptime assert size_of[dtype]() == 2, "16-bit elements"
    comptime assert BN % (16 * kw) == 0, "bn: whole kernel rows, n16"
    comptime assert BK % 16 == 0, "bk: a multiple of 16"
    comptime assert WM % 16 == 0 and WN % 16 == 0, "whole m16 and n16 tiles"
    comptime assert THREADS % KC == 0, "a thread's chunks share their k"

    var images = Int(g[0])
    var channels = Int32(g[1])
    var h = Int32(g[2])
    var w = Int32(g[3])
    var kh = Int32(g[4])
    var oh = Int32(g[7])
    var ow = Int32(g[8])
    var o8 = Int32(g[9])
    var M = Int(g[14])
    var N = Int(channels) * Int(kh) * kw
    var K = images * Int(oh) * Int(o8)
    var image = Int(channels) * Int(h) * Int(w)
    var out_image = M * Int(oh) * Int(ow)
    var lo4 = Int(x) & ~3
    var hi4 = (Int(x) + 2 * Int(g[13]) - 2) & ~3
    var dlo4 = Int(dy) & ~3
    var dhi4 = (Int(dy) + 2 * Int(g[15]) - 2) & ~3

    var As = external_memory[
        Scalar[dtype], address_space=AddressSpace.SHARED, alignment=16
    ]()
    var Bs = As.unsafe_offset(2 * SA)
    var dg = dy.unsafe_address_space_cast[AddressSpace.GLOBAL]()
    var t = Int(thread_idx.x)
    var lane = t % 32
    var warp = t // 32
    var wm0 = (warp // WARPS_N) * WM
    var wn0 = (warp % WARPS_N) * WN
    var row0 = Int(block_idx.y) * BM
    var col0 = Int(block_idx.x) * BN
    var z = Int(block_idx.z)
    var k_begin = z * Int(k_chunk)
    var k_end = min(K, k_begin + Int(k_chunk))
    # This thread's chunks of both tiles are at the same 8 k of a tile.
    var kc = t % KC

    # A: per chunk, the offset of its output channel in the first image;
    # -1 for a row past the matrix.
    var base_a = Array[Int64, UA](fill=-1)
    comptime for q in range(UA):
        var u = t + q * THREADS
        var r = row0 + u // KC
        if u < BM * KC and r < M:
            base_a[q] = Int64(r * Int(oh) * Int(ow))

    # B: per unit, the element of its channel and kernel row at position
    # (0, 0) of an image, and the kernel row less the padding; a huge row
    # for a pair past the matrix.
    var base_b = Array[Int64, UB](fill=0)
    var row_b = Array[Int32, UB](fill=Int32(-(1 << 30)))
    comptime for q in range(UB):
        var u = t + q * THREADS
        var ch_ky = divmod32(Int32(col0 // kw + u // KC), kh, g[12])
        if u < PB * KC and ch_ky[0] < channels:
            var r = ch_ky[1] - Int32(g[5])
            base_b[q] = Int64(
                Int(ch_ky[0]) * Int(h) * Int(w) + Int(r) * Int(w) - Int(g[6])
            )
            row_b[q] = r

    # Where this thread's 8 k of the next tile to load lie: the k, and its
    # image, row and column. A tile later they are BK further. The steps
    # are the same for every thread, so no thread divides in the tile loop.
    var k_at = k_begin + 8 * kc
    var first_rc = divmod32(Int32(k_at), o8, g[10])
    var first_ir = divmod32(first_rc[0], oh, g[11])
    var img = first_ir[0]
    var row = first_ir[1]
    var col = first_rc[1]
    var step_rc = divmod32(Int32(BK), o8, g[10])
    var step_ir = divmod32(step_rc[0], oh, g[11])
    # The masks depend only on the column. It is the same in every tile
    # when a tile covers whole rows.
    var varying = step_rc[1] != 0
    var wmask = _Raw[stride](0)
    var tmask = _Words(0)

    @always_inline
    @__parameter
    def masks():
        """The masks of the tile to load: the window's columns inside the
        image, and the positions inside the row."""
        wmask = _window_mask[kw, stride](col * Int32(stride) - Int32(g[6]), w)
        tmask = _tail_mask[4](ow - col)

    @always_inline
    @__parameter
    def issue(stage: Int) -> Array[_Words, UA]:
        """Start the copies of the next tile of the output gradient, or
        load its windows."""
        var out = Array[_Words, UA](fill=_Words(0))
        var inside = k_at < k_end
        var pos = Int(img) * out_image + Int(row) * Int(ow) + Int(col)
        comptime for q in range(UA):
            var u = t + q * THREADS
            if u < BM * KC:
                var ok = inside and base_a[q] >= 0
                comptime if aligned:
                    async_copy[16, fill=Scalar[dtype](0)](
                        dg.unsafe_offset(Int(base_a[q]) + pos if ok else 0),
                        As.unsafe_offset(stage * SA + _swz[BK](u // KC, kc)),
                        src_size=Int32(16) if ok else Int32(0),
                    )
                else:
                    if ok:
                        out[q] = _fetch(dy, Int(base_a[q]) + pos, dlo4, dhi4)
        return out^

    @always_inline
    @__parameter
    def put_a(raw: Array[_Words, UA], stage: Int):
        """Store the windows of the output gradient, masked past the row."""
        comptime if not aligned:
            comptime for q in range(UA):
                var u = t + q * THREADS
                if u < BM * KC:
                    var xw = _window(raw[q], tmask)
                    _put(
                        As,
                        stage * SA + _swz[BK](u // KC, kc),
                        SIMD[_U32, 4](xw[0], xw[1], xw[2], xw[3]),
                    )

    @always_inline
    @__parameter
    def fetch() -> Array[_Raw[stride], UB]:
        """Load this thread's windows of the next tile of the input, and
        step to the tile after it."""
        var out = Array[_Raw[stride], UB](fill=_Raw[stride](0))
        var inside = k_at < k_end
        var pos = Int(img) * image + (Int(row) * Int(w) + Int(col)) * stride
        comptime for q in range(UB):
            if inside and UInt32(row * Int32(stride) + row_b[q]) < UInt32(h):
                out[q] = _fetch[kw, stride](x, Int(base_b[q]) + pos, lo4, hi4)
        k_at += BK
        img += step_ir[0]
        row += step_ir[1]
        col += step_rc[1]
        if col >= o8:
            col -= o8
            row += 1
        if row >= oh:
            row -= oh
            img += 1
        return out^

    @always_inline
    @__parameter
    def put(raw: Array[_Raw[stride], UB], stage: Int):
        """Shift the chunks out of the windows and store them. Positions
        past the row are 0 in both tiles."""
        var tail = SIMD[_U32, 4](tmask[0], tmask[1], tmask[2], tmask[3])
        comptime for q in range(UB):
            var u = t + q * THREADS
            if u < PB * KC:
                var ch = _chunks[kw, stride](_window[kw, stride](raw[q], wmask))
                comptime for d in range(kw):
                    var v = ch[d]
                    if o8 != ow:
                        v &= tail
                    _put(
                        Bs,
                        stage * SB + _swz[BK](kw * (u // KC) + d, kc),
                        v,
                    )

    var acc = Array[Array[Float32, 4], MI * NI](fill=Array[Float32, 4](fill=0))
    if k_begin < k_end:
        var n_tiles = ceildiv(k_end - k_begin, BK)
        masks()
        var ra = issue(0)
        async_copy_commit_group()
        var raw = fetch()
        put_a(ra, 0)
        put(raw, 0)
        async_copy_wait_group(0)
        barrier()
        # Tile 1 loads while the k steps of tile 0 run.
        if n_tiles > 1:
            if varying:
                masks()
            ra = issue(1)
            async_copy_commit_group()
            raw = fetch()
        var la = _lanes16[_KC, BM, BK, STEPS, True](lane, wm0)
        var lb = _lanes16[_KC, BN, BK, STEPS, False](lane, wn0)
        var pa = As
        var pb = Bs
        var fa = _load16_a[dtype, _KC, MI, BM, BK, 0](pa, la)
        var fb = _load16_b[dtype, _KC, NI, BN, BK, 0](pb, lb)
        for j in range(n_tiles):
            var nxt = (j + 1) % 2
            comptime for step in range(STEPS):
                var na: Array[SIMD[dtype, 8], MI]
                var nb: Array[SIMD[dtype, 4], NI]
                comptime if step == STEPS - 1:
                    # See the forward kernel for the branches and for when
                    # a stage is free.
                    if j + 1 < n_tiles:
                        put_a(ra, nxt)
                        put(raw, nxt)
                        async_copy_wait_group(0)
                        barrier()
                        if j + 2 < n_tiles:
                            if varying:
                                masks()
                            ra = issue(j % 2)
                            async_copy_commit_group()
                            raw = fetch()
                    pa = As.unsafe_offset(nxt * SA)
                    pb = Bs.unsafe_offset(nxt * SB)
                    na = _load16_a[dtype, _KC, MI, BM, BK, 0](pa, la)
                    nb = _load16_b[dtype, _KC, NI, BN, BK, 0](pb, lb)
                else:
                    na = _load16_a[dtype, _KC, MI, BM, BK, step + 1](pa, la)
                    nb = _load16_b[dtype, _KC, NI, BN, BK, step + 1](pb, lb)
                _mma16_step[dtype, MI, NI](fa, fb, acc)
                fa = na^
                fb = nb^

    var gq = lane // 4
    var q4 = lane % 4
    comptime for mi in range(MI):
        comptime for hh in range(2):
            var r = row0 + wm0 + 16 * mi + gq + 8 * hh
            if r < M:
                comptime for ni in range(NI):
                    ref v = acc[mi * NI + ni]
                    C.store[cdtype, DType.float32, 2, accumulate](
                        dw,
                        gc,
                        z,
                        r,
                        col0 + wn0 + 8 * ni + 2 * q4,
                        SIMD[DType.float32, 2](v[2 * hh], v[2 * hh + 1]),
                        M,
                        N,
                    )


def _pack_kernel[
    dtype: DType, flip: Bool
](
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    rows: Int64,
    k8: Int64,
    k: Int64,
    taps: Int64,
):
    """dst, [rows, k8], row-major with zeros from k on, from the weight
    `src`: the weight itself, [rows, k], or with `flip` the weight of the
    input gradient, dst(c, (o, tap)) = src[o, c, taps - 1 - tap] for a
    weight [k / taps, rows, taps]."""
    var i = Int(global_idx.x)
    var r = i // Int(k8)
    if r >= Int(rows):
        return
    var kk = i - r * Int(k8)
    var v = Scalar[dtype](0)
    if kk < Int(k):
        comptime if flip:
            var o = kk // Int(taps)
            var tap = kk - o * Int(taps)
            v = src.unsafe_load(
                (o * Int(rows) + r) * Int(taps) + Int(taps) - 1 - tap
            )
        else:
            v = src.unsafe_load(r * Int(k) + kk)
    dst.unsafe_store(i, v)


def _pack[
    dtype: DType, flip: Bool
](
    ctx: DeviceContext,
    weight: GpuPointer[dtype],
    rows: Int,
    k: Int,
    taps: Int,
) raises -> DeviceBuffer[dtype]:
    """Queue `_pack_kernel` into a new buffer. The caller keeps the
    buffer until it has queued the kernels that read it."""
    var k8 = ceildiv(k, 8) * 8
    var packed = ctx.enqueue_create_buffer[dtype](rows * k8)
    var p = GpuPointer[dtype](unsafe_from_address=Int(packed.unsafe_ptr()))
    ctx.enqueue_function[_pack_kernel[dtype, flip]](
        p,
        weight,
        Int64(rows),
        Int64(k8),
        Int64(k),
        Int64(taps),
        grid_dim=ceildiv(rows * k8, 256),
        block_dim=256,
    )
    return packed^


def _gather_geometry(
    images: Int,
    channels: Int,
    var height: Int,
    var width: Int,
    kernel_h: Int,
    pad_y: Int,
    pad_x: Int,
    var rows: Int,
    var cols: Int,
    pointwise: Bool = False,
) -> Geometry:
    """Entries 0 to 13 of the kernels' geometry (see the module)."""
    if pointwise:
        width *= height
        height = 1
        cols *= rows
        rows = 1
    var g = Geometry(0)
    var c8 = ceildiv(cols, 8) * 8
    g[0] = Int64(images)
    g[1] = Int64(channels)
    g[2] = Int64(height)
    g[3] = Int64(width)
    g[4] = Int64(kernel_h)
    g[5] = Int64(pad_y)
    g[6] = Int64(pad_x)
    g[7] = Int64(rows)
    g[8] = Int64(cols)
    g[9] = Int64(c8)
    g[10] = reciprocal_bits(c8)
    g[11] = reciprocal_bits(rows)
    g[12] = reciprocal_bits(kernel_h)
    g[13] = Int64(images * channels * height * width)
    return g


def gather_fits(
    images: Int,
    kernel_w: Int,
    stride: Int,
    padding: Int,
    rows: Int,
    cols: Int,
    kernel_h: Int = 0,
) -> Bool:
    """Whether the kernels of this module compute a convolution's products
    with `rows` x `cols` positions per image.

    Args:
        images: The batch.
        kernel_w: The kernel width.
        stride: The step between windows.
        padding: The zero border on each side.
        rows: Rows of positions per image.
        cols: Positions per row.
        kernel_h: Pass the height to enable square 5 x 5 kernels.

    Returns:
        True for 3-wide or 5 x 5 kernels with stride 1 and padding up to 2
        if the positions rounded up to 8 per row fit in 31 bits.
    """
    return (
        (kernel_w == KERNEL_W or (kernel_w == 5 and kernel_h == 5))
        and stride == 1
        and 0 <= padding <= 2
        and images * rows * (ceildiv(cols, 8) * 8) < (1 << 31) - 1024
    )


def _valid_gather(kh: Int, kw: Int, stride: Int, py: Int, px: Int) -> Bool:
    if stride == 2:
        return kh == 3 and kw == 3 and 0 <= px <= 1 and 0 <= py <= 1
    if stride != 1:
        return False
    if kw == 1:
        return kh == 1 and px == 0 and py == 0
    return (kw == 3 or kw == 5) and 0 <= px < kw


@always_inline
def _rgb_row[
    dtype: DType, has_bias: Bool, full: Bool
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    height: Int,
    width: Int,
    filters: Int,
    start: Int,
    first: Int,
):
    """One block per 128-pixel tile. Form a single K=32 tile in shared
    memory with five zero terms after the 27 RGB filter coefficients."""
    comptime assert dtype == DType.bfloat16
    comptime B = dtype
    var a = external_memory[
        Scalar[B], address_space=AddressSpace.SHARED, alignment=16
    ]()
    var b = a.unsafe_offset(16 * 32)
    var t = Int(thread_idx.x)
    var image = Int(block_idx.x) // height
    var row = Int(block_idx.x) % height
    var lane = t % 32
    var col0 = (t // 32) * 32
    var r = t // 8
    var k = (t % 8) * 4
    var coeff = SIMD[B, 4](0)
    comptime for j in range(4):
        if k + j < 27:
            coeff[j] = weight.unsafe_load((first + r) * 27 + k + j)
    a.unsafe_store[alignment=8](_swz[32](r, k // 8) + k % 8, coeff)

    # Six words hold the ten input elements for three adjacent taps.
    # Restrict the read to the current row on the left and right edges.
    var chunk = t % 16
    comptime for half in range(2):
        var pair = t // 16 + half * 8
        if pair < 9:
            var iy = row + pair % 3 - 1
            var raw = _Words(0)
            if UInt32(iy) < UInt32(height):
                var at = ((image * 3 + pair // 3) * height + iy) * width
                raw = _fetch(
                    x,
                    at + start + 8 * chunk - 1,
                    Int(x) + 2 * at,
                    Int(x) + 2 * (at + width - 2),
                )
            var ch = _chunks(
                _window(
                    raw,
                    _window_mask(Int32(start + chunk * 8 - 1), Int32(width)),
                )
            )
            comptime for d in range(3):
                _put(b, _swz[128](3 * pair + d, chunk), ch[d])
    if t < 80:
        _put(b, _swz[128](27 + t // 16, chunk), SIMD[_U32, 4](0))
    barrier()
    var la = _lanes16[_KC, 16, 32, 2, True](lane, 0)
    var lb = _lanes16[_KM, 128, 32, 2, False](lane, col0)
    var acc = Array[Array[Float32, 4], 4](fill=Array[Float32, 4](fill=0))
    comptime for step in range(2):
        var fa = _load16_a[B, _KC, 1, 16, 32, step](a, la)
        var fb = _load16_b[B, _KM, 4, 128, 32, step](b, lb)
        _mma16_step[B, 1, 4](fa, fb, acc)
    comptime for part in range(2):
        var channel = first + lane // 4 + 8 * part
        var shift = Float32(0)
        comptime if has_bias:
            shift = Float32(bias.unsafe_load(channel))
        var col = start + col0 + 2 * (lane % 4)
        var base = ((image * filters + channel) * height + row) * width + col
        comptime for n in range(4):
            var out = (
                SIMD[DType.float32, 2](acc[n][part * 2], acc[n][part * 2 + 1])
                + shift
            )
            if full or col + 8 * n < width:
                y.unsafe_store[alignment=4](base + 8 * n, out.cast[B]())


def _rgb_kernel[
    dtype: DType, has_bias: Bool
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
):
    _rgb_row[dtype, has_bias, True](y, x, weight, bias, 128, 128, 16, 0, 0)


def _rgb_tiles[
    dtype: DType, has_bias: Bool
](
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    height: Int32,
    width: Int32,
    filters: Int32,
):
    _rgb_row[dtype, has_bias, False](
        y,
        x,
        weight,
        bias,
        Int(height),
        Int(width),
        Int(filters),
        Int(block_idx.y) * 128,
        Int(block_idx.z) * 16,
    )


def _rgb_forward[
    dtype: DType, //, has_bias: Bool
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    images: Int,
    height: Int = 128,
    width: Int = 128,
    filters: Int = 16,
) raises:
    if height != 128 or width != 128 or filters != 16:
        ctx.enqueue_function[_rgb_tiles[dtype, has_bias]](
            y,
            x,
            weight,
            bias,
            Int32(height),
            Int32(width),
            Int32(filters),
            grid_dim=(images * height, ceildiv(width, 128), filters // 16),
            block_dim=128,
            shared_mem_bytes=(16 + 128) * 32 * 2,
        )
        return
    ctx.enqueue_function[_rgb_kernel[dtype, has_bias]](
        y,
        x,
        weight,
        bias,
        grid_dim=images * 128,
        block_dim=128,
        shared_mem_bytes=(16 + 128) * 32 * 2,
    )


def _launch_forward[
    dtype: DType,
    //,
    vector: Bool,
    has_bias: Bool,
    tiles: GatherTiles,
    stride: Int,
    kw: Int,
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    g: Geometry,
    m: Int,
) raises:
    var n = Int(g[0]) * Int(g[7]) * Int(g[9])
    comptime row = tiles._weight_row()
    comptime smem = 2 * (tiles.bm * row + tiles.bk * tiles.bn) * size_of[
        dtype
    ]()
    ctx.enqueue_function[
        _conv16_kernel[dtype, vector, has_bias, tiles, stride, kw]
    ](
        y,
        x,
        weight,
        bias,
        g,
        Int64(m),
        grid_dim=(ceildiv(n, tiles.bn), ceildiv(m, tiles.bm)),
        block_dim=tiles.threads(),
        shared_mem_bytes=smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(smem)
        ),
    )


def forward[
    dtype: DType, //, has_bias: Bool
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: GpuPointer[dtype],
    images: Int,
    channels: Int,
    height: Int,
    width: Int,
    kernel_h: Int,
    pad_y: Int,
    pad_x: Int,
    rows: Int,
    cols: Int,
    m: Int,
    packed: Bool,
    kernel_w: Int = KERNEL_W,
    stride: Int = 1,
) raises:
    """Queue y = the forward pass over `x`, [images, channels, height,
    width], with a 1-, 3- or 5-wide kernel.

    Parameters:
        dtype: The element type, 16 bits.
        has_bias: Whether to add `bias`.

    Args:
        ctx: The context of the GPU that holds the memory.
        y: The output, [images, m, rows, cols].
        x: The gathered tensor.
        weight: The weight, [m, channels * kernel_h * kernel_w] row-major; with
            `packed` its rows are a multiple of 8 long, zero from K on, and
            16-byte aligned.
        bias: The bias, [m], with `has_bias`.
        images: The batch.
        channels: The channels of `x`.
        height: Its height.
        width: Its width.
        kernel_h: The kernel height.
        pad_y: The zero border above.
        pad_x: The zero border on the left.
        rows: Rows of `y`.
        cols: Columns of `y`.
        m: Channels of `y`.
        packed: Whether `weight` is in `_pack`'s layout.
        kernel_w: The kernel width, 1, 3 or 5.
        stride: The spatial step, 1 or 2.

    Raises:
        An error for an unsupported width or if a launch fails.
    """
    if not _valid_gather(kernel_h, kernel_w, stride, pad_y, pad_x):
        raise Error("Unsupported forward gather")
    var k = channels * kernel_h * kernel_w
    if not packed and (k % 8 != 0 or Int(weight) % 16 != 0):
        var copy = _pack[dtype, False](ctx, weight, m, k, 1)
        forward[has_bias](
            ctx,
            y,
            x,
            GpuPointer[dtype](unsafe_from_address=Int(copy.unsafe_ptr())),
            bias,
            images,
            channels,
            height,
            width,
            kernel_h,
            pad_y,
            pad_x,
            rows,
            cols,
            m,
            True,
            kernel_w,
            stride,
        )
        return
    var wt = weight
    var g = _gather_geometry(
        images,
        channels,
        height,
        width,
        kernel_h,
        pad_y,
        pad_x,
        rows,
        cols,
        kernel_w == 1,
    )
    g[14] = Int64(ceildiv(k, 8) * 8)
    g[15] = Int64(k)

    @always_inline
    @__parameter
    def run[T: GatherTiles, kw: Int = KERNEL_W, step: Int = 1]() raises:
        if cols % 2 == 0 and Int(y) % 4 == 0:
            _launch_forward[True, has_bias, T, step, kw](
                ctx, y, x, wt, bias, g, m
            )
        else:
            _launch_forward[False, has_bias, T, step, kw](
                ctx, y, x, wt, bias, g, m
            )

    # From a sweep over the layers of the benchmarks (docs/performance/
    # gpu-tensor-cores.md). With K of 6 tiles or fewer, the start and the
    # end of a block cost more than its tiles, and the wide tile halves
    # the blocks. With few columns its blocks do not fill the GPU.
    var n = images * Int(g[7]) * Int(g[9])
    if kernel_w == 1:
        run[GatherTiles(64, 64, 32, 32, 32), 1]()
    elif stride == 2:
        run[FWD_64, 3, 2]()
    elif kernel_w == 5:
        var p = _policy(ctx)
        if p.settings.conv5_rows == 64 and p.block_bytes >= 52 * 1024:
            run[GatherTiles(64, 64, _PAIRS * 5, 32, 32), 5]()
        else:
            run[FWD_5, 5]()
    elif m > 32:
        run[FWD_64]()
    elif m > 16:
        var p = _policy(ctx)
        if (
            k <= 6 * _FK
            and ceildiv(n, FWD_32_WIDE.bn)
            >= p.settings.conv3_wide_blocks * p.sms
        ):
            run[FWD_32_WIDE]()
        else:
            run[FWD_32]()
    else:
        run[FWD_16]()


def input_grad[
    dtype: DType, //
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    images: Int,
    channels: Int,
    height: Int,
    width: Int,
    kernel_h: Int,
    padding: Int,
    out_h: Int,
    out_w: Int,
    out_channels: Int,
    kernel_w: Int = KERNEL_W,
) raises:
    """Queue dx = the input gradient of a 3- or 5-wide stride-1 convolution: the
    forward pass over `dy` with the transposed, flipped weight and padding
    `kernel - 1 - padding`.

    Parameters:
        dtype: The element type, 16 bits.

    Args:
        ctx: The context of the GPU that holds the memory.
        dx: The input gradient, [images, channels, height, width].
        dy: The output gradient, [images, out_channels, out_h, out_w].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        images: The batch.
        channels: Input channels.
        height: Input height.
        width: Input width.
        kernel_h: The kernel height.
        padding: The zero border of the forward pass, at most
            `kernel_h - 1` and 2.
        out_h: Output height.
        out_w: Output width.
        out_channels: Output channels.
        kernel_w: The kernel width, 3 or 5.

    Raises:
        An error for an unsupported width or if a launch fails.
    """
    if kernel_w != KERNEL_W and kernel_w != 5:
        raise Error("The input gradient gather needs a kernel width of 3 or 5")
    var taps = kernel_h * kernel_w
    var packed = _pack[dtype, True](
        ctx, weight, channels, out_channels * taps, taps
    )
    var wt = GpuPointer[dtype](unsafe_from_address=Int(packed.unsafe_ptr()))
    forward[False](
        ctx,
        dx,
        dy,
        wt,
        wt,
        images,
        out_channels,
        out_h,
        out_w,
        kernel_h,
        kernel_h - 1 - padding,
        kernel_w - 1 - padding,
        height,
        width,
        channels,
        True,
        kernel_w,
    )


def _fold_pairs[
    dtype: DType
](dx: GpuPointer[dtype], patches: GpuPointer[DType.float32], g: Geometry):
    """For padding 1 and even sides, the center of each window starts a
    2 x 2 square of input pixels. Its right and lower neighbors can also
    contribute to three of those four pixels."""
    var i = Int(global_idx.x)
    var oh = Int(g[8])
    var ow = Int(g[9])
    var plane = oh * ow
    if i >= Int(g[0] * g[1]) * plane:
        return
    var co = divmod32(Int32(i), Int32(plane), g[13])
    var rc = divmod32(co[1], Int32(ow), g[14])
    var x = Int(rc[1])
    var y = Int(rc[0])
    var a = Int(co[0]) * 9 * plane + Int(co[1])
    var tl = patches.unsafe_load(a + 4 * plane)
    var tr = patches.unsafe_load(a + 5 * plane)
    var bl = patches.unsafe_load(a + 7 * plane)
    var br = patches.unsafe_load(a + 8 * plane)
    if x + 1 < ow:
        tr += patches.unsafe_load(a + 3 * plane + 1)
        br += patches.unsafe_load(a + 6 * plane + 1)
    if y + 1 < oh:
        bl += patches.unsafe_load(a + plane + ow)
        br += patches.unsafe_load(a + 2 * plane + ow)
        if x + 1 < ow:
            br += patches.unsafe_load(a + ow + 1)
    var out_at = 4 * (Int(co[0]) * plane + y * ow) + 2 * x
    dx.unsafe_store(out_at, SIMD[DType.float32, 2](tl, tr).cast[dtype]())
    dx.unsafe_store(
        out_at + 2 * ow, SIMD[DType.float32, 2](bl, br).cast[dtype]()
    )


def _fold_stride2[
    dtype: DType
](
    dx: GpuPointer[dtype],
    patches: GpuPointer[DType.float32],
    g: Geometry,
    reciprocal: Int64,
):
    """Fold a 3 x 3 patch gradient into each pixel without atomic adds."""
    var i = Int(global_idx.x)
    var plane = Int(g[2] * g[3])
    if i >= plane:
        return
    var channel = Int(block_idx.z) * Int(g[1]) + Int(block_idx.y)
    var rc = divmod32(Int32(i), Int32(g[3]), reciprocal)
    var y = Int(rc[0]) + Int(g[7])
    var x = Int(rc[1]) + Int(g[7])
    var oh = Int(g[8])
    var ow = Int(g[9])
    # y = 2 * oy + ky. Odd y admits only tap 1, even y taps 0 and 2.
    # Apply the same rule to x. Clip both ends for partial windows.
    var total = Float32(0)
    comptime for r in range(2):
        var oy = (y >> 1) - r
        var ky = (y & 1) + 2 * r
        if ky < 3 and 0 <= oy < oh:
            comptime for c in range(2):
                var ox = (x >> 1) - c
                var kx = (x & 1) + 2 * c
                if kx < 3 and 0 <= ox < ow:
                    var row = channel * 9 + ky * 3 + kx
                    total += patches.unsafe_load((row * oh + oy) * ow + ox)
    dx.unsafe_store(channel * plane + i, Scalar[dtype](total))


def _stride2_input_grad[
    dtype: DType, //
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
) raises:
    """Compute W.T @ dy per image, keeping float32 through the overlap sum.

    Uses the NCHW geometry from conv.mojo. The transposed weight is shared
    across images. Only the operands need padded rows for 16-byte reads.
    """
    var batch = Int(g[0])
    var channels = Int(g[1])
    var m = channels * 9
    var n = Int(g[8] * g[9])
    var k = Int(g[10])
    var parts = ctx.enqueue_create_buffer[DType.float32](batch * m * n)
    var p = GpuPointer[DType.float32](
        unsafe_from_address=Int(parts.unsafe_ptr())
    )
    var ga = Geometry(0)
    var gb = Geometry(0)
    var gc = Geometry(0)
    ga[0] = 1
    ga[1] = Int64(ceildiv(m, 8) * 8)
    gb[0] = 1
    gb[1] = Int64(ceildiv(n, 8) * 8)
    gb[2] = Int64(k) * gb[1]
    gc[0] = Int64(n)
    gc[1] = Int64(m * n)
    comptime T = MMA_32x64
    comptime X = Strided[False, True]
    comptime smem = shared_bytes[X, X, T, dtype]()

    @always_inline
    @__parameter
    def product(a: GpuPointer[dtype], b: GpuPointer[dtype]) raises:
        ctx.enqueue_function[
            _gemm_mma16_kernel[
                dtype, X, X, StridedOutput[False], T, False, DType.float32
            ]
        ](
            p,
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
            grid_dim=(ceildiv(m, T.bm) * ceildiv(n, T.bn), 1, batch),
            block_dim=T.threads(),
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
        )

    @always_inline
    @__parameter
    def with_weight(a: GpuPointer[dtype]) raises:
        if n % 8 or Int(dy) % 16:
            var packed = _pack[dtype, False](ctx, dy, batch * k, n, 1)
            product(
                a,
                GpuPointer[dtype](unsafe_from_address=Int(packed.unsafe_ptr())),
            )
        else:
            product(a, dy)

    if m % 8 or Int(weight) % 16:
        var packed = _pack[dtype, False](ctx, weight, k, m, 1)
        with_weight(
            GpuPointer[dtype](unsafe_from_address=Int(packed.unsafe_ptr()))
        )
    else:
        with_weight(weight)
    if g[7] == 1 and (Int(g[2]) | Int(g[3])) % 2 == 0 and Int(dx) % 4 == 0:
        ctx.enqueue_function[_fold_pairs[dtype]](
            dx,
            p,
            g,
            grid_dim=ceildiv(batch * channels * n, 128),
            block_dim=128,
        )
        return
    ctx.enqueue_function[_fold_stride2[dtype]](
        dx,
        p,
        g,
        reciprocal_bits(Int(g[3])),
        grid_dim=(ceildiv(Int(g[2] * g[3]), 128), channels, batch),
        block_dim=128,
    )


def _launch_wgrad[
    dtype: DType,
    //,
    kw: Int,
    stride: Int,
    aligned: Bool,
    tiles: GatherTiles,
    accumulate: Bool,
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    g: Geometry,
    m: Int,
    n: Int,
    k: Int,
    splits: Int,
) raises:
    comptime smem = (2 * (tiles.bm + tiles.bn) * tiles.bk * size_of[dtype]())
    var gc = Geometry(0)
    gc[0] = Int64(n)
    if splits == 1:
        ctx.enqueue_function[
            _conv16_wgrad_kernel[
                dtype,
                kw,
                stride,
                aligned,
                StridedOutput[False],
                tiles,
                accumulate,
                dtype,
            ]
        ](
            dw,
            x,
            dy,
            g,
            gc,
            Int64(k),
            grid_dim=(ceildiv(n, tiles.bn), ceildiv(m, tiles.bm), 1),
            block_dim=tiles.threads(),
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
        )
        return
    # The partial products in float32, then a kernel that adds them in a
    # fixed order.
    var chunk = ceildiv(ceildiv(k, splits), tiles.bk) * tiles.bk
    var parts = ctx.enqueue_create_buffer[DType.float32](splits * m * n)
    var p = GpuPointer[DType.float32](
        unsafe_from_address=Int(parts.unsafe_ptr())
    )
    var gp = Geometry(0)
    gp[0] = Int64(n)
    gp[1] = Int64(m * n)
    ctx.enqueue_function[
        _conv16_wgrad_kernel[
            dtype,
            kw,
            stride,
            aligned,
            StridedOutput[False],
            tiles,
            False,
            DType.float32,
        ]
    ](
        p,
        x,
        dy,
        g,
        gp,
        Int64(chunk),
        grid_dim=(
            ceildiv(n, tiles.bn),
            ceildiv(m, tiles.bm),
            ceildiv(k, chunk),
        ),
        block_dim=tiles.threads(),
        shared_mem_bytes=smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(smem)
        ),
    )
    _add_partials[StridedOutput[False], accumulate](
        ctx, dw, gc, p, m, n, 1, ceildiv(k, chunk)
    )


def _rgb_weight_grad[
    dtype: DType, //, accumulate: Bool
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    images: Int,
    height: Int = 128,
    width: Int = 128,
    filters: Int = 16,
) raises:
    """Split the long spatial reduction across the device. Three warps
    cover the 16 filters and the smallest complete 3-wide gather tile.
    Keep the split partials in FP32 through the fixed-order reduction."""
    comptime assert dtype == DType.bfloat16
    var g = _gather_geometry(images, 3, height, width, 3, 1, 1, height, width)
    var k = images * height * width
    g[14] = Int64(filters)
    g[15] = Int64(k * filters)
    if k == 128 * 128 * 128 and filters == 16:
        _launch_wgrad[3, 1, True, GatherTiles(16, 48, 128, 16, 16), accumulate](
            ctx, dw, x, dy, g, 16, 27, k, 288
        )
    else:
        var splits = max(1, min(144 // (filters // 16), k // 256))
        _launch_wgrad[3, 1, True, GatherTiles(16, 48, 64, 16, 16), accumulate](
            ctx, dw, x, dy, g, filters, 27, k, splits
        )


def weight_grad[
    dtype: DType, //, accumulate: Bool
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    images: Int,
    channels: Int,
    height: Int,
    width: Int,
    kernel_h: Int,
    padding: Int,
    out_h: Int,
    out_w: Int,
    out_channels: Int,
    kernel_w: Int = KERNEL_W,
    stride: Int = 1,
) raises:
    """Queue dw = (or +=) the weight gradient of a convolution.

    Parameters:
        dtype: The element type, 16 bits.
        accumulate: Whether to add to `dw` instead of overwriting it.

    Args:
        ctx: The context of the GPU that holds the memory.
        dw: The weight gradient, [out_channels, channels, kernel_h, kernel_w].
        x: The input of the forward pass, [images, channels, height,
            width].
        dy: The output gradient, [images, out_channels, out_h, out_w].
        images: The batch.
        channels: Input channels.
        height: Input height.
        width: Input width.
        kernel_h: The kernel height.
        padding: The zero border on each side.
        out_h: Output height.
        out_w: Output width.
        out_channels: Output channels.
        kernel_w: The kernel width, 1, 3 or 5.
        stride: The spatial step, 1 or 2.

    Raises:
        An error for an unsupported width or if a launch fails.
    """
    if not _valid_gather(kernel_h, kernel_w, stride, padding, padding):
        raise Error("Unsupported weight gradient gather")
    var g = _gather_geometry(
        images,
        channels,
        height,
        width,
        kernel_h,
        padding,
        padding,
        out_h,
        out_w,
        kernel_w == 1,
    )
    g[14] = Int64(out_channels)
    g[15] = Int64(images * out_channels * out_h * out_w)
    var m = out_channels
    var n = channels * kernel_h * kernel_w
    var k = images * Int(g[7]) * Int(g[9])
    var policy = _policy(ctx)
    var sms = policy.sms
    var aligned = Int(g[8]) % 8 == 0 and Int(dy) % 16 == 0

    @always_inline
    @__parameter
    def run[T: GatherTiles, kw: Int = KERNEL_W, step: Int = 1]() raises:
        var blocks = ceildiv(m, T.bm) * ceildiv(n, T.bn)
        var splits = max(
            1,
            min(
                ceildiv(policy.settings.wgrad_blocks_per_sm * sms, blocks),
                k // (policy.settings.wgrad_min_tiles * T.bk),
            ),
        )
        if aligned:
            _launch_wgrad[kw, step, True, T, accumulate](
                ctx, dw, x, dy, g, m, n, k, splits
            )
        else:
            _launch_wgrad[kw, step, False, T, accumulate](
                ctx, dw, x, dy, g, m, n, k, splits
            )

    if kernel_w == 1:
        run[GatherTiles(64, 32, 64, 32, 16), 1]()
    elif stride == 2:
        run[WGRAD_64, 3, 2]()
    elif kernel_w == 5:
        run[WGRAD_5, 5]()
    elif m > 32:
        if aligned:
            run[WGRAD_64]()
        else:
            run[WGRAD_64_WINDOWS]()
    else:
        run[WGRAD_32]()
