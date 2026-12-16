"""2D convolution on the GPU, as products of the tiled GEMM kernel.

The three products of a convolution use the kernel of
`ember.kernels.gpu.gemm` with operand types that compute the address of
each element while they copy it, so no im2col matrix is written to
memory. Each such operand is PIPELINED: per thread it computes what it can
once per block (`start`), then decodes k once per tile (`copy`):

| Product          | M          | N                     | K                     |
| ---------------- | ---------- | --------------------- | --------------------- |
| forward          | out ch.    | batch x out positions | in ch. x kernel       |
| input gradient   | in ch.     | batch x in positions  | out ch. x kernel      |
| weight gradient  | out ch.    | in ch. x kernel       | batch x out positions |

The input gradient gathers, for each input position, the output gradients
of the windows that contain it, so it needs no atomics. The weight
gradient has a long K and few blocks, so it splits K (see `gemm`).

With 1 to 4 input channels the input gradient, and for 3 x 3 kernels with
stride 1 and 1 to 3 input channels the weight gradient, have too few rows
or columns for the general GEMM tiles. Direct kernels normally compute them
(`_input_grad_direct_kernel`, `_weight_grad_direct_kernel`).
For BF16 RGB layers, a device profile can independently
select the single-tile forward and split-K weight gradient in
`conv_tensor_core`. See `_rgb_measured` for the default geometries.

Tensors are NCHW and contiguous. All operands read the same `Geometry`:
[0] batch, [1] in channels, [2] height, [3] width, [4] kernel height,
[5] kernel width, [6] stride, [7] padding, [8] out height, [9] out width,
[10] out channels, and the reciprocals for `divmod32` of [11] kernel
positions, [12] kernel width, [13] out positions, [14] out width and
[15] stride.
"""

from std.collections import Array
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import size_of
from std.utils.numerics import get_accum_type
from max.gpu.primitives.warp import shuffle_xor

from max.gpu.host import DeviceContext

from ember.kernels.gpu.elementwise import GpuPointer, sm_count
import ember.kernels.gpu.conv_tensor_core as conv16
from ember.kernels.gpu.tuning import (
    _policy,
    _selected,
    _RGB_FORWARD,
    _RGB_WGRAD,
)
from max.gpu import barrier, block_idx, global_idx, syncwarp, thread_idx
from max.gpu.memory import AddressSpace, async_copy

from ember.kernels.gpu.gemm import (
    _async_position,
    _Global,
    _Shared,
    Cursor,
    PipeState,
    divmod32,
    reciprocal_bits,
    Geometry,
    Operand,
    Output,
    Strided,
    StridedOutput,
    gemm,
)


@always_inline
def _run[width: Int](at: Int) -> SIMD[DType.int64, width]:
    """The offsets at, at + 1, ..., at + width - 1."""
    var v = SIMD[DType.int64, width](0)
    comptime for i in range(width):
        v[i] = Int64(at + i)
    return v


struct Im2col(Operand):
    """B of the forward pass: B(n, k), n = (image, oy, ox) and
    k = (channel, ky, kx), read from the input.

    Cursor of n: [0] the offset of the image, [1] oy, [2] ox.
    """

    comptime K_CONTIGUOUS = False
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = False
    """See `Operand.RUNS`."""
    comptime AFFINE = False
    """See `Operand.AFFINE`."""

    comptime PIPELINED = True
    """See `Operand.PIPELINED`."""

    @staticmethod
    @always_inline
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """For the 4 columns this thread copies (the same at every k): in
        lanes 0 to 3 the offset of input (iy0, ix0) of the window's corner,
        and in lanes 4 to 7 iy0 and ix0, packed. Columns past the matrix
        read the last one: their products are not stored.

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
        comptime groups = outer_tile // 4
        var o = outer0 + Int(thread_idx.x) % groups * 4
        var ow = Int(g[9])
        var plane = Int(g[8]) * ow
        var image = Int(g[1]) * Int(g[2]) * Int(g[3])
        var w = Int(g[3])
        var stride = Int(g[6])
        var pad = Int(g[7])
        var st = PipeState(0)
        comptime for i in range(4):
            var n = min(o + i, outer_size - 1)
            var img = n // plane
            var q = n - img * plane
            var oy = q // ow
            var iy0 = oy * stride - pad
            var ix0 = (q - oy * ow) * stride - pad
            st[i] = Int64(img * image + iy0 * w + ix0)
            st[4 + i] = (Int64(iy0) << 32) | (Int64(ix0) & 0xFFFFFFFF)
        return st

    @staticmethod
    @always_inline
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
        comptime groups = outer_tile // 4
        comptime per = outer_tile * bk // 4 // threads
        comptime row = outer_tile + pad
        comptime size = size_of[dtype]()
        var t = Int(thread_idx.x)
        var o = t % groups * 4
        var h = UInt32(g[2])
        var w = Int32(g[3])
        var kw = Int32(g[5])
        comptime for q in range(per):
            var kk = t // groups + q * (threads // groups)
            var c_r = divmod32(Int32(k0 + kk), Int32(g[4]) * kw, g[11])
            var ky_kx = divmod32(c_r[1], kw, g[12])
            var at = c_r[0] * Int32(h) * w + ky_kx[0] * w + ky_kx[1]
            comptime for i in range(4):
                var iy = Int32(state[4 + i] >> 32) + ky_kx[0]
                var ix = Int32(state[4 + i]) + ky_kx[1]
                var ok = UInt32(iy) < h and UInt32(ix) < UInt32(w)
                async_copy[size, fill=Scalar[dtype](0)](
                    p.unsafe_offset(Int(state[i]) + Int(at) if ok else 0),
                    s.unsafe_offset(kk * row + o + i),
                    src_size=Int32(size) if ok else Int32(0),
                )

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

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
        var ow = Int(g[9])
        var plane = Int(g[8]) * ow
        var img = outer // plane
        var q = outer - img * plane
        var oy = q // ow
        return Cursor(
            Int64(img * Int(g[1]) * Int(g[2]) * Int(g[3])),
            Int64(oy),
            Int64(q - oy * ow),
            0,
        )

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
        var v = SIMD[dtype, width](0)
        if k >= depth:
            return v
        # 32-bit index math: offsets inside one image fit (`_check_sizes`).
        var h = Int32(g[2])
        var w = Int32(g[3])
        var kw = Int32(g[5])
        var stride = Int32(g[6])
        var pad = Int32(g[7])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var c_r = divmod32(Int32(k), Int32(g[4]) * kw, g[11])
        var ky_kx = divmod32(c_r[1], kw, g[12])
        var image = Int(cur[0])
        var plane = c_r[0] * h * w
        var oy = Int32(cur[1])
        var ox = Int32(cur[2])
        # Usually all `width` positions lie in one output row and their
        # inputs inside the image: then no checks per element.
        var iy0 = oy * stride - pad + ky_kx[0]
        var ix0 = ox * stride - pad + ky_kx[1]
        if ox + Int32(width) <= ow and outer + width <= outer_size:
            # One input row: at the left and right border some columns
            # are padding.
            if UInt32(iy0) >= UInt32(h):
                return v
            var at = plane + iy0 * w + ix0
            if ix0 >= 0 and ix0 + Int32(width - 1) * stride < w:
                comptime for i in range(width):
                    v[i] = p.unsafe_load(image + Int(at + Int32(i) * stride))
            else:
                comptime for i in range(width):
                    if UInt32(ix0 + Int32(i) * stride) < UInt32(w):
                        v[i] = p.unsafe_load(
                            image + Int(at + Int32(i) * stride)
                        )
            return v
        comptime for i in range(width):
            if outer + i < outer_size:
                var iy = oy * stride - pad + ky_kx[0]
                var ix = ox * stride - pad + ky_kx[1]
                # One unsigned compare per axis checks 0 <= i < size.
                if UInt32(iy) < UInt32(h) and UInt32(ix) < UInt32(w):
                    v[i] = p.unsafe_load(image + Int(plane + iy * w + ix))
            comptime if i + 1 < width:
                ox += 1
                if ox == ow:
                    ox = 0
                    oy += 1
                    if oy == oh:
                        oy = 0
                        image += Int(g[1]) * Int(g[2]) * Int(g[3])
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
        if k >= depth:
            return v
        # 32-bit index math: offsets inside one image fit (`_check_sizes`).
        var h = Int32(g[2])
        var w = Int32(g[3])
        var kw = Int32(g[5])
        var stride = Int32(g[6])
        var pad = Int32(g[7])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var c_r = divmod32(Int32(k), Int32(g[4]) * kw, g[11])
        var ky_kx = divmod32(c_r[1], kw, g[12])
        var image = Int(cur[0])
        var plane = c_r[0] * h * w
        var oy = Int32(cur[1])
        var ox = Int32(cur[2])
        # Usually all `width` positions lie in one output row and their
        # inputs inside the image: then no checks per element.
        var iy0 = oy * stride - pad + ky_kx[0]
        var ix0 = ox * stride - pad + ky_kx[1]
        if ox + Int32(width) <= ow and outer + width <= outer_size:
            # One input row: at the left and right border some columns
            # are padding.
            if UInt32(iy0) >= UInt32(h):
                return v
            var at = plane + iy0 * w + ix0
            if ix0 >= 0 and ix0 + Int32(width - 1) * stride < w:
                comptime for i in range(width):
                    v[i] = Int64(image + Int(at + Int32(i) * stride))
            else:
                comptime for i in range(width):
                    if UInt32(ix0 + Int32(i) * stride) < UInt32(w):
                        v[i] = Int64(image + Int(at + Int32(i) * stride))
            return v
        comptime for i in range(width):
            if outer + i < outer_size:
                var iy = oy * stride - pad + ky_kx[0]
                var ix = ox * stride - pad + ky_kx[1]
                # One unsigned compare per axis checks 0 <= i < size.
                if UInt32(iy) < UInt32(h) and UInt32(ix) < UInt32(w):
                    v[i] = Int64(image + Int(plane + iy * w + ix))
            comptime if i + 1 < width:
                ox += 1
                if ox == ow:
                    ox = 0
                    oy += 1
                    if oy == oh:
                        oy = 0
                        image += Int(g[1]) * Int(g[2]) * Int(g[3])
        return v


struct Im2colT[pipe: Bool](Operand):
    """B of the weight gradient: B(n, k), n = (channel, ky, kx) and
    k = (image, oy, ox), read from the input.

    Cursor of n: [0] the offset of the channel, [1] ky - padding,
    [2] kx - padding.

    Parameters:
        pipe: Whether it copies whole tiles in the `cp.async` kernel
            (PIPELINED); with few columns (few input channels) the kernel
            that stages tiles in registers is faster.
    """

    comptime K_CONTIGUOUS = True
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = False
    """See `Operand.RUNS`."""
    comptime AFFINE = False
    """See `Operand.AFFINE`."""

    comptime PIPELINED = Self.pipe
    """See `Operand.PIPELINED`."""

    @staticmethod
    @always_inline
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """Per copy, packed: the offset of channel `c` in an image (high 32
        bits), ky - padding and kx - padding (16 bits each). Rows past the
        matrix read the last one: their products are not stored.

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
        comptime per = outer_tile * bk // threads
        comptime assert per <= 16, "at most 16 copies per thread and tile"
        var st = PipeState(0)
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            var o = min(outer0 + pos[0], outer_size - 1)
            var kw = Int(g[5])
            var khw = Int(g[4]) * kw
            var ch = o // khw
            var r = o - ch * khw
            var ky = r // kw
            var pad = Int(g[7])
            st[q] = (
                (Int64(ch * Int(g[2]) * Int(g[3])) << 32)
                | ((Int64(ky - pad) & 0xFFFF) << 16)
                | (Int64(r - ky * kw - pad) & 0xFFFF)
            )
        return st

    @staticmethod
    @always_inline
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
        comptime per = outer_tile * bk // threads
        comptime row = outer_tile + pad
        comptime size = size_of[dtype]()
        # A thread's copies share one k (`_async_position`).
        var kk = _async_position[outer_tile, bk, threads](Int(thread_idx.x), 0)[
            1
        ]
        var h = Int32(g[2])
        var w = Int32(g[3])
        var stride = Int32(g[6])
        var ow = Int32(g[9])
        var img_q = divmod32(Int32(k0 + kk), Int32(g[8]) * ow, g[13])
        var oy_ox = divmod32(img_q[1], ow, g[14])
        var image = Int(img_q[0]) * Int(g[1]) * Int(h) * Int(w)
        var y = oy_ox[0] * stride
        var x = oy_ox[1] * stride
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            var iy = y + Int32(Int16(state[q] >> 16))
            var ix = x + Int32(Int16(state[q]))
            var ok = UInt32(iy) < UInt32(h) and UInt32(ix) < UInt32(w)
            async_copy[size, fill=Scalar[dtype](0)](
                p.unsafe_offset(
                    image
                    + Int(Int32(state[q] >> 32) + iy * w + ix) if ok else 0
                ),
                s.unsafe_offset(pos[1] * row + pos[0]),
                src_size=Int32(size) if ok else Int32(0),
            )

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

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
        var kw = Int(g[5])
        var khw = Int(g[4]) * kw
        var c = outer // khw
        var r = outer - c * khw
        var ky = r // kw
        return Cursor(
            Int64(c * Int(g[2]) * Int(g[3])),
            Int64(ky - Int(g[7])),
            Int64(r - ky * kw - Int(g[7])),
            0,
        )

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
        var v = SIMD[dtype, width](0)
        if outer >= outer_size:
            return v
        var h = Int32(g[2])
        var w = Int32(g[3])
        var stride = Int32(g[6])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var img_q = divmod32(Int32(k), oh * ow, g[13])
        var oy_ox = divmod32(img_q[1], ow, g[14])
        var oy = oy_ox[0]
        var ox = oy_ox[1]
        var image = Int(g[1]) * Int(g[2]) * Int(g[3])
        var base = Int(img_q[0]) * image + Int(cur[0])
        var dy = Int32(cur[1])
        var dx = Int32(cur[2])
        var iy0 = oy * stride + dy
        var ix0 = ox * stride + dx
        if ox + Int32(width) <= ow and k + width <= depth:
            if UInt32(iy0) >= UInt32(h):
                return v
            var at = iy0 * w + ix0
            if ix0 >= 0 and ix0 + Int32(width - 1) * stride < w:
                comptime for i in range(width):
                    v[i] = p.unsafe_load(base + Int(at + Int32(i) * stride))
            else:
                comptime for i in range(width):
                    if UInt32(ix0 + Int32(i) * stride) < UInt32(w):
                        v[i] = p.unsafe_load(base + Int(at + Int32(i) * stride))
            return v
        comptime for i in range(width):
            if k + i < depth:
                var iy = oy * stride + dy
                var ix = ox * stride + dx
                if UInt32(iy) < UInt32(h) and UInt32(ix) < UInt32(w):
                    v[i] = p.unsafe_load(base + Int(iy * w + ix))
            comptime if i + 1 < width:
                ox += 1
                if ox == ow:
                    ox = 0
                    oy += 1
                    if oy == oh:
                        oy = 0
                        base += image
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
        if outer >= outer_size:
            return v
        var h = Int32(g[2])
        var w = Int32(g[3])
        var stride = Int32(g[6])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var img_q = divmod32(Int32(k), oh * ow, g[13])
        var oy_ox = divmod32(img_q[1], ow, g[14])
        var oy = oy_ox[0]
        var ox = oy_ox[1]
        var image = Int(g[1]) * Int(g[2]) * Int(g[3])
        var base = Int(img_q[0]) * image + Int(cur[0])
        var dy = Int32(cur[1])
        var dx = Int32(cur[2])
        var iy0 = oy * stride + dy
        var ix0 = ox * stride + dx
        if ox + Int32(width) <= ow and k + width <= depth:
            if UInt32(iy0) >= UInt32(h):
                return v
            var at = iy0 * w + ix0
            if ix0 >= 0 and ix0 + Int32(width - 1) * stride < w:
                comptime for i in range(width):
                    v[i] = Int64(base + Int(at + Int32(i) * stride))
            else:
                comptime for i in range(width):
                    if UInt32(ix0 + Int32(i) * stride) < UInt32(w):
                        v[i] = Int64(base + Int(at + Int32(i) * stride))
            return v
        comptime for i in range(width):
            if k + i < depth:
                var iy = oy * stride + dy
                var ix = ox * stride + dx
                if UInt32(iy) < UInt32(h) and UInt32(ix) < UInt32(w):
                    v[i] = Int64(base + Int(iy * w + ix))
            comptime if i + 1 < width:
                ox += 1
                if ox == ow:
                    ox = 0
                    oy += 1
                    if oy == oh:
                        oy = 0
                        base += image
        return v


struct OutputPlanes[vector: Bool](Operand):
    """A of the weight gradient: A(m, k) = dy[image, m, position], with
    k = (image, position).

    Cursor of m: [0] the offset of channel m in the first image.

    Parameters:
        vector: Whether each plane of positions holds a multiple of 4
            elements and `dy` is 16-byte aligned.
    """

    comptime K_CONTIGUOUS = True
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = False
    """See `Operand.RUNS`."""
    comptime AFFINE = False
    """See `Operand.AFFINE`."""

    comptime PIPELINED = True
    """See `Operand.PIPELINED`."""

    @staticmethod
    @always_inline
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """Per copy, the offset of channel `o` in the first image. Rows
        past the matrix read the last one: their products are not stored.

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
        comptime per = outer_tile * bk // threads
        comptime assert per <= 16, "at most 16 copies per thread and tile"
        var st = PipeState(0)
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            var o = min(outer0 + pos[0], outer_size - 1)
            st[q] = Int64(o * Int(g[8]) * Int(g[9]))
        return st

    @staticmethod
    @always_inline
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
        comptime per = outer_tile * bk // threads
        comptime row = outer_tile + pad
        comptime size = size_of[dtype]()
        # A thread's copies share one k (`_async_position`).
        var kk = _async_position[outer_tile, bk, threads](Int(thread_idx.x), 0)[
            1
        ]
        var plane = Int32(g[8]) * Int32(g[9])
        var img_q = divmod32(Int32(k0 + kk), plane, g[13])
        var at = Int(img_q[0]) * Int(g[10]) * Int(plane) + Int(img_q[1])
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            async_copy[size](
                p.unsafe_offset(Int(state[q]) + at),
                s.unsafe_offset(pos[1] * row + pos[0]),
            )

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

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
        return Cursor(Int64(outer * Int(g[8]) * Int(g[9])), 0, 0, 0)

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
        var v = SIMD[dtype, width](0)
        if outer >= outer_size:
            return v
        var plane = Int32(g[8]) * Int32(g[9])
        var image = Int(g[10]) * Int(plane)
        var img_q = divmod32(Int32(k), plane, g[13])
        var at = Int(img_q[0]) * image + Int(cur[0]) + Int(img_q[1])
        comptime if Self.vector:
            if k + width <= depth:
                return p.unsafe_load[
                    width=width, alignment=width * size_of[dtype]()
                ](at)
        var q = img_q[1]
        comptime for i in range(width):
            if k + i < depth:
                v[i] = p.unsafe_load(at)
            comptime if i + 1 < width:
                at += 1
                q += 1
                if q == plane:
                    q = 0
                    at += image - Int(plane)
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
        if outer >= outer_size:
            return v
        var plane = Int32(g[8]) * Int32(g[9])
        var image = Int(g[10]) * Int(plane)
        var img_q = divmod32(Int32(k), plane, g[13])
        var at = Int(img_q[0]) * image + Int(cur[0]) + Int(img_q[1])
        comptime if Self.vector:
            if k + width <= depth:
                return _run[width](at)
        var q = img_q[1]
        comptime for i in range(width):
            if k + i < depth:
                v[i] = Int64(at)
            comptime if i + 1 < width:
                at += 1
                q += 1
                if q == plane:
                    q = 0
                    at += image - Int(plane)
        return v


struct WeightT(Operand):
    """A of the input gradient: A(m, k) = W[oc, m, ky, kx], with
    k = (oc, ky, kx).

    Cursor of m: [0] the offset of channel m in the first filter.
    """

    comptime K_CONTIGUOUS = True
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = False
    """See `Operand.RUNS`."""
    comptime AFFINE = False
    """See `Operand.AFFINE`."""

    comptime PIPELINED = True
    """See `Operand.PIPELINED`."""

    @staticmethod
    @always_inline
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """Per copy, the offset of channel `o` in the first filter. Rows past
        the matrix read the last one: their products are not stored.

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
        comptime per = outer_tile * bk // threads
        comptime assert per <= 16, "at most 16 copies per thread and tile"
        var st = PipeState(0)
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            var o = min(outer0 + pos[0], outer_size - 1)
            st[q] = Int64(o * Int(g[4]) * Int(g[5]))
        return st

    @staticmethod
    @always_inline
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
        comptime per = outer_tile * bk // threads
        comptime row = outer_tile + pad
        comptime size = size_of[dtype]()
        # A thread's copies share one k (`_async_position`).
        var kk = _async_position[outer_tile, bk, threads](Int(thread_idx.x), 0)[
            1
        ]
        var khw = Int32(g[4]) * Int32(g[5])
        var oc_r = divmod32(Int32(k0 + kk), khw, g[11])
        var at = Int(oc_r[0]) * Int(g[1]) * Int(khw) + Int(oc_r[1])
        comptime for q in range(per):
            var pos = _async_position[outer_tile, bk, threads](
                Int(thread_idx.x), q
            )
            async_copy[size](
                p.unsafe_offset(Int(state[q]) + at),
                s.unsafe_offset(pos[1] * row + pos[0]),
            )

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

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
        return Cursor(Int64(outer * Int(g[4]) * Int(g[5])), 0, 0, 0)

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
        var v = SIMD[dtype, width](0)
        if outer >= outer_size:
            return v
        var khw = Int32(g[4]) * Int32(g[5])
        var filter = Int(g[1]) * Int(khw)
        var oc_r = divmod32(Int32(k), khw, g[11])
        var r = oc_r[1]
        var at = Int(oc_r[0]) * filter + Int(cur[0]) + Int(r)
        comptime for i in range(width):
            if k + i < depth:
                v[i] = p.unsafe_load(at)
            comptime if i + 1 < width:
                at += 1
                r += 1
                if r == khw:
                    r = 0
                    at += filter - Int(khw)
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
        if outer >= outer_size:
            return v
        var khw = Int32(g[4]) * Int32(g[5])
        var filter = Int(g[1]) * Int(khw)
        var oc_r = divmod32(Int32(k), khw, g[11])
        var r = oc_r[1]
        var at = Int(oc_r[0]) * filter + Int(cur[0]) + Int(r)
        comptime for i in range(width):
            if k + i < depth:
                v[i] = Int64(at)
            comptime if i + 1 < width:
                at += 1
                r += 1
                if r == khw:
                    r = 0
                    at += filter - Int(khw)
        return v


struct Col2im(Operand):
    """B of the input gradient: B(n, k), n = (image, iy, ix) and
    k = (oc, ky, kx): the output gradient of the window whose kernel
    position (ky, kx) lies on (iy, ix), or 0 if there is none.

    Cursor of n: [0] the offset of the image in the output gradient,
    [1] iy + padding, [2] ix + padding.
    """

    comptime K_CONTIGUOUS = False
    """See `Operand.K_CONTIGUOUS`."""
    comptime RUNS = False
    """See `Operand.RUNS`."""
    comptime AFFINE = False
    """See `Operand.AFFINE`."""

    comptime PIPELINED = True
    """See `Operand.PIPELINED`."""

    @staticmethod
    @always_inline
    def start[
        outer_tile: Int, bk: Int, threads: Int
    ](g: Geometry, batch: Int, outer0: Int, outer_size: Int) -> PipeState:
        """For the 4 columns this thread copies: in lanes 0 to 3 the offset
        of the image in the output gradient, in lanes 4 to 7 iy + padding
        and ix + padding, packed. Columns past the matrix read the last
        one: their products are not stored.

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
        comptime groups = outer_tile // 4
        var o = outer0 + Int(thread_idx.x) % groups * 4
        var w = Int(g[3])
        var plane = Int(g[2]) * w
        var pad = Int(g[7])
        var st = PipeState(0)
        comptime for i in range(4):
            var n = min(o + i, outer_size - 1)
            var img = n // plane
            var q = n - img * plane
            var iy = q // w
            st[i] = Int64(img * Int(g[10]) * Int(g[8]) * Int(g[9]))
            st[4 + i] = (Int64(iy + pad) << 32) | (
                Int64(q - iy * w + pad) & 0xFFFFFFFF
            )
        return st

    @staticmethod
    @always_inline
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
        comptime groups = outer_tile // 4
        comptime per = outer_tile * bk // 4 // threads
        comptime row = outer_tile + pad
        comptime size = size_of[dtype]()
        var t = Int(thread_idx.x)
        var o = t % groups * 4
        var kw = Int32(g[5])
        var stride = Int32(g[6])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        comptime for q in range(per):
            var kk = t // groups + q * (threads // groups)
            var oc_r = divmod32(Int32(k0 + kk), Int32(g[4]) * kw, g[11])
            var ky_kx = divmod32(oc_r[1], kw, g[12])
            var at = oc_r[0] * oh * ow
            comptime for i in range(4):
                var ty = Int32(state[4 + i] >> 32) - ky_kx[0]
                var tx = Int32(state[4 + i]) - ky_kx[1]
                var ok: Bool
                if stride == 1:
                    ok = UInt32(ty) < UInt32(oh) and UInt32(tx) < UInt32(ow)
                else:
                    var y = divmod32(ty, stride, g[15])
                    var x = divmod32(tx, stride, g[15])
                    ok = (
                        ty >= 0
                        and tx >= 0
                        and y[1] == 0
                        and x[1] == 0
                        and y[0] < oh
                        and x[0] < ow
                    )
                    ty = y[0]
                    tx = x[0]
                async_copy[size, fill=Scalar[dtype](0)](
                    p.unsafe_offset(
                        Int(state[i]) + Int(at + ty * ow + tx) if ok else 0
                    ),
                    s.unsafe_offset(kk * row + o + i),
                    src_size=Int32(size) if ok else Int32(0),
                )

    @staticmethod
    def k_step(g: Geometry) -> Int:
        """See `Operand.k_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

    @staticmethod
    def row_step(g: Geometry) -> Int:
        """See `Operand.row_step`.

        Args:
            g: The geometry of the operand.

        Returns:
            The offset; 0 for an operand that is not AFFINE.
        """
        return 0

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
        var w = Int(g[3])
        var plane = Int(g[2]) * w
        var img = outer // plane
        var q = outer - img * plane
        var iy = q // w
        return Cursor(
            Int64(img * Int(g[10]) * Int(g[8]) * Int(g[9])),
            Int64(iy + Int(g[7])),
            Int64(q - iy * w + Int(g[7])),
            0,
        )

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
        var v = SIMD[dtype, width](0)
        if k >= depth:
            return v
        var h = Int32(g[2])
        var w = Int32(g[3])
        var pad = Int32(g[7])
        var kw = Int32(g[5])
        var stride = Int32(g[6])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var oc_r = divmod32(Int32(k), Int32(g[4]) * kw, g[11])
        var ky_kx = divmod32(oc_r[1], kw, g[12])
        var ky = ky_kx[0]
        var kx = ky_kx[1]
        var out_plane = Int(g[8]) * Int(g[9])
        var base = Int(cur[0]) + Int(oc_r[0]) * out_plane
        var ty = Int32(cur[1]) - ky
        var tx = Int32(cur[2]) - kx
        # With stride 1, consecutive inputs read consecutive outputs.
        if (
            stride == 1
            and outer + width <= outer_size
            and Int32(cur[2]) - pad + Int32(width) <= w
        ):
            if UInt32(ty) >= UInt32(oh):
                return v
            var at = ty * ow + tx
            if tx >= 0 and tx + Int32(width) <= ow:
                comptime for i in range(width):
                    v[i] = p.unsafe_load(base + Int(at + Int32(i)))
            else:
                comptime for i in range(width):
                    if UInt32(tx + Int32(i)) < UInt32(ow):
                        v[i] = p.unsafe_load(base + Int(at + Int32(i)))
            return v
        comptime for i in range(width):
            if outer + i < outer_size:
                if stride == 1:
                    if UInt32(ty) < UInt32(oh) and UInt32(tx) < UInt32(ow):
                        v[i] = p.unsafe_load(base + Int(ty * ow + tx))
                elif ty >= 0 and tx >= 0:
                    var oy = divmod32(ty, stride, g[15])
                    var ox = divmod32(tx, stride, g[15])
                    if oy[1] == 0 and ox[1] == 0 and oy[0] < oh and ox[0] < ow:
                        v[i] = p.unsafe_load(base + Int(oy[0] * ow + ox[0]))
            comptime if i + 1 < width:
                tx += 1
                if tx - pad + kx == w:
                    tx = pad - kx
                    ty += 1
                    if ty - pad + ky == h:
                        ty = pad - ky
                        base += Int(g[10]) * out_plane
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
        if k >= depth:
            return v
        var h = Int32(g[2])
        var w = Int32(g[3])
        var pad = Int32(g[7])
        var kw = Int32(g[5])
        var stride = Int32(g[6])
        var oh = Int32(g[8])
        var ow = Int32(g[9])
        var oc_r = divmod32(Int32(k), Int32(g[4]) * kw, g[11])
        var ky_kx = divmod32(oc_r[1], kw, g[12])
        var ky = ky_kx[0]
        var kx = ky_kx[1]
        var out_plane = Int(g[8]) * Int(g[9])
        var base = Int(cur[0]) + Int(oc_r[0]) * out_plane
        var ty = Int32(cur[1]) - ky
        var tx = Int32(cur[2]) - kx
        # With stride 1, consecutive inputs read consecutive outputs.
        if (
            stride == 1
            and outer + width <= outer_size
            and Int32(cur[2]) - pad + Int32(width) <= w
        ):
            if UInt32(ty) >= UInt32(oh):
                return v
            var at = ty * ow + tx
            if tx >= 0 and tx + Int32(width) <= ow:
                comptime for i in range(width):
                    v[i] = Int64(base + Int(at + Int32(i)))
            else:
                comptime for i in range(width):
                    if UInt32(tx + Int32(i)) < UInt32(ow):
                        v[i] = Int64(base + Int(at + Int32(i)))
            return v
        comptime for i in range(width):
            if outer + i < outer_size:
                if stride == 1:
                    if UInt32(ty) < UInt32(oh) and UInt32(tx) < UInt32(ow):
                        v[i] = Int64(base + Int(ty * ow + tx))
                elif ty >= 0 and tx >= 0:
                    var oy = divmod32(ty, stride, g[15])
                    var ox = divmod32(tx, stride, g[15])
                    if oy[1] == 0 and ox[1] == 0 and oy[0] < oh and ox[0] < ow:
                        v[i] = Int64(base + Int(oy[0] * ow + ox[0]))
            comptime if i + 1 < width:
                tx += 1
                if tx - pad + kx == w:
                    tx = pad - kx
                    ty += 1
                    if ty - pad + ky == h:
                        ty = pad - ky
                        base += Int(g[10]) * out_plane
        return v


struct Planes[vector: Bool, has_bias: Bool](Output):
    """C as an NCHW tensor: C(m, n) = out[image, m, position], with
    n = (image, position).

    Geometry of the output: [0] positions per plane, [1] channels (M),
    [2] the address of the bias, with `has_bias`.

    Parameters:
        vector: Whether each plane holds a multiple of 4 elements and the
            output is 16-byte aligned.
        has_bias: Whether to add bias[m] to every element.
    """

    comptime SLICES = False
    """See `Output.SLICES`: each store would add the bias again."""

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
            dtype: The element type of C and of the bias.
            vdtype: The element type of the values.
            width: How many consecutive elements.
            accumulate: Whether to add to C instead of overwriting it.
            fresh: Whether a load of C bypasses the L1 cache.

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
        var plane = Int(g[0])
        var channels = Int(g[1])
        var value = v
        comptime if Self.has_bias:
            value += (
                GpuPointer[dtype](unsafe_from_address=Int(g[2]))
                .unsafe_load(m)
                .cast[vdtype]()
            )
        var img = n // plane
        var q = n - img * plane
        comptime if Self.vector:
            if n + width <= cols:
                var at = (img * channels + m) * plane + q
                comptime align = width * size_of[dtype]()
                comptime if accumulate:
                    value += c.unsafe_load[
                        width=width, alignment=align, volatile=fresh
                    ](at).cast[vdtype]()
                c.unsafe_store[alignment=align](at, value.cast[dtype]())
                return
        comptime for i in range(width):
            if n + i < cols:
                var at = (img * channels + m) * plane + q
                comptime if accumulate:
                    c.unsafe_store(
                        at,
                        (
                            c.unsafe_load[volatile=fresh](at).cast[vdtype]()
                            + value[i]
                        ).cast[dtype](),
                    )
                else:
                    c.unsafe_store(at, value[i].cast[dtype]())
            q += 1
            if q == plane:
                q = 0
                img += 1


def _geometry(
    batch: Int,
    channels: Int,
    height: Int,
    width: Int,
    kernel_h: Int,
    kernel_w: Int,
    stride: Int,
    padding: Int,
    out_h: Int,
    out_w: Int,
    out_channels: Int,
) -> Geometry:
    var g = Geometry(0)
    g[0] = Int64(batch)
    g[1] = Int64(channels)
    g[2] = Int64(height)
    g[3] = Int64(width)
    g[4] = Int64(kernel_h)
    g[5] = Int64(kernel_w)
    g[6] = Int64(stride)
    g[7] = Int64(padding)
    g[8] = Int64(out_h)
    g[9] = Int64(out_w)
    g[10] = Int64(out_channels)
    g[11] = reciprocal_bits(kernel_h * kernel_w)
    g[12] = reciprocal_bits(kernel_w)
    g[13] = reciprocal_bits(out_h * out_w)
    g[14] = reciprocal_bits(out_w)
    g[15] = reciprocal_bits(stride)
    return g


@fieldwise_init
struct ConvShape(ImplicitlyCopyable):
    """The sizes of a convolution, as the launchers take them."""

    var batch: Int
    """Images."""
    var channels: Int
    """Input channels."""
    var height: Int
    """Input height."""
    var width: Int
    """Input width."""
    var kernel_h: Int
    """Kernel height."""
    var kernel_w: Int
    """Kernel width."""
    var stride: Int
    """The step between windows."""
    var padding: Int
    """The zero border on each side."""
    var out_h: Int
    """Output height."""
    var out_w: Int
    """Output width."""
    var out_channels: Int
    """Output channels."""

    def geometry(self) -> Geometry:
        """The sizes as the operand types read them.

        Returns:
            The geometry (see the module).
        """
        return _geometry(
            self.batch,
            self.channels,
            self.height,
            self.width,
            self.kernel_h,
            self.kernel_w,
            self.stride,
            self.padding,
            self.out_h,
            self.out_w,
            self.out_channels,
        )

    def check(self) raises:
        """Refuse images too large for the loaders' 32-bit offsets.

        Raises:
            An error if one image, or one channel over the batch, has 2^31
            elements or more.
        """
        comptime limit = 1 << 31
        if (
            self.channels * self.height * self.width >= limit
            or self.out_channels * self.out_h * self.out_w >= limit
            or self.batch * self.out_h * self.out_w >= limit
            or self.batch * self.height * self.width >= limit
        ):
            raise Error(
                "conv2d on the GPU: one image or one channel over the batch"
                " has 2^31 elements or more"
            )

    def patch(self) -> Int:
        """Input channels times kernel positions: K of the forward pass.

        Returns:
            The input channels times kernel_h times kernel_w.
        """
        return self.channels * self.kernel_h * self.kernel_w


comptime _Weight[vector: Bool] = Strided[True, vector]
"""The weight as A of the forward pass: [out channels, patch], row-major."""

comptime _RowMajor = StridedOutput[False]
"""The weight gradient: few columns, so no 16-byte stores."""


@always_inline
def _aligned[dtype: DType](*ptrs: GpuPointer[dtype]) -> Bool:
    for p in ptrs:
        if Int(p) % (4 * size_of[dtype]()) != 0:
            return False
    return True


def _optional_gather_fits(s: ConvShape) -> Bool:
    # A pointwise convolution can treat a whole image plane as one row.
    if s.kernel_h == 1 and s.kernel_w == 1 and s.stride == 1 and s.padding == 0:
        return s.batch * ceildiv(s.height * s.width, 8) * 8 < (1 << 31) - 1024
    return (
        s.kernel_h == 3
        and s.kernel_w == 3
        and s.stride == 2
        and 0 <= s.padding <= 1
        and s.batch * s.out_h * ceildiv(s.out_w, 8) * 8 < (1 << 31) - 1024
    )


def _prefer_native[
    dtype: DType
](s: ConvShape, ctx: DeviceContext, dw: Bool) raises -> Bool:
    comptime if dtype != DType.bfloat16:
        return False
    if _optional_gather_fits(s):
        var p = _policy(ctx).settings
        if s.kernel_w == 1:
            return (p.pointwise_wgrad if dw else p.pointwise_forward) == 1
        return (p.stride2_wgrad if dw else p.stride2_forward) == 1
    return forward_keeps_16_bits[dtype](s)


def forward_keeps_16_bits[dtype: DType](s: ConvShape) -> Bool:
    """Whether a native bfloat16 forward kernel supports this shape.
    The device profile selects which optional kernels to use.

    Parameters:
        dtype: The element type.

    Args:
        s: The sizes.

    Returns:
        False for the shapes that the float32 kernels compute faster, casts
        included.
    """
    comptime if dtype != DType.bfloat16:
        return False
    return _optional_gather_fits(s) or conv16.gather_fits(
        s.batch, s.kernel_w, s.stride, s.padding, s.out_h, s.out_w, s.kernel_h
    )


def input_grad_keeps_16_bits[dtype: DType](s: ConvShape) -> Bool:
    """Whether the input gradient can use the 16-bit kernels, including
    the direct kernel for at most four channels and the batched product
    for selected 3 x 3 convolutions with stride 2.

    Parameters:
        dtype: The element type.

    Args:
        s: The sizes.

    Returns:
        False for the shapes that the float32 kernels compute faster, casts
        included.
    """
    comptime if dtype != DType.bfloat16:
        return False
    return s.channels <= 4 or _input_grad_gathers(s) or _stride2_patches(s)


def _stride2_patches(s: ConvShape) -> Bool:
    # The general fold uses one grid plane per image and one row per channel.
    if not (
        s.stride == 2
        and s.kernel_h == 3
        and s.kernel_w == 3
        and 0 <= s.padding <= 1
        and 0 < s.batch <= 65535
        and 8 <= s.channels <= 65535
        and s.out_channels >= 16
    ):
        return False
    # Budget 64 MiB for float32 patches and both possible BF16 copies.
    # Each packed row starts on a 16-byte boundary.
    var m = s.channels * 9
    var n = s.out_h * s.out_w
    var patches = 4 * s.batch * m * n
    var packed = 16 * s.out_channels * (ceildiv(m, 8) + s.batch * ceildiv(n, 8))
    return patches + packed <= (1 << 26)


def _input_grad_gathers(s: ConvShape) -> Bool:
    return s.padding <= s.kernel_h - 1 and conv16.gather_fits(
        s.batch, s.kernel_w, s.stride, s.padding, s.height, s.width, s.kernel_h
    )


def weight_grad_keeps_16_bits[dtype: DType](s: ConvShape) -> Bool:
    """As `forward_keeps_16_bits`, for `conv2d_weight_grad`.

    Parameters:
        dtype: The element type.

    Args:
        s: The sizes.

    Returns:
        False for the shapes that the float32 kernels compute faster, casts
        included.
    """
    return forward_keeps_16_bits[dtype](s)


def _rgb3_shape(s: ConvShape) -> Bool:
    """The full and final training batches of the OI-20 RGB layer."""
    return (
        s.channels == 3
        and s.out_channels == 16
        and s.kernel_h == 3
        and s.kernel_w == 3
        and s.stride == 1
        and s.padding == 1
        and s.height == 128
        and s.width == 128
        and s.out_h == 128
        and s.out_w == 128
        and (s.batch == 128 or s.batch == 80)
    )


def _rgb_eligible(s: ConvShape, wgrad: Bool) -> Bool:
    # Even rows allow aligned BF16 pairs. Weight gradients require a full
    # 16-byte dy vector and unpadded spatial K. Both use the same domain.
    return (
        s.channels == 3
        and (
            s.out_channels == 16 or s.out_channels == 32 or s.out_channels == 64
        )
        and s.kernel_h == 3
        and s.kernel_w == 3
        and s.stride == 1
        and s.padding == 1
        and s.height == s.out_h
        and s.width == s.out_w
        and 0 < s.batch <= 4096
        and 0 < s.height <= 4096
        and 0 < s.width <= 4096
        and s.width % 8 == 0
        and s.batch * s.height * s.width * s.out_channels <= (1 << 25)
    )


def _rgb_measured(s: ConvShape, wgrad: Bool) -> Bool:
    return (
        _rgb_eligible(s, wgrad)
        and s.batch <= 128
        and 64 <= s.height <= 512
        and 64 <= s.width <= 512
        and s.batch * s.height * s.width
        >= (131072 if wgrad and s.out_channels == 32 else 65536)
    )


def _rgb3_forward[
    dtype: DType, //
](
    ctx: DeviceContext,
    s: ConvShape,
    x: GpuPointer[dtype],
    y: GpuPointer[dtype],
    has_bias: Bool = False,
) raises -> Bool:
    """The measured 16 by 128 tile needs aligned pairs at both ends."""
    if not _rgb_eligible(s, False) or Int(x) % 4 or Int(y) % 4:
        return False
    var mode = _policy(ctx).settings.rgb3_forward
    if mode == 0 or _rgb3_shape(s):
        return mode != 0
    return _selected(
        ctx,
        _RGB_FORWARD,
        s.batch,
        3,
        s.height,
        s.width,
        s.out_channels,
        has_bias,
        mode == 2 and _rgb_measured(s, False),
    )


def _rgb3_wgrad[
    dtype: DType, //
](
    ctx: DeviceContext,
    s: ConvShape,
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    accumulate: Bool = False,
) raises -> Bool:
    """The gather reads words and the dy tile uses 16-byte async copies."""
    if not _rgb_eligible(s, True) or Int(x) % 4 or Int(dy) % 16:
        return False
    var mode = _policy(ctx).settings.rgb3_wgrad
    if mode == 0 or _rgb3_shape(s):
        return mode != 0
    return _selected(
        ctx,
        _RGB_WGRAD,
        s.batch,
        3,
        s.height,
        s.width,
        s.out_channels,
        accumulate,
        mode == 2 and _rgb_measured(s, True),
    )


def _rgb_trial(
    ctx: DeviceContext,
    s: ConvShape,
    dst: GpuPointer[DType.bfloat16],
    x: GpuPointer[DType.bfloat16],
    other: GpuPointer[DType.bfloat16],
    bias: GpuPointer[DType.bfloat16],
    wgrad: Bool,
    flag: Bool,
    special: Bool,
) raises:
    """Run one forced variant on aligned, eligible scratch inputs."""
    if wgrad:
        if special:
            if flag:
                conv16._rgb_weight_grad[True](
                    ctx,
                    dst,
                    x,
                    other,
                    s.batch,
                    s.height,
                    s.width,
                    s.out_channels,
                )
            else:
                conv16._rgb_weight_grad[False](
                    ctx,
                    dst,
                    x,
                    other,
                    s.batch,
                    s.height,
                    s.width,
                    s.out_channels,
                )
        elif flag:
            _weight_grad_small[3, True](ctx, dst, x, other, s.geometry(), s)
        else:
            _weight_grad_small[3, False](ctx, dst, x, other, s.geometry(), s)
    elif special:
        if flag:
            conv16._rgb_forward[True](
                ctx,
                dst,
                x,
                other,
                bias,
                s.batch,
                s.height,
                s.width,
                s.out_channels,
            )
        else:
            conv16._rgb_forward[False](
                ctx,
                dst,
                x,
                other,
                other,
                s.batch,
                s.height,
                s.width,
                s.out_channels,
            )
    else:
        var gw = Geometry(0)
        gw[0] = 27
        gw[1] = 1
        var gy = Geometry(0)
        gy[0] = Int64(s.height * s.width)
        gy[1] = Int64(s.out_channels)
        if flag:
            gy[2] = Int64(Int(bias))
            _forward[_Weight[False], Planes[True, True]](
                ctx, dst, x, other, s.geometry(), gw, gy, s, False
            )
        else:
            _forward[_Weight[False], Planes[True, False]](
                ctx, dst, x, other, s.geometry(), gw, gy, s, False
            )


def conv2d[
    dtype: DType, //
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    bias: Optional[GpuPointer[dtype]],
    s: ConvShape,
    tf32: Bool = False,
) raises:
    """Queue y = conv2d(x, weight) (+ bias).

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        y: The output, [batch, out_channels, out_h, out_w].
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        bias: The bias, [out_channels], if any.
        s: The sizes.
        tf32: Whether float32 products may run on tensor cores in TF32.
            Only products with K (channels x kernel) of at least 256 do:
            with fewer, and in the two gradient passes, whose operands are
            both gathered, the copies bound the time and the float32
            kernels are faster.

    Raises:
        An error if a launch fails.
    """
    s.check()
    comptime if dtype == DType.bfloat16:
        if _rgb3_forward(ctx, s, x, y, Bool(bias)):
            if bias:
                conv16._rgb_forward[True](
                    ctx,
                    y,
                    x,
                    weight,
                    bias.value(),
                    s.batch,
                    s.height,
                    s.width,
                    s.out_channels,
                )
            else:
                conv16._rgb_forward[False](
                    ctx,
                    y,
                    x,
                    weight,
                    weight,
                    s.batch,
                    s.height,
                    s.width,
                    s.out_channels,
                )
            return
        # The small-channel direct path applies to 3-wide kernels only.
        if (
            s.channels > 4 or s.kernel_w != 3 or s.stride != 1
        ) and forward_keeps_16_bits[dtype](s):
            if bias:
                conv16.forward[True](
                    ctx,
                    y,
                    x,
                    weight,
                    bias.value(),
                    s.batch,
                    s.channels,
                    s.height,
                    s.width,
                    s.kernel_h,
                    s.padding,
                    s.padding,
                    s.out_h,
                    s.out_w,
                    s.out_channels,
                    False,
                    kernel_w=s.kernel_w,
                    stride=s.stride,
                )
            else:
                conv16.forward[False](
                    ctx,
                    y,
                    x,
                    weight,
                    weight,
                    s.batch,
                    s.channels,
                    s.height,
                    s.width,
                    s.kernel_h,
                    s.padding,
                    s.padding,
                    s.out_h,
                    s.out_w,
                    s.out_channels,
                    False,
                    kernel_w=s.kernel_w,
                    stride=s.stride,
                )
            return
    var g = s.geometry()
    var plane = s.out_h * s.out_w
    var gw = Geometry(0)
    gw[0] = Int64(s.patch())
    gw[1] = 1
    var gy = Geometry(0)
    gy[0] = Int64(plane)
    gy[1] = Int64(s.out_channels)
    if bias:
        gy[2] = Int64(Int(bias.value()))
    var wide = plane % 4 == 0 and _aligned(y)
    var k_wide = s.patch() % 4 == 0 and _aligned(weight)
    if bias:
        if wide and k_wide:
            _forward[_Weight[True], Planes[True, True]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )
        elif wide:
            _forward[_Weight[False], Planes[True, True]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )
        else:
            _forward[_Weight[False], Planes[False, True]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )
    else:
        if wide and k_wide:
            _forward[_Weight[True], Planes[True, False]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )
        elif wide:
            _forward[_Weight[False], Planes[True, False]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )
        else:
            _forward[_Weight[False], Planes[False, False]](
                ctx, y, x, weight, g, gw, gy, s, tf32
            )


def _forward[
    dtype: DType, //, A: Operand, C: Output
](
    ctx: DeviceContext,
    y: GpuPointer[dtype],
    x: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    gw: Geometry,
    gy: Geometry,
    s: ConvShape,
    tf32: Bool,
) raises:
    gemm[A, Im2col, C](
        ctx,
        y,
        weight,
        x,
        gw,
        g,
        gy,
        s.out_channels,
        s.batch * s.out_h * s.out_w,
        s.patch(),
        tf32=tf32 and s.patch() >= 256,
    )


def conv2d_input_grad[
    dtype: DType, //
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    s: ConvShape,
) raises:
    """Queue dx = the input gradient of a convolution.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dx: The input gradient, [batch, channels, height, width].
        dy: The output gradient, [batch, out_channels, out_h, out_w].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        s: The sizes.

    Raises:
        An error if a launch fails.
    """
    s.check()
    var g = s.geometry()
    var plane = s.height * s.width
    var gx = Geometry(0)
    gx[0] = Int64(plane)
    gx[1] = Int64(s.channels)
    var k = s.out_channels * s.kernel_h * s.kernel_w
    if s.channels <= 4:
        # A product with 1 to 4 rows: the direct kernel.
        _input_grad_small(ctx, dx, dy, weight, g, s)
        return
    comptime if dtype == DType.bfloat16:
        if _stride2_patches(s):
            conv16._stride2_input_grad(ctx, dx, dy, weight, g)
            return
        if _input_grad_gathers(s):
            conv16.input_grad(
                ctx,
                dx,
                dy,
                weight,
                s.batch,
                s.channels,
                s.height,
                s.width,
                s.kernel_h,
                s.padding,
                s.out_h,
                s.out_w,
                s.out_channels,
                kernel_w=s.kernel_w,
            )
            return
    if plane % 4 == 0 and _aligned(dx):
        gemm[WeightT, Col2im, Planes[True, False]](
            ctx, dx, weight, dy, g, g, gx, s.channels, s.batch * plane, k
        )
    else:
        gemm[WeightT, Col2im, Planes[False, False]](
            ctx, dx, weight, dy, g, g, gx, s.channels, s.batch * plane, k
        )


def _input_grad_small[
    dtype: DType, //
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    s: ConvShape,
) raises:
    """Launch `_input_grad_direct_kernel` for 1 to 4 input channels: 3 x 3
    kernels with their loops unrolled, 4 positions per thread, and the
    output channels split over 2 to 8 lanes, more when there are fewer
    positions: on MNIST's first layer (12544 groups of 4 positions) 8 lanes
    took half the time of 1, on a 128 x 128 x 128 one (524288 groups) 2 lanes
    7% less than 1 and 8 lanes 40% more. (1 or 2 positions per thread
    instead of 4, which would also add threads, load a weight per 1 or 2
    FMAs, and took longer.)"""
    var three = s.kernel_h == 3 and s.kernel_w == 3
    if s.channels == 1:
        _input_grad_k[1](ctx, dx, dy, weight, g, s, three)
    elif s.channels == 2:
        _input_grad_k[2](ctx, dx, dy, weight, g, s, three)
    elif s.channels == 3:
        _input_grad_k[3](ctx, dx, dy, weight, g, s, three)
    else:
        _input_grad_k[4](ctx, dx, dy, weight, g, s, three)


def _input_grad_k[
    dtype: DType, //, channels: Int
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    s: ConvShape,
    three: Bool,
) raises:
    var groups = s.batch * s.height * ceildiv(s.width, 4)
    if groups >= 256 * 1024:
        _input_grad_kernel[channels, 2](ctx, dx, dy, weight, g, s, three)
    elif groups >= 64 * 1024:
        _input_grad_kernel[channels, 4](ctx, dx, dy, weight, g, s, three)
    else:
        _input_grad_kernel[channels, 8](ctx, dx, dy, weight, g, s, three)


def _input_grad_kernel[
    dtype: DType, //, channels: Int, split: Int
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    s: ConvShape,
    three: Bool,
) raises:
    if three:
        _input_grad_direct[channels, 4, 3, split](ctx, dx, dy, weight, g, s)
    else:
        _input_grad_direct[channels, 4, 0, split](ctx, dx, dy, weight, g, s)


def _input_grad_direct[
    dtype: DType, //, channels: Int, per: Int, kernel: Int, split: Int = 1
](
    ctx: DeviceContext,
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    s: ConvShape,
) raises:
    var vector = Int64(
        1 if per == 4 and s.width % 4 == 0 and _aligned(dx) else 0
    )
    var threads = s.batch * s.height * ceildiv(s.width, per) * split
    ctx.enqueue_function[
        _input_grad_direct_kernel[dtype, channels, per, kernel, split]
    ](
        dx,
        dy,
        weight,
        g,
        vector,
        grid_dim=ceildiv(threads, 128),
        block_dim=128,
    )


def _input_grad_direct_kernel[
    dtype: DType, channels: Int, per: Int, kernel: Int, split: Int
](
    dx: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    weight: GpuPointer[dtype],
    g: Geometry,
    vector: Int64,
):
    """The input gradient of a convolution with few input channels, without
    the GEMM, whose tiles have at least 16 rows: one thread sums, for all
    `channels` input channels at `per` consecutive positions of a row, the
    output gradients of the windows that contain them. Its loads of the
    output gradient overlap those of its neighbours and of the other
    kernel positions, and come from L1. `kernel`: the kernel size if it is
    `kernel` x `kernel`, which unrolls the loops over it; 0 otherwise.
    `split` adjacent lanes share the positions, each summing every
    `split`-th output channel, and add up their sums with shuffles: more
    threads in flight when there are few positions."""
    var batch = Int(g[0])
    var h = Int(g[2])
    var w = Int(g[3])
    var kh = Int(g[4]) if kernel == 0 else kernel
    var kw = Int(g[5]) if kernel == 0 else kernel
    var stride = Int32(g[6])
    var pad = Int32(g[7])
    var oh = Int32(g[8])
    var ow = Int32(g[9])
    var out_channels = Int(g[10])
    var groups = ceildiv(w, per)
    var t = Int(global_idx.x) // split
    var sub = Int(global_idx.x) % split
    var img = t // (h * groups)
    # Lanes past the end skip the sums but take part in the shuffles.
    var live = img < batch
    var r = t - img * h * groups
    var iy = r // groups
    var ix0 = (r - iy * groups) * per
    # 16-bit elements are summed in float32.
    comptime AT = get_accum_type[dtype]()
    var acc = Array[SIMD[AT, per], channels](fill=SIMD[AT, per](0))
    var out_plane = Int(oh) * Int(ow)
    var taps = kh * kw
    var o = sub if live else out_channels
    while o < out_channels:
        var plane = (img * out_channels + o) * out_plane
        var filt = o * channels * taps
        for ky in range(kh):
            var ty = Int32(iy) + pad - Int32(ky)
            if stride == 1:
                if UInt32(ty) >= UInt32(oh):
                    continue
                var row = plane + Int(ty * ow)
                comptime if kernel != 0:
                    # The per + kernel - 1 output gradients that the
                    # positions' windows cover in this row, loaded once.
                    comptime span = per + kernel - 1
                    var x0 = Int32(ix0) + pad - Int32(kernel - 1)
                    var win = Array[Scalar[AT], span](fill=0)
                    comptime for j in range(span):
                        if UInt32(x0 + Int32(j)) < UInt32(ow):
                            win[j] = dy.unsafe_load(row + Int(x0) + j).cast[
                                AT
                            ]()
                    comptime for kx in range(kernel):
                        var v = SIMD[AT, per](0)
                        comptime for i in range(per):
                            v[i] = win[i - kx + kernel - 1]
                        comptime for ch in range(channels):
                            acc[ch] = v.fma(
                                weight.unsafe_load(
                                    filt + ch * taps + ky * kw + kx
                                ).cast[AT](),
                                acc[ch],
                            )
                else:
                    for kx in range(kw):
                        var v = SIMD[AT, per](0)
                        comptime for i in range(per):
                            var tx = Int32(ix0 + i - kx) + pad
                            if UInt32(tx) < UInt32(ow):
                                v[i] = dy.unsafe_load(row + Int(tx)).cast[AT]()
                        comptime for ch in range(channels):
                            acc[ch] = v.fma(
                                weight.unsafe_load(
                                    filt + ch * taps + ky * kw + kx
                                ).cast[AT](),
                                acc[ch],
                            )
            else:
                if ty < 0 or ty % stride != 0 or ty // stride >= oh:
                    continue
                var row = plane + Int(ty // stride * ow)
                for kx in range(kw):
                    var v = SIMD[AT, per](0)
                    comptime for i in range(per):
                        var tx = Int32(ix0 + i - kx) + pad
                        if tx >= 0 and tx % stride == 0 and tx // stride < ow:
                            v[i] = dy.unsafe_load(row + Int(tx // stride)).cast[
                                AT
                            ]()
                    comptime for ch in range(channels):
                        acc[ch] = v.fma(
                            weight.unsafe_load(
                                filt + ch * taps + ky * kw + kx
                            ).cast[AT](),
                            acc[ch],
                        )
        o += split
    comptime assert split in (1, 2, 4, 8, 16, 32), "split: a power of 2"
    comptime for e in range(5):
        comptime if (1 << e) < split:
            comptime for ch in range(channels):
                comptime for i in range(per):
                    acc[ch][i] += shuffle_xor(acc[ch][i], UInt32(1 << e))
    if not live or sub != 0:
        return
    comptime for ch in range(channels):
        var at = ((img * channels + ch) * h + iy) * w + ix0
        if vector != 0:
            dx.unsafe_store[alignment=per * size_of[dtype]()](
                at, acc[ch].cast[dtype]()
            )
        else:
            comptime for i in range(per):
                if ix0 + i < w:
                    dx.unsafe_store(at + i, acc[ch][i].cast[dtype]())


def conv2d_weight_grad[
    dtype: DType, //, accumulate: Bool
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    s: ConvShape,
) raises:
    """Queue dw = (or +=) the weight gradient of a convolution.

    Parameters:
        dtype: The element type.
        accumulate: Whether to add to `dw` instead of overwriting it.

    Args:
        ctx: The context of the GPU that holds the memory.
        dw: The weight gradient, [out_channels, channels, kernel_h,
            kernel_w].
        x: The input of the forward pass.
        dy: The output gradient, [batch, out_channels, out_h, out_w].
        s: The sizes.

    Raises:
        An error if a launch fails.
    """
    s.check()
    var g = s.geometry()
    var plane = s.out_h * s.out_w
    var gw = Geometry(0)
    gw[0] = Int64(s.patch())
    var vector = plane % 4 == 0 and _aligned(dy)
    if (
        s.channels <= 3
        and s.kernel_h == 3
        and s.kernel_w == 3
        and s.stride == 1
    ):
        comptime if dtype == DType.bfloat16:
            if _rgb3_wgrad(ctx, s, x, dy, accumulate):
                conv16._rgb_weight_grad[accumulate](
                    ctx, dw, x, dy, s.batch, s.height, s.width, s.out_channels
                )
                return
        # 9 to 27 columns: the direct kernel.
        if s.channels == 1:
            _weight_grad_small[1, accumulate](ctx, dw, x, dy, g, s)
        elif s.channels == 2:
            _weight_grad_small[2, accumulate](ctx, dw, x, dy, g, s)
        else:
            _weight_grad_small[3, accumulate](ctx, dw, x, dy, g, s)
        return
    comptime if dtype == DType.bfloat16:
        if weight_grad_keeps_16_bits[dtype](s):
            conv16.weight_grad[accumulate](
                ctx,
                dw,
                x,
                dy,
                s.batch,
                s.channels,
                s.height,
                s.width,
                s.kernel_h,
                s.padding,
                s.out_h,
                s.out_w,
                s.out_channels,
                kernel_w=s.kernel_w,
                stride=s.stride,
            )
            return
    # Few columns: the register kernel.
    if s.patch() >= 32:
        if vector:
            _weight_grad[OutputPlanes[True], Im2colT[True], accumulate](
                ctx, dw, x, dy, g, gw, s
            )
        else:
            _weight_grad[OutputPlanes[False], Im2colT[True], accumulate](
                ctx, dw, x, dy, g, gw, s
            )
    elif vector:
        _weight_grad[OutputPlanes[True], Im2colT[False], accumulate](
            ctx, dw, x, dy, g, gw, s
        )
    else:
        _weight_grad[OutputPlanes[False], Im2colT[False], accumulate](
            ctx, dw, x, dy, g, gw, s
        )


def _direct_warps[dtype: DType]() -> Int:
    """Each warp stages 32 * 33 + 102 * channels values. Eight warps
    with three channels need 43,584 bytes in float32. Halve the warp
    count for float64 to stay within the 48 KiB static limit."""
    return 8 if size_of[get_accum_type[dtype]()]() <= 4 else 4


def _weight_grad_small[
    dtype: DType, //, channels: Int, accumulate: Bool
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    g: Geometry,
    s: ConvShape,
) raises:
    """The weight gradient of a 3 x 3 convolution with stride 1 and 1 to 3
    input channels: `_weight_grad_direct_kernel` sums over blocks of rows,
    `_sum_parts_kernel` adds the blocks' sums."""
    comptime J = channels * 9
    var rows = s.batch * s.out_h
    # One block per SM: 2, 3 or 4 took 10 to 20% longer on MNIST's first
    # layer, more partial sums for `_sum_parts_kernel` to add.
    var blocks = min(sm_count(ctx), ceildiv(rows, 16))
    var per_block = ceildiv(rows, blocks)
    blocks = ceildiv(rows, per_block)
    var groups = ceildiv(s.out_channels, 32)
    var elems = s.out_channels * J
    comptime AT = get_accum_type[dtype]()
    var parts = ctx.enqueue_create_buffer[AT](blocks * elems)
    var p = GpuPointer[AT](unsafe_from_address=Int(parts.unsafe_ptr()))
    ctx.enqueue_function[_weight_grad_direct_kernel[dtype, channels]](
        p,
        x,
        dy,
        g,
        Int64(per_block),
        grid_dim=(blocks, groups),
        block_dim=_direct_warps[dtype]() * 32,
    )
    ctx.enqueue_function[_sum_parts_kernel[dtype, AT, accumulate]](
        dw,
        p,
        Int64(elems),
        Int64(blocks),
        grid_dim=ceildiv(elems * 32, 256),
        block_dim=256,
    )


def _weight_grad_direct_kernel[
    dtype: DType, channels: Int
](
    parts: GpuPointer[get_accum_type[dtype]()],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    g: Geometry,
    per_block: Int64,
):
    """Block (b, q) sums, for output channels 32 q to 32 q + 31 (one per
    lane), the products of the output gradient with the 3 x 3 windows of
    the input over rows b * per_block ... of all images, each warp a row at
    a time, and writes them to parts[b, channel, :].

    A warp copies 32 positions of the output gradient of its 32 channels,
    and the input under their windows, into shared memory (`stage`, `xs`),
    then each lane slides its window along the positions in registers, one
    new column per position. Read directly, each lane from its own
    channel's plane, the output gradient missed L1 and the kernel took 25
    to 35% longer than the GEMM. The warps' sums are added in shared
    memory in a fixed order, so the result is the same at every run."""
    comptime J = channels * 9
    comptime WARPS = _direct_warps[dtype]()
    var warp = Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var o = Int(block_idx.y) * 32 + lane
    var out_channels = Int(g[10])
    var batch = Int(g[0])
    var c_in = Int(g[1])
    var h = Int(g[2])
    var w = Int(g[3])
    var pad = Int(g[7])
    var oh = Int(g[8])
    var ow = Int(g[9])
    var plane = h * w
    var rows = batch * oh
    var r0 = Int(block_idx.x) * Int(per_block)
    var r_end = min(rows, r0 + Int(per_block))
    # 16-bit elements are staged and summed in float32.
    comptime AT = get_accum_type[dtype]()
    var acc = Array[Scalar[AT], J](fill=0)
    # Per warp, 32 positions of the output gradient for each of its 32
    # channels, loaded row by row (coalesced): lane l reads channel l's
    # from row l (bank l + position, no conflicts). And the 34 input columns
    # under them, for the 3 kernel rows of each input channel.
    comptime XS = 34
    var stages = stack_allocation[
        WARPS * 32 * 33, Scalar[AT], address_space=AddressSpace.SHARED
    ]()
    var stage = stages.unsafe_offset(warp * 32 * 33)
    var xs = stack_allocation[
        WARPS * channels * 3 * XS,
        Scalar[AT],
        address_space=AddressSpace.SHARED,
    ]().unsafe_offset(warp * channels * 3 * XS)
    var o0 = Int(block_idx.y) * 32
    var r = r0 + warp
    while r < r_end:
        var img = r // oh
        var oy = r - img * oh
        var x_img = img * c_in * plane
        var ox0 = 0
        while ox0 < ow:
            syncwarp()
            comptime for i in range(32):
                var oc = o0 + i
                var v = Scalar[AT](0)
                if oc < out_channels and ox0 + lane < ow:
                    v = dy.unsafe_load(
                        ((img * out_channels + oc) * oh + oy) * ow + ox0 + lane
                    ).cast[AT]()
                stage.unsafe_store(i * 33 + lane, v)
            comptime for c in range(channels):
                comptime for ky in range(3):
                    var iy = oy - pad + ky
                    comptime for half in range(2):
                        var t = lane + half * 32
                        if t < XS:
                            var ix = ox0 - pad + t
                            var v = Scalar[AT](0)
                            if UInt(iy) < UInt(h) and UInt(ix) < UInt(w):
                                v = x.unsafe_load(
                                    x_img + c * plane + iy * w + ix
                                ).cast[AT]()
                            xs.unsafe_store((c * 3 + ky) * XS + t, v)
            syncwarp()
            var steps = min(32, ow - ox0)
            # win[(c * 3 + ky) * 3 + kx]: the input under kernel tap
            # (ky, kx) of position q; it moves one column per position.
            var win = Array[Scalar[AT], J](fill=0)
            comptime for c in range(channels):
                comptime for ky in range(3):
                    comptime for kx in range(1, 3):
                        win[(c * 3 + ky) * 3 + kx] = xs.unsafe_load(
                            (c * 3 + ky) * XS + kx - 1
                        )
            comptime for q in range(32):
                if q < steps:
                    comptime for c in range(channels):
                        comptime for ky in range(3):
                            comptime b = (c * 3 + ky) * 3
                            win[b] = win[b + 1]
                            win[b + 1] = win[b + 2]
                            win[b + 2] = xs.unsafe_load(
                                (c * 3 + ky) * XS + q + 2
                            )
                    var d = stage.unsafe_load(lane * 33 + q)
                    comptime for j in range(J):
                        acc[j] = d.fma(win[j], acc[j])
            ox0 += 32
        r += WARPS
    # Reuse each warp's staging area after its last read. Different warps
    # can finish at different times, so keep their original 32 x 33 stride.
    comptime assert J <= 33
    syncwarp()
    comptime for j in range(J):
        stage.unsafe_store(j * 32 + lane, acc[j])
    barrier()
    var t = Int(thread_idx.x)
    while t < J * 32:
        var j = t // 32
        var l = t % 32
        var s = Scalar[AT](0)
        comptime for wp in range(WARPS):
            s += stages.unsafe_load((wp * 33 + j) * 32 + l)
        var oc = Int(block_idx.y) * 32 + l
        if oc < out_channels:
            parts.unsafe_store(
                Int(block_idx.x) * out_channels * J + oc * J + j, s
            )
        t += WARPS * 32


def _sum_parts_kernel[
    dtype: DType, pdtype: DType, accumulate: Bool
](
    dst: GpuPointer[dtype],
    parts: GpuPointer[pdtype],
    elems: Int64,
    count: Int64,
):
    """dst[e] = (or +=) the sum over i of parts[i, e]: one warp per element,
    lane l summing parts l, l + 32, ..., then shuffles in a fixed order."""
    var e = Int(global_idx.x) // 32
    var lane = Int(global_idx.x) % 32
    var n = Int(elems)
    var live = e < n
    var s = Scalar[pdtype](0)
    if live:
        var i = lane
        while i < Int(count):
            s += parts.unsafe_load(i * n + e)
            i += 32
    comptime for b in range(5):
        s += shuffle_xor(s, UInt32(1 << b))
    if live and lane == 0:
        comptime if accumulate:
            s += dst.unsafe_load(e).cast[pdtype]()
        dst.unsafe_store(e, s.cast[dtype]())


def _weight_grad[
    dtype: DType, //, A: Operand, B: Operand, accumulate: Bool
](
    ctx: DeviceContext,
    dw: GpuPointer[dtype],
    x: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    g: Geometry,
    gw: Geometry,
    s: ConvShape,
) raises:
    gemm[A, B, _RowMajor, accumulate](
        ctx,
        dw,
        dy,
        x,
        g,
        g,
        gw,
        s.out_channels,
        s.patch(),
        s.batch * s.out_h * s.out_w,
    )
