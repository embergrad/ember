"""Elementwise kernels for the GPU.

They apply the same SIMD formulas as the CPU loops (`add`, `relu`, ...,
from `ember.kernels.cpu.elementwise` and `ember.kernels.cpu.activation`),
so the CPU and the GPU compute each element the same way. Each thread
handles `_WIDTH` consecutive elements, 16 bytes (4 of float32, 8 of
bfloat16); the last thread of an odd-sized tensor handles the rest one by
one.

When every pointer is 16-byte aligned, as new GPU buffers are, the kernel
is compiled with that alignment and each thread reads each input with one
16-byte load. Without it, the compiler must assume 4-byte alignment and
splits each vector into four 4-byte loads. Views that start elsewhere use
that slower form.

The launch functions queue the kernel on the context's stream and return
without waiting.
"""

from std.collections import Array
from std.math import ceildiv
from std.sys import size_of

from max.gpu import global_idx
from max.gpu.host import DeviceAttribute, DeviceContext

from ember.kernels.cpu.elementwise import (
    MAP_SLOTS,
    MAP_VALUES,
    BinaryFn,
    OutputsFn,
    UnaryFn,
    Values,
    ValuesFn,
    convert,
)

comptime GpuPointer[dtype: DType] = MutPointer[Scalar[dtype], MutAnyOrigin]
"""A pointer to GPU memory, as kernels take it.

Parameters:
    dtype: The element type.
"""

comptime _BLOCK = 256
"""Threads per block."""

comptime _WIDTH[dtype: DType] = (
    4 if size_of[dtype]() >= 4 else 16 // size_of[dtype]()
)
"""Elements per thread: 16-byte loads for float32 and 16-bit types."""


comptime _ALIGNED[dtype: DType] = _WIDTH[dtype] * size_of[dtype]()
"""The alignment of a full vector, in bytes."""


@always_inline
def _blocks[dtype: DType](size: Int) -> Int:
    return max(1, ceildiv(ceildiv(size, _WIDTH[dtype]), _BLOCK))


@always_inline
def sm_count(ctx: DeviceContext) raises -> Int:
    """The streaming multiprocessors of the GPU of `ctx`; launches size their
    grids and splits by it.

    Args:
        ctx: The context of the GPU.

    Returns:
        The number of multiprocessors.

    Raises:
        An error if the driver does not answer.
    """
    return Int(ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT))


def _aligned[dtype: DType](a: GpuPointer[dtype], b: GpuPointer[dtype]) -> Bool:
    """Whether both pointers are aligned to a full vector."""
    return (Int(a) | Int(b)) % _ALIGNED[dtype] == 0


def _unary_kernel[
    dtype: DType, aligned: Bool, f: UnaryFn[dtype]
](dst: GpuPointer[dtype], a: GpuPointer[dtype], size: Int64):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i)
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j)))


def _binary_kernel[
    dtype: DType, aligned: Bool, f: BinaryFn[dtype]
](
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int64,
):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
                b.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j), b.unsafe_load(j)))


def _formula_kernel[
    dtype: DType, n: Int, scalars: Int, aligned: Bool, f: ValuesFn[dtype]
](
    dst: GpuPointer[dtype],
    addresses: SIMD[DType.int64, MAP_VALUES],
    constants: SIMD[dtype, MAP_VALUES],
    size: Int64,
):
    """dst = f(values): value j is a scalar if bit j of `scalars` is set,
    else an element of the tensor at `addresses[j]`."""
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var count = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= count:
        var values = Values[dtype, _WIDTH[dtype]](
            fill=SIMD[dtype, _WIDTH[dtype]](0)
        )
        comptime for j in range(n):
            comptime if (scalars >> j) & 1 == 1:
                values[j] = SIMD[dtype, _WIDTH[dtype]](constants[j])
            else:
                values[j] = GpuPointer[dtype](
                    unsafe_from_address=Int(addresses[j])
                ).unsafe_load[width=_WIDTH[dtype], alignment=align](i)
        dst.unsafe_store[alignment=align](i, f[_WIDTH[dtype]](values))
    else:
        for e in range(i, count):
            var values = Values[dtype, 1](fill=Scalar[dtype](0))
            comptime for j in range(n):
                comptime if (scalars >> j) & 1 == 1:
                    values[j] = constants[j]
                else:
                    values[j] = GpuPointer[dtype](
                        unsafe_from_address=Int(addresses[j])
                    ).unsafe_load(e)
            dst.unsafe_store(e, f[1](values))


def _formulas_kernel[
    dtype: DType,
    n: Int,
    outs: Int,
    scalars: Int,
    aligned: Bool,
    f: OutputsFn[dtype, n, outs],
](
    addresses: SIMD[DType.int64, MAP_SLOTS],
    constants: SIMD[dtype, MAP_SLOTS],
    size: Int64,
):
    """Value k = f(values)[k] for the first `outs` values: value j is a
    scalar if bit j of `scalars` is set, else an element of the tensor at
    `addresses[j]`. A thread loads all its values before it stores one."""
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var count = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= count:
        var values = Array[SIMD[dtype, _WIDTH[dtype]], n](
            fill=SIMD[dtype, _WIDTH[dtype]](0)
        )
        comptime for j in range(n):
            comptime if (scalars >> j) & 1 == 1:
                values[j] = SIMD[dtype, _WIDTH[dtype]](constants[j])
            else:
                values[j] = GpuPointer[dtype](
                    unsafe_from_address=Int(addresses[j])
                ).unsafe_load[width=_WIDTH[dtype], alignment=align](i)
        var results = f[_WIDTH[dtype]](values)
        comptime for k in range(outs):
            GpuPointer[dtype](
                unsafe_from_address=Int(addresses[k])
            ).unsafe_store[alignment=align](i, results[k])
    else:
        for e in range(i, count):
            var values = Array[SIMD[dtype, 1], n](fill=Scalar[dtype](0))
            comptime for j in range(n):
                comptime if (scalars >> j) & 1 == 1:
                    values[j] = constants[j]
                else:
                    values[j] = GpuPointer[dtype](
                        unsafe_from_address=Int(addresses[j])
                    ).unsafe_load(e)
            var results = f[1](values)
            comptime for k in range(outs):
                GpuPointer[dtype](
                    unsafe_from_address=Int(addresses[k])
                ).unsafe_store(e, results[k])


def _binary_scalar_kernel[
    dtype: DType, aligned: Bool, f: BinaryFn[dtype]
](dst: GpuPointer[dtype], a: GpuPointer[dtype], b: Scalar[dtype], size: Int64):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
                SIMD[dtype, _WIDTH[dtype]](b),
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j), b))


def unary[
    dtype: DType, //, f: UnaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a`.
        a: The input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a):
        ctx.enqueue_function[_unary_kernel[dtype, True, f]](
            dst, a, Int64(size), grid_dim=_blocks[dtype](size), block_dim=_BLOCK
        )
    else:
        ctx.enqueue_function[_unary_kernel[dtype, False, f]](
            dst, a, Int64(size), grid_dim=_blocks[dtype](size), block_dim=_BLOCK
        )


def binary[
    dtype: DType, //, f: BinaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i], b[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a` or `b`.
        a: The first input.
        b: The second input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a) and _aligned(b, b):
        ctx.enqueue_function[_binary_kernel[dtype, True, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[_binary_kernel[dtype, False, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def formula[
    dtype: DType, //, n: Int, scalars: Int, f: ValuesFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    addresses: SIMD[DType.int64, MAP_VALUES],
    constants: SIMD[dtype, MAP_VALUES],
    size: Int,
) raises:
    """Queue dst[i] = f(values) for `size` contiguous elements, where value
    j is element i of a tensor or one scalar: one kernel for any number of
    inputs.

    Parameters:
        dtype: The element type.
        n: The number of values, at most `MAP_VALUES`.
        scalars: Bit j is set if value j is the scalar `constants[j]`, and
            clear if it is read from the memory at `addresses[j]`.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be one of the inputs.
        addresses: The address of the first element of each tensor, and 0
            for a scalar.
        constants: The scalars.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    var bits = Int(dst)
    for j in range(n):
        bits |= Int(addresses[j])
    if bits % _ALIGNED[dtype] == 0:
        ctx.enqueue_function[_formula_kernel[dtype, n, scalars, True, f]](
            dst,
            addresses,
            constants,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[_formula_kernel[dtype, n, scalars, False, f]](
            dst,
            addresses,
            constants,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def formulas[
    dtype: DType,
    //,
    n: Int,
    outs: Int,
    scalars: Int,
    f: OutputsFn[dtype, n, outs],
](
    ctx: DeviceContext,
    addresses: SIMD[DType.int64, MAP_SLOTS],
    constants: SIMD[dtype, MAP_SLOTS],
    size: Int,
) raises:
    """Queue one kernel that writes the first `outs` tensors in place:
    value k becomes f(values)[k] for `size` contiguous elements, where
    value j is element i of a tensor or one scalar.

    Parameters:
        dtype: The element type.
        n: The number of values, at most `MAP_SLOTS`.
        outs: The number of results. The first `outs` values are tensors.
        scalars: Bit j is set if value j is the scalar `constants[j]`, and
            clear if it is read from the memory at `addresses[j]`.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        addresses: The address of the first element of each tensor, and 0
            for a scalar. The outputs do not share memory.
        constants: The scalars.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    var bits = 0
    for j in range(n):
        bits |= Int(addresses[j])
    if bits % _ALIGNED[dtype] == 0:
        ctx.enqueue_function[
            _formulas_kernel[dtype, n, outs, scalars, True, f]
        ](
            addresses,
            constants,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[
            _formulas_kernel[dtype, n, outs, scalars, False, f]
        ](
            addresses,
            constants,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def binary_scalar[
    dtype: DType, //, f: BinaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: Scalar[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i], b) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a`.
        a: The input.
        b: The scalar second operand.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a):
        ctx.enqueue_function[_binary_scalar_kernel[dtype, True, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[_binary_scalar_kernel[dtype, False, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def _strided_kernel[
    dtype: DType, n: Int
](
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    size: Int64,
    rank: Int64,
    shape: Array[Int64, n],
    ds: Array[Int64, n],
    ss: Array[Int64, n],
):
    var flat = Int(global_idx.x)
    if flat >= Int(size):
        return
    var a = 0
    var b = 0
    for d in range(Int(rank)):
        var index = flat % Int(shape[d])
        flat //= Int(shape[d])
        a += index * Int(ds[d])
        b += index * Int(ss[d])
    dst.unsafe_store(a, src.unsafe_load(b))


def _offsets[
    n: Int
](shape: List[Int], ds: List[Int], ss: List[Int]) raises -> Tuple[
    Int64, Array[Int64, n], Array[Int64, n], Array[Int64, n]
]:
    # Pass metadata by value so captured graphs never borrow host pointers.
    var dims = Array[Int64, n](fill=1)
    var out_steps = Array[Int64, n](fill=0)
    var in_steps = Array[Int64, n](fill=0)
    var rank = 0
    for d in reversed(range(len(shape))):
        if shape[d] == 1:
            continue
        if rank == n:
            raise Error("too many non-singleton axes")
        dims[rank] = Int64(shape[d])
        out_steps[rank] = Int64(ds[d])
        in_steps[rank] = Int64(ss[d])
        rank += 1
    return (Int64(rank), dims^, out_steps^, in_steps^)


def _broadcast_kernel[
    dtype: DType, n: Int, f: BinaryFn[dtype]
](
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int64,
    rank: Int64,
    shape: Array[Int64, n],
    sa: Array[Int64, n],
    sb: Array[Int64, n],
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var flat = i
    var ia = 0
    var ib = 0
    for d in range(Int(rank)):
        var coord = flat % Int(shape[d])
        flat //= Int(shape[d])
        ia += coord * Int(sa[d])
        ib += coord * Int(sb[d])
    dst.unsafe_store(i, f[1](a.unsafe_load(ia), b.unsafe_load(ib)))


def _broadcast[
    dtype: DType, //, n: Int, f: BinaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int,
    shape: List[Int],
    sa: List[Int],
    sb: List[Int],
) raises:
    var layout = _offsets[n](shape, sa, sb)
    ctx.enqueue_function[_broadcast_kernel[dtype, n, f]](
        dst,
        a,
        b,
        Int64(size),
        layout[0],
        layout[1],
        layout[2],
        layout[3],
        grid_dim=ceildiv(size, _BLOCK),
        block_dim=_BLOCK,
    )


def _copy_strided[
    dtype: DType, //, n: Int
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    size: Int,
    shape: List[Int],
    ds: List[Int],
    ss: List[Int],
) raises:
    var layout = _offsets[n](shape, ds, ss)
    ctx.enqueue_function[_strided_kernel[dtype, n]](
        dst,
        src,
        Int64(size),
        layout[0],
        layout[1],
        layout[2],
        layout[3],
        grid_dim=ceildiv(size, _BLOCK),
        block_dim=_BLOCK,
    )


def _cast_kernel[
    src: DType, dst: DType, aligned: Bool
](out_: GpuPointer[dst], a: GpuPointer[src], size: Int64):
    comptime W = _WIDTH[src] if size_of[src]() >= size_of[dst]() else _WIDTH[
        dst
    ]
    var i = Int(global_idx.x) * W
    var n = Int(size)
    if i + W <= n:
        comptime if aligned:
            out_.unsafe_store[alignment=W * size_of[dst]()](
                i,
                convert[dst, src, W](
                    a.unsafe_load[width=W, alignment=W * size_of[src]()](i)
                ),
            )
        else:
            out_.unsafe_store(
                i, convert[dst, src, W](a.unsafe_load[width=W](i))
            )
    else:
        for j in range(i, n):
            out_.unsafe_store(j, convert[dst, src, 1](a.unsafe_load(j)))


def cast[
    src: DType, dst: DType, //
](
    ctx: DeviceContext,
    out_: GpuPointer[dst],
    a: GpuPointer[src],
    size: Int,
) raises:
    """Queue out_[i] = a[i] converted to `dst` (to nearest, ties to even),
    for `size` contiguous elements.

    Parameters:
        src: The element type of the input.
        dst: The element type of the output.

    Args:
        ctx: The context of the GPU that holds the memory.
        out_: The output.
        a: The input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    comptime W = _WIDTH[src] if size_of[src]() >= size_of[dst]() else _WIDTH[
        dst
    ]
    var blocks = max(1, ceildiv(ceildiv(size, W), _BLOCK))
    if (Int(a) % (W * size_of[src]())) | (
        Int(out_) % (W * size_of[dst]())
    ) == 0:
        ctx.enqueue_function[_cast_kernel[src, dst, True]](
            out_, a, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
    else:
        ctx.enqueue_function[_cast_kernel[src, dst, False]](
            out_, a, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
