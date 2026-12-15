"""Matrix products: `matmul`, `matmul_nt`, `matmul_tn` and their `_into`
forms.

This module has the shape rules (1D, 2D and batched inputs, broadcasting)
and checks the operands. The blocked GEMM kernel that does the work on the
CPU is in `ember.kernels.cpu`; on the GPU, the tiled kernel of
`ember.kernels.gpu.gemm`.
"""

from std.sys import has_accelerator, simd_width_of, size_of
from std.utils.numerics import get_accum_type

import ember._spark as spark
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context
import ember.kernels.gpu.gemm as gpu_gemm
import ember.kernels.gpu.tensor_core as gpu_tensor_core
import ember.kernels.gpu.elementwise as gpu_elementwise
from ember.ops.precision import allow_tf32
from ember.kernels.cpu.gemm import gemm
from ember.kernels.cpu.skinny import SKINNY_ROWS, skinny_nt

comptime _MATVEC_SERIAL = 1 << 22
"""The most elements of a matrix that a matrix-vector product reads on one
core."""

comptime _SIZE_HINT = 4096
"""Problem-size hint for runtime-shaped matmuls; it only caps the `mc` block,
so a large value lets the cache-derived block size apply."""


def matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    """Matrix product of two tensors, following `torch.matmul` semantics.

    - 1D x 1D: dot product, returns a 0-dimensional tensor.
    - 2D x 2D: matrix-matrix product.
    - 1D x 2D: a 1 is prepended to the first operand's shape for the product,
      then removed from the result.
    - 2D x 1D: matrix-vector product.
    - N-D (N > 2): batched matrix multiply with broadcasting of batch dims.

    Args:
        input: The left operand, with at least 1 dimension.
        other: The right operand, with at least 1 dimension.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the product.

    Raises:
        An error if an operand has 0 dimensions, the inner dimensions do not
        match, or the batch dimensions cannot broadcast.
    """
    var a_rank = input.rank()
    var b_rank = other.rank()

    if a_rank == 0 or b_rank == 0:
        raise Error("matmul: both arguments need at least 1 dimension")
    if input.device() != other.device():
        raise Error("matmul: inputs must be on the same device")
    if input._on_gpu():
        return _gpu_matmul(input, other)

    if a_rank == 1 and b_rank == 1:
        return _dot(input, other)
    if a_rank == 2 and b_rank == 2:
        return _matmul_2d(input, other)
    if a_rank == 1 and b_rank == 2:
        var row = input.reshape([1, input.layout.shape[0]])
        return _matmul_2d(row, other).reshape([other.layout.shape[1]])
    if a_rank == 2 and b_rank == 1:
        return _matvec(input, other)
    return _batched_matmul(input, other)


def matmul_nt[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a @ b.T` for 2D `a` [m, k] and `b` [n, k], without copying `b.T`.

    The kernel packs B's columns straight from the rows of `b`, so this is
    the fast way to apply a weight stored as [out, in] (as in `nn.Linear`):
    materializing `b.T()` first costs a full single-threaded copy of `b`.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
    if a.rank() != 2 or b.rank() != 2:
        raise Error("matmul_nt: both arguments must be 2D")
    if a.layout.shape[1] != b.layout.shape[1] or a.device() != b.device():
        raise Error(
            "matmul_nt: incompatible inputs ",
            a.layout,
            " on ",
            a.device(),
            " and ",
            b.layout,
            " on ",
            b.device(),
        )
    var c = Tensor[dtype].uninitialized(
        [a.layout.shape[0], b.layout.shape[0]], a.device()
    )
    matmul_nt_into(c, a, b)
    return c^


@always_inline
def _check_destination[
    dtype: DType
](c: Tensor[dtype], a: Tensor[dtype], b: Tensor[dtype]) raises:
    if c.device() != a.device() or c.device() != b.device():
        raise Error("matmul: all operands must be on the same device")
    if not (c.is_contiguous() and a.is_contiguous() and b.is_contiguous()):
        raise Error("matmul: output and inputs must be contiguous")
    if c._overlaps(a) or c._overlaps(b):
        raise Error("matmul: output overlaps an input")


def matmul_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a @ b` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand, shape [k, n].
        accumulate: If True, compute c += a @ b.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if (
        k != b.layout.shape[0]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_into: shapes [",
            m,
            ", ",
            k,
            "] @ [",
            b.layout.shape[0],
            ", ",
            n,
            "] do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    _check_destination(c, a, b)
    c._mark_write()
    if c._on_gpu():
        spark.push[spark.MATMUL_INTO]()
        try:
            if accumulate:
                _gpu_product[False, False, True](
                    c, a, b, m, n, k, "matmul_into"
                )
            else:
                _gpu_product[False, False, False](
                    c, a, b, m, n, k, "matmul_into"
                )
        finally:
            spark.pop()
        return
    if accumulate:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, accumulate=True](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)


def matmul_nt_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a @ b.T` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].
        accumulate: If True, compute c += a @ b.T.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_nt_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[0]
    if (
        k != b.layout.shape[1]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_nt: shapes [",
            m,
            ", ",
            k,
            "] and [",
            n,
            ", ",
            b.layout.shape[1],
            "].T do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    _check_destination(c, a, b)
    c._mark_write()
    if c._on_gpu():
        if accumulate:
            _gpu_product[False, True, True](c, a, b, m, n, k, "matmul_nt")
        else:
            _gpu_product[False, True, False](c, a, b, m, n, k, "matmul_nt")
        return
    if (
        0 < m <= SKINNY_ROWS
        and k > 0
        and n > 0
        and a.is_contiguous()
        and b.is_contiguous()
        and c.is_contiguous()
    ):
        # A few rows, e.g. a linear layer at batch 1: dot products read the
        # weight once; the blocked GEMM would copy all of it into panels.
        if accumulate:
            skinny_nt[accumulate=True](
                c.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), m, n, k
            )
        else:
            skinny_nt(c.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), m, n, k)
        return
    if accumulate:
        gemm[
            _SIZE_HINT,
            _SIZE_HINT,
            _SIZE_HINT,
            transpose_b=True,
            accumulate=True,
        ](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, transpose_b=True](c, a, b)


def matmul_tn[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a.T @ b` for 2D `a` [k, m] and `b` [k, n], without copying `a.T`.

    This is the weight gradient of a linear layer: dW = dyᵀ x, with `dy`
    [batch, out] and `x` [batch, in].

    Args:
        a: The left operand before the transpose, shape [k, m].
        b: The right operand, shape [k, n].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
    if a.rank() != 2 or b.rank() != 2:
        raise Error("matmul_tn: both arguments must be 2D")
    if a.layout.shape[0] != b.layout.shape[0] or a.device() != b.device():
        raise Error(
            "matmul_tn: incompatible inputs ",
            a.layout,
            " on ",
            a.device(),
            " and ",
            b.layout,
            " on ",
            b.device(),
        )
    var c = Tensor[dtype].uninitialized(
        [a.layout.shape[1], b.layout.shape[1]], a.device()
    )
    matmul_tn_into(c, a, b)
    return c^


def matmul_tn_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a.T @ b` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand before the transpose, shape [k, m].
        b: The right operand, shape [k, n].
        accumulate: If True, compute c += a.T @ b.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_tn_into: all arguments must be 2D")
    var k = a.layout.shape[0]
    var m = a.layout.shape[1]
    var n = b.layout.shape[1]
    if (
        k != b.layout.shape[0]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_tn: shapes [",
            k,
            ", ",
            m,
            "].T and [",
            b.layout.shape[0],
            ", ",
            n,
            "] do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    _check_destination(c, a, b)
    c._mark_write()
    if c._on_gpu():
        if accumulate:
            _gpu_product[True, False, True](c, a, b, m, n, k, "matmul_tn")
        else:
            _gpu_product[True, False, False](c, a, b, m, n, k, "matmul_tn")
        return
    if accumulate:
        gemm[
            _SIZE_HINT,
            _SIZE_HINT,
            _SIZE_HINT,
            transpose_a=True,
            accumulate=True,
        ](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, transpose_a=True](c, a, b)


def _dot[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    if a.size != b.size:
        raise Error(
            "matmul: dot product of tensors with ",
            a.size,
            " and ",
            b.size,
            " elements",
        )
    var k = a.size
    if not (a.is_contiguous() and b.is_contiguous()):
        return _matmul_2d(a.reshape([1, k]), b.reshape([k, 1])).reshape(
            List[Int]()
        )
    return Tensor[dtype].scalar(_dot_sum(a.unsafe_ptr(), b.unsafe_ptr(), k))


@always_inline
def _dot_sum[
    dtype: DType
](
    ap: Pointer[Scalar[dtype], _], bp: Pointer[Scalar[dtype], _], k: Int
) -> Scalar[dtype]:
    """The sum of ap[i] * bp[i] over k contiguous elements, as four vectors
    of partial sums, in float32 for 16-bit elements. One sum in `dtype` was
    off by 9e-5 in float32 for 100,000 equal elements, and stopped growing
    in bfloat16."""
    comptime AT = get_accum_type[dtype]()
    comptime w = simd_width_of[dtype]()
    # Limit the number of additions per SIMD lane on narrow-vector CPUs.
    # Combine block sums in float64 before rounding to the result type.
    comptime block = 4 * w * 256
    comptime if AT == DType.float32:
        if k > block:
            var total = Float64(0)
            for start in range(0, k, block):
                total += Float64(
                    _dot_block[dtype, AT](
                        ap.unsafe_offset(start),
                        bp.unsafe_offset(start),
                        min(block, k - start),
                    )
                )
            return total.cast[dtype]()
    return _dot_block[dtype, AT](ap, bp, k).cast[dtype]()


@always_inline
def _dot_block[
    dtype: DType, AT: DType
](
    ap: Pointer[Scalar[dtype], _], bp: Pointer[Scalar[dtype], _], k: Int
) -> Scalar[AT]:
    comptime w = simd_width_of[dtype]()
    var acc0 = SIMD[AT, w](0)
    var acc1 = SIMD[AT, w](0)
    var acc2 = SIMD[AT, w](0)
    var acc3 = SIMD[AT, w](0)
    var main = k // (4 * w) * (4 * w)
    for i in range(0, main, 4 * w):
        acc0 += (
            ap.unsafe_load[width=w](i).cast[AT]()
            * bp.unsafe_load[width=w](i).cast[AT]()
        )
        acc1 += (
            ap.unsafe_load[width=w](i + w).cast[AT]()
            * bp.unsafe_load[width=w](i + w).cast[AT]()
        )
        acc2 += (
            ap.unsafe_load[width=w](i + 2 * w).cast[AT]()
            * bp.unsafe_load[width=w](i + 2 * w).cast[AT]()
        )
        acc3 += (
            ap.unsafe_load[width=w](i + 3 * w).cast[AT]()
            * bp.unsafe_load[width=w](i + 3 * w).cast[AT]()
        )
    var total = ((acc0 + acc1) + (acc2 + acc3)).reduce_add()
    for i in range(main, k):
        total += ap.unsafe_load(i).cast[AT]() * bp.unsafe_load(i).cast[AT]()
    return total


def _matvec[
    dtype: DType
](a: Tensor[dtype], x: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    if k != x.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            x.layout.shape[0],
            "] are not aligned",
        )
    # Row by row up to `_MATVEC_SERIAL` elements; more go to the blocked
    # product, which runs on all cores.
    if m * k > _MATVEC_SERIAL or not (a.is_contiguous() and x.is_contiguous()):
        return _matmul_2d(a, x.reshape([k, 1])).reshape([m])
    var result = Tensor[dtype].uninitialized([m])
    var ap = a.unsafe_ptr()
    var xp = x.unsafe_ptr()
    var rp = result.unsafe_ptr()
    for i in range(m):
        rp.unsafe_store(i, _dot_sum(ap.unsafe_offset(i * k), xp, k))
    return result^


def _matmul_2d[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if k != b.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            b.layout.shape[0],
            ", ",
            n,
            "] are not aligned",
        )
    var c = Tensor[dtype].uninitialized([m, n])
    gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)
    return c^


def _broadcast_batch_shape(
    a: Span[Int, _], b: Span[Int, _]
) raises -> List[Int]:
    """Broadcast two batch shapes (right-aligned, NumPy rules)."""
    var rank = max(len(a), len(b))
    var result = List[Int](length=rank, fill=1)
    for i in range(rank):
        var da = a[len(a) - rank + i] if i >= rank - len(a) else 1
        var db = b[len(b) - rank + i] if i >= rank - len(b) else 1
        if da != db and da != 1 and db != 1:
            raise Error("matmul: cannot broadcast batch dims ", da, " and ", db)
        result[i] = db if da == 1 else da
    return result^


def _batch_offset(
    tensor_shape: List[Int],
    tensor_strides: List[Int],
    batch_coords: List[Int],
) -> Int:
    """Flat offset of the matrix at `batch_coords` (broadcast coordinates)."""
    var batch_rank = len(tensor_shape) - 2
    var skip = len(batch_coords) - batch_rank
    var offset = 0
    for d in range(batch_rank):
        if tensor_shape[d] != 1:
            offset += batch_coords[skip + d] * tensor_strides[d]
    return offset


def _batched_matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    # Promote 1D operands to matrices, remembering which dim to drop later.
    var a = (
        input.reshape([1, input.layout.shape[0]]) if input.rank()
        == 1 else input.copy()
    )
    var b = (
        other.reshape([other.layout.shape[0], 1]) if other.rank()
        == 1 else other.copy()
    )

    var m = a.layout.shape[a.rank() - 2]
    var k = a.layout.shape[a.rank() - 1]
    var n = b.layout.shape[b.rank() - 1]
    if k != b.layout.shape[b.rank() - 2]:
        raise Error(
            "matmul: inner dimensions ",
            k,
            " and ",
            b.layout.shape[b.rank() - 2],
            " do not match",
        )

    var batch_shape = _broadcast_batch_shape(
        a.layout.shape[: a.rank() - 2], b.layout.shape[: b.rank() - 2]
    )
    var result_shape = batch_shape.copy()
    result_shape.append(m)
    result_shape.append(n)
    var result = Tensor[dtype].uninitialized(result_shape)

    var num_batches = 1
    for d in batch_shape:
        num_batches *= d

    var coords = List[Int](length=len(batch_shape), fill=0)
    for batch in range(num_batches):
        var rem = batch
        for d in reversed(range(len(batch_shape))):
            coords[d] = rem % batch_shape[d]
            rem //= batch_shape[d]

        var a_view = Tensor[dtype].unsafe_from_pointer(
            a.unsafe_ptr().unsafe_offset(
                _batch_offset(a.layout.shape, a.layout.strides, coords)
            ),
            (m, k),
        )
        var b_view = Tensor[dtype].unsafe_from_pointer(
            b.unsafe_ptr().unsafe_offset(
                _batch_offset(b.layout.shape, b.layout.strides, coords)
            ),
            (k, n),
        )
        var c_view = Tensor[dtype].unsafe_from_pointer(
            result.unsafe_ptr().unsafe_offset(batch * m * n), (m, n)
        )
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c_view, a_view, b_view)

    # Drop the dimensions that were added by promoting 1D operands.
    if input.rank() == 1 or other.rank() == 1:
        var final_shape = batch_shape.copy()
        if input.rank() != 1:
            final_shape.append(m)
        if other.rank() != 1:
            final_shape.append(n)
        return result.reshape(final_shape)
    return result^


def _gpu_product[
    dtype: DType,
    //,
    transpose_a: Bool,
    transpose_b: Bool,
    accumulate: Bool,
](
    c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    m: Int,
    n: Int,
    k: Int,
    name: StaticString,
    batches: Int = 1,
    a_batch: Int = 0,
    b_batch: Int = 0,
    exact_tf32: Bool = False,
) raises:
    """Queue c = a @ b (or c += a @ b) on the GPU that holds all three.

    `a` is [m, k], or [k, m] with `transpose_a`; `b` is [k, n], or [n, k]
    with `transpose_b`; `c` is [m, n]. With several batches, the matrices
    of `a` and `b` lie `a_batch` and `b_batch` elements apart (0 to reuse
    one matrix), and those of `c` follow each other.

    The bfloat16 tensor-core kernel normally copies 16 bytes at a time.
    If B and C keep that alignment, A can also use 4-byte pairs. Other
    unaligned 16-bit inputs are widened to float32 and the float32
    product runs in TF32 (`exact_tf32`): TF32 holds every bfloat16 value,
    so the result is the same, and the float32 kernels need rows of only 4
    bytes.
    """
    var device = c.device()
    if a.device() != device or b.device() != device:
        raise Error(
            name,
            ": the operands are on ",
            a.device(),
            " and ",
            b.device(),
            ", the output on ",
            device,
        )
    if not (a.is_contiguous() and b.is_contiguous() and c.is_contiguous()):
        raise Error(name, ": on the GPU, the tensors must be contiguous")
    if c.size == 0:
        return
    if k == 0:
        comptime if not accumulate:
            var output = c.view()
            output.fill(0)
        return
    comptime if not has_accelerator():
        raise Error(name, ": Ember was compiled without GPU support")
    else:
        var ga = gpu_gemm.Geometry(0)
        var gb = gpu_gemm.Geometry(0)
        var gc = gpu_gemm.Geometry(0)
        # A(m, k) and B(n, k), as the kernel reads them: [0] the stride of
        # the row or column, [1] the stride of k, [2] the batch stride.
        comptime if transpose_a:
            ga[0] = 1
            ga[1] = Int64(m)
        else:
            ga[0] = Int64(k)
            ga[1] = 1
        comptime if transpose_b:
            gb[0] = Int64(k)
            gb[1] = 1
        else:
            gb[0] = 1
            gb[1] = Int64(n)
        ga[2] = Int64(a_batch)
        gb[2] = Int64(b_batch)
        gc[0] = Int64(n)
        gc[1] = Int64(m * n)
        # 16-byte loads and stores need every row of every operand to start
        # on a 16-byte boundary: rows a multiple of 4 float32 or 8 bfloat16
        # elements long.
        comptime run = max(4, 16 // size_of[dtype]())
        comptime vector_bytes = run * size_of[dtype]()
        var lead_a = m if transpose_a else k
        var lead_b = k if transpose_b else n
        var vector_ab = (
            Int(a._gpu_ptr()) | Int(b._gpu_ptr())
        ) % vector_bytes == 0 and (
            lead_a | lead_b | a_batch | b_batch
        ) % run == 0
        var vector = (
            vector_ab and Int(c._gpu_ptr()) % vector_bytes == 0 and n % run == 0
        )
        var ctx = gpu_context(device)
        comptime if dtype == DType.bfloat16:
            # A narrow output gradient often has ten columns. Read it in
            # pairs while retaining full vector loads of B and stores to C.
            if (
                not vector_ab
                and min(m, n, k) > 0
                and (lead_a | a_batch) % 2 == 0
                and Int(a._gpu_ptr()) % 4 == 0
                and (lead_b | b_batch | n) % run == 0
                and (Int(b._gpu_ptr()) | Int(c._gpu_ptr())) % vector_bytes == 0
            ):
                gpu_tensor_core.choose_mma[
                    gpu_gemm.Strided[not transpose_a, False],
                    gpu_gemm.Strided[transpose_b, True],
                    gpu_gemm.StridedOutput[True],
                    accumulate,
                ](
                    ctx,
                    c._gpu_ptr(),
                    a._gpu_ptr(),
                    b._gpu_ptr(),
                    ga,
                    gb,
                    gc,
                    m,
                    n,
                    k,
                    batches,
                )
                return
        comptime if dtype.is_half_float():
            if not vector_ab:
                comptime F32 = DType.float32
                var c32: Tensor[F32]
                comptime if accumulate:
                    c32 = c.cast[F32]()
                else:
                    c32 = Tensor[F32].uninitialized(c.layout.shape, device)
                _gpu_product[transpose_a, transpose_b, accumulate](
                    c32,
                    a.cast[F32](),
                    b.cast[F32](),
                    m,
                    n,
                    k,
                    name,
                    batches,
                    a_batch,
                    b_batch,
                    exact_tf32=True,
                )
                gpu_elementwise.cast(ctx, c._gpu_ptr(), c32._gpu_ptr(), c.size)
                return
            if not vector:
                # Rows of C that are not 16-byte aligned: the tensor cores
                # store them element by element.
                gpu_gemm.gemm[
                    gpu_gemm.Strided[not transpose_a, True],
                    gpu_gemm.Strided[transpose_b, True],
                    gpu_gemm.StridedOutput[False],
                    accumulate,
                ](
                    ctx,
                    c._gpu_ptr(),
                    a._gpu_ptr(),
                    b._gpu_ptr(),
                    ga,
                    gb,
                    gc,
                    m,
                    n,
                    k,
                    batches,
                )
                return
        var tf32 = allow_tf32() or exact_tf32
        comptime A = gpu_gemm.Strided[not transpose_a, True]
        comptime B = gpu_gemm.Strided[transpose_b, True]
        comptime A_ = gpu_gemm.Strided[not transpose_a, False]
        comptime B_ = gpu_gemm.Strided[transpose_b, False]
        if vector:
            gpu_gemm.gemm[A, B, gpu_gemm.StridedOutput[True], accumulate](
                ctx,
                c._gpu_ptr(),
                a._gpu_ptr(),
                b._gpu_ptr(),
                ga,
                gb,
                gc,
                m,
                n,
                k,
                batches,
                tf32,
            )
        else:
            gpu_gemm.gemm[A_, B_, gpu_gemm.StridedOutput[False], accumulate](
                ctx,
                c._gpu_ptr(),
                a._gpu_ptr(),
                b._gpu_ptr(),
                ga,
                gb,
                gc,
                m,
                n,
                k,
                batches,
                tf32,
            )


def _gpu_matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    """`matmul` for operands on a GPU, with the same shape rules.

    Batched operands must have the same batch shape, or one of them a batch
    shape of only ones; general broadcasting of batches runs on the CPU only.
    """
    var device = input.device()
    if other.device() != device:
        raise Error(
            "matmul: the operands are on ",
            device,
            " and ",
            other.device(),
            ": move one with .to() first",
        )
    var a_rank = input.rank()
    var b_rank = other.rank()
    # 1D operands act as a row (left) or a column (right).
    var m = 1 if a_rank == 1 else input.layout.shape[a_rank - 2]
    var k = input.layout.shape[a_rank - 1]
    var kb = (
        other.layout.shape[0] if b_rank == 1 else other.layout.shape[b_rank - 2]
    )
    var n = 1 if b_rank == 1 else other.layout.shape[b_rank - 1]
    if k != kb:
        raise Error(
            "matmul: inner dimensions ", k, " and ", kb, " do not match"
        )
    var a_batch_shape = List[Int]()
    for d in range(max(0, a_rank - 2)):
        a_batch_shape.append(input.layout.shape[d])
    var b_batch_shape = List[Int]()
    for d in range(max(0, b_rank - 2)):
        b_batch_shape.append(other.layout.shape[d])
    var batch_shape = _broadcast_batch_shape(a_batch_shape, b_batch_shape)
    var batches = 1
    for d in batch_shape:
        batches *= d

    var a_batch = _gpu_batch_stride(a_batch_shape, batch_shape, m * k)
    var b_batch = _gpu_batch_stride(b_batch_shape, batch_shape, k * n)

    var shape = batch_shape.copy()
    if a_rank != 1:
        shape.append(m)
    if b_rank != 1:
        shape.append(n)
    var c = Tensor[dtype].uninitialized(shape, device)
    _gpu_product[False, False, False](
        c,
        input,
        other,
        m,
        n,
        k,
        "matmul",
        batches,
        a_batch,
        b_batch,
    )
    return c^


def _gpu_batch_stride(
    shape: List[Int], batch_shape: List[Int], matrix: Int
) raises -> Int:
    """The distance between an operand's matrices on the GPU: `matrix` if
    its batch shape is the result's (missing leading dimensions are 1 in
    the result), 0 if it is all ones."""
    var ones = True
    for d in shape:
        if d != 1:
            ones = False
    if ones:
        return 0
    var skip = len(batch_shape) - len(shape)
    for i in range(len(batch_shape)):
        var d = shape[i - skip] if i >= skip else 1
        if d != batch_shape[i]:
            raise Error(
                "matmul: on the GPU, batch dimensions broadcast only between"
                " equal shapes and shapes of ones"
            )
    return matrix
