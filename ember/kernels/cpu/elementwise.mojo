"""Elementwise loops over contiguous memory, and the arithmetic they apply.

`unary`, `binary` and `binary_scalar` run a SIMD function over every element
on all cores (`parallel_vectorize`). The functions themselves (`add`, `relu`, ...) take and
return SIMD vectors of any width, so the same formula serves every loop and,
later, GPU kernels.
"""

from std.algorithm import vectorize
from std.collections import Array
from std.math import sqrt
from std.sys import simd_width_of

from ember.kernels.cpu.parallel import parallel_vectorize
from ember.tensor._pointer import DataPointer


comptime UnaryFn[dtype: DType] = def[w: Int](SIMD[dtype, w]) thin -> SIMD[
    dtype, w
]
"""A function applied to each element: dst = f(a).

Parameters:
    dtype: The element type.
"""

comptime BinaryFn[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A function applied to each pair of elements: dst = f(a, b).

Parameters:
    dtype: The element type.
"""


@always_inline
def convert[dst: DType, src: DType, w: Int](x: SIMD[src, w]) -> SIMD[dst, w]:
    """Convert the elements to `dst`, as PyTorch does.

    A float becomes `True` unless it is zero, so NaN is `True` and -0.0 is
    `False`. `SIMD.cast` compares with `ne`, which Mojo 1.3 made true for
    NaN and Mojo 1.2 kept false; `eq` is false for NaN on both.

    Parameters:
        dst: The element type to convert to.
        src: The element type of `x`.
        w: The SIMD width.

    Args:
        x: The values to convert.

    Returns:
        The converted values.
    """
    comptime if dst == DType.bool and src.is_floating_point():
        return rebind[SIMD[dst, w]](~x.eq(0))
    return x.cast[dst]()


comptime MAP_VALUES = 8
"""The most values, tensors and scalars together, that a `ValuesFn` takes."""

comptime Values[dtype: DType, w: Int] = Array[SIMD[dtype, w], MAP_VALUES]
"""The values of one step of a `formula` loop: `w` elements of each tensor,
and each scalar `w` times.

Parameters:
    dtype: The element type.
    w: The SIMD width.
"""

comptime ValuesFn[dtype: DType] = def[w: Int](Values[dtype, w]) thin -> SIMD[
    dtype, w
]
"""A function of up to `MAP_VALUES` values: dst = f(values).

Parameters:
    dtype: The element type.
"""


@always_inline
def unary[
    dtype: DType, //, f: UnaryFn[dtype]
](dst: MutPointer[Scalar[dtype], _], a: Pointer[Scalar[dtype], _], size: Int):
    """Write dst[i] = f(a[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The output; it may be `a` itself.
        a: The input.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm a}:
        dst.unsafe_store(i, f[w](a.unsafe_load[width=w](i)))

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def unary_inplace[
    dtype: DType, //, f: UnaryFn[dtype]
](dst: MutPointer[Scalar[dtype], _], size: Int):
    """Write dst[i] = f(dst[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The input and the output.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst}:
        dst.unsafe_store(i, f[w](dst.unsafe_load[width=w](i)))

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def binary[
    dtype: DType, //, f: BinaryFn[dtype]
](
    dst: MutPointer[Scalar[dtype], _],
    a: Pointer[Scalar[dtype], _],
    b: Pointer[Scalar[dtype], _],
    size: Int,
):
    """Write dst[i] = f(a[i], b[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The output; it may be `a` or `b`.
        a: The first input.
        b: The second input.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm a, imm b}:
        dst.unsafe_store(
            i, f[w](a.unsafe_load[width=w](i), b.unsafe_load[width=w](i))
        )

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def binary_inplace[
    dtype: DType, //, f: BinaryFn[dtype]
](dst: MutPointer[Scalar[dtype], _], b: Pointer[Scalar[dtype], _], size: Int):
    """Write dst[i] = f(dst[i], b[i]) for `size` contiguous elements.

    Use it instead of `binary(dst, dst, b, size)`: Mojo does not allow two
    mutable pointers to the same tensor in one call.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The first input and the output.
        b: The second input.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm b}:
        dst.unsafe_store(
            i, f[w](dst.unsafe_load[width=w](i), b.unsafe_load[width=w](i))
        )

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def binary_inplace_right[
    dtype: DType, //, f: BinaryFn[dtype]
](dst: MutPointer[Scalar[dtype], _], a: Pointer[Scalar[dtype], _], size: Int):
    """Write dst[i] = f(a[i], dst[i]) for `size` contiguous elements.

    The form of `binary_inplace` whose second input is the output.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The second input and the output.
        a: The first input.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm a}:
        dst.unsafe_store(
            i, f[w](a.unsafe_load[width=w](i), dst.unsafe_load[width=w](i))
        )

    parallel_vectorize[simd_width_of[dtype]()](size, body)


def _array_count(n: Int, scalars: Int) -> Int:
    var arrays = n
    for j in range(n):
        arrays -= (scalars >> j) & 1
    return arrays


@always_inline
def formula[
    dtype: DType, //, n: Int, scalars: Int, f: ValuesFn[dtype]
](
    dst: MutPointer[Scalar[dtype], _],
    addresses: SIMD[DType.int64, MAP_VALUES],
    constants: SIMD[dtype, MAP_VALUES],
    size: Int,
):
    """Write dst[i] = f(values) for `size` contiguous elements, where value
    j is element i of a tensor or one scalar.

    One loop for any number of inputs: `unary` and `binary` are the cases
    that the tensor operators use.

    Parameters:
        dtype: The element type.
        n: The number of values, at most `MAP_VALUES`.
        scalars: Bit j is set if value j is the scalar `constants[j]`, and
            clear if it is read from the memory at `addresses[j]`.
        f: The function.

    Args:
        dst: The output; it may be one of the inputs.
        addresses: The address of the first element of each tensor.
        constants: The scalars.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm addresses, imm constants}:
        var values = Values[dtype, w](fill=SIMD[dtype, w](0))
        comptime for j in range(n):
            comptime if (scalars >> j) & 1 == 1:
                values[j] = SIMD[dtype, w](constants[j])
            else:
                values[j] = MutPointer[Scalar[dtype], MutAnyOrigin](
                    unsafe_from_address=Int(addresses[j])
                ).unsafe_load[width=w](i)
        dst.unsafe_store(i, f[w](values))

    comptime wide = _array_count(n, scalars) >= 5
    parallel_vectorize[simd_width_of[dtype](), wide](size, body)


comptime MAP_SLOTS = 16
"""The length of the address vector and of the scalar vector of `formulas`.
A SIMD vector needs a power of two, so it is more than the 12 values that the
`map_` functions with several outputs take."""

comptime OutputsFn[dtype: DType, n: Int, outs: Int] = def[w: Int](
    Array[SIMD[dtype, w], n]
) thin -> Array[SIMD[dtype, w], outs]
"""A function of `n` values with `outs` results: f(values)[k] is the new
value k.

Parameters:
    dtype: The element type.
    n: The number of values.
    outs: The number of results.
"""


def formulas[
    dtype: DType,
    //,
    n: Int,
    outs: Int,
    scalars: Int,
    f: OutputsFn[dtype, n, outs],
](
    addresses: SIMD[DType.int64, MAP_SLOTS],
    constants: SIMD[dtype, MAP_SLOTS],
    size: Int,
):
    """Write the first `outs` tensors in place, in one loop: value k
    becomes f(values)[k] for `size` contiguous elements, where value j is
    element i of a tensor or one scalar.

    Each step loads every value before it stores a result, so a result may
    depend on the old elements of every output. Three loops of `formula`
    read and write ten tensors for an AdamW step. This loop reads four and
    writes three.

    Parameters:
        dtype: The element type.
        n: The number of values, at most `MAP_SLOTS`.
        outs: The number of results. The first `outs` values are tensors.
        scalars: Bit j is set if value j is the scalar `constants[j]`, and
            clear if it is read from the memory at `addresses[j]`.
        f: The function.

    Args:
        addresses: The address of the first element of each tensor. The
            outputs do not share memory.
        constants: The scalars.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm addresses, imm constants}:
        var values = Array[SIMD[dtype, w], n](fill=SIMD[dtype, w](0))
        comptime for j in range(n):
            comptime if (scalars >> j) & 1 == 1:
                values[j] = SIMD[dtype, w](constants[j])
            else:
                values[j] = MutPointer[Scalar[dtype], MutAnyOrigin](
                    unsafe_from_address=Int(addresses[j])
                ).unsafe_load[width=w](i)
        var results = f[w](values)
        comptime for k in range(outs):
            MutPointer[Scalar[dtype], MutAnyOrigin](
                unsafe_from_address=Int(addresses[k])
            ).unsafe_store(i, results[k])

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def binary_scalar[
    dtype: DType, //, f: BinaryFn[dtype]
](
    dst: MutPointer[Scalar[dtype], _],
    a: Pointer[Scalar[dtype], _],
    b: Scalar[dtype],
    size: Int,
):
    """Write dst[i] = f(a[i], b) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        dst: The output; it may be `a`.
        a: The input.
        b: The scalar second operand.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm a, imm b}:
        dst.unsafe_store(i, f[w](a.unsafe_load[width=w](i), SIMD[dtype, w](b)))

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def axpy[
    dtype: DType, //
](
    y: MutPointer[Scalar[dtype], _],
    x: Pointer[Scalar[dtype], _],
    alpha: Scalar[dtype],
    size: Int,
):
    """In place: y[i] += alpha * x[i] for `size` contiguous elements.

    Parameters:
        dtype: The element type.

    Args:
        y: The values to update.
        x: The values to add, scaled by `alpha`.
        alpha: The scale factor.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm y, imm x, imm alpha}:
        y.unsafe_store(
            i, x.unsafe_load[width=w](i).fma(alpha, y.unsafe_load[width=w](i))
        )

    parallel_vectorize[simd_width_of[dtype]()](size, body)


@always_inline
def cast_affine[
    dst_dtype: DType, src_dtype: DType, //
](
    dst: MutPointer[Scalar[dst_dtype], _],
    src: Pointer[Scalar[src_dtype], _],
    scale: Scalar[dst_dtype],
    shift: Scalar[dst_dtype],
    size: Int,
):
    """Write dst[i] = dst_dtype(src[i]) * scale + shift, on one thread.

    For example, bytes to normalized floats. The caller splits the work
    over cores; see `ember.ops.gather_rows`.

    Parameters:
        dst_dtype: The element type of the output.
        src_dtype: The element type of the input.

    Args:
        dst: The output.
        src: The input.
        scale: The factor.
        shift: The value added after scaling.
        size: The number of elements.
    """

    def body[w: Int](i: Int) {imm dst, imm src, imm scale, imm shift}:
        var x = src.unsafe_load[width=w](i).cast[dst_dtype]()
        dst.unsafe_store(i, x.fma(scale, shift))

    vectorize[simd_width_of[dst_dtype]()](size, body)


# ===----------------------------------------------------------------------=== #
# Arithmetic
# ===----------------------------------------------------------------------=== #


@always_inline
def add[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The sum a + b.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The first operand.
        b: The second operand.

    Returns:
        The elementwise sum.
    """
    return a + b


@always_inline
def sub[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The difference a - b.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The first operand.
        b: The second operand.

    Returns:
        The elementwise difference.
    """
    return a - b


@always_inline
def mul[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The product a * b.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The first operand.
        b: The second operand.

    Returns:
        The elementwise product.
    """
    return a * b


@always_inline
def div[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The quotient a / b.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        The elementwise quotient.
    """
    return a / b


@always_inline
def pow[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The power a ** b.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The base.
        b: The exponent.

    Returns:
        The elementwise power.
    """
    return a**b


@always_inline
def root[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The square root of a, with the shape of a binary function, so that
    `a ** 0.5` and `Tensor.sqrt` run it in the loops and GPU kernels of
    the operators. `pow` takes 10 ns for an element on the CPU, the square
    root instruction a fraction of one.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The input.
        b: Not used.

    Returns:
        The elementwise square root.
    """
    return sqrt(a)


@always_inline
def square[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    """The square a * a, with the shape of a binary function, for `a ** 2`.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        a: The input.
        b: Not used.

    Returns:
        The elementwise square.
    """
    return a * a
