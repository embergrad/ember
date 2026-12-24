"""Differentiable layouts and detached values."""

from ember.autograd.tape import Tape, Value
from ember.tensor import Tensor


def reshape[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, shape: List[Int]) raises -> Value:
    """The same elements in a new shape.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        shape: The new shape, with the same number of elements.

    Returns:
        `x` with the new shape: a view without a copy if `x` is contiguous,
        otherwise a copy.

    Raises:
        An error if the number of elements differs.
    """
    var y = (
        tape[x]
        .view(shape) if tape[x]
        .is_contiguous() else tape[x]
        .reshape(shape)
    )
    return tape.record("reshape", [x], y^, _reshape_backward[dtype])


def _reshape_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dy = tape.take_grad(y)
    tape.accumulate(x, dy.view(tape.shape(x).copy()))


def view[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, shape: Optional[List[Int]] = None
) raises -> Value:
    """Share contiguous storage with a new shape.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        shape: New dimensions.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].view(shape[]) if shape else tape[x].view()
    return tape.record("view", [x], y^, _reshape_backward[dtype])


def squeeze[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, axis: Optional[Int] = None) raises -> Value:
    """Remove singleton dimensions.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        axis: Dimension index.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].squeeze(axis)
    return tape.record("squeeze", [x], y^, _reshape_backward[dtype])


def unsqueeze[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, axis: Int) raises -> Value:
    """Insert a singleton dimension.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        axis: Dimension index.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].unsqueeze(axis)
    return tape.record("unsqueeze", [x], y^, _reshape_backward[dtype])


def contiguous[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Return row-major data, sharing storage when possible.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].contiguous()
    return tape.record("contiguous", [x], y^, _reshape_backward[dtype])


def clone[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Copy a value and preserve its gradient path.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].clone()
    return tape.record("clone", [x], y^, _reshape_backward[dtype])


def permute[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, axes: List[Int]) raises -> Value:
    """Reorder dimensions without copying.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        axes: Permutation of all axes.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].permute(axes)
    var inverse = List[Int](length=len(axes), fill=0)
    for i in range(len(axes)):
        inverse[Tensor[dtype]._axis(axes[i], len(axes))] = i
    return tape.record(
        "permute", [x], y^, _permute_backward[dtype], int_attrs=inverse^
    )


def transpose[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, axis1: Int, axis2: Int) raises -> Value:
    """Copy with two dimensions exchanged.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        axis1: First dimension.
        axis2: Second dimension.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].transpose(axis1, axis2)
    return tape.record(
        "transpose",
        [x],
        y^,
        _transpose_backward[dtype],
        int_attrs=[axis1, axis2],
    )


def slice[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, row: Int, col: Int, rows: Int, cols: Int
) raises -> Value:
    """Share a rectangular region of a matrix.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        row: First row.
        col: First column.
        rows: Height.
        cols: Width.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].slice(row, col, rows, cols)
    return tape.record(
        "slice",
        [x],
        y^,
        _slice_backward[dtype],
        int_attrs=[row, col, rows, cols],
    )


def detach[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Share the data as a new input without a gradient path.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The resulting value on this tape.

    Raises:
        An error for an invalid input or layout.
    """
    var y = tape[x].view()
    return tape.input(y^)


def _permute_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var dx = tape.grad(tape.nodes[i].output).permute(tape.nodes[i].int_attrs)
    tape.accumulate(x, dx^)


def _transpose_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    ref axes = tape.nodes[i].int_attrs
    var dx = tape.grad(tape.nodes[i].output).transpose(axes[0], axes[1])
    tape.accumulate(x, dx^)


def _slice_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    ref rect = tape.nodes[i].int_attrs
    ref dy = tape.grad(tape.nodes[i].output)
    var dx = Tensor[dtype].zeros(tape.shape(x), dy.device())
    var region = dx.slice(rect[0], rect[1], rect[2], rect[3])
    # RTX 5060 Ti (j0734): scatter won at 33 x 16384 but lost at 4 x 262144.
    # The row floor is conservative: short-slice gains were within noise.
    comptime min_scatter_rows = 32
    comptime max_scatter_cols = 16_384
    if (
        dy.device().is_gpu()
        and rect[2] >= min_scatter_rows
        and rect[3] <= max_scatter_cols
        and not region.is_contiguous()
        and region.layout.shape == dy.layout.shape
    ):
        region._copy_strided(dy)
    else:
        region.copy_from(dy)
    tape.accumulate(x, dx^)


def T[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Transpose a matrix.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: A matrix.

    Returns:
        A contiguous transposed copy on the tape.

    Raises:
        An error if the input is not a matrix.
    """
    if tape[x].rank() != 2:
        raise Error("T requires a matrix")
    return transpose(tape, x, 0, 1)
