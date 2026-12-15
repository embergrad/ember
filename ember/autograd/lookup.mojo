"""Indexed gradients share one deterministic scatter-add implementation."""
from ember.tensor import Tensor
from ember.autograd.tape import Tape, Value
from ember.autograd.join import narrow
import ember.ops.lookup as lookup


def _save[
    d: DType
](
    mut t: Tape[d],
    x: Value,
    name: String,
    axis: Int,
    var data: Tensor[d],
    idx: Tensor[DType.int64],
) raises -> Value:
    var slot = len(t._indices)
    var saved = idx.clone() if t.needs_grad(x) and t._grad_enabled else Tensor[
        DType.int64
    ]([0])
    var y = t.record(name, [x], data^, _scatter[d], int_attrs=[axis, slot])
    if t.needs_grad(y):
        t._indices.append(saved^)
    return y


def _scatter[d: DType](mut t: Tape[d], i: Int) raises:
    ref node = t.nodes[i]
    var x = node.inputs[0]
    var dx = lookup._run(
        t.grad(node.output),
        t._indices[node.int_attrs[1]],
        node.int_attrs[0],
        t.shape(x),
        1,
    )
    t.accumulate(x, dx^)


def _triangle_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var x = t.nodes[i].inputs[0]
    var dx = lookup._triangle(
        t.grad(t.nodes[i].output),
        t.nodes[i].int_attrs[0],
        t.nodes[i].name == "triu",
    )
    t.accumulate(x, dx^)


def gather[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, indices: Tensor[DType.int64]
) raises -> Value:
    """Gather along one axis using a same-rank index tensor.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        indices: Integer indices.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, tape[x].rank())
    var y = lookup.gather(tape[x], dim, indices)
    var source = x
    for j in range(indices.rank()):
        if j != axis and indices.shape()[j] != tape.shape(x)[j]:
            source = narrow(tape, source, j, 0, indices.shape()[j])
    return _save(tape, source, "gather", axis, y^, indices)


def index_select[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, indices: Tensor[DType.int64]
) raises -> Value:
    """Select entries using a vector of indices.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        indices: Integer indices.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, tape[x].rank())
    var grid = lookup._index_grid(tape[x], axis, indices)
    return gather(tape, x, dim, grid)


def sort[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int = -1, descending: Bool = False
) raises -> Tuple[Value, Tensor[DType.int64]]:
    """Return stably sorted values and their int64 indices.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        descending: Sort in descending order.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, tape[x].rank())
    var pair = lookup.sort(tape[x], dim, descending)
    var y = _save(tape, x, "sort", axis, pair[0].view(), pair[1])
    return (y, pair[1].view())


def topk[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, k: Int, dim: Int = -1, largest: Bool = True
) raises -> Tuple[Value, Tensor[DType.int64]]:
    """Return the sorted first k values and their int64 indices.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        k: Number of entries.
        dim: Axis, counting negative axes from the end.
        largest: Select the largest entries.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, tape[x].rank())
    var pair = lookup.topk(tape[x], k, dim, largest)
    var y = _save(tape, x, "topk", axis, pair[0].view(), pair[1])
    return (y, pair[1].view())


def tril[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, diagonal: Int = 0) raises -> Value:
    """Keep the lower triangle.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        diagonal: Offset of the main diagonal.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "tril",
        [x],
        lookup.tril(tape[x], diagonal),
        _triangle_grad[dtype],
        int_attrs=[diagonal],
    )


def triu[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, diagonal: Int = 0) raises -> Value:
    """Keep the upper triangle.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        diagonal: Offset of the main diagonal.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "triu",
        [x],
        lookup.triu(tape[x], diagonal),
        _triangle_grad[dtype],
        int_attrs=[diagonal],
    )
