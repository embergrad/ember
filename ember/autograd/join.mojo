"""Backward passes for slicing, joining and matrix products."""
from ember.tensor import Tensor
from ember.tensor._shape import _broadcast_shape
from ember.autograd.tape import Tape, Value
from ember.autograd.reshape import squeeze, unsqueeze
import ember.ops.join as join
from ember.ops.matmul import matmul as product
from ember.ops.reduce import sum_to_shape


def _narrow_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var x = t.nodes[i].inputs[0]
    ref dy = t.grad(t.nodes[i].output)
    ref attrs = t.nodes[i].int_attrs
    var dx = Tensor[d].zeros(t.shape(x), dy.device())
    var dst = join.narrow(dx, attrs[0], attrs[1], attrs[2])
    dst.copy_from(dy)
    t.accumulate(x, dx^)


def _cat_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var dim = t.nodes[i].int_attrs[0]
    var start = 0
    var dy = t.grad(t.nodes[i].output).view()
    for j in range(len(t.nodes[i].inputs)):
        var x = t.nodes[i].inputs[j]
        var n = t.shape(x)[dim]
        if t.needs_grad(x):
            t.accumulate(x, join.narrow(dy, dim, start, n))
        start += n


def _product[d: DType](x: Tensor[d], y: Tensor[d]) raises -> Tensor[d]:
    if x.rank() == 0 or y.rank() == 0:
        raise Error("matmul requires at least one dimension")
    if x.device() != y.device():
        raise Error("matmul: devices differ")
    var a = x.unsqueeze(0) if x.rank() == 1 else x.view()
    var b = y.unsqueeze(1) if y.rank() == 1 else y.view()
    var left = List[Int]()
    var right = List[Int]()
    for i in range(a.rank() - 2):
        left.append(a.shape()[i])
    for i in range(b.rank() - 2):
        right.append(b.shape()[i])
    var batch = _broadcast_shape(left, right)
    var sa = batch.copy()
    var sb = batch.copy()
    sa.append(a.shape()[a.rank() - 2])
    sa.append(a.shape()[a.rank() - 1])
    sb.append(b.shape()[b.rank() - 2])
    sb.append(b.shape()[b.rank() - 1])
    if sa[len(sa) - 1] != sb[len(sb) - 2]:
        raise Error("matmul: incompatible inner dimensions")
    var result = product(
        a.broadcast_to(sa).contiguous(), b.broadcast_to(sb).contiguous()
    )
    if x.rank() == 1:
        result = result.squeeze(-2)
    if y.rank() == 1:
        result = result.squeeze(-1)
    return result^


def _matmul_grad[d: DType](mut t: Tape[d], i: Int) raises:
    var a = t.nodes[i].inputs[0]
    var b = t.nodes[i].inputs[1]
    var left = t[a].unsqueeze(0) if t[a].rank() == 1 else t[a].view()
    var right = t[b].unsqueeze(1) if t[b].rank() == 1 else t[b].view()
    var g = t.grad(t.nodes[i].output).view()
    if t[b].rank() == 1:
        g = g.unsqueeze(-1)
    if t[a].rank() == 1:
        g = g.unsqueeze(-2)
    if t.needs_grad(a):
        var da = sum_to_shape(
            _product(g, right.transpose(-1, -2)), left.shape()
        )
        t.accumulate(a, da.view(t.shape(a)))
    if t.needs_grad(b):
        var db = sum_to_shape(
            _product(left.transpose(-1, -2), g), right.shape()
        )
        t.accumulate(b, db.view(t.shape(b)))


def narrow[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, dim: Int, start: Int, size: Int
) raises -> Value:
    """Record an axis slice.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        start: First index.
        size: Size of each part except possibly the last.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "narrow",
        [x],
        join.narrow(tape[x], dim, start, size),
        _narrow_grad[dtype],
        int_attrs=[dim, start, size],
    )


def select[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, dim: Int, start: Int) raises -> Value:
    """Select one index with a gradient path.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        dim: Axis, counting negative axes from the end.
        start: First index.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var axis = Tensor[dtype]._axis(dim, tape[x].rank())
    var i = start + tape.shape(x)[axis] if start < 0 else start
    return squeeze(tape, narrow(tape, x, axis, i, 1), axis)


def cat[
    dtype: DType, //
](mut tape: Tape[dtype], xs: List[Value], dim: Int = 0) raises -> Value:
    """Concatenate values and distribute their gradients.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        xs: Inputs in output order.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var data = List[Tensor[dtype]]()
    for x in xs:
        data.append(tape[x].view())
    var y = join.cat(data, dim)
    var axis = Tensor[dtype]._axis(dim, y.rank())
    return tape.record("cat", xs.copy(), y^, _cat_grad[dtype], int_attrs=[axis])


def stack[
    dtype: DType, //
](mut tape: Tape[dtype], xs: List[Value], dim: Int = 0) raises -> Value:
    """Stack values on a new dimension.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        xs: Inputs in output order.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var parts = List[Value]()
    for x in xs:
        parts.append(unsqueeze(tape, x, dim))
    return cat(tape, parts, dim)


def split[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, size: Int, dim: Int = 0) raises -> List[
    Value
]:
    """Split along an axis, preserving gradients.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        x: Input tensor or tape value.
        size: Size of each part except possibly the last.
        dim: Axis, counting negative axes from the end.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    if size <= 0:
        raise Error("split: size must be positive")
    var n = tape.shape(x)[Tensor[dtype]._axis(dim, tape[x].rank())]
    var parts = List[Value]()
    for i in range(0, max(n, 1), size):
        parts.append(narrow(tape, x, dim, i, min(size, n - i)))
    return parts^


def matmul[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Multiply matrices, vectors or broadcast batches.

    Parameters:
        dtype: The element type.

    Args:
        tape: Recording tape.
        a: Left input.
        b: Right input.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return tape.record(
        "matmul",
        [a, b],
        _product(tape[a], tape[b]),
        _matmul_grad[dtype],
        keeps=[a, b],
    )
