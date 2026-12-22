"""Tape contracts for classification rows and equal-shape floating losses."""

from ember.autograd.tape import Tape, Value
from ember.nn.loss import _check_loss_dtype, _check_reduction, _loss_cast
from ember.ops.map import Formula3, map
from ember.ops.reduce import sum as sum_all
from ember.ops.scale import scale_by
from ember.tensor import Tensor


def _record_classification[
    dtype: DType
](
    mut tape: Tape[dtype],
    name: String,
    x: Value,
    output: Tensor[dtype],
    derivative: Tensor[dtype],
) raises -> Value:
    # Keep only the normalized derivative. No external labels or weights
    # are read after forward, even if their caller overwrites them.
    var grad = tape.input(derivative.view(), name=String("d_", name))
    return tape.record(
        name,
        [x],
        output.view(),
        _classification_backward[dtype],
        keeps=[grad],
    )


def _seed_row[
    d: DType, w: Int
](local: SIMD[d, w], seed: SIMD[d, w]) -> SIMD[d, w]:
    # Even a nonfinite seed cannot unmask a skipped row.
    return local.eq(SIMD[d, w](0)).select(SIMD[d, w](0), local * seed)


def _classification_backward[d: DType](mut tape: Tape[d], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    ref local = tape[tape.nodes[i].keeps[0]]
    var known = tape.host_grad(y)
    if known and known[] == 1:
        tape.accumulate(x, local.view())
        return
    ref seed = tape.grad(y)
    if seed.rank() == 1:
        tape.accumulate(
            x, local._zip[_seed_row[d, ...]](seed.view([seed.size, 1]))
        )
    else:
        tape.accumulate(x, local._zip[_seed_row[d, ...]](seed))


comptime _Formula = Formula3[DType.float32]


def _elementwise_loss[
    d: DType, //, f: _Formula, dx: _Formula, dt: _Formula
](
    mut tape: Tape[d],
    name: String,
    input: Value,
    target: Value,
    reduction: String,
    option: Float64 = 0,
    *,
    allow_batchmean: Bool = False,
) raises -> Value:
    """Run three Float32 formulas (value, input slope, target slope).

    Their third argument is a runtime scalar, e.g. Huber's delta. Reduce
    before narrowing and apply the seed before rounding each gradient.
    """
    _check_loss_dtype[d](name)
    _check_reduction(name, reduction, allow_batchmean)
    ref x = tape[input]
    ref t = tape[target]
    try:
        x._check_binary(t)
    except err:
        raise Error(name, ": ", err)
    if x.size == 0 or tape._backward_done:
        raise Error(name, ": expected nonempty inputs on an active tape")
    var divisor = 1
    if reduction == "mean":
        divisor = x.size
    elif reduction == "batchmean" and x.rank() != 0:
        divisor = x.layout.shape[0]
    var values = map[f](
        _loss_cast[DType.float32](x), _loss_cast[DType.float32](t), option
    )
    if reduction != "none":
        values = sum_all(values)
        if divisor != 1:
            values = values / Float32(divisor)
    return tape.record(
        name,
        [input, target],
        _loss_cast[d](values),
        _elementwise_backward[d, dx, dt],
        attrs=[option, 1 / Float64(divisor)],
        keeps=[input, target],
    )


def _elementwise_backward[
    d: DType, dx: _Formula, dt: _Formula
](mut tape: Tape[d], i: Int) raises:
    var input = tape.nodes[i].inputs[0]
    var target = tape.nodes[i].inputs[1]
    var option = tape.nodes[i].attrs[0]
    var factor = tape.nodes[i].attrs[1]
    var x = _loss_cast[DType.float32](tape[input])
    var t = _loss_cast[DType.float32](tape[target])
    var seed = _loss_cast[DType.float32](tape.grad(tape.nodes[i].output))
    comptime for k in range(2):
        var v = tape.nodes[i].inputs[k]
        if tape.needs_grad(v):
            comptime slope = dx if k == 0 else dt
            var local = map[slope](x, t, option)
            var grad = (
                scale_by(local, seed, factor) if seed.rank()
                == 0 else local * seed
            )
            tape.accumulate(v, _loss_cast[d](grad))
