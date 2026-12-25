"""Mean squared error on the tape."""

import ember._spark as spark
from ember.autograd._loss import _elementwise_loss
from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_squared_diff
from ember.ops.reduce import sum as sum_on_device
from ember.ops.scale import scale_by
from ember.tensor import Tensor

comptime _F = DType.float32


def _value[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    var r = x - t
    return r * r


def _dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return 2 * (x - t)


def _dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return -_dx(x, t, option)


def mse[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    prediction: Value,
    target: Value,
    *,
    reduction: String = "mean",
) raises -> Value:
    """Squared error, (prediction - target) ** 2, averaged by default.

    Matches `torch.nn.functional.mse_loss` for operands of equal shape.

    On a GPU BFloat16 tape, `mean` rounds each difference and each square to
    BFloat16. `sum` and `none` compute in Float32 and round the result once,
    so `mean` can differ slightly from `sum` divided by the element count.

    Parameters:
        dtype: The element type. `none` and `sum` need Float32 or BFloat16.

    Args:
        tape: The tape.
        prediction: The prediction.
        target: The target, with the shape of `prediction`.
        reduction: `none` for elementwise errors, `sum`, or `mean` over elements.

    Returns:
        A scalar or, for `none`, a value with the shape of `prediction`.

    Raises:
        An error for invalid inputs, reduction or tape type.
    """
    if reduction != "mean":
        return _elementwise_loss[_value, _dx, _dt](
            tape, "mse", prediction, target, reduction
        )
    ref p = tape[prediction]
    ref t = tape[target]
    if p.layout.shape != t.layout.shape:
        raise Error("mse: shapes ", p.layout, " and ", t.layout, " differ")
    if p.size == 0:
        raise Error("mse: expected a non-empty prediction")
    p._check_binary(t)
    if p.device().is_gpu():
        spark.push[spark.MSE]()
        try:
            var d = p - t
            return tape.record(
                "mse",
                [prediction, target],
                sum_on_device(d * d) * Scalar[dtype](1 / Float64(p.size)),
                _mse_backward[dtype],
                keeps=[prediction, target],
            )
        finally:
            spark.pop()
    var total = sum_squared_diff(p.unsafe_ptr(), t.unsafe_ptr(), p.size)
    var loss = Tensor[dtype].scalar(Scalar[dtype](total / Float64(p.size)))
    return tape.record(
        "mse",
        [prediction, target],
        loss^,
        _mse_backward[dtype],
        keeps=[prediction, target],
    )


def _mse_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var p = tape.nodes[i].inputs[0]
    var t = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    var n = tape[p].size
    # d loss / d prediction = 2 (prediction - target) dy / n
    var dp = scale_by(tape[p] - tape[t], tape.grad(y), 2 / Float64(n))
    if tape.needs_grad(t):
        tape.accumulate(t, dp * Scalar[dtype](-1))
    tape.accumulate(p, dp^)
