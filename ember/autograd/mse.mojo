"""Mean squared error on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_squared_diff
from ember.ops.reduce import sum as sum_on_device
from ember.ops.scale import scale_by
from ember.tensor import Tensor


def mse[
    dtype: DType, //
](mut tape: Tape[dtype], prediction: Value, target: Value) raises -> Value:
    """Mean squared error: mean((prediction - target) ** 2).

    Matches `torch.nn.functional.mse_loss` with the default mean reduction.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        prediction: The prediction.
        target: The target, with the shape of `prediction`.

    Returns:
        The loss, a tensor of shape [].

    Raises:
        An error if the shapes differ.
    """
    ref p = tape[prediction]
    ref t = tape[target]
    if p.layout.shape != t.layout.shape:
        raise Error("mse: shapes ", p.layout, " and ", t.layout, " differ")
    if p.device().is_gpu():
        var d = p - t
        return tape.record(
            "mse",
            [prediction, target],
            sum_on_device(d * d) * Scalar[dtype](1 / Float64(p.size)),
            _mse_backward[dtype],
            keeps=[prediction, target],
        )
    var total = Float64(0)
    if p.is_contiguous() and t.is_contiguous():
        total = sum_squared_diff(p.unsafe_ptr(), t.unsafe_ptr(), p.size)
    else:
        for k in range(p.size):
            var d = Float64(p.load(k)) - Float64(t.load(k))
            total += d * d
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
