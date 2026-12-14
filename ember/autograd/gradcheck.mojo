"""Numerical gradient checks for small scalar objectives."""

from std.math import isfinite
from ember.autograd.tape import Tape, Value
from ember.tensor import Tensor

comptime _F = DType.float32
comptime _Objective = def(mut Tape[_F], Value) raises thin -> Value


def _eval[f: _Objective](x: Tensor[_F]) raises -> Float64:
    var tape = Tape[_F]()
    var v = tape.leaf(x.view())
    var y = f(tape, v)
    return Float64(tape[y].item())


def gradcheck[
    f: _Objective
](
    input: Tensor[_F],
    *,
    eps: Float64 = 1e-3,
    atol: Float64 = 1e-3,
    rtol: Float64 = 1e-2,
) raises -> Bool:
    """Compare a scalar objective's input gradient to central differences.

    Parameters:
        f: A deterministic function of a tape and one leaf.

    Args:
        input: A small float32 CPU tensor.
        eps: Perturbation on each side of the input.
        atol: Absolute error tolerance.
        rtol: Relative error tolerance.

    Returns:
        True when every component agrees within tolerance.

    Raises:
        An error for an invalid input, step size or objective.
    """
    if input.device().is_gpu() or not (eps > 0 and atol >= 0 and rtol >= 0):
        raise Error("gradcheck: expected CPU input and valid tolerances")
    if not (isfinite(eps) and isfinite(atol) and isfinite(rtol)):
        raise Error("gradcheck: expected finite settings")
    var x = input.clone()
    var tape = Tape[_F]()
    var v = tape.leaf(x.view())
    var y = f(tape, v)
    if not isfinite(tape[y].item()):
        return False
    if tape.needs_grad(y):
        tape.backward(y)
    for i in range(x.size):
        var old = x.load(i)
        var hi = Float32(Float64(old) + eps)
        var lo = Float32(Float64(old) - eps)
        if not (isfinite(lo) and isfinite(hi) and lo < old and old < hi):
            raise Error("gradcheck: cannot perturb float32 input")
        x.store(i, hi)
        var plus = _eval[f](x)
        x.store(i, lo)
        var minus = _eval[f](x)
        x.store(i, old)
        var numerical = (plus - minus) / (Float64(hi) - Float64(lo))
        var actual = Float64(tape.grad(v).load(i)) if tape.has_grad(
            v
        ) else Float64(0)
        if not (isfinite(actual) and isfinite(numerical)):
            return False
        if abs(actual - numerical) > atol + rtol * abs(numerical):
            return False
    return True
