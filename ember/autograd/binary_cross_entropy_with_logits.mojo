"""Binary cross-entropy on the tape, directly from logits."""

from ember.autograd._loss import _elementwise_loss
from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.activation import exponential, log

comptime _F = DType.float32


def _loss[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    # Factor the linear part before multiplying: x - x*t loses precision
    # for positive logits with targets close to one.
    var linear = x * x.gt(SIMD[_F, w](0)).select(1 - t, -t)
    var tail = exponential(-abs(x))
    var u = 1 + tail
    # Correct log(u) for the rounding in 1 + tail, even when u == 1.
    var log_tail = log(u) + (tail - (u - 1)) / u
    return linear + log_tail


def _dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    # Subtract the small probability last so sigmoid(20) - 1 stays negative.
    var tail = exponential(-abs(x))
    var p = tail / (1 + tail)
    return x.gt(SIMD[_F, w](0)).select((1 - t) - p, p - t)


def _dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return -x


def binary_cross_entropy_with_logits[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    input: Value,
    target: Value,
    *,
    reduction: String = "mean",
) raises -> Value:
    """Compute binary cross-entropy without rounding logits to probabilities.

    Both operands can receive gradients. The loss uses Float32 arithmetic
    through reduction, then rounds the result to the tape type.

    Parameters:
        dtype: Float32 or bfloat16.

    Args:
        tape: The recording tape.
        input: Nonempty contiguous logits of any shape, including a scalar.
        target: Contiguous target probabilities of the same shape and device.
        reduction: `none` for each element, `sum`, or `mean` over all elements.

    Returns:
        A scalar or, for `none`, a value of the input shape on its device.

    Raises:
        An error for invalid operands, tape handles or reduction.
    """
    return _elementwise_loss[_loss, _dx, _dt](
        tape, "binary_cross_entropy_with_logits", input, target, reduction
    )
