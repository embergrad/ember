"""Kullback-Leibler divergence on the tape."""

from std.math import nan
from ember.autograd._loss import _elementwise_loss
from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.activation import exponential, log

comptime _F = DType.float32


def _value[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    # Only xlogy(t, t) vanishes at zero. Preserve 0 * -inf in the other term.
    var zero = SIMD[_F, w](0)
    return t.eq(zero).select(zero, t * log(t)) - t * x


def _dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return -t


def _dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    # At zero, differentiating both arguments of xlogy includes 0 / 0.
    return t.eq(SIMD[_F, w](0)).select(SIMD[_F, w](nan[_F]()), log(t) + 1 - x)


def _log_value[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return exponential(t) * (t - x)


def _log_dx[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return -exponential(t)


def _log_dt[
    w: Int
](x: SIMD[_F, w], t: SIMD[_F, w], option: SIMD[_F, w]) -> SIMD[_F, w]:
    return exponential(t) * (t - x + 1)


def kl_div[
    d: DType, //
](
    mut tape: Tape[d],
    input: Value,
    target: Value,
    *,
    reduction: String = "mean",
    log_target: Bool = False,
) raises -> Value:
    """Compute KL divergence from the target distribution to the input.

    For finite input, a zero target probability contributes zero loss. A log
    target of negative infinity contributes NaN. Both give zero input gradient
    and NaN target gradient.

    Parameters:
        d: The tape element type, Float32 or BFloat16.

    Args:
        tape: The recording tape.
        input: Nonempty contiguous log-probabilities.
        target: Contiguous probabilities of the same shape on the same device.
        reduction: `none`, `sum`, `mean` over elements, or `batchmean` to divide
            the sum by the first dimension (no division for a scalar).
        log_target: Interpret target values as log-probabilities.

    Returns:
        A scalar or, for `none`, a value with the input shape.

    Raises:
        An error for invalid shapes, layouts, devices, tape values or reduction.
    """
    if log_target:
        return _elementwise_loss[_log_value, _log_dx, _log_dt](
            tape, "kl_div", input, target, reduction, allow_batchmean=True
        )
    return _elementwise_loss[_value, _dx, _dt](
        tape, "kl_div", input, target, reduction, allow_batchmean=True
    )
