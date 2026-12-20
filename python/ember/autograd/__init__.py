"""Automatic differentiation with an explicit tape."""

import math

import numpy as np

from .._api import Tape, Value

__all__ = [
    "gradcheck",
    "Tape",
    "Value",
]


def gradcheck(func, inputs, *, eps=1e-3, atol=1e-3, rtol=1e-2, raise_exception=True):
    """Compare a scalar function's float32 gradients to central differences.

    Use small inputs away from non-differentiable points.

    :param func: Deterministic, side-effect-free function that receives fresh
        CPU Values and returns a scalar Value.
    :param inputs: One array or a tuple of arrays.
    :param eps: Positive perturbation for each element.
    :param atol: Absolute tolerance.
    :param rtol: Relative tolerance.
    :param raise_exception: Raise on disagreement instead of returning False.
    :return: Whether the analytic gradients match the numerical estimates.
    :rtype: bool
    :raises AssertionError: If the check fails and ``raise_exception`` is true.
    :raises ValueError: If the inputs, output shape or tolerances are invalid.
    """
    if not all(math.isfinite(x) and x >= 0 for x in (eps, atol, rtol)) or eps == 0:
        raise ValueError("expected finite eps > 0 and nonnegative finite tolerances")
    if not isinstance(inputs, tuple):
        inputs = (inputs,)
    if not inputs:
        raise ValueError("gradcheck needs at least one input")
    arrays = [np.array(x, dtype=np.float32, order="C", copy=True) for x in inputs]

    def evaluate():
        tape = Tape()
        leaves = [tape.leaf(a) for a in arrays]
        loss = func(*leaves)
        tape._check(loss)
        if math.prod(loss.shape) != 1:
            raise ValueError("gradcheck requires a scalar output")
        return loss, leaves

    loss, leaves = evaluate()
    if not math.isfinite(loss.item()):
        if not raise_exception:
            return False
        raise AssertionError("nonfinite objective")
    if loss.requires_grad:
        loss.backward()
    for arg, (array, leaf) in enumerate(zip(arrays, leaves)):
        analytic = leaf.grad
        for index in np.ndindex(array.shape):
            old = float(array[index])
            array[index] = old + eps
            upper = float(array[index])
            plus = evaluate()[0].item()
            array[index] = old - eps
            lower = float(array[index])
            minus = evaluate()[0].item()
            array[index] = old
            if not math.isfinite(upper - lower) or not lower < old < upper:
                raise ValueError("eps cannot perturb this float32 input")
            expected = (plus - minus) / (upper - lower)
            actual = 0.0 if analytic is None else float(analytic[index])
            if not (
                math.isfinite(actual)
                and math.isfinite(expected)
                and abs(actual - expected) <= atol + rtol * abs(expected)
            ):
                if not raise_exception:
                    return False
                raise AssertionError(
                    f"input {arg} at {index}: analytic {actual}, numerical {expected}"
                )
    return True
