"""Live loss oracles. Run directly without importing Ember to inspect torch masks."""

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Case:
    name: str
    x: list | float
    target: list | float
    seed: list | float
    weight: list | None = None
    ignore_index: int = -100


def classification():
    y, w, g = [2, -100, 0, -100], [1, 2, 4], [2, -3, -0.5, 7]
    x = [[0.31, -1, 2], [-2, 3, 1], [1, 0.7, -1.2], [4, 1, -1]]
    yield Case("zero", [[0, 0, 0]] * 4, y, g, w)
    yield Case("asymmetric", x, y, g, w)
    yield Case("in_range", x, [2, 1, 0, 1], g, w, 1)
    yield Case("one_zero", x, y, g, [0, 1, 4])
    yield Case("ignored", x, [-100] * 4, g, w)
    yield Case("no_weight", x, [-100] * 4, g)
    two = [[1, -1], [-0.3, 0.7]]
    yield Case("zero_total", two, [0, 0], g[:2], [0, 1])
    yield Case("zero_mixed", two, [0, -100], g[:2], [0, 1])
    yield Case("cancel", two, [0, 1], g[:2], [1, -1])


def elementwise():
    seed = [[2, -3, -0.5], [7, 1.5, -1]]
    bce = F.binary_cross_entropy_with_logits
    for margin in (0, 20, 100, 1000):
        x = [[margin] * 3, [-margin] * 3]
        yield bce, Case(f"margin{margin}", x, [[0, 1, 0.25], [1, 0, 0.75]], seed), {}
    for fn in (F.l1_loss, F.huber_loss):
        for delta in ((1, 1.5) if fn == F.huber_loss else (1,)):
            x = [[-2, -delta, -0.5], [0.5, delta, 2]]
            opts = {"delta": delta} if fn == F.huber_loss else {}
            yield fn, Case("slopes", x, [[0] * 3] * 2, seed), opts
            yield fn, Case("equal", 0.5, 0.5, -2.0), opts
    x = [[-2.1, -0.25, -1.4], [-1.2, -0.9, -3]]
    for log in (False, True):
        for p in (0.25, 0):
            y = [[p, 0.5, 0.5 - p], [0.125, 0.25, 0.625]]
            if log:
                with np.errstate(divide="ignore"):
                    y = np.log(y).tolist()
            yield F.kl_div, Case(f"prob{p}", x, y, seed), {"log_target": log}
        yield F.kl_div, Case("scalar", -1.25, -0.5 if log else 0.5, 2.0), {"log_target": log}
    yield bce, Case("scalar", -0.5, 0.25, 2.0), {}


def matrix():
    for case in classification():
        for s in (0, 0.2, 1):
            yield F.cross_entropy, case, {"label_smoothing": s}
        yield F.nll_loss, case, {}
    yield from elementwise()


def reductions(fn):
    return ("none", "sum", "mean") + (("batchmean",) if fn == F.kl_div else ())


def ce64(case, reduction, smoothing):
    """Independent finite-divisor calculation, including the full upstream."""
    x = np.asarray(case.x, np.float32).astype(np.float64)
    labels = np.asarray(case.target)
    valid = labels != case.ignore_index
    n, c = x.shape
    weights = np.ones(c) if case.weight is None else np.asarray(case.weight, np.float64)
    masses = (labels[:, None] == np.arange(c)) * (1 - smoothing) + smoothing / c
    masses *= weights
    masses[~valid] = 0
    logp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    rows = -(masses * logp).sum(axis=1)
    dx = np.exp(logp) * masses.sum(axis=1, keepdims=True) - masses
    if reduction == "none":
        return rows, dx * np.asarray(case.seed).reshape(n, 1)
    divisor = weights[labels[valid]].sum() if reduction == "mean" else 1
    if divisor:
        return rows.sum() / divisor, dx * (-1.5 / divisor)
    # Torch reduces NLL and smoothing separately. Use its live nonfinite
    # masks, not the ratio of a combined numerator and zero.
    return None


def compare(got, expected, *, bf16=False, bce=False):
    """Pin shapes and masks independently of the finite-value tolerance."""
    assert len(got) == len(expected)
    for index, (actual, want) in enumerate(zip(got, expected)):
        actual, want = np.asarray(actual), np.asarray(want)
        assert actual.shape == want.shape, (actual.shape, want.shape)
        for mask in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(mask(actual), mask(want))
        # Torch FP32 rounds the -20 BCE loss and +20 sigmoid tail to
        # zero. The stable formula may retain them; never relax target dx.
        if bce and index < 2:
            assert np.all(np.abs(actual[want == 0]) < 1e-7)
        else:
            np.testing.assert_array_equal(actual == 0, want == 0)
        np.testing.assert_allclose(actual, want, rtol=0.016 if bf16 else 1e-5,
                                   atol=2e-6, equal_nan=True)


def reference(fn, case, reduction, device, precision, **kwargs):
    # Native BF16 is diagnostic only: Ember accumulates in FP32 and uses
    # FP32 class weights even on a BF16 tape.
    dtype = torch.bfloat16 if precision == "native" else torch.float32

    def operand(data):
        t = torch.tensor(data, device=device, dtype=dtype)
        if precision == "rounded":
            t = t.bfloat16().float()
        return t.requires_grad_()

    x = operand(case.x)
    if fn in (F.cross_entropy, F.nll_loss):
        y = torch.tensor(case.target, device=device, dtype=torch.long)
        kwargs["ignore_index"] = case.ignore_index
        if case.weight is not None:
            kwargs["weight"] = torch.tensor(case.weight, device=device, dtype=dtype)
    else:
        y = operand(case.target)
    loss = fn(x, y, reduction=reduction, **kwargs)
    assert loss.shape == (y.shape if reduction == "none" else ())
    loss.backward(loss.new_tensor(case.seed if reduction == "none" else -1.5))
    result = (loss.detach(), x.grad) + ((y.grad,) if y.requires_grad else ())
    if precision == "rounded":
        result = tuple(t.bfloat16() for t in result)
    return tuple(t.float().cpu().numpy() for t in result)


if __name__ == "__main__":
    cuda = torch.cuda.is_available()
    print(torch.__version__, torch.__file__, torch.version.cuda, cuda)
    assert torch.__version__.split("+")[0] == "2.15.0"
    assert cuda == (os.environ["EMBER_REQUIRE_GPU"] == "1")
    device = "cuda" if cuda else "cpu"
    if cuda:
        print(torch.cuda.get_device_name())
    for fn, case, options in matrix():
        for reduction in reductions(fn):
            for precision in ("fp32", "rounded", "native"):
                values = reference(fn, case, reduction, device, precision, **options)
                if fn == F.cross_entropy and precision == "fp32":
                    analytic = ce64(case, reduction, options["label_smoothing"])
                    if analytic is not None:
                        compare(values, analytic)
                print(fn.__name__, case.name, options, reduction, precision,
                      *(v.tolist() for v in values))
