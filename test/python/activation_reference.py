"""Inspect live activation values and seeded gradients without importing Ember."""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F


def cases():
    for mode in ("none", "tanh"):
        yield "gelu", dict(approximate=mode)
    yield "silu", {}
    for slope in (0.01, 0.0, 0.2, -0.25):
        yield "leaky_relu", dict(negative_slope=slope)
    for alpha in (1.0, 2.0):
        yield "elu", dict(alpha=alpha)
    yield "softplus", {}
    yield "softplus", dict(beta=2.0, threshold=2.0)
    yield "softplus", dict(beta=1.001, threshold=1.0)
    yield "softplus", dict(beta=1.0, threshold=100.0)


# One full block, then repeat each probe in the last lane of an odd length.
PROBES = np.array([
    -np.inf, np.inf, np.nan, -0.0, 0.0, -1e-8, 1e-8, -1e20,
    1e20, -1000, 1000, -100, -90, -20, 20, 100,
    -7, -6, -5, -2, -1, -0.25, 0.25, 1, 2, 5, 6, 7,
    np.nextafter(np.float32(1), np.float32(0)),
    np.nextafter(np.float32(1), np.float32(2)), 0.99609375, 1.0078125,
], dtype=np.float32)


def reference(name, x, seed, device, precision, *, layout="dense", **options):
    """Native BF16 is diagnostic. The rounded oracle multiplies before narrowing."""
    assert precision in ("fp32", "rounded", "native")

    def tensor(data):
        t = torch.as_tensor(data, dtype=torch.float32, device=device)
        if precision == "native":
            return t.bfloat16()
        return t.bfloat16().float() if precision == "rounded" else t

    leaf = tensor(x).requires_grad_()
    y = getattr(F, name)(_view(leaf, layout), **options)
    y.backward(tensor(seed))
    result = y.detach(), leaf.grad
    if precision == "rounded":
        result = tuple(t.bfloat16() for t in result)
    return tuple(t.float().cpu().numpy() for t in result)


def _gelu64(x, mode):
    if mode == "none":
        p = math.erfc(-x / math.sqrt(2)) / 2
        return x * p, p + x * math.exp(-x*x / 2) / math.sqrt(2 * math.pi)
    # Torch loses 1+tanh(u) here. Use a reciprocal exponential in double.
    c = math.sqrt(2 / math.pi)
    p = 1 / (1 + math.exp(-2 * c * (x + 0.044715 * x**3)))
    return x * p, p + 2 * x * c * (1 + 3 * 0.044715 * x*x) * p * (1 - p)


def compare_probes(actual, name, x, seed, device, bf16, **options):
    """Compare to live torch except at measured tail losses and overflows."""
    def rounded(a):
        t = torch.as_tensor(a, dtype=torch.float32)
        return (t.bfloat16().float() if bf16 else t).numpy()

    y, dx = reference(name, x, seed, device, "rounded" if bf16 else "fp32", **options)
    x, seed = rounded(x), rounded(seed)
    strict = np.zeros_like(x, dtype=bool)
    if name == "gelu":
        mode = options["approximate"]
        if mode == "none":
            # PyTorch 2.15 x86 CPU alone returns NaN at positive infinity.
            y[np.isposinf(x)] = np.inf
        else:
            huge = np.isfinite(x) & (np.abs(x) > 1e19)
            dx[huge] = np.where(x[huge] > 0, seed[huge], 0)
        for z in (-7, -6, -5):
            mask = x == z
            value, slope = _gelu64(z, mode)
            y[mask] = rounded(value)
            dx[mask] = rounded(slope * seed[mask].astype(np.float64))
            strict |= mask
    elif name == "silu":
        # Torch computes exp(-x) in float32 and returns zero at both inputs.
        # At -90 the final product is normal even though sigmoid is not.
        for z in (-90, -100):
            mask = x == z
            s = 1 / (1 + math.exp(-z))
            y[mask] = rounded(z * s)
            dx[mask] = rounded(s * (1 + z * (1 - s)) * seed[mask].astype(np.float64))
        strict |= (x == -90) | (x == -20)
    elif name == "leaky_relu" and bf16:
        # Distinguish rounding the option or slope early from one final cast.
        np.testing.assert_array_equal(actual[0][x == -7], y[x == -7])
        np.testing.assert_array_equal(actual[1][x == -7], dx[x == -7])
    elif name == "elu":
        # Torch's vector CPU path propagates NaN; its scalar tail and CUDA
        # select slope 1. Require a single NaN-propagating derivative.
        dx[np.isnan(x)] = np.nan
        strict |= (x == -20) | ((x < 0) & (x > -1e-7))
    elif name == "softplus":
        strict |= x == -20
        if options.get("threshold") == 100:
            # Torch overflows exp(100) in the curved branch on CPU and CUDA.
            mask = x == 100
            y[mask] = np.logaddexp(0.0, 100.0)
            dx[mask] = seed[mask] / (1 + math.exp(-100))
            np.testing.assert_array_equal(actual[0][mask], y[mask])
            np.testing.assert_array_equal(actual[1][mask], dx[mask])
        if options.get("beta") == 1.001:
            np.testing.assert_array_equal(actual[0][x == 1], y[x == 1])
            np.testing.assert_array_equal(actual[1][x == 1], dx[x == 1])
    for index, (got, want) in enumerate(zip(actual, (y, dx), strict=True)):
        assert got.shape == want.shape
        for mask in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(mask(got), mask(want))
        # Converting BF16 subnormals on x86 can flush them. Never exempt a
        # structural zero or a normal result, including a scaled SiLU tail.
        tiny = bf16 & (want != 0) & (np.abs(want) < np.finfo(np.float32).tiny)
        if tiny.any():
            print(name, device, index, "BF16 subnormal", x[tiny], got[tiny], want[tiny])
            assert (np.abs(got[tiny]) < np.finfo(np.float32).tiny).all()
        np.testing.assert_array_equal(got[~tiny] == 0, want[~tiny] == 0)
        rtol = 0.008 if bf16 else 1e-5
        np.testing.assert_allclose(got, want, atol=2e-6, rtol=rtol, equal_nan=True)
        np.testing.assert_allclose(got[strict], want[strict], atol=0, rtol=rtol)
    zeros = x == 0
    np.testing.assert_array_equal(np.signbit(actual[0][zeros]), np.signbit(y[zeros]))


LAYOUTS = ("dense", "offset", "slice", "permute", "transpose", "rectangle")


def _view(x, layout):
    if layout == "dense":
        return x
    if layout == "offset":
        return x[1:2, :]
    if layout == "slice":
        return x[1:3, 1:4]
    if layout == "rectangle":
        return x[1:3, 1:4].T
    assert layout in ("permute", "transpose")
    return x.T if layout == "permute" else x.T.contiguous()


def fixture(name, layout, device, **options):
    """The first two outputs see 1 and 2 regardless of their storage order."""
    indices = torch.arange(24).reshape(4, 6)
    view = _view(indices, layout)
    i, j = view.flatten()[:2].tolist()
    direction = np.where(indices.numpy() % 3 == 0, 1, -1).astype(np.float32)
    direction.flat[i], direction.flat[j] = 1, -1
    x = np.where(indices.numpy() % 2 == 0, -0.25, 0.25).astype(np.float32)
    x.flat[i], x.flat[j] = 1, 2
    weights = np.resize(np.array([0.5, -0.25, -0.5, 0.25], np.float32), tuple(view.shape))
    weights.flat[:2] = 2, -3
    y, dx = reference(name, x, weights, device, "fp32", layout=layout, **options)
    outside = ~np.isin(indices.numpy(), view.numpy())
    assert np.count_nonzero(dx[outside]) == 0
    if layout == "rectangle":
        assert outside.sum() == 18
    return x, direction, weights, y, dx


if __name__ == "__main__":
    cuda = torch.cuda.is_available()
    print(torch.__version__, torch.__file__, torch.version.cuda, cuda)
    assert torch.__version__.split("+")[0] == "2.15.0"
    assert cuda == (os.environ["EMBER_REQUIRE_GPU"] == "1")
    device = "cuda" if cuda else "cpu"
    if cuda:
        print(torch.cuda.get_device_name())
    print("inputs", PROBES.tolist())
    for name, options in cases():
        for precision in ("fp32", "rounded", "native"):
            def run(x, seed):
                return reference(name, x, seed, device, precision, **options)

            full = run(PROBES, np.ones_like(PROBES))
            odd = [run(np.append(PROBES, x), np.ones(33)) for x in PROBES]
            tail = np.array([[y[-1], dx[-1]] for y, dx in odd]).T
            signed = run(PROBES, np.tile([9, -3, 0.3, -0.7], 8))
            print(name, options, precision)
            for label, pair in (("full", full), ("tail", tail), ("signed", signed)):
                print(label, *(v.tolist() for v in pair))
