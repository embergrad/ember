"""Inspect live activation values and seeded gradients without importing Ember."""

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


def reference(name, x, seed, device, precision, **options):
    """Native BF16 is diagnostic. The rounded oracle multiplies before narrowing."""
    assert precision in ("fp32", "rounded", "native")

    def tensor(data):
        t = torch.as_tensor(data, dtype=torch.float32, device=device)
        if precision == "native":
            return t.bfloat16()
        return t.bfloat16().float() if precision == "rounded" else t

    leaf = tensor(x).requires_grad_()
    y = getattr(F, name)(leaf, **options)
    y.backward(tensor(seed))
    result = y.detach(), leaf.grad
    if precision == "rounded":
        result = tuple(t.bfloat16() for t in result)
    return tuple(t.float().cpu().numpy() for t in result)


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
    leaf = torch.tensor(x, device=device, requires_grad=True)
    y = getattr(F, name)(_view(leaf, layout), **options)
    y.backward(torch.tensor(weights, device=device))
    dx = leaf.grad.cpu().numpy()
    outside = ~np.isin(indices.numpy(), view.numpy())
    assert np.count_nonzero(dx[outside]) == 0
    if layout == "rectangle":
        assert outside.sum() == 18
    return x, direction, weights, y.detach().cpu().numpy(), dx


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
