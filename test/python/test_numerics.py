"""Cross-entropy with small tail probabilities and large common offsets."""

import numpy as np
import pytest

import ember
from ember.nn.functional import cross_entropy


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


def _check(logits, labels, device):
    # Work in log odds relative to the label. logaddexp avoids rounding
    # 1 + a tiny probability to 1 even in the double-precision reference.
    rows = np.arange(len(labels))
    data = np.asarray(logits, dtype=np.float32)
    odds = data.astype(np.float64) - data[rows, labels, None]
    losses = np.logaddexp.reduce(odds, axis=1)
    grad = np.exp(odds - losses[:, None])
    grad[rows, labels] = 0
    grad[rows, labels] = -grad.sum(axis=1)
    grad /= len(labels)

    param = ember.nn.Parameter(data, device=device)
    tape = ember.autograd.Tape()
    loss = cross_entropy(tape.param(param), ember.Tensor(labels, device))
    loss.backward()
    np.testing.assert_allclose(loss.item(), losses.mean(), rtol=2e-6, atol=0)
    np.testing.assert_allclose(param.grad, grad.astype(np.float32), rtol=2e-6, atol=0)


@pytest.mark.parametrize("margin", [0, 10, 16, 20, 40, 80])
def test_confident_prediction(device, margin):
    _check([[0, -margin], [65536 - margin, 65536]], [0, 1], device)


def test_many_classes(device):
    # A target beyond the first warp, multiple maxima, and a losing target.
    data = np.full((3, 73), -40, dtype=np.float32)
    data[0, 64] = 0
    data[1, [1, 33, 72]] = 0
    data[2, 0] = 0
    _check(data, [64, 33, 72], device)


def test_large_logits(device):
    _check([[10000, -10000], [-20000, -20000]], [1, 0], device)
