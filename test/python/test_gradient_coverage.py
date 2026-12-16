"""Gradient probes and traceability for docs/operations.csv."""

import runpy
from pathlib import Path

import numpy as np
import pytest

import ember


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_index_select_and_layout_gradients(device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    p = ember.nn.Parameter(
        np.arange(24, dtype=np.float32).reshape(2, 3, 4), device=device
    )
    tape = ember.autograd.Tape()
    x = tape.param(p).transpose(1, 2).select(0, 1).narrow(0, 1, 2)
    ids = ember.Tensor([2, 1, 2], device=device, dtype="int64")
    y = x.index_select(1, ids)
    weights = ember.Tensor([[1, 2, 3], [4, 5, 6]], device=device, dtype="float32")
    (y * tape.input(weights)).sum().backward()
    expected = np.zeros_like(p.numpy())
    expected[1, 1, 1:3] = [2, 5]
    expected[1, 2, 1:3] = [4, 10]
    np.testing.assert_array_equal(p.grad, expected)


def test_gradient_inventory():
    checks = runpy.run_path(str(Path(__file__).parents[1] / "check_operations.py"))
    checks["check_gradients"](checks["exports"]("autograd"))
