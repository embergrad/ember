"""Public import paths shared by the Python examples and training scripts."""

import numpy as np

import ember
import ember.nn.functional as F
from ember import nn
from ember.autograd import Tape, Value
from ember.nn import Linear
from ember.optim import Adam, AdamW
from ember.optim.lr_scheduler import StepLR


def test_training_namespaces():
    assert nn is ember.nn and F is nn.functional
    assert Linear is nn.Linear
    assert Tape is ember.autograd.Tape and Value is ember.autograd.Value
    assert Adam is ember.optim.Adam and AdamW is ember.optim.AdamW
    assert issubclass(AdamW, Adam)
    assert StepLR is ember.optim.lr_scheduler.StepLR
    schedules = ember.optim.lr_scheduler
    assert schedules.__all__ == [
        "StepLR",
        "MultiStepLR",
        "ExponentialLR",
        "LinearLR",
        "CosineAnnealingLR",
        "LambdaLR",
        "ReduceLROnPlateau",
        "SequentialLR",
        "CosineAnnealingWarmRestarts",
        "OneCycleLR",
    ]
    for name in schedules.__all__:
        assert getattr(schedules, name).__name__ == name
        assert not hasattr(ember.optim, name)
    for module in (
        ember,
        nn,
        F,
        ember.optim,
        ember.autograd,
        ember.gpu,
        ember.data,
        ember.onnx,
    ):
        for name in module.__all__:
            assert hasattr(module, name)
    for name in (
        *nn.__all__,
        *ember.optim.__all__,
        *ember.autograd.__all__,
        *ember.data.__all__,
        *ember.gpu.__all__,
        *ember.onnx.__all__,
        "linear",
        "conv2d",
        "max_pool2d",
        "binary_cross_entropy_with_logits",
        "cross_entropy",
        "elu",
        "gelu",
        "huber_loss",
        "kl_div",
        "l1_loss",
        "leaky_relu",
        "mse",
        "mse_loss",
        "nll_loss",
        "silu",
        "softplus",
    ):
        assert not hasattr(ember, name)
    for name in ("relu", "relu_", "sigmoid", "tanh"):
        assert getattr(F, name) is getattr(ember, name)


def test_layer_and_function_share_weights():
    x = np.ones((2, 128), dtype=np.float32)
    layer = nn.Linear(128, 10)
    np.testing.assert_allclose(layer(x), F.linear(x, layer.weight, layer.bias))
    tape = Tape()
    out = F.linear(tape.input(x), layer.weight, layer.bias)
    loss = F.mse_loss(out, np.zeros((2, 10), dtype=np.float32))
    tape.backward(loss)
    assert layer.weight.grad.shape == (10, 128)
