"""Public import paths shared by the Python examples and training scripts."""

import os
import subprocess
import sys

import numpy as np
import pytest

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


PYTHON_VARIABLES = [
    "MOJO_PYTHON",
    "MOJO_PYTHON_LIBRARY",
    "PYTHONEXECUTABLE",
    "PYTHONPATH",
]


def inherited(code, env):
    """Run `code`, then report the Python that a child process of it gets."""
    child = "import os, sys, numpy; print([sys.prefix, *map(os.environ.get, %s)])"
    child = f"subprocess.run([sys.executable, '-c', {child % PYTHON_VARIABLES!r}])"
    result = subprocess.run(
        [sys.executable, "-c", f"import os, subprocess, sys\n{code}\n{child}"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture(params=["other-python", "no-python"])
def python_env(request, tmp_path):
    # An environment's Python started by its path, without activation: PATH
    # finds another python3 or none at all.
    if request.param == "other-python":
        (tmp_path / "python3").symlink_to(os.path.realpath(sys.executable))
    env = {k: v for k, v in os.environ.items() if k not in PYTHON_VARIABLES}
    if os.environ.get("PYTHONPATH"):  # may hold the package under test
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return dict(env, PATH=str(tmp_path))


@pytest.mark.parametrize("preset", [False, True])
def test_import_keeps_child_environment(python_env, tmp_path, preset):
    if preset:
        path = [python_env.get("PYTHONPATH"), str(tmp_path)]
        python_env.update(
            MOJO_PYTHON=os.path.realpath(sys.executable),
            MOJO_PYTHON_LIBRARY="",
            PYTHONEXECUTABLE=sys.executable,
            PYTHONPATH=os.pathsep.join(filter(None, path)),
        )
    expected = [sys.prefix, *map(python_env.get, PYTHON_VARIABLES)]
    assert inherited("import ember", python_env) == str(expected)


def test_failed_import_restores_child_environment(python_env):
    code = f"""
class Broken:
    def find_spec(self, name, *args):
        if name == "ember._ext":
            for variable in {PYTHON_VARIABLES[1:]}:
                os.putenv(variable, "/changed")
            raise ImportError("broken extension")

sys.meta_path.insert(0, Broken())
try:
    import ember
except ImportError as error:
    assert str(error) == "broken extension"
else:
    raise AssertionError("import succeeded")
"""
    expected = [sys.prefix, *map(python_env.get, PYTHON_VARIABLES)]
    assert inherited(code, python_env) == str(expected)
