"""Export a CNN to ONNX, load it again and continue training it.

Needs the optional dependency: pip install "ember-mojo[onnx]".
With onnxruntime installed, also checks the file there.
"""

import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import ember
import ember.nn.functional as F

data = np.random.default_rng(0)
images = data.random((8, 1, 28, 28), dtype=np.float32)
labels = data.integers(0, 10, 8, dtype=np.int32)


def exported(path):
    ember.seed(42)
    # --8<-- [start:export]
    model = ember.nn.Sequential(
        ember.nn.Conv2d(1, 8, 3, padding=1),
        ember.nn.SiLU(),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(8 * 14 * 14, 10),
    )
    # ... train the model ...
    model.eval()
    ember.onnx.export(model, (8, 1, 28, 28), path)  # the batch size is fixed
    # --8<-- [end:export]
    return model


def loaded(path, model):
    # --8<-- [start:load]
    restored = ember.onnx.load(path)  # an nn.Sequential on the CPU
    scores = restored(images)
    # --8<-- [end:load]
    assert isinstance(restored, ember.nn.Sequential) and not restored.training
    np.testing.assert_allclose(scores, model(images), rtol=1e-4, atol=1e-5)


def tuned(path, device):
    # --8<-- [start:tune]
    model = ember.onnx.load(path).to(device)  # move it before the optimizer
    model.train()
    opt = ember.optim.SGD(model.parameters(), lr=0.01)
    tape = ember.autograd.Tape()
    x = ember.Tensor(images, device=device)
    y = ember.Tensor(labels, device=device)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = F.cross_entropy(model(tape.input(x)), y)
        losses.append(loss.item())
        tape.backward(loss)
        opt.step()
        tape.reset()
    # --8<-- [end:tune]
    assert losses[-1] < losses[0]


def in_onnxruntime(path, model):
    # --8<-- [start:runtime]
    import onnxruntime

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    (scores,) = session.run(["output"], {"input": images})
    # --8<-- [end:runtime]
    np.testing.assert_allclose(scores, model(images), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "digits.onnx")
        model = exported(path)
        loaded(path, model)
        print("ok export and load")
        for device in ["cpu"] + ["gpu"] * bool(ember.gpu_count()):
            tuned(path, device)
            print("ok fine-tuning on", device)
        if find_spec("onnxruntime"):
            in_onnxruntime(path, model)
            print("ok onnxruntime")
        else:
            print("no onnxruntime: skipped its check")
