"""Checkpoint, logits and gradient parity without a training run."""

import numpy as np
import pytest

ember = pytest.importorskip("ember")
torch = pytest.importorskip("torch")

import quality_model as q  # noqa: E402
import quality_torch as pt  # noqa: E402
from quality_loss import objective_loss  # noqa: E402
from train import digest  # noqa: E402


def setup(pyramid=True, size=128):
    cfg = dict(
        stage="iou",
        multiscale=True,
        deeper=True,
        pyramid=pyramid,
        size=size,
        pool_first=True,
    )
    state = q.build_model(
        device="cpu", multiscale=True, deeper=True, pyramid=pyramid
    ).state_dict()
    return cfg, state


@pytest.mark.parametrize("pyramid", [False, True])
def test_checkpoint_and_cpu_prediction(pyramid):
    cfg, state = setup(pyramid)
    m = q.build_model(device="cpu", multiscale=True, deeper=True, pyramid=pyramid)
    m.load_state_dict(state)
    ref = pt.build_model(cfg, state, device="cpu")
    assert digest(ref.snapshot()) == digest(state)
    x = np.random.default_rng(42).random((1, 3, 128, 128), dtype=np.float32)
    tape = ember.autograd.Tape()
    with ember.no_grad(), torch.no_grad():
        actual = m.forward(tape, tape.input(x), False, pool_first=True).numpy()
        expected = ref(torch.from_numpy(x), False).numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=2e-5)
    assert digest(ref.snapshot()) == digest(state)


@pytest.mark.skipif(
    not ember.gpu_count() or not torch.cuda.is_available(), reason="needs CUDA"
)
@pytest.mark.parametrize("channels_last", [False, True])
def test_bf16_pyramid_backward(channels_last):
    cfg, state = setup()
    m = q.build_model(multiscale=True, deeper=True, pyramid=True)
    m.load_state_dict(state)
    ref = pt.build_model(cfg, state, channels_last=channels_last)
    assert digest(ref.snapshot()) == digest(state)
    x = np.random.default_rng(42).random((4, 3, 128, 128), dtype=np.float32)
    y = np.zeros((4, 25, 1, 320), np.float32)
    y[:, 0, 0, [0, -1]] = 1
    y[:, 1:5, 0, [0, -1]] = 0.4
    y[:, 7, 0, [0, -1]] = 1
    w = np.zeros_like(y)
    w[:, :, 0, [0, -1]] = 0.125
    w[:, 1:5, 0, [0, -1]] = 0.625
    tape = ember.autograd.Tape("bfloat16")

    def arg(array):
        return tape.input(ember.Tensor(array, device="gpu"))

    z = m.forward(tape, arg(x), True)
    loss = objective_loss(z, arg(y), arg(w), "iou", arg(q.grid_sizes(128)))
    scores = z.numpy()
    scalar = loss.numpy()
    tape.backward(loss)
    images, targets, weights = [torch.from_numpy(a).cuda() for a in (x, y, w)]
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    expected, raw = ref.train_forward(images, targets, weights)
    expected.backward()
    grad = np.concatenate([p.grad.ravel() for p in m.parameters()])
    other = np.concatenate([p.grad.cpu().numpy().ravel() for p in ref.parameters()])
    rel = np.linalg.norm(grad - other) / np.linalg.norm(other)
    cosine = grad @ other / (np.linalg.norm(grad) * np.linalg.norm(other))
    rms = np.sqrt(np.mean((scores - raw.detach().float().cpu().numpy()) ** 2))
    print(
        "loss",
        float(scalar),
        expected.item(),
        "logits RMS",
        rms,
        "grad L2",
        rel,
        "cos",
        cosine,
    )
    np.testing.assert_allclose(scalar, expected.item(), rtol=0.025)
    assert rms < 0.02 and rel < 0.12 and cosine > 0.99
