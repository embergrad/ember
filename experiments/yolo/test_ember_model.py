"""Run from experiments/yolo with Ember installed. Parity also needs PyTorch."""

import numpy as np
import pytest

import ember_model
from data import weights

ember = pytest.importorskip("ember")


def fixture():
    x = np.random.default_rng(42).random((4, 3, 128, 128), dtype=np.float32)
    y = np.zeros((4, 25, 8, 8), dtype=np.float32)
    # Include border positives, multiple objects and an empty frame.
    for i, row, col, category in (
        (0, 0, 0, 0),
        (0, 7, 7, 19),
        (1, 3, 7, 6),
        (2, 6, 4, 8),
    ):
        y[i, :5, row, col] = (1, 0.2, 0.75, 0.41, 0.5)
        y[i, 5 + category, row, col] = 1
    return x, y, weights(y) / len(y)


def test_masked_loss_and_backward():
    _, y, w = fixture()
    logits = np.random.default_rng(43).standard_normal(y.shape).astype(np.float32)
    tape = ember.autograd.Tape()
    z = tape.leaf(logits)
    loss = ember_model.detection_loss(z, tape.input(y), tape.input(w))
    tape.backward(loss)
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    np.testing.assert_allclose(loss.numpy(), np.sum(w * (p - y) ** 2), rtol=2e-6)
    np.testing.assert_allclose(
        z.grad, 2 * w * (p - y) * p * (1 - p), rtol=2e-5, atol=1e-7
    )
    assert not z.grad[:, 1:].transpose(0, 2, 3, 1)[y[:, 0] == 0].any()


@pytest.mark.skipif(not ember.gpu_count(), reason="needs GPU")
@pytest.mark.parametrize("optimizer, lr", [("SGD", 0.03), ("Adam", 0.001)])
def test_replay_reads_fresh_inputs_and_updates_once(optimizer, lr):
    initial = ember_model.build_model(20, device="cpu").state_dict()
    eager, graph = ember_model.build_model(20), ember_model.build_model(20)
    for model in (eager, graph):
        model.load_state_dict(initial)
    step = ember_model.Batch(eager, 4, 128, 20, lr=lr, optimizer=optimizer)
    replay = ember_model.Batch(
        graph, 4, 128, 20, lr=lr, optimizer=optimizer, graph=True
    )
    infer = ember_model.Inference(graph, 4, 128, 20)
    x, y, w = fixture()
    for data in ((x, y, w), (1 - x, y[::-1].copy(), w[::-1].copy())):
        expected = step(*data)
        np.testing.assert_array_equal(infer(data[0]), expected[1])
        actual = replay(*data)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        reference = eager.state_dict()
        for key, a in graph.state_dict().items():
            np.testing.assert_array_equal(a, reference[key])
    assert not np.array_equal(graph.state_dict()["p10"], initial["p10"])


@pytest.mark.skipif(not ember.gpu_count(), reason="needs GPU")
def test_first_step_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA PyTorch")
    import torch_model

    initial = ember_model.build_model(20, device="cpu").state_dict()
    a = ember_model.build_model(20)
    a.load_state_dict(initial)
    b = torch_model.build_model(20, initial)
    data = fixture()
    loss, logits = ember_model.Batch(a, 4, 128, 20, lr=0.01, graph=True)(*data)
    ref_loss, ref_logits = torch_model.Batch(b, 4, 128, 20, lr=0.01)(*data)
    grad = np.concatenate([p.grad.ravel() for p in a.parameters()]).astype(np.float64)
    ref = np.concatenate(
        [p.grad.float().cpu().numpy().ravel() for p in b.parameters()]
    ).astype(np.float64)
    rel = np.linalg.norm(grad - ref) / np.linalg.norm(ref)
    cosine = grad @ ref / (np.linalg.norm(grad) * np.linalg.norm(ref))
    rms = np.mean((logits - ref_logits) ** 2) ** 0.5
    print(
        f"loss {loss:g}/{ref_loss:g} logits RMS {rms:g} grad relative L2 {rel:g} cosine {cosine:g}"
    )
    np.testing.assert_allclose(loss, ref_loss, rtol=0.02)
    assert rms < 0.02 and rel < 0.1 and cosine > 0.995
