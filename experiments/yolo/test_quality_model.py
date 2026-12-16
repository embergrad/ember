"""Numerics, graph state and both upload slots for the detector ablations."""

import numpy as np
import pytest

ember = pytest.importorskip("ember")

import quality_model as q  # noqa: E402
from quality_loss import bce, diou, objective_loss  # noqa: E402


def test_diou_matches_corners_and_two_grids():
    tape = ember.autograd.Tape()
    grids = q.grid_sizes(160)
    assert grids.shape == (1, 1, 1, 500)
    assert np.all(grids[..., :400] == 20) and np.all(grids[..., 400:] == 10)
    pred = np.array([0.75, 0.4, 0.42, 0.53], np.float32)
    truth = np.array([0.31, 0.2, 0.4, 0.55], np.float32)
    x = tape.leaf(np.tile(pred[None, :, None, None], (1, 1, 1, 500)))
    y = tape.input(np.tile(truth[None, :, None, None], (1, 1, 1, 500)))
    loss = diou(x, y, tape.input(grids))
    values = loss.numpy().ravel()
    tape.backward(loss.sum())

    def reference(p, g):
        a, b = p[:2] / g, truth[:2] / g
        h, k = p[2:] ** 2 / 2, truth[2:] ** 2 / 2
        extent = np.minimum(a + h, b + k) - np.maximum(a - h, b - k)
        inter = np.maximum(extent, 0).prod()
        union = 4 * (h.prod() + k.prod()) - inter
        sides = np.maximum(a + h, b + k) - np.minimum(a - h, b - k)
        return 1 - inter / union + ((a - b) ** 2).sum() / (sides**2).sum()

    for i, g in [(0, 20), (400, 10)]:
        np.testing.assert_allclose(values[i], reference(pred, g), atol=2e-6)
        eps = 1e-5
        grad = [
            (reference(pred + d, g) - reference(pred - d, g)) / (2 * eps)
            for d in np.eye(4) * eps
        ]
        np.testing.assert_allclose(x.grad[0, :, 0, i], grad, atol=2e-5)


@pytest.mark.parametrize("objective", ["bce", "iou", "mse_iou"])
def test_empty_frame_ignores_box_and_class_gradients(objective):
    tape = ember.autograd.Tape("bfloat16")
    y = np.zeros((1, 25, 8, 8), np.float32)
    w = np.zeros_like(y)
    w[:, 0] = 1 / 64
    z = tape.leaf(y - 100)
    loss = objective_loss(z, tape.input(y), tape.input(w), objective, 8)
    assert np.isfinite(loss.numpy()).all()
    tape.backward(loss)
    assert np.isfinite(z.grad).all()
    assert not z.grad[:, 1:].any()


def test_bce_tail_and_origin():
    tape = ember.autograd.Tape()
    x = np.array([-1000, -100, 0, 100, 1000], dtype=np.float32)
    y = np.array([1, 0, 1, 1, 0], dtype=np.float32)
    z = tape.leaf(x)
    losses = bce(z, tape.input(y))
    np.testing.assert_allclose(losses.numpy(), [1000, 0, np.log(2), 0, 1000], atol=2e-6)
    tape.backward(losses.sum())
    np.testing.assert_allclose(z.grad, [-1, 0, -0.5, 0, 1], atol=1e-6)


def test_normalization_and_running_moments():
    norm = q.BatchNorm(3, "cpu")
    tape = ember.autograd.Tape()
    x = np.random.default_rng(42).standard_normal((2, 3, 4, 4)).astype(np.float32)
    x[:, 1] = 3
    x[:, 2] += 10
    leaf = tape.leaf(x)
    out = norm(tape, leaf, True)
    axes = (0, 2, 3)
    mean = x.mean(axis=axes, keepdims=True)
    variance = x.var(axis=axes, keepdims=True)
    expected = (x - mean) / np.sqrt(variance + 1e-5)
    np.testing.assert_allclose(out.numpy(), expected, atol=3e-6)
    np.testing.assert_allclose(norm.mean.numpy(), 0.1 * mean.ravel(), atol=2e-7)
    np.testing.assert_allclose(
        norm.variance.numpy(), 0.9 + 0.1 * variance.ravel() * 32 / 31, atol=2e-7
    )
    normalized = out.numpy()
    tape.backward((out * tape.input(x)).sum())
    np.testing.assert_allclose(
        norm.gamma.grad, (normalized * x).sum(axis=axes), atol=2e-4
    )
    np.testing.assert_allclose(norm.beta.grad, x.sum(axis=axes), atol=2e-4)
    assert np.isfinite(leaf.grad).all()


def test_pyramid_upsampling():
    tape = ember.autograd.Tape()
    rng = np.random.default_rng(42)
    a = rng.standard_normal((2, 3, 7, 5)).astype(np.float32)
    grad = rng.standard_normal((2, 3, 14, 10)).astype(np.float32)
    x = tape.leaf(a)
    y = q.nearest2x(x)
    np.testing.assert_array_equal(y.numpy(), a.repeat(2, axis=2).repeat(2, axis=3))
    tape.backward((y * tape.input(grad)).sum())
    np.testing.assert_allclose(
        x.grad, grad.reshape(2, 3, 7, 2, 5, 2).sum((3, 5)), atol=5e-7
    )


def test_pyramid_fine_head_gradient_reaches_coarse_path():
    with pytest.raises(ValueError, match="both heads"):
        q.build_model(device="cpu", pyramid=True)
    m = q.build_model(device="cpu", multiscale=True, pyramid=True, deeper=True)
    plain = q.build_model(device="cpu", multiscale=True, deeper=True)
    tape = ember.autograd.Tape()
    x = tape.input(np.random.default_rng(3).random((2, 3, 64, 64), dtype=np.float32))
    z = m.forward(tape, x, True)
    ref = plain.forward(tape, x, True)
    np.testing.assert_array_equal(z.numpy()[..., 64:], ref.numpy()[..., 64:])
    tape.backward(z[..., :64].sum())
    for layer in (m.projection, m.residual, m.base[6]):
        assert np.isfinite(layer.weight.grad).all()
        assert np.linalg.norm(layer.weight.grad) > 0


def same(model, state):
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, state[k], err_msg=k)


def test_deeper_opt_in():
    with pytest.raises(ValueError, match="normalization"):
        q.build_model(device="cpu", bn=False, deeper=True)
    original = q.build_model(device="cpu")
    default = q.build_model(device="cpu", deeper=False)
    same(default, original.state_dict())
    deep = q.build_model(device="cpu", deeper=True)
    with pytest.raises(ValueError, match="checkpoint"):
        deep.load_state_dict(original.state_dict())
    # The additional branch can represent the exact original path.
    deep.norms[3].gamma.assign(np.zeros(96, np.float32))
    x = np.random.default_rng(42).random((1, 3, 128, 128), dtype=np.float32)

    def predict(model):
        return q.Inference(model, 1, 128, 20, graph=False)(x)

    assert predict(original).tobytes() == predict(deep).tobytes()


@pytest.mark.skipif(not ember.gpu_count(), reason="needs GPU")
def test_deeper_replay_and_checkpoint():
    model = q.build_model(deeper=True)
    data = np.random.default_rng(42).random((4, 3, 128, 128), dtype=np.float32)
    y = np.zeros((4, 25, 8, 8), np.float32)
    y[:, 0] = 1
    w = np.zeros_like(y)
    w[:, 0] = 1 / 256
    before = model.residual.weight.numpy()
    step = q.Batch(model, 4, 128, 20, lr=0.001, objective="iou", graph=True)
    loss, _ = step(data, y, w)
    assert np.isfinite(loss)
    assert not np.array_equal(before, model.residual.weight.numpy())
    assert np.isfinite(model.residual.weight.grad).all()
    assert np.linalg.norm(model.residual.weight.grad) > 0
    restored = q.build_model(deeper=True)
    restored.load_state_dict(model.state_dict())
    control = q.Inference(model, 4, 128, 20, pool_first=False)
    fast = q.Inference(restored, 4, 128, 20)
    assert control(data).tobytes() == fast(data).tobytes()
    same(restored, model.state_dict())


@pytest.mark.parametrize("bn,multiscale", [(False, False), (True, False), (True, True)])
def test_cpu_pool_first(bn, multiscale):
    model = q.build_model(device="cpu", bn=bn, multiscale=multiscale)
    image = np.random.default_rng(42).random((1, 3, 128, 128), dtype=np.float32)
    control = q.Inference(model, 1, 128, 20, graph=False, pool_first=False)
    fast = q.Inference(model, 1, 128, 20, graph=False, pool_first=True)
    assert fast(image).tobytes() == control(image).tobytes()


@pytest.mark.skipif(not ember.gpu_count(), reason="needs GPU")
@pytest.mark.parametrize("size", [128, 160])
def test_multiscale_replay_both_heads(size):
    base = q.build_model().state_dict()
    model = q.build_model(multiscale=True)
    state = model.state_dict()
    for i in range(12):
        np.testing.assert_array_equal(state[f"p{i}"], base[f"p{i}"])
    step = q.Batch(model, 2, size, 20, lr=0.001, objective="iou", graph=True)
    infer = q.Inference(model, 2, size, 20)
    x = np.random.default_rng(42).random((2, 3, size, size), dtype=np.float32)
    cells = (size // 8) ** 2 + (size // 16) ** 2
    y = np.zeros((2, 25, 1, cells), np.float32)
    w = np.zeros_like(y)
    for i in (0, -1):
        y[:, 0, 0, i] = 1
        y[:, 1:5, 0, i] = 0.4
        y[:, 5, 0, i] = 1
        w[:, :, 0, i] = 0.25
        w[:, 1:5, 0, i] = 1.25
    loss, z = step(x, y, w)
    assert np.isfinite(loss) and np.isfinite(z).all()
    assert z.shape == y.shape == infer(x).shape
    fast = q.Inference(model, 2, size, 20, pool_first=True)
    control = q.Inference(model, 2, size, 20, pool_first=False)
    assert fast(x).tobytes() == control(x).tobytes()
    updated = model.state_dict()
    for key in ("p0", "p10", "p20"):
        assert np.isfinite(updated[key]).all()
        assert not np.array_equal(updated[key], state[key])


@pytest.mark.skipif(not ember.gpu_count(), reason="needs GPU")
def test_shared_adam_two_slots_and_frozen_inference():
    one, two = q.build_model(), q.build_model()
    initial = one.state_dict()
    two.load_state_dict(initial)
    single = q.Batch(one, 4, 128, 20, lr=0.001)
    adam = ember.optim.Adam(two.parameters(), lr=0.001)
    slots = [
        q.Batch(two, 4, 128, 20, optimizer_instance=adam, graph=True) for _ in range(2)
    ]
    infer = q.Inference(two, 4, 128, 20)
    same(two, initial)
    rng = np.random.default_rng(1)
    y = np.zeros((4, 25, 8, 8), np.float32)
    y[:, 0, 4, 4] = 1
    w = np.full_like(y, 0.001)
    for i in range(3):
        data = (rng.random((4, 3, 128, 128), dtype=np.float32), y, w)
        reference = single(*data)
        step = slots[i % 2](*data)
        for actual, expected in zip(step, reference):
            np.testing.assert_array_equal(actual, expected)
        same(two, one.state_dict())
    final = two.state_dict()
    assert not np.array_equal(initial["p18"], final["p18"])
    scores = infer(data[0])
    same(two, final)
    two.load_state_dict(initial)
    assert not np.array_equal(infer(data[0]), scores)
    two.load_state_dict(final)
    np.testing.assert_array_equal(infer(data[0]), scores)
    same(two, final)
