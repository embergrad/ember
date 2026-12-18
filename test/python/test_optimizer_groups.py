"""Parameter groups, live rates and gradient clipping on ordinary and recorded steps."""

import numpy as np
import pytest

import ember
from ember.nn.utils import clip_grad_norm_, clip_grad_value_

GPU = pytest.param("gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU"))


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_large_sgd_replay_with_vector_tail():
    # Cross the vector dispatch threshold, leaving three unpaired elements.
    expected = np.arange(65539, dtype=np.float32) / 1024
    slope = expected % 7 - 3
    p = ember.nn.Parameter(expected.copy(), device="gpu")
    gradient = ember.Tensor(slope, device="gpu")
    opt = ember.optim.SGD([p], lr=0.25)
    tape = ember.autograd.Tape()

    def step():
        opt.zero_grad()
        tape.backward((tape.param(p) * tape.input(gradient)).sum())
        opt.step()
        tape.reset()

    graph = ember.capture(step)
    for lr in (0.25, 0.0, 0.125):
        opt.lr = lr
        graph.replay()
        expected -= lr * slope
        np.testing.assert_array_equal(p.numpy(), expected)


@pytest.mark.parametrize("kind", [ember.optim.SGD, ember.optim.Adam])
@pytest.mark.parametrize("device", ["cpu", GPU])
def test_group_updates_and_clipping_match_torch(kind, device):
    torch = pytest.importorskip("torch")
    p, q = (ember.nn.Parameter([v], device=device) for v in (1.0, -2.0))
    a, b = (torch.nn.Parameter(torch.tensor([v])) for v in (1.0, -2.0))
    opt = kind([{"params": iter([p])}, {"params": q, "lr": 0.02}], lr=0.1)
    ref = getattr(torch.optim, kind.__name__)(
        [{"params": [a]}, {"params": [b], "lr": 0.02}], lr=0.1
    )
    tape = ember.autograd.Tape()
    norm = ember.Tensor.zeros((), device=device)
    gradient = ember.Tensor.zeros((1,), device=device)

    def step():
        opt.zero_grad()
        tape.backward(
            (tape.param(p) * tape.input(gradient) + tape.param(q) * -4.0).sum()
        )
        before = clip_grad_norm_([p, q], 2.5)
        assert before.shape == () and before.device == p.device
        norm.copy_from(before)
        clip_grad_value_([p, q], 1.75)
        opt.step()
        tape.reset()

    run = ember.capture(step).replay if device == "gpu" else step
    first, second = opt.param_groups
    assert first["params"] == (p,)
    for i, rates in enumerate([(0.1, 0.02), (0.0, 0.02), (0.0, 0.3), (0.01, 0.01)]):
        if i == 1:
            first["lr"] = 0.0
        elif i == 2:
            second["lr"] = 0.3
        elif i == 3:
            opt.lr = 0.01
        assert opt.lr == rates[0]
        assert (first["lr"], second["lr"]) == rates
        slope = (3.0, -0.5, 0.0, 9.0)[i]
        gradient.copy_from([slope])
        run()
        ref.param_groups[0]["lr"], ref.param_groups[1]["lr"] = rates
        ref.zero_grad()
        (a * slope + b * -4.0).sum().backward()
        before = torch.nn.utils.clip_grad_norm_([a, b], 2.5)
        torch.nn.utils.clip_grad_value_([a, b], 1.75)
        ref.step()
        assert norm.item() == pytest.approx(before.item())
        for actual, expected in ((p, a), (q, b)):
            np.testing.assert_allclose(
                actual.numpy(), expected.detach().numpy(), atol=2e-6
            )
            np.testing.assert_allclose(actual.grad, expected.grad.numpy(), atol=1e-6)
    if kind is ember.optim.Adam:
        assert all(opt.state_dict()[f"step.{i}"] == 4 for i in range(2))


@pytest.mark.parametrize("device", ["cpu", GPU])
def test_clip_empty_and_invalid(device):
    p, q = (ember.nn.Parameter([v], device=device) for v in (0.1, 0.2))
    assert clip_grad_norm_([p, q], 1.0).item() == 0
    tape = ember.autograd.Tape()
    (tape.param(p) * 3.0).sum().backward()
    for clip in (clip_grad_norm_, clip_grad_value_):
        for limit in (-1.0, np.inf, np.nan):
            with pytest.raises(Exception, match="finite"):
                clip([p, q], limit)
        with pytest.raises(ValueError):
            clip([], 1)
        with pytest.raises(ValueError):
            clip([p, p], 1)
        np.testing.assert_array_equal(p.grad, [3.0])
    assert clip_grad_norm_([p, q], 0).item() == 3.0
    np.testing.assert_array_equal(p.grad, [0])
    assert q.grad is None


@pytest.mark.parametrize("kind", [ember.optim.SGD, ember.optim.Adam])
def test_group_checkpoint_roundtrip(kind, tmp_path):
    def build(split):
        net = ember.nn.Sequential(ember.nn.Linear(1, 1), ember.nn.Linear(1, 1))
        params = list(net.parameters())
        return net, kind(
            [{"params": params[:split]}, {"params": params[split:], "lr": 0.2}], lr=0.1
        )

    def step(net, opt):
        tape = ember.autograd.Tape()
        opt.zero_grad()
        net(tape.input(np.ones((1, 1), np.float32))).sum().backward()
        opt.step()

    net, opt = build(2)
    step(net, opt)
    opt.param_groups[1]["lr"] = 0.03
    path = tmp_path / "run.npz"
    ember.checkpoint.save(path, net, opt, step=1)
    wrong, other = build(1)
    original = wrong.state_dict()
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, wrong, other)
    for key, value in wrong.state_dict().items():
        np.testing.assert_array_equal(value, original[key])
    restored, other = build(2)
    view = other.param_groups[1]
    assert ember.checkpoint.load(path, restored, other) == 1
    assert view["lr"] == 0.03
    step(net, opt)
    step(restored, other)
    for a, b in zip(net.parameters(), restored.parameters()):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    state = other.state_dict()
    assert state["version"] == 3
    for bad in (np.array([0.3, np.nan]), np.array(0.1), np.array([0.3, -1.0])):
        with pytest.raises(ValueError):
            other.load_state_dict(dict(state, lr=bad))
        assert other.lr == 0.1 and view["lr"] == 0.03


@pytest.mark.parametrize("kind", [ember.optim.SGD, ember.optim.Adam])
def test_group_guards_and_flat_compatibility(kind):
    p = ember.nn.Parameter([1.0])
    for invalid in (
        [p, p],
        [{"params": p}, {"params": [p]}],
        [{"params": []}],
        [{"params": p, "unknown": 1}],
        [{"params": p}, p],
        [p, {"params": p}],
    ):
        with pytest.raises((ValueError, TypeError)):
            kind(invalid, lr=0.1)
    opt = kind([p], lr=0.1)
    group = opt.param_groups[0]
    group["lr"] = 0.2
    assert opt.lr == 0.2
    with pytest.raises(KeyError):
        group["params"] = ()
    for invalid in (-1, float("nan"), float("inf"), 1e40):
        with pytest.raises(ValueError):
            group["lr"] = invalid
        with pytest.raises(ValueError):
            opt.lr = invalid
        with pytest.raises(ValueError):
            kind([{"params": p, "lr": invalid}], lr=0.1)
        assert group["lr"] == opt.lr == 0.2
    state = opt.state_dict()
    assert state["version"] == 3 and state["lr"].shape == (1,)
    assert state["group_sizes"].tolist() == [1]
