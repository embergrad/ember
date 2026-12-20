"""State copies, validation and exact resume on fresh optimizers."""

import numpy as np
import pytest

import ember


def _same(before, after):
    assert set(before) == set(after)
    for k in before:
        np.testing.assert_array_equal(before[k], after[k], strict=True)


def _step(p, opt, scale):
    tape = ember.autograd.Tape()
    opt.zero_grad()
    (tape.param(p) * scale).sum().backward()
    opt.step()


@pytest.mark.parametrize("kind", [ember.optim.Adam, ember.optim.SGD])
def test_optimizer_resume(tmp_path, kind):
    p = ember.nn.Parameter([1.0, -2.0])
    opts = {"betas": (0.85, 0.99), "eps": 1e-6} if kind is ember.optim.Adam else {}
    first = kind(iter([p]), lr=0.1, **opts)
    _step(p, first, 3.0)
    first.lr = 0.02
    state = first.state_dict()
    path = tmp_path / "optimizer.npz"
    np.savez(path, **state)
    q = ember.nn.Parameter(p.numpy())
    second = kind([q], lr=0.5)
    with np.load(path, allow_pickle=False) as archive:
        second.load_state_dict(archive)
    assert second.lr == first.lr
    _same(state, second.state_dict())
    for g in (-2.0, 0.3, 0.0):
        _step(p, first, g)
        _step(q, second, g)
        np.testing.assert_array_equal(q.numpy(), p.numpy())
        _same(first.state_dict(), second.state_dict())
    with np.load(path, allow_pickle=False) as archive:
        _same(state, archive)


def test_adam_rejects_malformed_without_writes():
    p = ember.nn.Parameter([1.0, 2.0])
    opt = ember.optim.Adam([p])
    _step(p, opt, 3.0)
    original = opt.state_dict()
    candidate = dict(original, lr=np.array([0.5]))
    for k, bad in [
        ("exp_avg_sq.0", np.array([3, -1], np.float32)),
        ("exp_avg.0", np.full(2, np.nan, np.float32)),
        ("exp_avg.0", np.zeros(2, np.float64)),
        ("shape.0", np.array([3], np.int64)),
        ("step.0", np.array(2**53, np.int64)),
        ("step.0", np.array(-1, np.int64)),
        ("betas", np.array([[1.0, 0.999]])),
        ("eps", np.array([0.0])),
        ("kind", np.array(0, np.int64)),
        ("extra", np.array(0)),
    ]:
        with pytest.raises(ValueError):
            opt.load_state_dict({**candidate, k: bad})
        _same(original, opt.state_dict())
    candidate.pop("exp_avg_sq.0")
    with pytest.raises(ValueError):
        opt.load_state_dict(candidate)
    _same(original, opt.state_dict())


def test_sgd_steps_stay_zero():
    # Version 3 has a step for each parameter of every kind. SGD counts
    # steps only in groups with momentum, so they stay 0 here.
    p, q = ember.nn.Parameter([1.0, 2.0]), ember.nn.Parameter([3.0])
    opt = ember.optim.SGD([{"params": p}, {"params": q, "lr": 0.2}], lr=0.1)
    _step(p, opt, 3.0)
    state = opt.state_dict()
    assert int(state["kind"]) == 0
    assert set(state) == {
        "version",
        "kind",
        "group_sizes",
        "lr",
        "momentum",
        "dampening",
        "weight_decay",
        "nesterov",
        "shape.0",
        "shape.1",
        "step.0",
        "step.1",
    }
    assert state["step.0"].dtype == np.int64 and int(state["step.0"]) == 0
    for bad in (
        {"step.1": np.array(1, np.int64)},
        {"exp_avg.0": np.zeros(2, np.float32)},
    ):
        with pytest.raises(ValueError):
            opt.load_state_dict({**state, **bad})
    with pytest.raises(ValueError):
        opt.load_state_dict({k: v for k, v in state.items() if k != "step.0"})
    _same(state, opt.state_dict())


@pytest.mark.parametrize("kind", [ember.optim.Adam, ember.optim.SGD])
def test_optimizer_order_and_lr_validation(kind):
    p = ember.nn.Parameter([1.0, 2.0])
    q = ember.nn.Parameter([[1.0], [2.0]])
    opt = kind([p, q], lr=0.25)
    original = opt.state_dict()
    reversed_state = kind([q, p], lr=1.0).state_dict()
    with pytest.raises(ValueError):
        opt.load_state_dict(reversed_state)
    for lr in (-1.0, np.inf, np.nan, 1e40):
        with pytest.raises(ValueError):
            opt.load_state_dict(dict(original, lr=np.array([lr])))
        _same(original, opt.state_dict())


@pytest.mark.skipif(ember.gpu_count() == 0, reason="requires a GPU")
def test_replay_count_and_resume():
    def capture(p, opt):
        tape = ember.autograd.Tape()

        def step():
            opt.zero_grad()
            tape.backward((tape.param(p) * 2.0).sum())
            opt.step()
            tape.reset()

        return ember.capture(step)

    p = ember.nn.Parameter([1.0], device="gpu")
    opt = ember.optim.Adam([p], lr=0.01)
    first = capture(p, opt)
    assert int(opt.state_dict()["step.0"]) == 0
    for _ in range(5):
        first.replay()
    state = opt.state_dict()
    assert int(state["step.0"]) == 5
    q = ember.nn.Parameter(p.numpy(), device="gpu")
    second = ember.optim.Adam([q])
    second.load_state_dict(state)
    replay = capture(q, second)
    for _ in range(3):
        first.replay()
        replay.replay()
    np.testing.assert_array_equal(q.numpy(), p.numpy())
    _same(opt.state_dict(), second.state_dict())
    assert int(second.state_dict()["step.0"]) == 8


ADAM_KEYS = ("lr", "betas", "eps", "weight_decay", "decoupled_weight_decay")


def test_adamw_settings_and_loads_as_torch():
    # AdamW takes no decoupled_weight_decay argument and defaults to
    # weight_decay=0.01. A group may turn decoupling off, but a loaded
    # state turns it on in every group, while Adam keeps the state's flags.
    torch = pytest.importorskip("torch")

    def pair(kind, flags=(None, None), **options):
        ours = [ember.nn.Parameter([1.0, -2.0]), ember.nn.Parameter([0.5, 3.0])]
        theirs = [torch.nn.Parameter(torch.tensor(p.numpy())) for p in ours]

        def groups(params):
            return [
                {"params": [p], **({} if f is None else {"decoupled_weight_decay": f})}
                for p, f in zip(params, flags)
            ]

        opt = getattr(ember.optim, kind)(groups(ours), **options)
        return ours, opt, theirs, getattr(torch.optim, kind)(groups(theirs), **options)

    def step(ours, opt, theirs, ref):
        tape = ember.autograd.Tape()
        opt.zero_grad()
        (
            (tape.param(ours[0]) * 3.0).sum() + (tape.param(ours[1]) * -1.0).sum()
        ).backward()
        opt.step()
        for r, scale in zip(theirs, (3.0, -1.0)):
            r.grad = torch.full_like(r, scale)
        ref.step()
        for p, r in zip(ours, theirs):
            np.testing.assert_allclose(p.numpy(), r.detach().numpy(), atol=2e-6)

    def settings(opt):
        return [{k: g[k] for k in ADAM_KEYS} for g in opt.param_groups]

    for kind in (ember.optim.AdamW, torch.optim.AdamW):
        with pytest.raises(TypeError):
            kind([ember.nn.Parameter([1.0])], decoupled_weight_decay=True)
    *_, opt, _, ref = pair("AdamW")
    assert settings(opt) == settings(ref)
    assert settings(opt)[0] == {
        "lr": 1e-3,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.01,
        "decoupled_weight_decay": True,
    }
    adam = pair("Adam", (None, True), lr=0.01, weight_decay=0.1)
    adamw = pair("AdamW", (False, None), lr=0.02)
    assert [g["decoupled_weight_decay"] for g in adam[1].param_groups] == [False, True]
    assert [g["decoupled_weight_decay"] for g in adamw[1].param_groups] == [False, True]
    step(*adam)
    step(*adamw)
    loaded = pair("AdamW", (False, False))
    loaded[1].load_state_dict(adam[1].state_dict())
    loaded[3].load_state_dict(adam[3].state_dict())
    assert settings(loaded[1]) == settings(loaded[3])
    assert all(g["decoupled_weight_decay"] for g in loaded[1].param_groups)
    assert loaded[1].state_dict()["decoupled_weight_decay"].all()
    step(*loaded)
    kept = pair("Adam")
    kept[1].load_state_dict(adamw[1].state_dict())
    kept[3].load_state_dict(adamw[3].state_dict())
    assert settings(kept[1]) == settings(kept[3]) == settings(adamw[1])
    step(*kept)
