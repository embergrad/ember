"""Adagrad against torch.optim.Adagrad, bitwise.

Ember rounds Adagrad as torch does on the CPU, with a correctly rounded
float32 square root, on every device. With torch running that square root
(`ieee_sqrt`), parameters, sums and steps equal torch's bit for bit after
every step.
"""

from contextlib import contextmanager

import numpy as np
import pytest

import ember
from test_optimizer_parity import DEVICES, GPU, SHAPES, Kind, Pair

torch = pytest.importorskip("torch")

ADAGRAD = Kind(
    ember.optim.Adagrad,
    torch.optim.Adagrad,
    ("step", "sum"),
    ("lr", "lr_decay", "weight_decay", "eps", "initial_accumulator_value"),
)
REPLAYS = pytest.mark.parametrize(
    "device, replay",
    [
        ("cpu", False),
        pytest.param("gpu", False, marks=GPU.marks),
        pytest.param("gpu", True, marks=GPU.marks),
    ],
    ids=["cpu", "gpu", "replay"],
)


@contextmanager
def ieee_sqrt():
    """torch with a correctly rounded float32 Tensor.sqrt.

    torch 2.15's CPU float32 sqrt is not correctly rounded: it is one
    float32 step off in some inputs. Ember rounds it correctly, as IEEE 754
    and the CUDA sqrt.rn do.
    """
    original = torch.Tensor.sqrt
    torch.Tensor.sqrt = lambda self: torch.from_numpy(np.sqrt(self.numpy()))
    try:
        yield
    finally:
        torch.Tensor.sqrt = original


def assert_same_bits(actual, desired, message):
    actual = np.ascontiguousarray(actual, np.float32)
    desired = np.ascontiguousarray(np.broadcast_to(desired, actual.shape), np.float32)
    bad = np.flatnonzero(actual.view(np.uint32) != desired.view(np.uint32))
    assert not bad.size, (
        f"{message} at {bad[:5]} of {actual.size}: {actual.flat[bad[:5]]} "
        f"(actual), {desired.flat[bad[:5]]} (desired)"
    )


class ExactPair(Pair):
    """A `Pair` of Adagrad optimizers whose torch reference uses
    `ieee_sqrt`, compared bitwise after every step, besides the checks of
    `Pair`."""

    def __init__(self, device, groups, *, exact=True, **options):
        super().__init__(ADAGRAD, device, groups, **options)
        self.exact = exact
        if exact:
            step = self.torch_opt.step

            def ieee_step():
                with ieee_sqrt():
                    step()

            self.torch_opt.step = ieee_step

    def check(self):
        super().check()
        if not self.exact:
            return
        state = self.opt.state_dict()
        for i, (p, r) in enumerate(zip(self.params, self.ref)):
            expected = self.torch_opt.state[r]
            assert_same_bits(p.numpy(), r.detach().numpy(), f"param {i}")
            assert_same_bits(state[f"sum.{i}"], expected["sum"].numpy(), f"sum {i}")
            assert int(state[f"step.{i}"]) == int(expected["step"]), f"step {i}"


GROUPS = [
    (2, {"lr": 0.05, "lr_decay": 0.1, "eps": 1e-6, "weight_decay": 0.05}),
    (1, {"lr": 0.002, "lr_decay": 0.0, "eps": 1e-4, "weight_decay": 0.1}),
]


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_groups(device):
    pair = ExactPair(device, GROUPS)
    for _ in range(12):
        pair.step()
    state = pair.opt.state_dict()
    assert int(state["kind"]) == 3
    assert state["lr_decay"].tolist() == [0.1, 0.0]
    assert set(state) == {
        "version",
        "kind",
        "group_sizes",
        "lr",
        "lr_decay",
        "weight_decay",
        "eps",
        "initial_accumulator_value",
        *(f"{k}.{i}" for k in ("shape", "step", "sum") for i in range(3)),
    }


ROUNDING = {
    "defaults": {},
    # 0.1 is not a float32: every step's rate comes from the double, as in
    # torch, and lr / (1 + (t - 1) * lr_decay) is rounded once.
    "decay": {"lr": 0.1, "lr_decay": 0.1},
    "slow_decay": {"lr": 0.03, "lr_decay": 1e-3},
    "weight_decay": {"lr": 0.07, "lr_decay": 0.01, "weight_decay": 0.07},
    "initial_sum": {"initial_accumulator_value": 0.1, "eps": 0.0},
    "large_eps": {"lr": 0.3, "eps": 0.5, "lr_decay": 0.3},
}


@pytest.mark.parametrize("case", ROUNDING)
@REPLAYS
def test_adagrad_rounds_as_torch(case, device, replay):
    # 300 steps of the same gradients, bitwise equal to torch after each.
    shapes = [(4099,), (7, 5)]
    pair = ExactPair(device, [(2, {})], shapes=shapes, **ROUNDING[case])
    grads = [
        (pair.rng.standard_normal(s) * 10.0 ** pair.rng.integers(-3, 3, s)).astype(
            np.float32
        )
        for s in shapes
    ]
    graph = pair.capture() if replay else None
    for _ in range(300):
        pair.step(graph=graph, grads=grads)


@REPLAYS
def test_adagrad_long_run(device, replay):
    # 2000 steps of fresh gradients with lr_decay and weight decay, in two
    # groups: the rates of late steps and the sums of many terms still
    # match bitwise.
    groups = [
        (1, {"lr": 0.1, "lr_decay": 0.01, "weight_decay": 0.01}),
        (1, {"lr": 0.02, "lr_decay": 0.3, "eps": 1e-8}),
    ]
    pair = ExactPair(device, groups, shapes=[(257,), (3, 5)])
    graph = pair.capture() if replay else None
    for _ in range(2000):
        pair.step(graph=graph)
    state = pair.opt.state_dict()
    assert [int(state[f"step.{i}"]) for i in range(2)] == [2000, 2000]


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_against_torch_sqrt(device):
    # Against torch's own sqrt: the sums and steps still match bitwise
    # (without weight decay they do not depend on the parameters), the
    # parameters to within its sqrt's rounding.
    pair = ExactPair(device, [(3, {})], exact=False, lr=0.05, lr_decay=0.1)
    for _ in range(12):
        pair.step()
        state = pair.opt.state_dict()
        for i, r in enumerate(pair.ref):
            assert_same_bits(
                state[f"sum.{i}"], pair.torch_opt.state[r]["sum"].numpy(), f"sum {i}"
            )


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_missing_gradients(device):
    # The second parameter misses the first two steps and every third one
    # after, the third gets a gradient once: each counts its own steps, so
    # its lr_decay starts with its first gradient.
    pair = ExactPair(device, GROUPS)
    for step in range(12):
        active = [0] if step < 2 or step % 3 == 0 else [0, 1]
        pair.step(active + ([2] if step == 5 else []))
    state = pair.opt.state_dict()
    assert [int(state[f"step.{i}"]) for i in range(3)] == [12, 7, 1]


CHANGING = [
    (2, {"lr_decay": 0.2, "weight_decay": 0.1}),
    (1, {"eps": 1e-3}),
    (1, {"lr": 0.03}),
]


def _changes(pair, step):
    """Change one setting at some steps; whether this step changed one."""
    changes = {
        1: (0, "lr", 0.03),
        2: (1, "lr_decay", 0.5),
        3: (0, "eps", 1e-3),
        4: (2, "weight_decay", 0.2),
        5: (0, "lr_decay", 0.0),
        6: (1, "weight_decay", 0.05),
        8: (0, "weight_decay", 0.0),
        9: (2, "lr_decay", 0.7),
        10: (1, "eps", 0.1),
        11: (2, "lr", 0.0),
    }
    if step in changes:
        pair.set(*changes[step])
    return step in changes


def _missing(pair, graph=None):
    """A step in which the third parameter, alone in its group, gets no
    gradient: it and its state stay as they are."""
    before = pair.opt.state_dict()
    value = pair.params[2].numpy()
    pair.step([0, 1, 3], graph=graph)
    np.testing.assert_array_equal(pair.params[2].numpy(), value)
    after = pair.opt.state_dict()
    for key in ("step.2", "sum.2"):
        np.testing.assert_array_equal(after[key], before[key], strict=True)


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_changed_settings(device):
    # After each change, a step with every parameter applies every group's
    # settings, also those of the third parameter's group.
    pair = ExactPair(device, CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    changed = 0
    for step in range(12):
        if _changes(pair, step):
            pair.step()
            changed += 1
        _missing(pair)
    state = pair.opt.state_dict()
    assert state["step.2"] == changed and state["step.3"] == 12 + changed


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_adagrad_replay_with_changed_settings():
    # The third parameter gets no gradient in one capture. A second capture
    # gives every parameter a gradient and is replayed after each change,
    # without recapture, so that the changed settings of every group apply.
    pair = ExactPair("gpu", CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    partial = pair.capture([0, 1, 3])
    full = pair.capture()
    _missing(pair, graph=partial)
    state = pair.opt.state_dict()
    assert state["step.2"] == 0 and not state["sum.2"].any()
    changed = 0
    for step in range(12):
        if _changes(pair, step):
            pair.step(graph=full)
            changed += 1
        _missing(pair, graph=partial)
    state = pair.opt.state_dict()
    assert state["step.2"] == changed and state["step.3"] == 13 + changed
    # The optimizer's lr applies to every group on the next replay too.
    pair.opt.lr = 0.004
    for group in pair.torch_opt.param_groups:
        group["lr"] = 0.004
    pair.step(graph=full)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_clipping(device, replay):
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    # The clipped gradients differ from torch's in rounding, so this
    # compares within the tolerance of the other kinds.
    groups = [(1, {"lr_decay": 0.1}), (2, {"eps": 1e-4, "weight_decay": 0.1})]
    pair = ExactPair(device, groups, exact=False, lr=0.01)
    pair.clip = 5.0
    graph = pair.capture() if replay else None
    for _ in range(12):
        pair.step(graph=graph)


@pytest.mark.parametrize("saved", [0, 6])
@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_resume_matches_uninterrupted(device, saved):
    groups = [
        (1, {"lr_decay": 0.1, "initial_accumulator_value": 0.5}),
        (2, {"weight_decay": 0.1, "eps": 1e-4, "initial_accumulator_value": 0.5}),
    ]

    def active(step):
        return [0, 1] if step < 6 else None

    whole, resumed = (
        ExactPair(device, groups, lr=0.1, initial_accumulator_value=0.5)
        for _ in range(2)
    )
    for step in range(saved):
        whole.step(active(step))
        resumed.step(active(step))
    state = resumed.opt.state_dict()
    assert state["step.2"] == 0
    np.testing.assert_array_equal(state["sum.2"], np.full((3,), 0.5, np.float32))
    # A fresh optimizer with other settings takes the saved settings, steps
    # and sums, and continues exactly.
    params = [ember.nn.Parameter(p.numpy(), device=device) for p in resumed.params]
    plain = ember.optim.Adagrad(
        [{"params": params[:1]}, {"params": params[1:]}], lr=1.0, lr_decay=0.9
    )
    with pytest.raises(ValueError):
        ember.optim.Adagrad(params, lr=1.0).load_state_dict(state)
    plain.load_state_dict(state)
    assert plain.param_groups[1]["eps"] == 1e-4
    assert plain.param_groups[0]["initial_accumulator_value"] == 0.5
    resumed.params, resumed.opt = params, plain
    resumed.check()
    with pytest.raises(ValueError):
        plain.param_groups[0]["initial_accumulator_value"] = 0.0
    for step in range(saved, 12):
        whole.step(active(step))
        resumed.step(active(step))
        expected = whole.opt.state_dict()
        actual = resumed.opt.state_dict()
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            np.testing.assert_array_equal(value, actual[key], strict=True)


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_checkpoint(device, tmp_path):
    def build():
        ember.seed(5)
        model = ember.nn.Sequential(ember.nn.Linear(3, 3), ember.nn.Linear(3, 2))
        model.to(device)
        model[0].bias.requires_grad_(False)
        params = list(model.parameters())
        opt = ember.optim.Adagrad(
            [
                {"params": params[:2], "lr_decay": 0.1},
                {"params": params[2:], "initial_accumulator_value": 0.1},
            ],
            lr=0.1,
            weight_decay=0.01,
        )
        return model, opt

    def update(model, opt):
        tape = ember.autograd.Tape()
        x = np.linspace(-1, 1, 9, dtype=np.float32).reshape(3, 3)
        y = model(tape.input(ember.Tensor(x, device=device)))
        tape.backward(ember.nn.functional.mse_loss(y, np.ones((3, 2), np.float32)))
        opt.step()
        opt.zero_grad()
        tape.reset()

    model, opt = build()
    for _ in range(2):
        update(model, opt)
    path = tmp_path / "run.npz"
    ember.checkpoint.save(path, model, opt, step=2)
    saved = opt.state_dict()
    assert int(saved["kind"]) == 3
    assert [int(saved[f"step.{i}"]) for i in range(4)] == [2, 0, 2, 2]
    new, resumed = build()
    assert ember.checkpoint.load(path, new, resumed) == 2
    with pytest.raises((TypeError, ValueError)):
        ember.checkpoint.load(path, build()[0], ember.optim.RMSprop(new.parameters()))
    for _ in range(3):
        update(model, opt)
        update(new, resumed)
    for key, value in model.state_dict(named=True).items():
        np.testing.assert_array_equal(new.state_dict(named=True)[key], value)
    for key, value in opt.state_dict().items():
        np.testing.assert_array_equal(resumed.state_dict()[key], value)


@pytest.mark.parametrize("device", DEVICES)
def test_adagrad_initial_accumulator_until_the_first_step(device):
    # torch fills every sum with the optimizer's initial_accumulator_value
    # and ignores the groups'. Ember fills each group's sums with its own,
    # which can change until the first step and is fixed after it. The
    # torch reference gets the same sums by hand.
    pair = ExactPair(device, [(2, {}), (1, {})], lr=0.05)
    pair.set(0, "initial_accumulator_value", 0.3)
    pair.set(1, "initial_accumulator_value", 2.0)
    pair.set(1, "initial_accumulator_value", 0.7)
    for p, value in zip(pair.ref, (0.3, 0.3, 0.7)):
        pair.torch_opt.state[p]["sum"].fill_(value)
    state = pair.opt.state_dict()
    for i, value in enumerate((0.3, 0.3, 0.7)):
        np.testing.assert_array_equal(state[f"sum.{i}"], np.float32(value))
    assert state["initial_accumulator_value"].tolist() == [0.3, 0.7]
    pair.check()
    for _ in range(3):
        pair.step()
    before = pair.opt.state_dict()
    with pytest.raises(ValueError):
        pair.opt.param_groups[0]["initial_accumulator_value"] = 0.0
    pair.opt.param_groups[0]["initial_accumulator_value"] = 0.3
    after = pair.opt.state_dict()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value, strict=True)
    pair.step()
    if device == "gpu":
        fresh = ExactPair(device, [(3, {})])
        fresh.capture()
        with pytest.raises(ValueError):
            fresh.opt.param_groups[0]["initial_accumulator_value"] = 1.0


def test_adagrad_validation_leaves_state_unchanged():
    p, q = ember.nn.Parameter([1.0, 2.0]), ember.nn.Parameter([3.0])
    for spec in [
        {"lr_decay": -0.1},
        {"lr_decay": np.nan},
        {"lr_decay": np.inf},
        {"eps": -1e-8},
        {"eps": np.inf},
        {"weight_decay": -1.0},
        {"weight_decay": np.nan},
        {"weight_decay": 1e-50},
        {"initial_accumulator_value": -0.1},
        {"initial_accumulator_value": np.inf},
        {"lr": -1.0},
        {"momentum": 0.9},
        {"betas": (0.9, 0.99)},
    ]:
        with pytest.raises(ValueError):
            ember.optim.Adagrad([{"params": p, **spec}], lr=0.1)
    opt = ember.optim.Adagrad(
        [{"params": p, "lr_decay": 0.1}, {"params": q}],
        lr=0.1,
        weight_decay=0.01,
        initial_accumulator_value=0.2,
    )
    tape = ember.autograd.Tape()
    (tape.param(p) * 2.0 + tape.param(q) * 3.0).sum().backward()
    opt.step()
    before = opt.state_dict()
    values = (p.numpy(), q.numpy())
    first, second = opt.param_groups
    for group, key, bad, error in [
        (first, "initial_accumulator_value", 0.0, ValueError),
        (first, "lr_decay", -1.0, ValueError),
        (first, "lr_decay", np.nan, ValueError),
        (first, "eps", -1.0, ValueError),
        (first, "weight_decay", np.inf, ValueError),
        (second, "weight_decay", 1e-50, ValueError),
        (second, "params", (), KeyError),
        (second, "momentum", 0.9, KeyError),
        (second, "lr", -1.0, ValueError),
    ]:
        with pytest.raises(error):
            group[key] = bad
    legacy = {k: v for k, v in before.items() if k.startswith("shape.")}
    for bad in [
        {"sum.0": np.array([-1.0, 0], np.float32)},
        {"sum.1": np.array([np.nan], np.float32)},
        {"sum.0": np.array([np.inf, 0], np.float32)},
        {"sum.0": np.zeros(2, np.float64)},
        {"sum.0": np.zeros(3, np.float32)},
        {"step.1": np.array(-1, np.int64)},
        {"lr_decay": np.array([0.1, -1.0])},
        {"lr_decay": np.array([0.1, np.nan])},
        {"eps": np.array([1e-10, -1.0])},
        {"weight_decay": np.array([0.01, np.inf])},
        {"initial_accumulator_value": np.array([0.2, -0.2])},
        {"initial_accumulator_value": np.array([0.2, 0.2], np.float32)},
        {"lr": np.array([0.1])},
        {"momentum_buffer.0": np.zeros(2, np.float32)},
    ]:
        with pytest.raises(ValueError):
            opt.load_state_dict(dict(before, **bad))
    for name in ("sum.1", "lr_decay", "initial_accumulator_value"):
        missing = dict(before)
        del missing[name]
        with pytest.raises(ValueError):
            opt.load_state_dict(missing)
    # Adagrad states have version 3 only.
    for version in (1, 2):
        old = {
            "version": np.array(version, np.int64),
            "kind": np.array(3, np.int64),
            "lr": np.array([0.1, 0.1]) if version == 2 else np.array(0.1),
            **({"group_sizes": before["group_sizes"]} if version == 2 else {}),
            **legacy,
        }
        with pytest.raises(ValueError):
            opt.load_state_dict(old)
    after = opt.state_dict()
    assert after.keys() == before.keys()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value, strict=True)
    for param, value in zip((p, q), values):
        np.testing.assert_array_equal(param.numpy(), value)
    assert dict(first, params=None) == {
        "params": None,
        "lr": 0.1,
        "lr_decay": 0.1,
        "weight_decay": 0.01,
        "eps": 1e-10,
        "initial_accumulator_value": 0.2,
    }
    opt.step()


@pytest.mark.skipif(
    not (ember.gpu_count() and torch.cuda.is_available()), reason="GPU and CUDA torch"
)
def test_adagrad_matches_torch_cuda():
    # torch on CUDA rounds Adagrad as on the CPU, with a correctly rounded
    # sqrt, so Ember on the GPU matches it bitwise with torch's own sqrt.
    rng = np.random.default_rng(3)
    shapes = [(4099,), (7, 5)]
    values = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    groups = [
        {"lr": 0.1, "lr_decay": 0.1, "weight_decay": 0.07},
        {"lr": 0.03, "eps": 1e-6},
    ]
    ref = [torch.nn.Parameter(torch.from_numpy(v.copy()).cuda()) for v in values]
    params = [ember.nn.Parameter(v, device="gpu") for v in values]
    torch_opt = torch.optim.Adagrad(
        [{"params": [r], **g} for r, g in zip(ref, groups)],
        initial_accumulator_value=0.1,
    )
    opt = ember.optim.Adagrad(
        [{"params": [p], **g} for p, g in zip(params, groups)],
        initial_accumulator_value=0.1,
    )
    grads = [ember.Tensor.zeros(s, device="gpu") for s in shapes]
    tape = ember.autograd.Tape()
    for _ in range(300):
        loss = None
        for i, s in enumerate(shapes):
            g = (rng.standard_normal(s) * 10.0 ** rng.integers(-3, 3, s)).astype(
                np.float32
            )
            ref[i].grad = torch.from_numpy(g).cuda()
            grads[i].copy_from(g)
            term = (tape.param(params[i]) * tape.input(grads[i])).sum()
            loss = term if loss is None else loss + term
        tape.backward(loss)
        torch_opt.step()
        opt.step()
        opt.zero_grad()
        tape.reset()
        state = opt.state_dict()
        for i, r in enumerate(ref):
            assert_same_bits(params[i].numpy(), r.detach().cpu().numpy(), f"param {i}")
            assert_same_bits(
                state[f"sum.{i}"], torch_opt.state[r]["sum"].cpu().numpy(), f"sum {i}"
            )
