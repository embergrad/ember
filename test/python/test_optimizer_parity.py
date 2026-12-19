"""Parameters, optimizer state and group settings against torch.optim.

A `Pair` steps an Ember optimizer and its torch.optim reference (CPU,
float32) on the same seeded gradients and compares them after every step.
New optimizers add a `Kind` and cases.
"""

from dataclasses import dataclass

import numpy as np
import pytest

import ember

torch = pytest.importorskip("torch")

GPU = pytest.param("gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU"))
DEVICES = ["cpu", GPU]
# Float32 updates differ from torch by a few rounding steps (fused
# multiply-adds, the order of the bias corrections, settings stored in
# float32). exp_avg_sq holds squared gradients of up to about 10, where one
# float32 step is 1e-6, hence the relative tolerance next to the absolute
# one of the existing comparisons.
TOLERANCE = dict(rtol=1e-5, atol=2e-6)
SHAPES = [(65539,), (7, 5), (3,)]


@dataclass(frozen=True)
class Kind:
    """An Ember optimizer, its torch reference and the state to compare."""

    ember: type
    torch: type
    state: tuple = ()
    """Per-parameter buffers, named as in torch's state[p]."""
    settings: tuple = ("lr",)
    """Group settings, named as in torch's param_groups."""
    defaults: tuple = ()
    """Ember arguments the torch reference needs explicitly."""


SGD = Kind(ember.optim.SGD, torch.optim.SGD)
ADAM_SETTINGS = ("lr", "betas", "eps", "weight_decay", "decoupled_weight_decay")
ADAM = Kind(
    ember.optim.Adam,
    torch.optim.Adam,
    ("step", "exp_avg", "exp_avg_sq"),
    ADAM_SETTINGS,
)
ADAMW = Kind(
    ember.optim.Adam,
    torch.optim.AdamW,
    ("step", "exp_avg", "exp_avg_sq"),
    ADAM_SETTINGS,
    (("decoupled_weight_decay", True),),
)


class Pair:
    """An Ember optimizer and its torch reference on identical parameters.

    `groups` is a list of (size, settings) for consecutive parameters.
    """

    def __init__(self, kind, device, groups, shapes=SHAPES, seed=0, **options):
        self.kind, self.device = kind, device
        self.groups = groups
        self.rng = np.random.default_rng(seed)
        values = [self.rng.standard_normal(s).astype(np.float32) for s in shapes]
        self.ref = [torch.nn.Parameter(torch.from_numpy(v.copy())) for v in values]
        self.torch_opt = kind.torch(self._specs(self.ref), **options)
        self.grads = [ember.Tensor.zeros(s, device=device) for s in shapes]
        self.tape = ember.autograd.Tape()
        self.params, self.opt = self.build(values, **options, **dict(kind.defaults))

    def _specs(self, params):
        specs, first = [], 0
        for size, settings in self.groups:
            specs.append({"params": params[first : first + size], **settings})
            first += size
        return specs

    def build(self, values, **options):
        """Fresh Ember parameters with these values, and their optimizer."""
        params = [ember.nn.Parameter(v, device=self.device) for v in values]
        return params, self.kind.ember(self._specs(params), **options)

    def resume(self, **options):
        """Continue on a fresh optimizer loaded from a state dict."""
        state = self.opt.state_dict()
        options = {**dict(self.kind.defaults), **options}
        self.params, self.opt = self.build([p.numpy() for p in self.params], **options)
        self.opt.load_state_dict(state)

    def _ember_step(self, active):
        self.opt.zero_grad()
        loss = None
        for i in active:
            term = (
                self.tape.param(self.params[i]) * self.tape.input(self.grads[i])
            ).sum()
            loss = term if loss is None else loss + term
        self.tape.backward(loss)
        self.opt.step()
        self.tape.reset()

    def capture(self, active=None):
        """A graph of one Ember step in which only `active` get gradients."""
        active = range(len(self.params)) if active is None else active
        return ember.capture(lambda: self._ember_step(active))

    def set(self, group, key, value):
        """Change a group setting on both sides."""
        self.opt.param_groups[group][key] = value
        self.torch_opt.param_groups[group][key] = value

    def step(self, active=None, graph=None):
        """One step on both sides with fresh gradients for `active`."""
        active = range(len(self.params)) if active is None else list(active)
        for i, p in enumerate(self.ref):
            p.grad = None
            if i in active:
                g = self.rng.standard_normal(p.shape).astype(np.float32)
                self.grads[i].copy_from(g)
                p.grad = torch.from_numpy(g)
        self.torch_opt.step()
        if graph is None:
            self._ember_step(active)
        else:
            graph.replay()
        self.check()

    def check(self):
        state = self.opt.state_dict()
        for i, (p, r) in enumerate(zip(self.params, self.ref)):
            expected = self.torch_opt.state[r]
            np.testing.assert_allclose(
                p.numpy(), r.detach().numpy(), err_msg=f"param {i}", **TOLERANCE
            )
            for key in self.kind.state:
                actual = state[f"{key}.{i}"]
                if key == "step":
                    assert int(actual) == int(expected.get("step", 0)), f"step {i}"
                    continue
                reference = expected.get(key)
                reference = 0 if reference is None else reference.numpy()
                np.testing.assert_allclose(
                    actual,
                    np.broadcast_to(reference, actual.shape),
                    err_msg=f"{key} {i}",
                    **TOLERANCE,
                )
            if not self.kind.state:
                assert not any(x is not None for x in self.torch_opt.state[r].values())
        for g, (ours, ref) in enumerate(
            zip(self.opt.param_groups, self.torch_opt.param_groups)
        ):
            assert list(ours) == ["params", *self.kind.settings]
            for key in self.kind.settings:
                assert ours[key] == ref[key], (g, key)
        np.testing.assert_array_equal(
            state["lr"], [g["lr"] for g in self.torch_opt.param_groups]
        )
        if "betas" in self.kind.settings:
            for key in ("betas", "eps", "weight_decay", "decoupled_weight_decay"):
                np.testing.assert_array_equal(
                    state[key], [g[key] for g in self.torch_opt.param_groups]
                )


TWO_GROUPS = [
    (2, {"lr": 0.01, "betas": (0.8, 0.99), "eps": 1e-6, "weight_decay": 0.05}),
    (1, {"lr": 0.002, "betas": (0.95, 0.9), "eps": 1e-4, "weight_decay": 0.1}),
]


@pytest.mark.parametrize("device", DEVICES)
def test_adam_groups(device):
    pair = Pair(ADAM, device, TWO_GROUPS)
    for _ in range(12):
        pair.step()


@pytest.mark.parametrize("decoupled", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_adam_weight_decay(device, decoupled):
    groups = [(1, {"weight_decay": 0.3}), (2, {"lr": 0.05})]
    pair = Pair(
        ADAM,
        device,
        groups,
        lr=0.02,
        weight_decay=0.1,
        decoupled_weight_decay=decoupled,
    )
    for _ in range(12):
        pair.step()


@pytest.mark.parametrize("device", DEVICES)
def test_adamw(device):
    pair = Pair(
        ADAMW,
        device,
        [(2, {}), (1, {"weight_decay": 0.2, "lr": 0.03})],
        lr=0.01,
        weight_decay=0.05,
    )
    for _ in range(12):
        pair.step()
    assert pair.opt.param_groups[0]["decoupled_weight_decay"] is True


@pytest.mark.parametrize("kind", [ADAM, ADAMW, SGD], ids=["adam", "adamw", "sgd"])
@pytest.mark.parametrize("device", DEVICES)
def test_missing_gradients(kind, device):
    # The second parameter gets a gradient on every third step only, the
    # third never: Adam's bias correction counts each parameter's own steps.
    groups = [(1, {"lr": 0.01}), (2, {"lr": 0.02})]
    options = {} if kind is SGD else {"weight_decay": 0.1}
    pair = Pair(kind, device, groups, lr=0.01, **options)
    for step in range(12):
        pair.step([0, 1] if step % 3 == 2 else [0])
    if kind is not SGD:
        state = pair.opt.state_dict()
        assert [int(state[f"step.{i}"]) for i in range(3)] == [12, 4, 0]


@pytest.mark.parametrize("device", DEVICES)
def test_adam_counts_beyond_one_chunk(device):
    # The GPU counts up to 1024 parameters per launch, one mask bit each.
    groups = [(700, {"lr": 0.01}), (600, {"lr": 0.02, "betas": (0.8, 0.9)})]
    pair = Pair(ADAM, device, groups, shapes=[(2,)] * 1300)
    for step in range(3):
        pair.step([i for i in range(1300) if i % 3 != step])
    state = pair.opt.state_dict()
    assert {int(state[f"step.{i}"]) for i in range(1300)} == {2}


@pytest.mark.parametrize("count", [17, 18])
@pytest.mark.parametrize("device", DEVICES)
def test_adam_counts_with_many_groups(device, count):
    # The GPU passes up to 16 group starts per launch by value and reads
    # the groups from memory beyond that.
    groups = [
        (1, {"lr": 0.001 * (k + 1), "betas": (0.5 + 0.02 * k, 0.9 + 0.005 * k)})
        for k in range(count)
    ]
    pair = Pair(ADAM, device, groups, shapes=[(3,)] * count)
    for step in range(4):
        pair.step([i for i in range(count) if (i + step) % 4])


@pytest.mark.parametrize("device", DEVICES)
def test_decoupled_weight_decay_until_the_first_step(device):
    # torch reads the flag at every step. Ember selects the kernel with it,
    # so it can change until the first step and is fixed after it.
    groups = [(2, {"weight_decay": 0.1}), (1, {})]
    pair = Pair(ADAM, device, groups, lr=0.02, weight_decay=0.05)
    pair.set(0, "decoupled_weight_decay", True)
    pair.set(1, "decoupled_weight_decay", True)
    pair.set(1, "decoupled_weight_decay", False)
    for _ in range(3):
        pair.step()
    with pytest.raises(ValueError):
        pair.opt.param_groups[0]["decoupled_weight_decay"] = False
    pair.set(1, "weight_decay", 0.2)
    pair.step()
    # A loaded state and a capture count as the first step too.
    pair.resume()
    with pytest.raises(ValueError):
        pair.opt.param_groups[1]["decoupled_weight_decay"] = True
    pair.step()
    if device == "gpu":
        fresh = Pair(ADAM, device, groups, weight_decay=0.05)
        fresh.capture()
        with pytest.raises(ValueError):
            fresh.opt.param_groups[0]["decoupled_weight_decay"] = True


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
@pytest.mark.parametrize("kind", [ADAM, ADAMW, SGD], ids=["adam", "adamw", "sgd"])
def test_replay_with_changed_settings(kind):
    groups = [(2, {"lr": 0.01}), (1, {"lr": 0.005})]
    options = {} if kind is SGD else {"weight_decay": 0.05}
    pair = Pair(kind, "gpu", groups, lr=0.01, **options)
    graph = pair.capture()
    changes = {
        2: (0, "lr", 0.03),
        4: (1, "betas", (0.7, 0.95)),
        6: (0, "eps", 1e-3),
        8: (1, "weight_decay", 0.0),
        9: (0, "weight_decay", 0.2),
        10: (1, "lr", 0.0),
    }
    for step in range(12):
        group, key, value = changes.get(step, (None, None, None))
        if key is not None and key in kind.settings:
            pair.set(group, key, value)
        pair.step(graph=graph)


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
@pytest.mark.parametrize("kind", [ADAM, SGD], ids=["adam", "sgd"])
def test_replay_without_a_gradient(kind):
    pair = Pair(kind, "gpu", [(3, {})], lr=0.01)
    before = pair.params[1].numpy()
    graph = pair.capture([0, 2])
    for _ in range(6):
        pair.step([0, 2], graph=graph)
    np.testing.assert_array_equal(pair.params[1].numpy(), before)
    if kind is ADAM:
        state = pair.opt.state_dict()
        assert [int(state[f"step.{i}"]) for i in range(3)] == [6, 0, 6]
        assert not state["exp_avg.1"].any() and not state["exp_avg_sq.1"].any()


@pytest.mark.parametrize("kind", [ADAM, ADAMW, SGD], ids=["adam", "adamw", "sgd"])
@pytest.mark.parametrize("device", DEVICES)
def test_resume_matches_uninterrupted(kind, device):
    def pair():
        options = {} if kind is SGD else {"weight_decay": 0.1}
        return Pair(kind, device, [(1, {"lr": 0.03}), (2, {})], lr=0.01, **options)

    def active(step):
        return [0, 1] if step % 2 else [0, 1, 2]

    whole, resumed = pair(), pair()
    for step in range(6):
        whole.step(active(step))
        resumed.step(active(step))
    resumed.resume(lr=1.0)
    resumed.check()
    for step in range(6, 12):
        whole.step(active(step))
        resumed.step(active(step))
        for a, b in zip(whole.params, resumed.params):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
        for key, value in whole.opt.state_dict().items():
            np.testing.assert_array_equal(value, resumed.opt.state_dict()[key])


def _legacy(pair, grouped):
    """The pair's state in the 0.5.2 layout: version 1 or 2."""
    state = pair.opt.state_dict()
    groups = pair.torch_opt.param_groups
    old = {
        "version": np.array(2 if grouped else 1, np.int64),
        "kind": state["kind"],
        "lr": np.array([g["lr"] for g in groups] if grouped else groups[0]["lr"]),
        **({"group_sizes": state["group_sizes"]} if grouped else {}),
        **{k: v for k, v in state.items() if k.startswith("shape.")},
    }
    if "betas" in state:
        b1, b2 = groups[0]["betas"]
        old.update(
            beta1=np.array(b1),
            beta2=np.array(b2),
            eps=np.array(groups[0]["eps"]),
            steps=state["step.0"],
        )
        for i in range(len(pair.params)):
            old[f"m.{i}"] = state[f"exp_avg.{i}"]
            old[f"v.{i}"] = state[f"exp_avg_sq.{i}"]
    return old


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("kind", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("device", DEVICES)
def test_legacy_state_continues(kind, device, grouped):
    settings = {"betas": (0.85, 0.99), "eps": 1e-6} if kind is ADAM else {}
    groups = [(1, {"lr": 0.03}), (2, {})] if grouped else [(3, {})]
    pair = Pair(kind, device, groups, lr=0.01, **settings)
    for _ in range(3):
        pair.step()
    old = _legacy(pair, grouped)
    pair.params, pair.opt = pair.build([p.numpy() for p in pair.params], lr=1.0)
    pair.opt.load_state_dict(old)
    pair.check()
    for _ in range(4):
        pair.step()
    assert pair.opt.state_dict()["version"] == 3


@pytest.mark.parametrize("kind", [ember.optim.Adam, ember.optim.SGD])
def test_group_settings_validation(kind):
    p, q = ember.nn.Parameter([1.0]), ember.nn.Parameter([2.0])
    adam = kind is ember.optim.Adam
    if adam:
        opt = kind(
            [{"params": p, "betas": (0.5, 0.6), "eps": 1e-3}, {"params": q}],
            lr=0.1,
            weight_decay=0.2,
            decoupled_weight_decay=True,
        )
        first, second = opt.param_groups
        assert dict(first, params=None) == {
            "params": None,
            "lr": 0.1,
            "betas": (0.5, 0.6),
            "eps": 1e-3,
            "weight_decay": 0.2,
            "decoupled_weight_decay": True,
        }
        assert second["betas"] == (0.9, 0.999) and second["eps"] == 1e-8
        before = opt.state_dict()
        for key, bad in [
            ("betas", (1.0, 0.5)),
            ("betas", (0.5,)),
            ("betas", (0.5, np.nan)),
            ("eps", 0.0),
            ("eps", np.inf),
            ("eps", 1e-50),
            ("weight_decay", -0.1),
            ("weight_decay", np.nan),
            ("lr", -1),
        ]:
            with pytest.raises(ValueError):
                first[key] = bad
            with pytest.raises(ValueError):
                kind([{"params": p, key: bad}])
        for key in ("params", "momentum"):
            with pytest.raises(KeyError):
                first[key] = 0
        with pytest.raises(ValueError):
            first["decoupled_weight_decay"] = 0
        for key, value in before.items():
            np.testing.assert_array_equal(opt.state_dict()[key], value)
        with pytest.raises(ValueError):
            kind([{"params": p, "decoupled_weight_decay": 1}])
        for key, bad in [
            ("betas", np.array([[0.5, 1.0], [0.9, 0.999]])),
            ("weight_decay", np.array([0.1, -1.0])),
            ("decoupled_weight_decay", np.array([1, 0], np.int64)),
            ("step.0", np.array(-1, np.int64)),
            ("group_sizes", np.array([2], np.int64)),
            ("version", np.array(4, np.int64)),
        ]:
            with pytest.raises(ValueError):
                opt.load_state_dict(dict(before, **{key: bad}))
            np.testing.assert_array_equal(opt.state_dict()["betas"], before["betas"])
    else:
        opt = kind([{"params": p}, {"params": q, "lr": 0.2}], lr=0.1)
        assert list(opt.param_groups[1]) == ["params", "lr"]
        with pytest.raises(ValueError):
            kind([{"params": p, "betas": (0.9, 0.99)}], lr=0.1)
        with pytest.raises(KeyError):
            opt.param_groups[0]["momentum"] = 0.9
