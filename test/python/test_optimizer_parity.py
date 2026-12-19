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
    present: object = None
    """Whether a group with these torch settings has the buffers and counts
    steps; None for always. Torch creates buffers at the first step,
    Ember has zeros there."""


SGD = Kind(
    ember.optim.SGD,
    torch.optim.SGD,
    ("momentum_buffer",),
    ("lr", "momentum", "dampening", "weight_decay", "nesterov"),
    present=lambda group: group["momentum"] != 0,
)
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

    def __init__(
        self, kind, device, groups, shapes=SHAPES, seed=0, values=None, **options
    ):
        self.kind, self.device = kind, device
        self.groups = groups
        self.clip = None
        self.steps = [0] * len(shapes)
        self.rng = np.random.default_rng(seed)
        if values is None:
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
        if self.clip is not None:
            ember.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.tape.reset()

    def capture(self, active=None):
        """A graph of one Ember step in which only `active` get gradients."""
        active = range(len(self.params)) if active is None else active
        return ember.capture(lambda: self._ember_step(active))

    def _present(self, i):
        """Whether parameter `i` has buffers and counts steps."""
        if self.kind.present is None:
            return True
        first = 0
        for group in self.torch_opt.param_groups:
            first += len(group["params"])
            if i < first:
                return self.kind.present(group)

    def set(self, group, key, value):
        """Change a group setting on both sides."""
        self.opt.param_groups[group][key] = value
        self.torch_opt.param_groups[group][key] = value

    def step(self, active=None, graph=None, grads=None):
        """One step on both sides with fresh gradients for `active`, by
        default random ones."""
        active = range(len(self.params)) if active is None else list(active)
        for i, p in enumerate(self.ref):
            p.grad = None
            if i in active:
                g = self.rng.standard_normal(p.shape).astype(np.float32)
                g = g if grads is None else grads[i]
                self.grads[i].copy_from(g)
                p.grad = torch.from_numpy(g)
        for i in active:
            self.steps[i] += self._present(i)
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.ref, self.clip)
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
            assert int(state[f"step.{i}"]) == self.steps[i], f"step {i}"
            for key in self.kind.state:
                if not self._present(i):
                    assert f"{key}.{i}" not in state, f"{key} {i}"
                    continue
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
        for key in self.kind.settings[1:]:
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


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_legacy_sgd_into_momentum(device, grouped):
    # A 0.5.2 state records only the learning rate: the receiving groups
    # keep their momentum settings and momentum starts fresh.
    groups = [(1, {"lr": 0.03}), (2, {})] if grouped else [(3, {})]
    pair = Pair(SGD, device, groups, lr=0.01)
    for _ in range(3):
        pair.step()
    old = _legacy(pair, grouped)
    momentum = {"momentum": 0.9, "weight_decay": 0.1, "nesterov": True}
    pair.params, pair.opt = pair.build(
        [p.numpy() for p in pair.params], lr=1.0, **momentum
    )
    pair.opt.load_state_dict(old)
    for group in pair.opt.param_groups:
        assert {k: group[k] for k in momentum} == momentum
    state = pair.opt.state_dict()
    for i in range(3):
        assert state[f"step.{i}"] == 0 and not state[f"momentum_buffer.{i}"].any()
    pair.torch_opt = torch.optim.SGD(pair._specs(pair.ref), lr=0.01, **momentum)
    pair.steps = [0] * 3
    pair.check()
    for _ in range(12):
        pair.step()
    with pytest.raises(ValueError):
        pair.opt.param_groups[0]["nesterov"] = False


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
        assert list(opt.param_groups[1]) == ["params", *SGD.settings]
        with pytest.raises(ValueError):
            kind([{"params": p, "betas": (0.9, 0.99)}], lr=0.1)
        with pytest.raises(KeyError):
            opt.param_groups[0]["betas"] = (0.9, 0.99)
        # Structural settings change until the first step, then are fixed.
        first = opt.param_groups[0]
        first["momentum"] = 0.9
        first["nesterov"] = True
        assert "momentum_buffer.0" in opt.state_dict()
        first["nesterov"] = False
        first["momentum"] = 0.0
        assert "momentum_buffer.0" not in opt.state_dict()
        first["momentum"] = 0.5
        opt.step()
        first["momentum"] = 0.8
        for key, value in [("momentum", 0.0), ("nesterov", True)]:
            with pytest.raises(ValueError):
                first[key] = value
        assert first["momentum"] == 0.8 and first["nesterov"] is False


SGD_GROUPS = [
    (1, {"lr": 0.01, "momentum": 0.9, "dampening": 0.1, "weight_decay": 0.01}),
    (1, {"lr": 0.02, "momentum": 0.8, "nesterov": True, "weight_decay": 0.05}),
    (1, {"lr": 0.05}),
]


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_momentum_groups(device):
    pair = Pair(SGD, device, SGD_GROUPS, lr=0.01)
    for _ in range(12):
        pair.step()
    state = pair.opt.state_dict()
    assert "momentum_buffer.2" not in state
    assert state["nesterov"].tolist() == [False, True, False]
    assert [int(state[f"step.{i}"]) for i in range(3)] == [12, 12, 0]


@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_sgd_buffer_starts_with_first_gradient(device, nesterov):
    # Dampening applies from the second step of each buffer only. The
    # second parameter first gets a gradient in step 3; until then its
    # step is 0 and its buffer zero.
    options = {"dampening": 0.0, "nesterov": True} if nesterov else {"dampening": 0.5}
    pair = Pair(SGD, device, [(3, {})], lr=0.02, momentum=0.9, **options)
    for step in range(12):
        pair.step([0, 2] if step < 2 else None)
    assert [int(pair.opt.state_dict()[f"step.{i}"]) for i in range(3)] == [12, 10, 12]


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_momentum_counts_beyond_one_chunk(device):
    # The GPU counts the momentum steps of up to 1024 parameters per
    # launch, one mask bit each. Cover the edges of the mask words and of
    # the chunks, and chunks without any gradient.
    n = 1030
    groups = [(600, {"momentum": 0.9}), (n - 600, {"momentum": 0.5, "dampening": 0.25})]
    pair = Pair(SGD, device, groups, shapes=[(2,)] * n, lr=0.01)
    edges = [63, 64, 1023, 1024, 1025]
    for active in [
        range(n),
        [i for i in range(n) if i not in edges],
        edges,
        [i for i in range(n) if i not in (64, 1024)],
        range(10),
        [1024, 1025, 1029],
        [63, 1023],
        range(n),
    ]:
        pair.step(active)


@pytest.mark.parametrize("power", [26, 53])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_sgd_dampening_rounds_once(device, replay, power):
    # torch rounds 1 - dampening, computed in float64, to float32. Rounding
    # this dampening to float32 first gives 1, and the coefficient 0.
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    zero = np.zeros(1, np.float32)
    pair = Pair(
        SGD,
        device,
        [(1, {})],
        shapes=[(1,)],
        values=[zero],
        lr=1.0,
        momentum=0.5,
        dampening=1 - 2.0**-power,
    )
    graph = pair.capture() if replay else None
    pair.step(graph=graph, grads=[zero])
    pair.step(graph=graph, grads=[np.full(1, 2.0**power, np.float32)])
    np.testing.assert_array_equal(pair.params[0].numpy(), [-1.0])
    np.testing.assert_array_equal(pair.opt.state_dict()["momentum_buffer.0"], [1.0])


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_dampening_survives_a_resume(device):
    # The state holds the float64 dampening, from which loading computes
    # 1 - dampening again, though it rounds to float32 1.
    zero = np.zeros(1, np.float32)
    pair = Pair(
        SGD,
        device,
        [(1, {})],
        shapes=[(1,)],
        values=[zero],
        lr=1.0,
        momentum=0.5,
        dampening=1 - 2**-26,
    )
    pair.step(grads=[zero])
    pair.resume(lr=1.0)
    pair.step(grads=[np.full(1, 2.0**26, np.float32)])
    np.testing.assert_array_equal(pair.params[0].numpy(), [-1.0])


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_weight_decay_without_momentum(device):
    pair = Pair(
        SGD, device, [(2, {}), (1, {"weight_decay": 0.3})], lr=0.05, weight_decay=0.1
    )
    for _ in range(12):
        pair.step()
    state = pair.opt.state_dict()
    assert not any(k.startswith("momentum_buffer") for k in state)
    assert all(state[f"step.{i}"] == 0 for i in range(3))


def _sgd_changes(pair, step):
    changes = {
        2: (0, "momentum", 0.5),
        4: (0, "dampening", 0.3),
        6: (1, "weight_decay", 0.2),
        7: (2, "weight_decay", 0.4),
        8: (0, "lr", 0.03),
        9: (1, "momentum", 0.6),
        10: (0, "weight_decay", 0.1),
        11: (2, "lr", 0.0),
    }
    if step in changes:
        pair.set(*changes[step])


SGD_CHANGING = [
    (2, {"momentum": 0.9}),
    (1, {"momentum": 0.8, "nesterov": True}),
    (1, {}),
]


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_changed_settings(device):
    pair = Pair(SGD, device, SGD_CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    for step in range(12):
        _sgd_changes(pair, step)
        pair.step([0, 1, 3])


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_sgd_replay_with_changed_settings():
    # The third parameter, in a group with momentum, gets no gradient in
    # the capture: its buffer never starts.
    pair = Pair(SGD, "gpu", SGD_CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    before = pair.params[2].numpy()
    graph = pair.capture([0, 1, 3])
    for step in range(12):
        _sgd_changes(pair, step)
        pair.step([0, 1, 3], graph=graph)
    np.testing.assert_array_equal(pair.params[2].numpy(), before)
    state = pair.opt.state_dict()
    assert state["step.2"] == 0 and not state["momentum_buffer.2"].any()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_sgd_clipping_with_momentum(device, replay):
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    pair = Pair(SGD, device, SGD_GROUPS, lr=0.01, momentum=0.9)
    pair.clip = 5.0
    graph = pair.capture() if replay else None
    for _ in range(12):
        pair.step(graph=graph)


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_resume_matches_uninterrupted(device):
    groups = [
        (1, {"momentum": 0.9, "dampening": 0.2}),
        (2, {"momentum": 0.8, "nesterov": True, "weight_decay": 0.1}),
    ]

    def active(step):
        return [0, 1] if step < 6 else None

    whole, resumed = (Pair(SGD, device, groups, lr=0.01) for _ in range(2))
    for step in range(6):
        whole.step(active(step))
        resumed.step(active(step))
    # The third buffer has not started when the state is saved.
    state = resumed.opt.state_dict()
    assert state["step.2"] == 0 and not state["momentum_buffer.2"].any()
    # A fresh optimizer without momentum takes the saved settings.
    params = [ember.nn.Parameter(p.numpy(), device=device) for p in resumed.params]
    plain = ember.optim.SGD([{"params": params[:1]}, {"params": params[1:]}], lr=1.0)
    with pytest.raises(ValueError):
        ember.optim.SGD(params, lr=1.0).load_state_dict(state)
    plain.load_state_dict(state)
    resumed.params, resumed.opt = params, plain
    resumed.check()
    with pytest.raises(ValueError):
        plain.param_groups[1]["nesterov"] = False
    for step in range(6, 12):
        whole.step(active(step))
        resumed.step(active(step))
        for a, b in zip(whole.params, resumed.params):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
        expected = whole.opt.state_dict()
        actual = resumed.opt.state_dict()
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            np.testing.assert_array_equal(value, actual[key], strict=True)


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_momentum_checkpoint(device, tmp_path):
    def build():
        ember.seed(5)
        model = ember.nn.Sequential(ember.nn.Linear(3, 3), ember.nn.Linear(3, 2))
        model.to(device)
        model[0].bias.requires_grad_(False)
        params = list(model.parameters())
        opt = ember.optim.SGD(
            [
                {"params": params[:2], "momentum": 0.9, "dampening": 0.1},
                {"params": params[2:], "nesterov": True, "momentum": 0.5},
            ],
            lr=0.05,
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
    assert [int(saved[f"step.{i}"]) for i in range(4)] == [2, 0, 2, 2]
    assert not saved["momentum_buffer.1"].any()
    new, resumed = build()
    assert ember.checkpoint.load(path, new, resumed) == 2
    for _ in range(3):
        update(model, opt)
        update(new, resumed)
    for key, value in model.state_dict(named=True).items():
        np.testing.assert_array_equal(new.state_dict(named=True)[key], value)
    for key, value in opt.state_dict().items():
        np.testing.assert_array_equal(resumed.state_dict()[key], value)


def test_sgd_validation_leaves_state_unchanged():
    p, q = ember.nn.Parameter([1.0, 2.0]), ember.nn.Parameter([3.0])
    for spec, options in [
        ({"momentum": -0.1}, {}),
        ({"momentum": np.inf}, {}),
        ({"momentum": 1e-50}, {}),
        ({"dampening": np.nan}, {}),
        ({"weight_decay": -1.0}, {}),
        ({"nesterov": True}, {}),
        ({"nesterov": True, "momentum": 0.9, "dampening": 0.1}, {}),
        ({"nesterov": 1, "momentum": 0.9}, {}),
        ({}, {"nesterov": True}),
        ({"betas": (0.9, 0.99)}, {}),
    ]:
        with pytest.raises(ValueError):
            ember.optim.SGD([{"params": p, **spec}], lr=0.1, **options)
    opt = ember.optim.SGD(
        [{"params": p, "momentum": 0.9, "nesterov": True}, {"params": q}],
        lr=0.1,
        weight_decay=0.01,
    )
    tape = ember.autograd.Tape()
    (tape.param(p) * 2.0 + tape.param(q) * 3.0).sum().backward()
    opt.step()
    before = opt.state_dict()
    values = (p.numpy(), q.numpy())
    first, second = opt.param_groups
    for group, key, bad, error in [
        (first, "momentum", 0.0, ValueError),
        (second, "momentum", 0.5, ValueError),
        (first, "dampening", 0.1, ValueError),
        (first, "momentum", -1.0, ValueError),
        (first, "weight_decay", np.inf, ValueError),
        (second, "dampening", np.nan, ValueError),
        (first, "nesterov", False, ValueError),
        (second, "nesterov", True, ValueError),
        (second, "params", (), KeyError),
        (second, "betas", (0.9, 0.99), KeyError),
        (second, "lr", -1.0, ValueError),
    ]:
        with pytest.raises(error):
            group[key] = bad
    started = dict(before, **{"step.0": np.array(0, np.int64)})
    for bad in [
        {"momentum_buffer.1": np.zeros(1, np.float32)},
        {"momentum_buffer.0": np.array([np.nan, 0], np.float32)},
        {"momentum_buffer.0": np.zeros(2, np.float64)},
        {"momentum_buffer.0": np.zeros(3, np.float32)},
        {"momentum_buffer.2": np.zeros(1, np.float32)},
        {"step.1": np.array(1, np.int64)},
        {"step.0": np.array(-1, np.int64)},
        {"momentum": np.array([0.0, 0.0])},
        {"momentum": np.array([0.9, -1.0])},
        {"dampening": np.array([0.5, 0.0])},
        {"nesterov": np.array([1, 0], np.int64)},
        {"weight_decay": np.array([0.01, np.nan])},
        {"lr": np.array([0.1])},
        started,
    ]:
        with pytest.raises(ValueError):
            opt.load_state_dict(dict(before, **bad))
    missing = dict(before)
    del missing["momentum_buffer.0"]
    with pytest.raises(ValueError):
        opt.load_state_dict(missing)
    after = opt.state_dict()
    assert after.keys() == before.keys()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value, strict=True)
    for param, value in zip((p, q), values):
        np.testing.assert_array_equal(param.numpy(), value)
    assert dict(first, params=None) == {
        "params": None,
        "lr": 0.1,
        "momentum": 0.9,
        "dampening": 0.0,
        "weight_decay": 0.01,
        "nesterov": True,
    }
