"""Module traversal, transfer and checkpoint contracts."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.nn import functional as F

ACTIVATIONS = [
    (
        nn.LeakyReLU,
        F.leaky_relu,
        {"negative_slope": 0.2},
        "LeakyReLU(negative_slope=0.2)",
    ),
    (nn.SiLU, F.silu, {}, "SiLU()"),
    (nn.ELU, F.elu, {"alpha": 2.0}, "ELU(alpha=2.0)"),
    (
        nn.Softplus,
        F.softplus,
        {"beta": 2.0, "threshold": 2.0},
        "Softplus(beta=2.0, threshold=2.0)",
    ),
]


@pytest.mark.parametrize("module,function,options,text", ACTIVATIONS)
def test_activation_modules(module, function, options, text):
    x = (np.arange(24, dtype=np.float32).reshape(4, 6) - 11) / 4

    class Doubled(module):
        def forward(self, x):
            return super().forward(x + x)

    layer = module(**options)
    assert repr(layer) == text and layer.parameters() == []
    model = nn.Sequential(layer, Doubled(**options)).eval()
    assert not layer.training and model.to("cpu") is model

    def by_hand(x):
        y = function(x, **options)
        return function(y + y, **options)

    np.testing.assert_array_equal(model(x), by_hand(x))
    results = []
    for run in (model, by_hand):
        leaf = ember.autograd.Tape().leaf(x)
        y = run(leaf)
        value = y.numpy()
        y.sum().backward()
        results.append((value, leaf.grad))
    np.testing.assert_array_equal(results[0], results[1])
    with pytest.raises(TypeError, match="not supported in a formula"):
        ember.compile(lambda v: function(v, **options))(x)


@pytest.mark.parametrize(
    "module,function,bad",
    [
        (nn.LeakyReLU, F.leaky_relu, {"negative_slope": float("nan")}),
        (nn.LeakyReLU, F.leaky_relu, {"negative_slope": -1e60}),
        (nn.ELU, F.elu, {"alpha": float("inf")}),
        (nn.Softplus, F.softplus, {"beta": 0.0}),
        (nn.Softplus, F.softplus, {"beta": 1e-60}),
        (nn.Softplus, F.softplus, {"threshold": float("nan")}),
        (nn.LeakyReLU, F.leaky_relu, {"negative_slope": None}),
        (nn.ELU, F.elu, {"alpha": "2"}),
        (nn.Softplus, F.softplus, {"beta": "1"}),
        (nn.Softplus, F.softplus, {"threshold": "20"}),
    ],
)
def test_activation_options_are_checked(module, function, bad):
    ((option, value),) = bad.items()
    error = ValueError if isinstance(value, float) else TypeError
    x = np.ones(3, np.float32)
    leaf = ember.autograd.Tape().leaf(x)
    for call in (
        lambda: module(**bad),
        lambda: function(x, **bad),
        lambda: function(leaf, **bad),
    ):
        with pytest.raises(error, match=f"{option} must be"):
            call()
    with pytest.raises(TypeError):
        function(x, *bad.values())
    # NumPy and integer scalars are numbers too.
    function(x, **{option: np.float32(2)})
    function(x, **{option: 2})
    function(leaf).sum().backward()
    assert np.isfinite(leaf.grad).all()


class Shared(nn.Module):
    def __init__(self):
        layer = nn.Linear(3, 3)
        self.net = nn.Sequential(layer, nn.ReLU(), layer)
        self.alias = layer.weight
        self.extra = {"head": (nn.Linear(3, 1, bias=False),)}
        self.register_buffer("scratch", ember.Tensor([0]), persistent=False)
        self.register_buffer("count", self.scratch)
        self.net.register_buffer("mask", ember.Tensor([True]))
        self.register_buffer("cache", ember.Tensor.zeros((3,)), persistent=False)


def test_paths_aliases_and_mode():
    m = Shared()
    assert [n for n, _ in m.named_parameters()] == [
        "net.0.weight",
        "net.0.bias",
        "extra.head.0.weight",
    ]
    assert len(m.parameters()) == 3
    assert m.parameters()[0] is m.alias
    assert list(m.state_dict()) == ["p0", "p1", "buffer.net.mask", "p2", "buffer.count"]
    assert list(m.state_dict(named=True)) == [
        "net.0.weight",
        "net.0.bias",
        "net.mask",
        "extra.head.0.weight",
        "count",
    ]
    assert [n for n, _ in m.named_buffers()] == ["net.mask", "scratch", "cache"]
    assert len(m.buffers()) == 3
    m.cycle = m
    assert [n for n, _ in m.named_modules()] == [
        "",
        "net",
        "net.0",
        "net.1",
        "extra.head.0",
    ]
    assert m.eval() is m and all(not child.training for _, child in m.named_modules())
    assert m.alias.requires_grad
    m.extra["head"][0].train()
    assert not m.net.training and m.extra["head"][0].training
    assert m.train() is m and all(child.training for _, child in m.named_modules())
    with pytest.raises(TypeError):
        m.train(1)


@pytest.mark.parametrize("named", [True, False])
def test_load_validates_before_writing(named, tmp_path):
    m = Shared()
    saved = m.state_dict(named=named)
    m.count.copy_from([7])
    m.cache.copy_from([1, 2, 3])
    m.alias.assign(np.ones((3, 3), np.float32))
    before = m.state_dict(named=named)
    key = list(saved)[-1]
    for bad in [
        dict(saved, missing=saved[key]),
        {k: v for k, v in saved.items() if k != key},
        dict(saved, **{key: np.zeros(1, dtype=np.float32)}),
        dict(saved, **{key: np.zeros(2, dtype=np.int32)}),
    ]:
        with pytest.raises(ValueError):
            m.load_state_dict(bad)
        for k, a in before.items():
            np.testing.assert_array_equal(m.state_dict(named=named)[k], a)
    path = tmp_path / "model.npz"
    np.savez(path, **saved)
    with np.load(path, allow_pickle=False) as archive:
        m.load_state_dict(archive)
    for k, a in saved.items():
        np.testing.assert_array_equal(m.state_dict(named=named)[k], a)
    np.testing.assert_array_equal(m.cache.numpy(), [1, 2, 3])


def test_legacy_tied_checkpoint():
    layer = nn.Linear(2, 2)
    m = nn.Sequential(layer, layer)
    state = m.state_dict()
    old = dict(state, p2=state["p0"].copy(), p3=state["p1"].copy())
    layer.weight.assign(np.ones_like(state["p0"]))
    with pytest.raises(ValueError, match="conflicting"):
        m.load_state_dict(dict(old, p3=old["p3"] + 1))
    np.testing.assert_array_equal(layer.weight.numpy(), np.ones_like(state["p0"]))
    m.load_state_dict(old)
    np.testing.assert_array_equal(layer.weight.numpy(), old["p0"])


def test_invalid_buffer_and_conversion():
    m = Shared()
    for name in ("", "a.b", "train", "alias"):
        with pytest.raises(ValueError):
            m.register_buffer(name, m.count)
    with pytest.raises(TypeError):
        m.register_buffer("a", np.zeros(1))
    with pytest.raises(ValueError):
        m.register_buffer("a", ember.Tensor.zeros((2, 3)).permute(1, 0))
    with pytest.raises(TypeError):
        m.to(dtype="int32")
    with pytest.raises(ValueError):
        m.to("gpu:999999")
    assert m.to("cpu", dtype=np.float32) is m
    assert m.alias.device == "cpu" and m.alias.dtype == "float32"


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_transfer_and_restore():
    m = Shared().requires_grad_(False)
    state = m.state_dict(named=True)
    aliases = m.alias, m.count
    assert m.to("cuda") is m
    assert all(v.device == "gpu:0" for v in m.parameters() + m.buffers())
    assert m.alias is m.net[0].weight is m.net[2].weight is aliases[0]
    assert m.scratch is m.count is aliases[1]
    assert not m.alias.requires_grad and m.net.mask.dtype == "bool"
    m.count.copy_from([7])
    m.load_state_dict(state, named=True)
    for k, v in m.to("cpu").state_dict(named=True).items():
        np.testing.assert_array_equal(v, state[k])


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_active_optimizer_blocks_conversion():
    m = nn.Linear(3, 2)
    optimizer = ember.optim.Adam(m.parameters())
    with pytest.raises(RuntimeError, match="optimizer"):
        m.to("gpu")
    assert m.weight.device == "cpu"
    del optimizer
    assert m.to("gpu").weight.device == "gpu:0"


class Scaled(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(3, 2)

    def forward(self, x, scale, *, shift=None):
        y = self.layer(x) * scale
        return y if shift is None else y + shift


def test_module_passes_every_argument():
    model = Scaled()
    tape = ember.autograd.Tape()
    data = np.array([[2, -1, 0.5], [-1, 3, 0.25], [0, -2, 1]], np.float32)
    x = tape.input(data)
    scale = tape.leaf(np.array([2, -3], np.float32))
    base = model.layer(data)
    np.testing.assert_allclose(model(x, scale).numpy(), base * [2, -3], rtol=1e-6)
    shift = tape.leaf(np.array([5, 7], np.float32))
    y = model(x, scale=scale, shift=shift)
    np.testing.assert_allclose(y.numpy(), base * [2, -3] + [5, 7], atol=1e-5)
    y.sum().backward()
    np.testing.assert_allclose(scale.grad, base.sum(0), rtol=1e-5)
    np.testing.assert_array_equal(shift.grad, [3, 3])
    with pytest.raises(TypeError):
        model(x)
    with pytest.raises(TypeError, match="other"):
        model(x, scale, other=1)
    # A Sequential passes one value from layer to layer.
    with pytest.raises(TypeError):
        nn.Sequential(nn.Linear(3, 2))(data, data)
