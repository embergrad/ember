"""Parameters, optimizer state and group settings against torch.optim.

A `Pair` steps an Ember optimizer and its torch.optim reference (CPU,
float32) on the same seeded gradients and compares them after every step.
New optimizers add a `Kind` and cases.
"""

import math
import platform
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import pytest

import ember

torch = pytest.importorskip("torch")

GPU = pytest.param("gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU"))
DEVICES = ["cpu", GPU]
# Float32 updates of the kinds compared approximately differ from torch by
# a few rounding steps (fused multiply-adds, torch's float32 sqrt below).
# exp_avg_sq holds squared gradients of up to about 10, where one float32
# step is 1e-6, hence the relative tolerance next to the absolute one of
# the existing comparisons.
TOLERANCE = dict(rtol=1e-5, atol=2e-6)


@contextmanager
def ieee_sqrt():
    """torch with a correctly rounded float32 Tensor.sqrt.

    torch 2.15's CPU float32 sqrt is not correctly rounded: it is one
    float32 step off in about 18% of random inputs. Ember rounds it
    correctly, as IEEE 754 and the CUDA sqrt.rn do, and otherwise rounds
    Adam as torch does, so the exact kinds compare bitwise with torch
    running this sqrt.
    """
    original = torch.Tensor.sqrt
    torch.Tensor.sqrt = lambda self: torch.from_numpy(np.sqrt(self.numpy()))
    try:
        yield
    finally:
        torch.Tensor.sqrt = original


def exact_pow(beta, t):
    """beta**t correctly rounded to Float64, ties to even, for beta in
    [0, 1) and integer t from 1 to 2**53 - 1 (results above 2**-4000).

    beta = n / 2**k with n odd. float(Fraction) divides integers, which
    CPython rounds correctly. Large powers bound n**t from below and above
    on p-bit mantissas, truncating down and up; once both bounds round
    alike, so does n**t between them. They do for large enough p: odd n**t
    beyond 54 bits is neither a Float64 nor halfway between two, so every
    tie is computed exactly.
    """
    n, d = beta.as_integer_ratio()
    if n.bit_length() * t <= 4096:
        return float(Fraction(n**t, d**t))
    p, shift = t.bit_length() + 64, (d.bit_length() - 1) * t
    while True:
        lo = hi = 1
        e = 0
        for bit in bin(t)[2:]:
            lo, hi, e = lo * lo, hi * hi, 2 * e
            if bit == "1":
                lo, hi = lo * n, hi * n
            s = max(hi.bit_length() - p, 0)
            lo, hi, e = lo >> s, -(-hi >> s), e + s
        lo, hi = (float(Fraction(x, 1 << (shift - e))) for x in (lo, hi))
        if lo == hi:
            return lo
        p += 64


class ExactBeta(float):
    """A beta whose `**` rounds correctly, for torch.optim.Adam's bias
    corrections `1 - beta**step` and `bias_correction2**0.5`.

    Ember computes them from the correctly rounded power and square root,
    alike on the CPU and the GPU. torch 2.15 uses glibc's pow for both,
    which is one Float64 step off in rare cases (0.99999**75 is one step
    low, and (1 - 5.960464399823451e-08)**0.5 one step high) and rounds some ties
    of the power away from even. For CPU parameters torch.optim.Adam takes
    `_single_tensor_adam`, which receives the group's betas unchanged,
    computes `beta**step` with step a Python float and `1 - beta**step`
    in Python, and takes `bias_correction2**0.5` of that.
    """

    def __pow__(self, exponent):
        if exponent == 0.5:
            return math.sqrt(self)
        assert exponent == int(exponent) >= 1, exponent
        return ExactBeta(exact_pow(float(self), int(exponent)))

    def __rsub__(self, other):
        return ExactBeta(other - float(self))


def assert_same_bits(actual, desired, message):
    actual = np.ascontiguousarray(actual, np.float32)
    desired = np.ascontiguousarray(np.broadcast_to(desired, actual.shape), np.float32)
    bad = np.flatnonzero(actual.view(np.uint32) != desired.view(np.uint32))
    assert not bad.size, (
        f"{message} at {bad[:5]} of {actual.size}: {actual.flat[bad[:5]].tolist()} "
        f"(actual), {desired.flat[bad[:5]].tolist()} (desired)"
    )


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
    buffers: tuple = ()
    """(buffer, predicate) pairs for buffers that a group has only when
    the predicate of its torch settings holds."""
    sums: tuple = ()
    """Buffers whose elements sum terms as large as the element has been.
    Where the terms cancel, an element keeps their rounding, about one
    float32 step of that magnitude, so its absolute tolerance scales with
    the largest magnitude it has had."""
    exact: bool = False
    """Whether parameters and buffers equal torch's bitwise, with torch
    running a correctly rounded sqrt (`ieee_sqrt`)."""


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
    exact=True,
)
ADAMW = Kind(
    ember.optim.AdamW,
    torch.optim.AdamW,
    ("step", "exp_avg", "exp_avg_sq"),
    ADAM_SETTINGS,
    exact=True,
)
RMSPROP = Kind(
    ember.optim.RMSprop,
    torch.optim.RMSprop,
    ("step", "square_avg", "momentum_buffer", "grad_avg"),
    ("lr", "alpha", "eps", "weight_decay", "momentum", "centered"),
    buffers=(
        ("momentum_buffer", lambda group: group["momentum"] != 0),
        ("grad_avg", lambda group: group["centered"]),
    ),
    sums=("momentum_buffer",),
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
        self.peak = {}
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

    def restore(self, step, **buffers):
        """Load a state at `step` with constant buffers on both sides.

        torch gets a float64 step, exact up to 2**53 (its own is float32).
        """
        state = self.opt.state_dict()
        for i, r in enumerate(self.ref):
            self.steps[i] = step
            state[f"step.{i}"] = np.array(step, np.int64)
            ref = {"step": torch.tensor(float(step), dtype=torch.float64)}
            for key, value in buffers.items():
                state[f"{key}.{i}"] = np.full(r.shape, value, np.float32)
                ref[key] = torch.full(r.shape, value)
            self.torch_opt.state[r] = ref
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

    def _group(self, i):
        """The torch group of parameter `i`."""
        first = 0
        for group in self.torch_opt.param_groups:
            first += len(group["params"])
            if i < first:
                return group

    def _present(self, i, key=None):
        """Whether parameter `i` has buffers and counts steps, or has the
        buffer `key`."""
        group = self._group(i)
        if self.kind.present is not None and not self.kind.present(group):
            return False
        return all(name != key or has(group) for name, has in self.kind.buffers)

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
        if self.kind.exact:
            for group in self.torch_opt.param_groups:
                group["betas"] = tuple(map(ExactBeta, group["betas"]))
            with ieee_sqrt():
                self.torch_opt.step()
        else:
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
            if self.kind.exact:
                assert_same_bits(p.numpy(), r.detach().numpy(), f"param {i}")
            else:
                np.testing.assert_allclose(
                    p.numpy(), r.detach().numpy(), err_msg=f"param {i}", **TOLERANCE
                )
            assert int(state[f"step.{i}"]) == self.steps[i], f"step {i}"
            for key in self.kind.state:
                if not self._present(i, key):
                    assert f"{key}.{i}" not in state, f"{key} {i}"
                    continue
                actual = state[f"{key}.{i}"]
                if key == "step":
                    assert int(actual) == int(expected.get("step", 0)), f"step {i}"
                    continue
                reference = expected.get(key)
                reference = 0 if reference is None else reference.numpy()
                reference = np.broadcast_to(reference, actual.shape)
                if self.kind.exact:
                    assert_same_bits(actual, reference, f"{key} {i}")
                    continue
                if key in self.kind.sums:
                    peak = np.maximum(self.peak.get((i, key), 1), np.abs(reference))
                    self.peak[(i, key)] = peak
                    limit = TOLERANCE["atol"] * peak
                    limit += TOLERANCE["rtol"] * np.abs(reference)
                    bad = np.flatnonzero(~(np.abs(actual - reference) <= limit))
                    assert not bad.size, (
                        f"{key} {i} at {bad[:5]}: {actual.flat[bad[:5]]} "
                        f"(actual), {reference.flat[bad[:5]]} (desired)"
                    )
                    continue
                np.testing.assert_allclose(
                    actual, reference, err_msg=f"{key} {i}", **TOLERANCE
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


ADAM_PATHS = pytest.mark.parametrize(
    "device, replay",
    [
        ("cpu", False),
        pytest.param("gpu", False, marks=GPU.marks),
        pytest.param("gpu", True, marks=GPU.marks),
    ],
    ids=["cpu", "gpu", "replay"],
)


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


@pytest.mark.parametrize(
    "groups",
    [
        [(2, {}), (1, {"weight_decay": 0.2, "lr": 0.03})],
        [(1, {}), (2, {"decoupled_weight_decay": False, "weight_decay": 0.2})],
    ],
    ids=["decoupled", "coupled_group"],
)
@ADAM_PATHS
def test_adamw(device, replay, groups):
    # The default weight_decay of 0.01, and a group that turns decoupling
    # off, which torch.optim.AdamW honours too.
    pair = Pair(ADAMW, device, groups, lr=0.01)
    graph = pair.capture() if replay else None
    for _ in range(12):
        pair.step(graph=graph)
    flags = [g["decoupled_weight_decay"] for g in pair.opt.param_groups]
    assert flags == [True, groups[1][1].get("decoupled_weight_decay", True)]
    assert pair.opt.param_groups[0]["weight_decay"] == 0.01


ADAM_ROUNDING = {
    # lr / (1 - 0.9**t) rounds differently from f32(lr) / (1 - 0.9**t) at
    # most steps, and the moments settle on a constant gradient.
    "constant": {},
    # Weights of 0.5 and more take torch's other lerp formula.
    "beta1_below_half": {"betas": (0.3, 0.999)},
    # 1 - beta2 is 2**-26; float32 beta2 would be 1.
    "beta2_near_one": {"betas": (0.9, 1 - 2**-26)},
    # 1 - beta**t is about t * 2**-41.7 and t * 2**-44.1: one Float64 step
    # of the power changes them by 2**-11.3 / t and 2**-8.9 / t relative,
    # far beyond float32 rounding, so a power one step off shows at once.
    "betas_near_one": {"betas": (1 - 0x9B3 * 2**-53, 1 - 0x1D3 * 2**-53)},
    "coupled_decay": {"weight_decay": 0.07},
    "decoupled_decay": {"weight_decay": 0.07, "decoupled_weight_decay": True},
}


@pytest.mark.parametrize("case", ADAM_ROUNDING)
@ADAM_PATHS
def test_adam_rounds_as_torch(case, device, replay):
    # 300 steps of the same gradient, bitwise equal to torch after each.
    pair = Pair(
        ADAM,
        device,
        [(2, {})],
        shapes=[(4099,), (7, 5)],
        lr=0.007,
        **ADAM_ROUNDING[case],
    )
    grads = [
        (pair.rng.standard_normal(s) * 10.0 ** pair.rng.integers(-3, 3, s)).astype(
            np.float32
        )
        for s in [(4099,), (7, 5)]
    ]
    graph = pair.capture() if replay else None
    for _ in range(300):
        pair.step(graph=graph, grads=grads)


# (betas, step, grad, lrs, parameters after the step, those of stock torch
# if they differ). From exp_avg = grad = 1 and beta2 = 0, a parameter of 0
# becomes exactly -f32(lr / (1 - beta1**step)), the float32 step size torch
# passes to addcdiv. Each lr puts it on a float32 midpoint or next to one,
# where one Float64 step of the power changes the result.
ADAM_POWER = {
    # glibc's 0.99999**75 is one step low and the step size a midpoint,
    # which ties to -2**-7; the correctly rounded power rounds it up.
    "glibc_low": (
        (0.99999, 0.0),
        75,
        1.0,
        [5.8572079077846824e-06],
        [-0.007812500931322575],
        None,
    ),
    # float32 beta1 would be 1, and 1 - beta1**19 is 19 * 2**-29 nearly.
    "near_one": ((1 - 2**-29, 0.0), 19, 1.0, [0.001], [-28256.36328125], None),
    # (1 - 7 * 2**-18)**3 is halfway between two Float64s; the lower is
    # even. glibc, ties away from zero and ties up take the upper, which
    # gives -0.007812499534338713.
    "tie": (
        (1 - 7 * 2**-18, 0.0),
        3,
        1.0,
        [6.258320023718964e-07],
        [-0.007812499068677425],
        None,
    ),
    # Restored near the last count. The step sizes are midpoints that tie
    # down and up: a 1 - beta1**step one Float64 step lower or higher
    # rounds the other way.
    "last_count": (
        (1 - 2**-53, 0.0),
        2**53 - 1,
        1.0,
        [0.004938440835608851, 0.004938441129962924],
        [-0.007812498137354851, -0.007812499068677425],
        None,
    ),
    # The first step, with beta1 = 0 and exp_avg_sq starting at 0: the
    # square root of the second bias correction 1 - beta2. Ember's, like
    # math.sqrt, is correctly rounded, 0x1.fffffefffffffp-1. glibc's
    # pow(1 - beta2, 0.5), which torch takes, is one Float64 step higher,
    # and the parameter one float32 step lower.
    "sqrt": (
        (0.0, 5.960464399823451e-08),
        1,
        0.75,
        [1.0],
        [-1.0],
        [-1.0000001192092896],
    ),
}


@pytest.mark.parametrize("case", ADAM_POWER)
@ADAM_PATHS
def test_adam_bias_correction_power(case, device, replay):
    betas, step, grad, lrs, expected, stock = ADAM_POWER[case]
    pair = Pair(
        ADAM,
        device,
        [(1, {"lr": lr}) for lr in lrs],
        shapes=[(1,)] * len(lrs),
        values=[np.zeros(1, np.float32)] * len(lrs),
        betas=betas,
    )
    # With beta1 = 0 the step replaces exp_avg, with beta2 = 0 exp_avg_sq.
    pair.restore(step - 1, exp_avg=1.0, exp_avg_sq=0.0)
    graph = pair.capture() if replay else None
    pair.step(graph=graph, grads=[np.full(1, grad, np.float32)] * len(lrs))
    assert_same_bits([p.numpy()[0] for p in pair.params], expected, "parameters")
    # The documented difference from torch with glibc's pow, from a fresh
    # state as the cases with one start at step 1.
    if stock is not None and platform.libc_ver()[0] == "glibc":
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in lrs]
        opt = torch.optim.Adam(
            [{"params": [p], "lr": lr} for p, lr in zip(params, lrs)], betas=betas
        )
        for p in params:
            p.grad = torch.full((1,), grad)
        opt.step()
        assert_same_bits([p.item() for p in params], stock, "stock torch")


@pytest.mark.parametrize("decoupled", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_adam_against_torch_sqrt(device, decoupled):
    # Against torch's own sqrt: the moments and step counts still match
    # bitwise (they do not depend on the parameters without coupled
    # decay), the parameters to within its sqrt's rounding.
    pair = Pair(
        replace(ADAM, exact=False), device, TWO_GROUPS, decoupled_weight_decay=decoupled
    )
    for _ in range(12):
        pair.step()
        if decoupled:
            state = pair.opt.state_dict()
            for i, r in enumerate(pair.ref):
                for key in ("exp_avg", "exp_avg_sq"):
                    assert_same_bits(
                        state[f"{key}.{i}"],
                        pair.torch_opt.state[r][key].numpy(),
                        f"{key} {i}",
                    )


@pytest.mark.parametrize(
    "kind", [ADAM, ADAMW, SGD, RMSPROP], ids=["adam", "adamw", "sgd", "rmsprop"]
)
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
@pytest.mark.parametrize(
    "kind", [ADAM, ADAMW, SGD, RMSPROP], ids=["adam", "adamw", "sgd", "rmsprop"]
)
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


@pytest.mark.parametrize(
    "kind", [ADAM, ADAMW, SGD, RMSPROP], ids=["adam", "adamw", "sgd", "rmsprop"]
)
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


RMSPROP_GROUPS = [
    (
        2,
        {
            "lr": 0.01,
            "alpha": 0.9,
            "eps": 1e-6,
            "weight_decay": 0.05,
            "momentum": 0.9,
            "centered": True,
        },
    ),
    (1, {"lr": 0.005, "alpha": 0.95, "eps": 1e-4, "momentum": 0.0}),
]


@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_groups(device):
    pair = Pair(RMSPROP, device, RMSPROP_GROUPS, momentum=0.5, weight_decay=0.1)
    for _ in range(12):
        pair.step()
    state = pair.opt.state_dict()
    assert state["centered"].tolist() == [True, False]
    assert "momentum_buffer.2" not in state and "grad_avg.2" not in state


@pytest.mark.parametrize("decay", [0.0, 0.1])
@pytest.mark.parametrize("momentum", [0.0, 0.9])
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_variants(device, centered, momentum, decay):
    pair = Pair(
        RMSPROP,
        device,
        [(3, {})],
        lr=0.01,
        alpha=0.9,
        centered=centered,
        momentum=momentum,
        weight_decay=decay,
    )
    for _ in range(12):
        pair.step()


@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_missing_gradients(device):
    # The second parameter misses the first two steps and every third one
    # after, the third gets a gradient once: buffers and steps start with
    # each parameter's first gradient.
    pair = Pair(RMSPROP, device, RMSPROP_GROUPS)
    for step in range(12):
        active = [0] if step < 2 or step % 3 == 0 else [0, 1]
        pair.step(active + ([2] if step == 5 else []))
    state = pair.opt.state_dict()
    assert [int(state[f"step.{i}"]) for i in range(3)] == [12, 7, 1]


def _rmsprop_changes(pair, step):
    """Change one setting at some steps; whether this step changed one."""
    changes = {
        1: (0, "lr", 0.03),
        2: (1, "alpha", 0.8),
        3: (0, "eps", 1e-3),
        4: (2, "weight_decay", 0.2),
        5: (0, "momentum", 0.5),
        6: (1, "momentum", 0.95),
        7: (0, "alpha", 0.5),
        8: (0, "weight_decay", 0.0),
        9: (2, "alpha", 0.0),
        10: (1, "eps", 0.1),
        11: (2, "lr", 0.0),
    }
    if step in changes:
        pair.set(*changes[step])
    return step in changes


RMSPROP_CHANGING = [
    (2, {"momentum": 0.9, "centered": True, "weight_decay": 0.1}),
    (1, {"momentum": 0.8}),
    (1, {"alpha": 0.9}),
]


@pytest.mark.parametrize("device", DEVICES)
def _rmsprop_missing(pair, step, graph=None):
    """A step in which the third parameter, alone in a group with momentum,
    gets no gradient: it and its state stay as they are."""
    before = pair.opt.state_dict()
    value = pair.params[2].numpy()
    pair.step([0, 1, 3], graph=graph)
    np.testing.assert_array_equal(pair.params[2].numpy(), value)
    after = pair.opt.state_dict()
    for key in ("step.2", "square_avg.2", "momentum_buffer.2"):
        np.testing.assert_array_equal(after[key], before[key], strict=True)


@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_changed_settings(device):
    # After each change, a step with every parameter applies every group's
    # settings, also those of the third parameter's group.
    pair = Pair(RMSPROP, device, RMSPROP_CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    changed = 0
    for step in range(12):
        if _rmsprop_changes(pair, step):
            pair.step()
            changed += 1
        _rmsprop_missing(pair, step)
    state = pair.opt.state_dict()
    assert state["step.2"] == changed and state["step.3"] == 12 + changed


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_rmsprop_replay_with_changed_settings():
    # The third parameter gets no gradient in one capture. A second capture
    # gives every parameter a gradient and is replayed after each change,
    # without recapture, so that the changed settings of every group apply.
    pair = Pair(RMSPROP, "gpu", RMSPROP_CHANGING, shapes=[*SHAPES, (4,)], lr=0.01)
    partial = pair.capture([0, 1, 3])
    full = pair.capture()
    _rmsprop_missing(pair, -1, graph=partial)
    state = pair.opt.state_dict()
    assert state["step.2"] == 0 and not state["square_avg.2"].any()
    changed = 0
    for step in range(12):
        if _rmsprop_changes(pair, step):
            pair.step(graph=full)
            changed += 1
        _rmsprop_missing(pair, step, graph=partial)
    state = pair.opt.state_dict()
    assert state["step.2"] == changed and state["step.3"] == 13 + changed


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_clipping(device, replay):
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    # Without weight decay on the large parameter: clipping scales its
    # gradients to the size of weight_decay * p, their sum cancels in some
    # element, and the first step amplifies the rounding of the clipped
    # gradient, which differs between Ember and torch, about 1000 times.
    groups = [
        (1, {"momentum": 0.9, "centered": True, "weight_decay": 0.0}),
        (2, {"alpha": 0.95, "eps": 1e-4, "momentum": 0.5}),
    ]
    pair = Pair(RMSPROP, device, groups, lr=0.01, weight_decay=0.1)
    pair.clip = 5.0
    graph = pair.capture() if replay else None
    for _ in range(12):
        pair.step(graph=graph)


@pytest.mark.parametrize("saved", [0, 6])
@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_resume_matches_uninterrupted(device, saved):
    groups = [
        (1, {"momentum": 0.9, "centered": True, "alpha": 0.8}),
        (2, {"momentum": 0.5, "weight_decay": 0.1, "eps": 1e-4}),
    ]

    def active(step):
        return [0, 1] if step < 6 else None

    whole, resumed = (Pair(RMSPROP, device, groups, lr=0.01) for _ in range(2))
    for step in range(saved):
        whole.step(active(step))
        resumed.step(active(step))
    state = resumed.opt.state_dict()
    assert state["step.2"] == 0 and not state["square_avg.2"].any()
    # A fresh optimizer without momentum or centering takes the saved
    # settings and buffers.
    params = [ember.nn.Parameter(p.numpy(), device=device) for p in resumed.params]
    plain = ember.optim.RMSprop(
        [{"params": params[:1]}, {"params": params[1:]}], lr=1.0
    )
    with pytest.raises(ValueError):
        ember.optim.RMSprop(params, lr=1.0).load_state_dict(state)
    plain.load_state_dict(state)
    resumed.params, resumed.opt = params, plain
    resumed.check()
    with pytest.raises(ValueError):
        plain.param_groups[0]["centered"] = False
    with pytest.raises(ValueError):
        plain.param_groups[1]["momentum"] = 0.0
    for step in range(saved, 12):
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
def test_rmsprop_checkpoint(device, tmp_path):
    def build():
        ember.seed(5)
        model = ember.nn.Sequential(ember.nn.Linear(3, 3), ember.nn.Linear(3, 2))
        model.to(device)
        model[0].bias.requires_grad_(False)
        params = list(model.parameters())
        opt = ember.optim.RMSprop(
            [
                {"params": params[:2], "momentum": 0.9, "centered": True},
                {"params": params[2:], "alpha": 0.9},
            ],
            lr=0.01,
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
    assert int(saved["kind"]) == 2
    assert [int(saved[f"step.{i}"]) for i in range(4)] == [2, 0, 2, 2]
    new, resumed = build()
    assert ember.checkpoint.load(path, new, resumed) == 2
    with pytest.raises((TypeError, ValueError)):
        ember.checkpoint.load(path, build()[0], ember.optim.Adam(new.parameters()))
    for _ in range(3):
        update(model, opt)
        update(new, resumed)
    for key, value in model.state_dict(named=True).items():
        np.testing.assert_array_equal(new.state_dict(named=True)[key], value)
    for key, value in opt.state_dict().items():
        np.testing.assert_array_equal(resumed.state_dict()[key], value)


@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_structure_until_the_first_step(device):
    # torch reads centered and momentum at every step. Ember sizes its
    # buffers and selects the kernel with them, so they can change until
    # the first step and are fixed after it.
    pair = Pair(RMSPROP, device, [(2, {}), (1, {"momentum": 0.5})], lr=0.01)
    pair.set(0, "centered", True)
    pair.set(0, "momentum", 0.9)
    pair.set(1, "centered", True)
    pair.set(1, "centered", False)
    pair.set(1, "momentum", 0.0)
    state = pair.opt.state_dict()
    assert "grad_avg.0" in state and "momentum_buffer.1" in state
    assert "grad_avg.2" not in state and "momentum_buffer.2" not in state
    for _ in range(3):
        pair.step()
    before = pair.opt.state_dict()
    for group, key, value in [(0, "centered", False), (0, "momentum", 0.0)]:
        with pytest.raises(ValueError):
            pair.opt.param_groups[group][key] = value
    with pytest.raises(ValueError):
        pair.opt.param_groups[1]["momentum"] = 0.5
    with pytest.raises(ValueError):
        pair.opt.param_groups[1]["centered"] = True
    after = pair.opt.state_dict()
    assert after.keys() == before.keys()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value, strict=True)
    pair.set(0, "momentum", 0.5)
    pair.step()
    if device == "gpu":
        fresh = Pair(RMSPROP, device, [(3, {})])
        fresh.capture()
        with pytest.raises(ValueError):
            fresh.opt.param_groups[0]["centered"] = True


def test_rmsprop_validation_leaves_state_unchanged():
    p, q = ember.nn.Parameter([1.0, 2.0]), ember.nn.Parameter([3.0])
    for spec in [
        {"alpha": -0.1},
        {"alpha": np.nan},
        {"alpha": np.inf},
        {"eps": -1e-8},
        {"eps": np.inf},
        {"momentum": -0.1},
        {"momentum": 1e-50},
        {"weight_decay": -1.0},
        {"weight_decay": np.nan},
        {"lr": -1.0},
        {"centered": 1},
        {"betas": (0.9, 0.99)},
        {"nesterov": False},
    ]:
        with pytest.raises(ValueError):
            ember.optim.RMSprop([{"params": p, **spec}], lr=0.1)
    opt = ember.optim.RMSprop(
        [{"params": p, "momentum": 0.9, "centered": True}, {"params": q}],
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
        (first, "centered", False, ValueError),
        (second, "centered", True, ValueError),
        (first, "alpha", -1.0, ValueError),
        (first, "alpha", np.nan, ValueError),
        (first, "eps", -1.0, ValueError),
        (first, "weight_decay", np.inf, ValueError),
        (second, "momentum", np.nan, ValueError),
        (second, "params", (), KeyError),
        (second, "betas", (0.9, 0.99), KeyError),
        (second, "lr", -1.0, ValueError),
    ]:
        with pytest.raises(error):
            group[key] = bad
    legacy = {k: v for k, v in before.items() if k.startswith("shape.")}
    for bad in [
        {"momentum_buffer.1": np.zeros(1, np.float32)},
        {"grad_avg.1": np.zeros(1, np.float32)},
        {"square_avg.0": np.array([-1.0, 0], np.float32)},
        {"square_avg.1": np.array([np.nan], np.float32)},
        {"grad_avg.0": np.array([np.inf, 0], np.float32)},
        {"momentum_buffer.0": np.array([0, -np.inf], np.float32)},
        {"momentum_buffer.0": np.zeros(2, np.float64)},
        {"square_avg.0": np.zeros(3, np.float32)},
        {"step.1": np.array(-1, np.int64)},
        {"alpha": np.array([0.99, -1.0])},
        {"alpha": np.array([0.99, np.nan])},
        {"eps": np.array([1e-8, -1.0])},
        {"momentum": np.array([0.0, 0.0])},
        {"momentum": np.array([0.9, 0.5])},
        {"centered": np.array([False, False])},
        {"centered": np.array([1, 0], np.int64)},
        {"weight_decay": np.array([0.01, np.inf])},
        {"lr": np.array([0.1])},
    ]:
        with pytest.raises(ValueError):
            opt.load_state_dict(dict(before, **bad))
    for name in ("square_avg.1", "grad_avg.0", "momentum_buffer.0"):
        missing = dict(before)
        del missing[name]
        with pytest.raises(ValueError):
            opt.load_state_dict(missing)
    # RMSprop states have version 3 only.
    for version in (1, 2):
        old = {
            "version": np.array(version, np.int64),
            "kind": np.array(2, np.int64),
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
        "alpha": 0.99,
        "eps": 1e-8,
        "weight_decay": 0.01,
        "momentum": 0.9,
        "centered": True,
    }
    opt.step()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_alpha_rounds_once(device, replay):
    # torch rounds 1 - alpha, computed in float64, to float32: 2^-26 here.
    # Rounding this alpha to float32 first gives 1, a coefficient of 0, a
    # mean square of 0 and an infinite update.
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    zero = np.zeros(1, np.float32)
    pair = Pair(
        RMSPROP,
        device,
        [(1, {})],
        shapes=[(1,)],
        values=[zero],
        lr=2.0**-13,
        alpha=1 - 2.0**-26,
        eps=0.0,
    )
    graph = pair.capture() if replay else None
    big = np.full(1, 2.0**13, np.float32)
    pair.step(graph=graph, grads=[big])
    np.testing.assert_array_equal(pair.params[0].numpy(), [-1.0])
    np.testing.assert_array_equal(pair.opt.state_dict()["square_avg.0"], [1.0])
    # The state holds alpha in float64, from which loading computes the
    # coefficient again.
    if not replay:
        pair.resume(lr=2.0**-13)
    pair.step(graph=graph, grads=[big])
    np.testing.assert_array_equal(pair.opt.state_dict()["square_avg.0"], [2.0])


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_rmsprop_centered_variance_rounds_as_torch(device, replay):
    # With a constant gradient the mean square and the squared mean of the
    # gradient converge to 1, and their difference to 0. torch rounds
    # square_avg * alpha and buf * momentum on their own; contracting
    # either into a fused multiply-add made the variance -5.7e-14 at step
    # 142, and the parameter NaN.
    if replay and device == "cpu":
        pytest.skip("replays need a GPU")
    zero = np.zeros(1, np.float32)
    pair = Pair(
        RMSPROP,
        device,
        [(1, {})],
        shapes=[(1,)],
        values=[zero],
        lr=0.01,
        alpha=0.9,
        eps=1e-8,
        momentum=0.9,
        centered=True,
    )
    graph = pair.capture() if replay else None
    one = np.ones(1, np.float32)
    for _ in range(160):
        pair.step(graph=graph, grads=[one])
        state = pair.opt.state_dict()
        assert np.isfinite(pair.params[0].numpy()).all()
        assert np.isfinite(state["momentum_buffer.0"]).all()
