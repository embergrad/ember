"""OneCycleLR against live torch, including every optimizer update."""

import math
from contextlib import nullcontext

import numpy as np
import pytest

import ember
from ember.optim import Adagrad, Adam, AdamW, RMSprop, SGD
from ember.optim.lr_scheduler import StepLR
from ember.optim.lr_scheduler.lr_onecycle import OneCycleLR
from test_lr_scheduler import _build, _same


def _bits(actual, expected):
    np.testing.assert_array_equal(
        np.asarray(actual, np.float64).view(np.uint64),
        np.asarray(expected, np.float64).view(np.uint64),
    )


@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
@pytest.mark.parametrize("kind", [SGD, RMSprop, Adam, AdamW, Adagrad])
@pytest.mark.parametrize("three_phase", [False, True])
@pytest.mark.parametrize("strategy", ["cos", "linear"])
def test_live_updates(kind, device, replay, three_phase, strategy):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    torch = pytest.importorskip("torch")
    from test_optimizer_adagrad import ExactPair, ieee_sqrt
    from test_optimizer_parity import ADAM, ADAMW, RMSPROP, SGD as SGD_PAIR, Pair

    groups = [(1, {"lr": 0.125}), (1, {"lr": 0.2})]
    if kind is Adagrad:
        # Let torch install its scheduler wrapper on the original bound method.
        pair = ExactPair(device, groups, exact=False, shapes=[(7,), (11,)])
        pair.exact = True
    else:
        spec = {SGD: SGD_PAIR, RMSprop: RMSPROP, Adam: ADAM, AdamW: ADAMW}[kind]
        if spec.exact:
            groups[1][1]["betas"] = (0.8, 0.98123456789)
        pair = Pair(spec, device, groups, shapes=[(7,), (11,)], lr=0.1)
    options = dict(
        max_lr=[0.1, 0.037],
        total_steps=11,
        three_phase=three_phase,
        anneal_strategy=strategy,
        cycle_momentum=kind is not Adagrad,
        base_momentum=(0.8, 0.72),
        max_momentum=[0.95, 0.93],
        div_factor=3.1,
        final_div_factor=1.25,
    )
    ours = OneCycleLR(pair.opt, **options)
    ref = torch.optim.lr_scheduler.OneCycleLR(pair.torch_opt, **options)
    graph = pair.capture() if replay else None
    for t in range(12):
        assert ours.last_epoch == ref.last_epoch == t
        ours.get_last_lr().clear()
        _bits(ours.get_last_lr(), ref.get_last_lr())
        _bits(pair.opt._opt.rates(), ref.get_last_lr())
        for a, b in zip(pair.opt.param_groups, pair.torch_opt.param_groups):
            _bits(a["lr"], b["lr"])
            if kind is not Adagrad:
                key = "betas" if pair.kind.exact else "momentum"
                _bits(a[key], b[key])
        if t == 11:
            break
        # Pair.step rewraps both betas in ExactBeta on every Adam update.
        with ieee_sqrt() if kind is Adagrad else nullcontext():
            pair.step(graph=graph)
        if pair.kind.exact:
            for group in pair.torch_opt.param_groups:
                group["betas"] = tuple(map(float, group["betas"]))
        ours.step()
        ref.step()
    with pytest.raises(ValueError, match="total_steps"):
        ours.step()
    assert ours.last_epoch == 11


@pytest.mark.parametrize("kind", [SGD, RMSprop])
def test_structural_change_rejects_both_rows(kind):
    _, opt, update = _build(kind)
    s = OneCycleLR(opt, [0.1, 0.2], epochs=2, steps_per_epoch=5, base_momentum=[0.5, 0])
    assert s.total_steps == 10
    assert "momentum_buffer.1" in opt.state_dict()
    update()
    s.step()
    update()
    before = opt.state_dict()
    with pytest.raises(ValueError, match="momentum"):
        s.step()
    assert s.last_epoch == 1
    _same(before, opt.state_dict())


@pytest.mark.parametrize("bad_beta", [False, True])
def test_invalid_extrapolation_holds_all_groups(bad_beta):
    _, opt, update = _build(AdamW)
    StepLR(opt, 2)
    s = OneCycleLR(
        opt,
        [0.1, 0.25],
        total_steps=10,
        anneal_strategy="linear",
        div_factor=2 if bad_beta else 25,
        final_div_factor=1 if bad_beta else 1e4,
        base_momentum=[0.75, 0],
        max_momentum=[0.875, 0.99],
    )
    for _ in range(9):
        update()
        s.step()
        if s.last_epoch == 2:
            assert opt.param_groups[1]["betas"][0] == 0
    update()
    before = opt.state_dict()
    previous = s.get_last_lr()
    rates, momentum = s._proposal(10)
    if bad_beta:
        assert min(rates) > 0 and momentum[0] < 1 < momentum[1]
    else:
        assert rates[0] < 0
    s.step()
    _same(before, opt.state_dict())
    assert s.last_epoch == 10 and s.get_last_lr() == previous
    with pytest.raises(ValueError):
        s.step()
    _same(before, opt.state_dict())


def test_validation_precedes_initialization():
    _, opt, _ = _build(Adam)
    before = opt.state_dict()
    for bad in [
        {"total_steps": None},
        {"total_steps": 0},
        {"total_steps": True},
        {"total_steps": 1.5},
        {"total_steps": None, "epochs": 2**62, "steps_per_epoch": 2},
        {"pct_start": 0.1},
        {"pct_start": 1.0},
        {"pct_start": 0.55, "three_phase": True},
        {"pct_start": math.nan},
        {"anneal_strategy": "exp"},
        {"div_factor": 0},
        {"final_div_factor": math.inf},
        {"max_lr": [0.1]},
        {"max_lr": [0.1, -0.1]},
        {"base_momentum": [0.8]},
        {"max_momentum": [0.8, 1]},
    ]:
        with pytest.raises(ValueError):
            OneCycleLR(opt, **{"max_lr": 0.1, "total_steps": 10, **bad})
        _same(before, opt.state_dict())
        assert opt._bases is None
    _, ada, _ = _build(Adagrad)
    with pytest.raises(ValueError, match="cycle_momentum=False"):
        OneCycleLR(ada, 0.1, 10)
    assert ada._bases is None
