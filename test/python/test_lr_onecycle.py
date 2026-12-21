"""OneCycleLR against live torch, including every optimizer update."""

import math
from contextlib import nullcontext

import numpy as np
import pytest

import ember
from ember.optim import Adagrad, Adam, AdamW, RMSprop, SGD
from ember.optim.lr_scheduler import StepLR
from ember.optim.lr_scheduler.lr_onecycle import OneCycleLR
from test_lr_scheduler import FAULT_INJECTION, GPU, _build, _same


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
@pytest.mark.parametrize("strategy", ["cos", "linear"])
def test_structural_change_rejected_before_initialization(kind, strategy):
    _, opt, _ = _build(kind)
    before = opt.state_dict()
    for options in [
        dict(epochs=2, steps_per_epoch=5, base_momentum=[0.5, 0]),
        dict(total_steps=11, max_momentum=[0.75, 0]),
    ]:
        with pytest.raises(ValueError, match="momentum cannot switch"):
            OneCycleLR(opt, [0.1, 0.2], anneal_strategy=strategy, **options)
        _same(before, opt.state_dict())
        assert opt._bases is None


@pytest.mark.parametrize("kind", [SGD, RMSprop])
@pytest.mark.parametrize("pct_start", [0.29, 0.07])
def test_cosine_rounds_to_zero_on_either_side_of_peak(kind, pct_start):
    _, opt, update = _build(kind)
    before = opt.state_dict()
    options = dict(total_steps=100, pct_start=pct_start, base_momentum=0)
    with pytest.raises(ValueError, match="momentum cannot switch"):
        OneCycleLR(opt, 0.1, **options)
    _same(before, opt.state_dict())
    assert opt._bases is None

    # The same tick on the linear curve still has positive momentum.
    s = OneCycleLR(opt, 0.1, anneal_strategy="linear", **options)
    for _ in range(round(pct_start * 100) - 1):
        update()
        s.step()
    assert 0 < opt.param_groups[0]["momentum"] < 1e-15


@pytest.mark.parametrize("kind", [SGD, RMSprop])
def test_manual_buffer_change_before_first_update_still_blocks_tick(kind):
    _, opt, update = _build(kind)
    s = OneCycleLR(opt, [0.1, 0.2], 10)
    opt.param_groups[1]["momentum"] = 0
    update()
    before = opt.state_dict()
    with pytest.raises(ValueError, match="momentum buffers"):
        s.step()
    assert s.last_epoch == 0
    _same(before, opt.state_dict())


@pytest.mark.parametrize("kind", [SGD, RMSprop])
def test_fractional_peak_and_constant_zero_keep_buffer_layout(kind):
    _, opt, update = _build(kind)
    s = OneCycleLR(opt, 0.1, 11, base_momentum=0, max_momentum=[0, 0.95])
    assert "momentum_buffer.0" not in opt.state_dict()
    assert "momentum_buffer.1" in opt.state_dict()
    for _ in range(11):
        update()
        s.step()
        assert opt.param_groups[0]["momentum"] == 0
        assert opt.param_groups[1]["momentum"] > 0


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
        {"pct_start": 1.0, "three_phase": True},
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


@pytest.mark.parametrize("kind", [SGD, RMSprop, Adam, AdamW, Adagrad])
@pytest.mark.parametrize("device", ["cpu", GPU])
@pytest.mark.parametrize("tick", [2, 3, 4, 5])
def test_paired_resume(tmp_path, kind, device, tick):
    options = dict(
        max_lr=[0.1, 0.025],
        total_steps=10,
        cycle_momentum=kind is not Adagrad,
        three_phase=True,
    )
    model, opt, update = _build(kind, device)
    s = OneCycleLR(opt, **options)
    run = ember.capture(update).replay if device == "gpu" else update
    for _ in range(tick):
        run()
        s.step()
    # The live row may differ from the last scheduled row at save time.
    opt.param_groups[1]["lr"] = 0.0123456789
    if kind in (Adam, AdamW):
        opt.param_groups[1]["betas"] = (0.812345678901, 0.98123456789)
    elif kind is not Adagrad:
        opt.param_groups[1]["momentum"] = 0.812345678901
    checkpoint, sidecar = tmp_path / "run.npz", tmp_path / "lr.npz"
    ember.checkpoint.save(checkpoint, model, opt, step=2 * tick)
    np.savez(sidecar, **s.state_dict(step=2 * tick))
    other, fresh, next_update = _build(kind, device)
    resumed = OneCycleLR(fresh, **options)
    k = ember.checkpoint.load(checkpoint, other, fresh)
    with np.load(sidecar, allow_pickle=False) as state:
        with pytest.raises(ValueError, match="step"):
            resumed.load_state_dict(state, step=k + 1)
        resumed.load_state_dict(state, step=k)
    if device == "gpu":
        next_update = ember.capture(next_update).replay
    _same(s.state_dict(step=k), resumed.state_dict(step=k))
    for _ in range(2):
        _bits(opt._opt.rates(), fresh._opt.rates())
        run()
        next_update()
        _same(model.state_dict(), other.state_dict())
        _same(opt.state_dict(), fresh.state_dict())
        s.step()
        resumed.step()
        k += 1
        _same(s.state_dict(step=k), resumed.state_dict(step=k))


def test_snapshot_rejects_incompatible_rows_and_phases():
    _, opt, update = _build(Adam)
    s = OneCycleLR(opt, [0.1, 0.2], 11)
    update()
    s.step()
    state = s.state_dict(step=17)
    assert state["kind"] == 10
    _bits(state["bases"], [0.1 / 25, 0.2 / 25])
    for key, bad in [
        ("last_momentum", [0.8, 1]),
        ("current_momentum", [0.8, 0.8]),
        ("phase_ends", [2.0, 10.0]),
        ("bases", [0.1, 0.2]),
        ("calls", 1),
        ("total_steps", 12),
    ]:
        with pytest.raises(ValueError):
            s.load_state_dict({**state, key: np.array(bad)}, step=17)
        _same(state, s.state_dict(step=17))
    beta1, beta2 = opt.param_groups[1]["betas"]
    opt.param_groups[1]["betas"] = (math.nextafter(beta1, 1), beta2)
    with pytest.raises(ValueError, match="current_momentum"):
        s.load_state_dict(state, step=17)


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_final_enqueue_failure_is_not_an_invalid_extrapolation():
    _, opt, update = _build(AdamW, "gpu")
    s = OneCycleLR(opt, [0.1, 0.025], 10)
    graph = ember.capture(update)
    for _ in range(9):
        graph.replay()
        s.step()
    graph.replay()
    opt._opt._fail_after(5)
    with pytest.raises(Exception, match="injected"):
        s.step()
    assert s.last_epoch == 9
    with pytest.raises(Exception, match="incomplete"):
        graph.replay()
    with pytest.raises(Exception, match="incomplete"):
        s.state_dict(step=10)
    s.recover()
    rates, momentum = s._proposal(10)
    assert s.last_epoch == 10
    _bits(s.get_last_lr(), rates)
    _bits(s.state_dict(step=10)["last_momentum"], momentum)
    _bits([g["betas"][0] for g in opt.param_groups], momentum)
