"""StepLR contract, exact seeds, paired snapshots and graph safety."""

import math

import numpy as np
import pytest

import ember
from ember.optim import Adagrad, Adam, AdamW, RMSprop, SGD
from ember.optim.lr_scheduler import StepLR
from ember.optim.lr_scheduler.base import _Progress, _Schedule
from ember.optim.lr_scheduler.state import _SEQUENTIAL_KINDS, _Kind
from ember.optim.lr_scheduler.step import _step_rates

GPU = pytest.param("gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU"))
KINDS = [SGD, RMSprop, Adam, AdamW, Adagrad]
FAULT_INJECTION = pytest.mark.skipif(
    not hasattr(ember._ext.SGD, "_fail_after"), reason="requires -D EMBER_OPTIM_TEST=1"
)


def _build(kind, device="cpu", **options):
    model = ember.nn.Linear(1, 1)
    model.to(device)
    opt = kind(
        [{"params": model.weight}, {"params": model.bias, "lr": 0.25}],
        lr=0.1,
        **options,
    )
    tape = ember.autograd.Tape()

    def update():
        opt.zero_grad()
        tape.backward(tape.param(model.weight).sum() + tape.param(model.bias).sum())
        opt.step()
        tape.reset()

    return model, opt, update


def _same(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


@pytest.mark.parametrize("kind", KINDS)
def test_all_seed_paths_and_optimizer_only_restore(kind):
    _, opt, _ = _build(kind)
    s = StepLR(opt, 1, 0.9)
    assert s.get_last_lr() == [0.1, 0.25]
    nearby = math.nextafter(0.1, 1.0)
    assert np.float32(nearby) == np.float32(0.1)
    opt.lr = nearby
    assert opt._opt.rates() == [nearby, nearby]
    opt.param_groups[1]["lr"] = 0.1
    assert opt._opt.rates() == [nearby, 0.1]
    # The full-row path includes a pre-step buffer replacement for SGD/RMSprop.
    key = "momentum" if kind in (SGD, RMSprop) else "weight_decay"
    opt.param_groups[1][key] = 0.7
    assert opt._opt.rates() == [nearby, 0.1]
    assert s.get_last_lr() == [0.1, 0.25]
    saved = opt.state_dict()
    assert saved["version"] == 3
    opt.lr = 0.5
    opt.load_state_dict(saved)
    fresh = StepLR(opt, 1, 0.9)
    assert fresh.get_last_lr() == [nearby, 0.1]
    np.testing.assert_array_equal(fresh.state_dict(step=7)["bases"], [nearby, 0.1])
    fresh.step()
    assert fresh.get_last_lr() == [nearby * 0.9, 0.1 * 0.9]


@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
def test_rates_used_across_boundaries(device, replay):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    model, opt, update = _build(SGD, device)
    s = StepLR(opt, 2, 0.9)
    run = ember.capture(update).replay if replay else update
    rates = [0.1, 0.25]
    expected = [p.numpy().copy() for p in model.parameters()]
    for t in range(7):
        if t == 1:
            opt.param_groups[1]["lr"] = rates[1] = 0.125
        assert s.last_epoch == t
        run()
        for p, value, rate in zip(model.parameters(), expected, rates):
            value -= np.float32(rate)
            np.testing.assert_array_equal(p.numpy(), value)
        s.step()
        if t % 2:
            rates = [rate * 0.9 for rate in rates]
        s.get_last_lr().clear()
        assert s.get_last_lr() == rates == opt._opt.rates()
    assert rates[0] == 0.07290000000000002
    bases = (0.1, 0.25)
    proposal = _step_rates(6, 2, 0.9, bases, rates, explicit=True)
    assert proposal == _step_rates(6, 2, 0.9, bases, rates, explicit=True)
    assert proposal[0] == 0.1 * 0.9**3
    assert s.last_epoch == 7 and s.get_last_lr() == rates
    s._advance(6, explicit=True)
    assert s.get_last_lr() == list(proposal)


def test_explicit_epoch_uses_torch_closed_form():
    torch = pytest.importorskip("torch")
    _, opt, _ = _build(SGD)
    s = StepLR(opt, 2, 0.9)
    ref = torch.optim.SGD(
        [{"params": [torch.zeros(1)], "lr": lr} for lr in (0.1, 0.25)]
    )
    schedule = torch.optim.lr_scheduler.StepLR(ref, 2, 0.9)
    opt.lr = 0.5
    for epoch in (6, 0, 1, 2, 3):
        ref.step()
        with pytest.warns(UserWarning, match="epoch"):
            schedule.step(epoch)
        s._advance(epoch, explicit=True)
        assert s.get_last_lr() == schedule.get_last_lr()


def test_validation_precedes_every_write():
    _, opt, _ = _build(AdamW, betas=(0.81234567891, 0.99123456789))
    for size, gamma in [
        (0, 1),
        (1.5, 0),
        (True, 1),
        (1, -1),
        (1, math.nan),
        (1, math.inf),
    ]:
        with pytest.raises(ValueError):
            StepLR(opt, size, gamma)
    s = StepLR(opt, 1, 3e38)
    before = opt.state_dict()
    # The first group accepts the rate; only the second step size overflows.
    with pytest.raises(ValueError, match="step size"):
        s.step()
    with pytest.raises(Exception, match="overflow"):
        opt._opt.schedule([3e37, 7.5e37], [])
    with pytest.raises(ValueError, match="betas"):
        s._apply(_Progress(1, 2, (0.2, 0.3)), (0.5, 1.0))
    assert s.last_epoch == 0
    assert opt._opt.rates() == [0.1, 0.25]
    _same(before, opt.state_dict())
    s._apply(_Progress(1, 2, (0.2, 0.3)), (0.5, 0.0))
    assert opt.param_groups[1]["betas"] == (0.0, 0.99123456789)
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_strict_snapshot_rejects_before_mutation():
    _, opt, _ = _build(SGD)
    s = StepLR(opt, 3)
    s.step()
    snapshot = s.state_dict(step=71)
    with pytest.raises(ValueError, match="step"):
        s.load_state_dict(snapshot, step=72)
    for key, bad in [
        ("version", 2),
        ("kind", 2),
        ("optimizer_kind", 1),
        ("group_sizes", [2, 1]),
        ("bases", [math.nan, 0.2]),
        ("last", [-1.0, 0.2]),
        ("last", [0.1]),
        ("calls", 1),
        ("last_epoch", -1),
        ("step_size", 4),
        ("gamma", 0.5),
        ("initialized", np.uint8(0)),
        ("child.0.kind", 1),
        ("step", np.float64(71)),
        ("current", [math.nextafter(0.1, 1.0), 0.25]),
    ]:
        with pytest.raises(ValueError):
            s.load_state_dict({**snapshot, key: np.array(bad)}, step=71)
        _same(snapshot, s.state_dict(step=71))


@pytest.mark.parametrize("device", ["cpu", GPU])
def test_history_round_trip(tmp_path, device):
    class History(_Schedule):
        _kind = _Kind.PLATEAU
        _history_keys = ("counters", "best")

        def _configuration(self):
            return {
                "factor": np.array(0.25),
                "counters": np.array(self._progress.integers, np.int64),
                "best": np.array(self._progress.floats[0], np.float64),
            }

        def _unpack(self, data):
            if (data["counters"] < 0).any():
                raise ValueError("invalid counters")
            return _Progress(
                int(data["last_epoch"]),
                int(data["calls"]),
                tuple(data["last"].tolist()),
                tuple(data["counters"].tolist()),
                (float(data["best"]),),
            )

    _, opt, _ = _build(SGD, device)
    s = History(opt, integers=(0, 0), floats=(math.inf,))
    tick = _Progress(1, 2, (0.5, 0.125), (3, 4), (0.875,))
    if device == "gpu" and hasattr(opt._opt, "_fail_after"):
        opt._opt._fail_after(1)
        with pytest.raises(Exception, match="injected"):
            s._apply(tick)
        assert s._progress == _Progress(0, 1, (0.1, 0.25), (0, 0), (math.inf,))
        s.recover()
    else:
        s._apply(tick)
    saved = s.state_dict(step=9)
    np.savez(tmp_path / "history.npz", **saved)
    _, fresh, _ = _build(SGD, device)
    resumed = History(fresh, integers=(0, 0), floats=(math.inf,))
    fresh.load_state_dict(opt.state_dict())
    for key, bad in [
        ("best", [0.75]),
        ("best", np.float32(0.75)),
        ("counters", [1, -1]),
        ("factor", 0.5),
    ]:
        with pytest.raises(ValueError, match=key):
            resumed.load_state_dict({**saved, key: np.array(bad)}, step=9)
        assert resumed.last_epoch == 0 and fresh._bases is None
    with np.load(tmp_path / "history.npz", allow_pickle=False) as data:
        resumed.load_state_dict(data, step=9)
    assert resumed._progress == tick
    _same(saved, resumed.state_dict(step=9))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", ["cpu", GPU])
@pytest.mark.parametrize("ticks", [1, 2])
def test_paired_resume(tmp_path, kind, device, ticks):
    model, opt, update = _build(kind, device)
    s = StepLR(opt, 2, 0.9)
    run = ember.capture(update).replay if device == "gpu" else update
    for _ in range(ticks):
        run()
        s.step()
    opt.param_groups[1]["lr"] = 0.123456789
    checkpoint, sidecar = tmp_path / "run.npz", tmp_path / "lr.npz"
    ember.checkpoint.save(checkpoint, model, opt, step=ticks)
    np.savez(sidecar, **s.state_dict(step=ticks))
    other, fresh, next_update = _build(kind, device)
    resumed = StepLR(fresh, 2, 0.9)
    if device == "gpu":
        stale = ember.capture(next_update)
    k = ember.checkpoint.load(checkpoint, other, fresh)
    with np.load(sidecar, allow_pickle=False) as state:
        resumed.load_state_dict(state, step=k)
    if device == "gpu":
        with pytest.raises(Exception, match="recapture"):
            stale.replay()
        next_update = ember.capture(next_update).replay
    for _ in range(2):
        assert s.get_last_lr() == resumed.get_last_lr()
        assert opt._opt.rates() == fresh._opt.rates()
        run()
        next_update()
        _same(model.state_dict(), other.state_dict())
        _same(opt.state_dict(), fresh.state_dict())
        s.step()
        resumed.step()
        _same(s.state_dict(step=k + 1), resumed.state_dict(step=k + 1))
        k += 1


def test_tick_zero_validates_before_seeding():
    assert _SEQUENTIAL_KINDS == {1, 2, 3, 4, 5, 6, 9}
    _, opt, _ = _build(Adam)
    before = opt.state_dict()
    with pytest.raises(ValueError, match="betas"):
        _Schedule(opt, (0.2, 0.3), (0.7, 1.0), (0.4, 0.5))
    assert opt._bases is None
    _same(before, opt.state_dict())
    s = _Schedule(opt, (0.2, 0.3), (0.7, 0.0), (0.4, 0.5))
    assert opt._bases == (0.4, 0.5)
    assert s.get_last_lr() == opt._opt.rates() == [0.2, 0.3]
    assert opt.param_groups[1]["betas"] == (0.0, 0.999)


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_failed_constructor_is_optimizer_owned():
    _, opt, update = _build(Adam, "gpu")
    existing = StepLR(opt, 1)
    graph = ember.capture(update)
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        _Schedule(opt, (0.2, 0.3), (0.7, 0.0), (0.4, 0.5))
    assert opt._bases == (0.1, 0.25)
    assert [group["lr"] for group in opt.param_groups] == [0.1, 0.25]
    with pytest.raises(Exception, match="incomplete"):
        graph.replay()
    with pytest.raises(RuntimeError, match="no matching"):
        existing.recover()
    opt.recover()
    assert opt._bases == (0.1, 0.25)
    assert opt._opt.rates() == [0.2, 0.3]
    assert [group["lr"] for group in opt.param_groups] == [0.2, 0.3]
    assert opt.param_groups[1]["betas"] == (0.0, 0.999)
    graph.replay()


def _rates(opt):
    """The group rates, after checking that Python and native agree exactly."""
    rates = [group["lr"] for group in opt.param_groups]
    assert opt._opt.rates() == rates
    return rates


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_scale_lr_keeps_ratios_and_bases(kind, device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    _, opt, _ = _build(kind, device)
    opt.param_groups[1]["lr"] = 0.02
    s = StepLR(opt, 1, 0.3)
    opt.scale_lr(0.5)
    assert _rates(opt) == [0.05, 0.01]
    assert opt._bases == (0.1, 0.02) and s.get_last_lr() == [0.1, 0.02]
    s.step()
    assert _rates(opt) == s.get_last_lr() == [0.05 * 0.3, 0.01 * 0.3]
    # A factor that does not scale exactly rounds once in both languages.
    opt.scale_lr(1 / 3)
    before = [0.05 * 0.3 * (1 / 3), 0.01 * 0.3 * (1 / 3)]
    assert _rates(opt) == before
    for factor in (0, -0.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="factor"):
            opt.scale_lr(factor)
    assert _rates(opt) == before
    # 1e20 overflows only the second group, in float32. 1e300 overflows both,
    # the second one also in float64.
    opt.param_groups[1]["lr"] = 1e30
    for factor in (1e20, 1e300):
        with pytest.raises(ValueError):
            opt.scale_lr(factor)
    assert _rates(opt) == [before[0], 1e30]
    opt.lr = 0.5
    opt.scale_lr(0.5)
    assert opt.lr == 0.25 and _rates(opt) == [0.25, 0.25]


def test_scale_lr_yields_to_a_schedule_computed_from_the_bases():
    _, opt, _ = _build(SGD)
    s = ember.optim.lr_scheduler.LambdaLR(opt, lambda t: 1 / (1 + t))
    opt.scale_lr(0.25)
    assert _rates(opt) == [0.025, 0.0625]
    s.step()
    assert _rates(opt) == [0.05, 0.125]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_scale_lr_reaches_the_next_update(device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    model, opt, update = _build(SGD, device)
    weight, bias = model.weight.numpy().copy(), model.bias.numpy().copy()
    run = ember.capture(update).replay if device == "gpu" else update
    for scale in (0.5, 0.25):
        opt.scale_lr(0.5)
        run()
        weight -= 0.1 * scale
        bias -= 0.25 * scale
        np.testing.assert_allclose(model.weight.numpy(), weight, atol=1e-6)
        np.testing.assert_allclose(model.bias.numpy(), bias, atol=1e-6)
    if device == "gpu":
        with pytest.raises(Exception, match="capture"):
            ember.capture(lambda: opt.scale_lr(0.5))
        assert _rates(opt) == [0.025, 0.0625]


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_failed_scale_recovers_once():
    model, opt, update = _build(Adam, "gpu")
    s = StepLR(opt, 1, 0.5)
    graph = ember.capture(update)
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        opt.scale_lr(0.5)
    assert [group["lr"] for group in opt.param_groups] == [0.1, 0.25]
    for action in (lambda: opt.scale_lr(0.5), graph.replay, s.step):
        with pytest.raises(Exception, match="incomplete"):
            action()
    with pytest.raises(RuntimeError, match="no matching"):
        s.recover()
    opt.recover()
    assert _rates(opt) == [0.05, 0.125] and s.last_epoch == 0
    before = model.bias.numpy().copy()
    graph.replay()
    np.testing.assert_allclose(model.bias.numpy(), before - 0.125, atol=1e-6)


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
@pytest.mark.parametrize("kind,after", [(SGD, 1), (Adam, 1), (Adam, 2)])
def test_failed_enqueue_recovery(kind, after):
    model, opt, update = _build(kind, "gpu")
    s = StepLR(opt, 1, 0.5)
    graph = ember.capture(update)
    saved = opt.state_dict()
    opt._opt._fail_after(after)
    with pytest.raises(Exception, match="injected"):
        s.step()
    assert s.last_epoch == 0
    assert [group["lr"] for group in opt.param_groups] == [0.1, 0.25]
    for action in [
        opt.step,
        graph.replay,
        s.step,
        opt.state_dict,
        lambda: s.state_dict(step=1),
        lambda: setattr(opt, "lr", 0.3),
        lambda: opt.param_groups[1].__setitem__("lr", 0.4),
    ]:
        with pytest.raises(Exception, match="incomplete"):
            action()
    with pytest.raises(RuntimeError):
        opt.recover()
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        s.recover()
    s.recover()
    assert s.last_epoch == 1 and s.get_last_lr() == opt._opt.rates() == [0.05, 0.125]
    before = model.bias.numpy().copy()
    graph.replay()
    np.testing.assert_allclose(model.bias.numpy(), before - 0.125, atol=1e-6)
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        opt.lr = 0.25
    opt.recover()
    assert opt.lr == 0.25 and opt._opt.rates() == [0.25, 0.25]
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        s.step()
    opt.load_state_dict(saved)
    opt.lr = 0.5
    with pytest.raises(Exception, match="recapture"):
        graph.replay()


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_capture_guards_and_lifetime():
    model, opt, update = _build(SGD, "gpu")
    s = StepLR(opt, 5)
    with pytest.raises(Exception, match="capture"):
        ember.capture(s.step)
    assert s.last_epoch == 0
    graph = ember.capture(update)
    output = ember.Tensor.zeros((1,), device="gpu")
    source = ember.Tensor([3.0], device="gpu")
    inference = ember.capture(lambda: output.copy_from(source))
    opt.load_state_dict(opt.state_dict())
    with pytest.raises(Exception, match="recapture"):
        graph.replay()
    inference.replay()
    np.testing.assert_array_equal(output.numpy(), [3.0])
    graph = ember.capture(update)
    before = model.bias.numpy().copy()
    del update, opt, s
    graph.replay()
    np.testing.assert_array_equal(model.bias.numpy(), before - 0.25)
