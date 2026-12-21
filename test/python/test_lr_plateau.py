"""Live metric comparisons and validation-history resume."""

import math

import numpy as np
import pytest

import ember
from ember.optim import SGD
from ember.optim.lr_scheduler.lr_plateau import ReduceLROnPlateau
from test_lr_scheduler import FAULT_INJECTION, _build, _same


@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("threshold_mode", ["rel", "abs"])
def test_live_history(device, replay, mode, threshold_mode):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    torch = pytest.importorskip("torch")
    model, opt, update = _build(SGD, device)
    ref = torch.optim.SGD([{"params": [torch.zeros(1)], "lr": r} for r in (0.1, 0.25)])
    config = dict(
        mode=mode,
        factor=0.4,
        threshold=0.25,
        threshold_mode=threshold_mode,
        patience=1,
        cooldown=2,
        min_lr=[0.02, 0.1],
    )
    s = ReduceLROnPlateau(opt, **config)
    reference = torch.optim.lr_scheduler.ReduceLROnPlateau(ref, **config)
    run = ember.capture(update).replay if replay else update
    expected = [p.numpy().copy() for p in model.parameters()]
    sign = 1 if mode == "max" else -1
    tie = 2 + sign * (0.25 if threshold_mode == "abs" else 0.5)
    for t, metric in enumerate([2, tie, math.nan, 2 + sign, 2, 2, 2, 2, 2, 2, 2]):
        rates = reference.get_last_lr()
        s.get_last_lr().clear()
        assert s.last_epoch == t
        assert np.array(s.get_last_lr()).tobytes() == np.array(rates).tobytes()
        assert opt._opt.rates() == rates
        run()
        for p, value, rate in zip(model.parameters(), expected, rates):
            value -= np.float32(rate)
            np.testing.assert_array_equal(p.numpy(), value)
        s.step(metric)
        reference.step(metric)
        assert s.best == reference.best
        assert s.num_bad_epochs == reference.num_bad_epochs
        assert s.cooldown_counter == reference.cooldown_counter
    assert s.get_last_lr() == [0.02, 0.1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "auto"},
        {"threshold_mode": "fraction"},
        {"threshold": math.nan},
        {"cooldown": -1},
        {"patience": True},
        {"factor": 1},
        {"factor": -0.2},
        {"min_lr": [0.1]},
        {"min_lr": [0.1, math.inf]},
        {"eps": -1},
    ],
)
def test_invalid_configuration(kwargs):
    _, opt, _ = _build(SGD)
    with pytest.raises(ValueError):
        ReduceLROnPlateau(opt, **kwargs)
    assert opt._bases is None


def test_strict_eps_and_host_input():
    _, opt, _ = _build(SGD)
    s = ReduceLROnPlateau(opt, patience=0, factor=0.5, eps=0.0625)
    for bad in (ember.Tensor([1.0]), "1", True):
        with pytest.raises(TypeError):
            s.step(bad)
    assert s.last_epoch == 0
    opt.param_groups[0]["lr"] = 0.125
    s.step(math.nan)
    assert s.get_last_lr() == [0.125, 0.125]


@pytest.mark.parametrize("ticks", [0, 2, 3, 4])
def test_resume_and_invalid_history(tmp_path, ticks):
    _, opt, _ = _build(SGD)
    s = ReduceLROnPlateau(opt, patience=1, cooldown=2)
    for _ in range(ticks):
        s.step(1.0)
    state = s.state_dict(step=17)
    for key, bad in [
        ("best", math.nan),
        ("cooldown_counter", 3),
        ("num_bad_epochs", 2),
        ("mode", np.uint8(1)),
        ("factor", 0.7),
        ("calls", 0),
    ]:
        with pytest.raises(ValueError):
            s.load_state_dict({**state, key: np.array(bad)}, step=17)
        _same(state, s.state_dict(step=17))
    np.savez(tmp_path / "plateau.npz", **state)
    _, fresh, _ = _build(SGD)
    resumed = ReduceLROnPlateau(fresh, patience=1, cooldown=2)
    fresh.load_state_dict(opt.state_dict())
    with np.load(tmp_path / "plateau.npz", allow_pickle=False) as data:
        resumed.load_state_dict(data, step=17)
    for t in range(5):
        s.step(1.0)
        resumed.step(1.0)
        _same(s.state_dict(step=t + 18), resumed.state_dict(step=t + 18))


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_capture_rejected_before_metric_update():
    _, opt, _ = _build(SGD, "gpu")
    s = ReduceLROnPlateau(opt, patience=1, cooldown=2)
    before = s.state_dict(step=0)
    with pytest.raises(Exception, match="capture"):
        ember.capture(lambda: s.step(0.1))
    _same(before, s.state_dict(step=0))


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_failed_write_stages_history():
    _, opt, _ = _build(SGD, "gpu")
    s = ReduceLROnPlateau(opt, patience=1, cooldown=2)
    s.step(1.0)
    s.step(1.0)
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        s.step(1.0)
    assert (s.last_epoch, s.num_bad_epochs, s.cooldown_counter) == (2, 1, 0)
    s.recover()
    assert (s.last_epoch, s.num_bad_epochs, s.cooldown_counter) == (3, 0, 2)
    assert s.get_last_lr() == [0.1 * 0.1, 0.025]
