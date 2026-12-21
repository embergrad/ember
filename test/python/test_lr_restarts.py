"""Fractional restart jumps, growing cycles and interleaved implicit ticks."""

import math

import numpy as np
import pytest

from ember.optim import SGD
from ember.optim.lr_scheduler.lr_restarts import CosineAnnealingWarmRestarts
from test_lr_decay import MODES, _live, _resume
from test_lr_scheduler import _build


@pytest.mark.parametrize("device,replay", MODES)
@pytest.mark.parametrize(
    "first,mult,ticks",
    [
        (1, 10, [None, 1.5, None, 11, 110.5, 111, None, None]),
        (1, 10, [None, math.nextafter(111, math.inf), None]),
        (1, 2, [None, math.nextafter(3, 0), None]),
        (3, 1, [None, 2.75, None, 6, 7.125, None, 0.5, None]),
        (3, 2, [None, 2.5, None, 8.5, None, 9, 1.25, None]),
    ],
)
def test_restarts(tmp_path, device, replay, first, mult, ticks):
    kwargs = dict(T_0=first, T_mult=mult, eta_min=0.0123)
    _live(CosineAnnealingWarmRestarts, kwargs, device, replay, ticks)
    for count in (2, 3, 5, 6):
        if count > len(ticks):
            break
        _resume(
            tmp_path,
            CosineAnnealingWarmRestarts,
            kwargs,
            device,
            replay,
            ticks[:count],
            9,
        )


def test_invalid_jumps_leave_phase_unchanged():
    _, opt, _ = _build(SGD)
    for bad in (0, -1, 1.5, True, 2**63):
        with pytest.raises(ValueError):
            CosineAnnealingWarmRestarts(opt, bad)
        with pytest.raises(ValueError):
            CosineAnnealingWarmRestarts(opt, 3, bad)
    s = CosineAnnealingWarmRestarts(opt, 3, 2)
    s.step(4.25)
    for bad in (True, -1, math.inf, math.nan, 2**63):
        with pytest.raises(ValueError):
            s.step(bad)
        assert (s.last_epoch, s.T_i, s.T_cur) == (4, 6, 1.25)
    s.step()
    assert (s.last_epoch, s.T_i, s.T_cur) == (5, 6, 2.25)


def test_restore_rejects_invalid_phase_before_commit():
    _, opt, _ = _build(SGD)
    s = CosineAnnealingWarmRestarts(opt, 3, 2)
    s.step(8.5)
    state = s.state_dict(step=7)
    for key, bad in [
        ("T_i", 0),
        ("T_i", 7),
        ("T_cur", math.nan),
        ("T_cur", 6.5),
        ("T_mult", 3),
    ]:
        with pytest.raises(ValueError):
            s.load_state_dict({**state, key: np.array(bad)}, step=7)
        assert (s.last_epoch, s.T_i, s.T_cur) == (8, 6, 5.5)
    s.step()
    assert (s.last_epoch, s.T_i, s.T_cur) == (9, 12, 0.5)
