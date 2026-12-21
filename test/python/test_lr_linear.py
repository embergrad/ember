"""Linear warm-up and decay through the final interpolation tick."""

import math

import pytest

from ember.optim import SGD
from ember.optim.lr_scheduler.lr_linear import LinearLR
from test_lr_decay import MODES, _live, _resume
from test_lr_scheduler import _build


@pytest.mark.parametrize("device,replay", MODES)
def test_linear(tmp_path, device, replay):
    kwargs = dict(start_factor=0.3, end_factor=0.95, total_iters=4)
    _live(LinearLR, kwargs, device, replay)
    _live(LinearLR, dict(start_factor=1, end_factor=0, total_iters=3), device, replay)
    for count in (3, 4):
        _resume(tmp_path, LinearLR, kwargs, device, replay, [None] * count, 4)


def test_invalid_factors_and_duration_leave_rates_untouched():
    _, opt, _ = _build(SGD)
    for bad in (0, -1, 1.1, math.nan, True):
        with pytest.raises(ValueError):
            LinearLR(opt, start_factor=bad)
        with pytest.raises(ValueError):
            LinearLR(opt, total_iters=bad)
        if bad != 0:
            with pytest.raises(ValueError):
                LinearLR(opt, end_factor=bad)
    assert opt._opt.rates() == [0.1, 0.25]
    s = LinearLR(opt, 0.5, 1.0, 1)
    assert s.get_last_lr() == [0.05, 0.125]
    s.step()
    opt.lr = 0.75
    s.step()
    assert s.get_last_lr() == [0.75, 0.75]
