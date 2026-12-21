"""Live cosine parity through two periods and a manual edit at the trough."""

import math

import pytest

from ember.optim import SGD
from ember.optim.lr_scheduler.lr_cosine import CosineAnnealingLR
from test_lr_decay import MODES, _live, _resume
from test_lr_scheduler import _build


@pytest.mark.parametrize("device,replay", MODES)
def test_cosine(tmp_path, device, replay):
    kwargs = dict(T_max=3, eta_min=0.0123)
    _live(CosineAnnealingLR, kwargs, device, replay)
    _live(CosineAnnealingLR, dict(T_max=1), device, replay)
    for count in (2, 3, 4):
        _resume(tmp_path, CosineAnnealingLR, kwargs, device, replay, [None] * count, 5)


def test_cosine_trough_and_validation():
    _, opt, _ = _build(SGD)
    for bad in (0, -1, 1.5, True, 2**63):
        with pytest.raises(ValueError):
            CosineAnnealingLR(opt, bad)
    for bad in (-1, True, math.inf, math.nan):
        with pytest.raises(ValueError):
            CosineAnnealingLR(opt, 3, bad)
    s = CosineAnnealingLR(opt, 3, 0.01)
    for _ in range(3):
        s.step()
    assert s.get_last_lr() == [0.01, 0.01]
    s.step()
    assert all(rate > 0.01 for rate in s.get_last_lr())
