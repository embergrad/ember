"""Milestone and exponential decay, and the common chainable tick."""

import math
from bisect import bisect_right
from collections.abc import Iterable
from numbers import Integral, Real

import numpy as np

from ..._api import _Optimizer
from .base import _Progress, _Schedule
from .state import _Kind


def _initial(optimizer):
    if not isinstance(optimizer, _Optimizer):
        raise TypeError("expected an Ember optimizer")
    current = tuple(optimizer._opt.rates())
    return optimizer._bases if optimizer._bases is not None else current, current


def _integer(name, value, minimum=1):
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not minimum <= value < 2**63
    ):
        raise ValueError(f"{name} must be a signed 64-bit integer >= {minimum}")
    return int(value)


def _nonnegative(name, value):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


class _Chain(_Schedule):
    def step(self) -> None:
        """Advance after a completed update or epoch, outside capture.

        :raises ValueError: If a proposed rate is invalid for its group.
        """
        self._advance(self.last_epoch + 1, explicit=False)

    def _advance(self, epoch, *, explicit):
        current = self._current()
        calls = self._progress.calls + int(not explicit)
        if calls >= 2**63:
            raise ValueError("scheduler call count exceeds signed 64-bit range")
        rates = self._rates(epoch, self.optimizer._bases, current, explicit=explicit)
        self._apply(_Progress(epoch, calls, rates))

    def _unpack(self, data):
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        if epoch < 0 or calls != epoch + 1:
            raise ValueError("invalid scheduler progress")
        return _Progress(epoch, calls, tuple(data["last"].tolist()))


class MultiStepLR(_Chain):
    """Scale current rates by ``gamma ** count`` at each milestone.

    Milestones at zero affect the first update. Repetitions at the same
    epoch count separately, even when the iterable is unsorted.

    :param optimizer: Ember optimizer with fixed groups.
    :param milestones: Nonnegative epochs at which to decay.
    :param gamma: Finite nonnegative multiplier.
    :raises ValueError: For invalid milestones, multiplier or rates.
    """

    _kind = _Kind.MULTI_STEP

    def __init__(self, optimizer, milestones: Iterable[int], gamma: float = 0.1):
        self.milestones = tuple(_integer("milestone", m, 0) for m in milestones)
        self._sorted = sorted(self.milestones)
        self.gamma = _nonnegative("gamma", gamma)
        bases, current = _initial(optimizer)
        super().__init__(optimizer, self._rates(0, bases, current, explicit=False))

    def _rates(self, epoch, bases, current, *, explicit):
        count = bisect_right(self._sorted, epoch)
        if not explicit:
            count -= bisect_right(self._sorted, epoch - 1)
            if count == 0:
                return tuple(current)
        factor = self.gamma**count
        return tuple(rate * factor for rate in (bases if explicit else current))

    def _configuration(self):
        return {
            "milestones": np.array(self.milestones, np.int64),
            "gamma": np.array(self.gamma, np.float64),
        }


class ExponentialLR(_Chain):
    """Multiply current group rates by gamma on every tick after initialization.

    :param optimizer: Ember optimizer with fixed groups.
    :param gamma: Finite nonnegative multiplier.
    :raises ValueError: For an invalid multiplier.
    """

    _kind = _Kind.EXPONENTIAL

    def __init__(self, optimizer, gamma: float):
        self.gamma = _nonnegative("gamma", gamma)
        super().__init__(optimizer)

    def _rates(self, epoch, bases, current, *, explicit):
        if explicit:
            return tuple(base * self.gamma**epoch for base in bases)
        if epoch == 0:
            return tuple(current)
        return tuple(rate * self.gamma for rate in current)

    def _configuration(self):
        return {"gamma": np.array(self.gamma, np.float64)}
