"""Step decay, with a separate explicit-epoch rule for composition."""

import math
from numbers import Integral, Real

import numpy as np

from .base import _Progress, _Schedule
from .state import _Kind


def _step_rates(epoch, interval, gamma, bases, current, *, explicit=False):
    if explicit:
        return tuple(base * gamma ** (epoch // interval) for base in bases)
    if epoch == 0 or epoch % interval:
        return tuple(current)
    return tuple(rate * gamma for rate in current)


class StepLR(_Schedule):
    """Multiply each group's current rate by gamma every ``step_size`` ticks.

    Construction starts at epoch zero. Call ``step()`` outside capture after
    a completed epoch or update, including an update run by graph replay.
    Skipped updates and accumulation microbatches should not consume ticks.

    :param optimizer: Ember optimizer with fixed parameter groups.
    :param step_size: Positive number of ticks between decays.
    :param gamma: Finite nonnegative multiplier.
    :raises ValueError: For an invalid interval or multiplier.
    """

    _kind = _Kind.STEP

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1):
        if (
            not isinstance(step_size, Integral)
            or isinstance(step_size, bool)
            or not 0 < step_size < 2**63
        ):
            raise ValueError("step_size must be a positive integer")
        if (
            not isinstance(gamma, Real)
            or isinstance(gamma, bool)
            or not math.isfinite(gamma)
            or gamma < 0
        ):
            raise ValueError("gamma must be a finite nonnegative number")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer)

    def step(self) -> None:
        """Advance one tick using the current rates, including manual edits.

        :raises ValueError: If a proposed rate is invalid for its group.
        """
        self._advance(self.last_epoch + 1, explicit=False)

    def _advance(self, epoch, *, explicit):
        current = self._current()
        rates = _step_rates(
            epoch,
            self.step_size,
            self.gamma,
            self.optimizer._bases,
            current,
            explicit=explicit,
        )
        self._apply(_Progress(epoch, self._progress.calls + int(not explicit), rates))

    def _configuration(self):
        return {
            "step_size": np.array(self.step_size, np.int64),
            "gamma": np.array(self.gamma, np.float64),
        }

    def _unpack(self, data):
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        if epoch < 0 or calls != epoch + 1:
            raise ValueError("invalid StepLR progress")
        return _Progress(epoch, calls, tuple(data["last"].tolist()))
