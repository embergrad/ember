"""Linear warm-up or decay over a fixed number of ticks."""

import numpy as np

from .lr_decay import _Chain, _initial, _integer, _nonnegative
from .state import _Kind


class LinearLR(_Chain):
    """Apply ``start_factor`` immediately and interpolate to ``end_factor``.

    Each tick scales the current group rates, including manual edits. After
    ``total_iters`` ticks the rates stay at their live values.

    :param optimizer: Ember optimizer with fixed groups.
    :param start_factor: Initial multiplier in (0, 1].
    :param end_factor: Final multiplier in [0, 1].
    :param total_iters: Positive number of interpolation ticks.
    :raises ValueError: For invalid factors or duration.
    """

    _kind = _Kind.LINEAR

    def __init__(
        self,
        optimizer,
        start_factor: float = 1 / 3,
        end_factor: float = 1.0,
        total_iters: int = 5,
    ):
        self.start_factor = _nonnegative("start_factor", start_factor)
        self.end_factor = _nonnegative("end_factor", end_factor)
        if not 0 < self.start_factor <= 1 or self.end_factor > 1:
            raise ValueError("expected start_factor in (0, 1] and end_factor in [0, 1]")
        self.total_iters = _integer("total_iters", total_iters)
        bases, current = _initial(optimizer)
        super().__init__(optimizer, self._rates(0, bases, current, explicit=False))

    def _rates(self, epoch, bases, current, *, explicit):
        start, n = self.start_factor, self.total_iters
        delta = self.end_factor - start
        if explicit:
            factor = start + delta * min(n, epoch) / n
            return tuple(base * factor for base in bases)
        if epoch > n:
            return tuple(current)
        factor = (
            start if epoch == 0 else 1.0 + delta / (n * start + (epoch - 1) * delta)
        )
        return tuple(rate * factor for rate in current)

    def _configuration(self):
        return {
            "start_factor": np.array(self.start_factor, np.float64),
            "end_factor": np.array(self.end_factor, np.float64),
            "total_iters": np.array(self.total_iters, np.int64),
        }
