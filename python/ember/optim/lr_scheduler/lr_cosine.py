"""Cosine annealing with torch's chainable and closed-form rules."""

import math

import numpy as np

from .lr_decay import _Chain, _integer, _nonnegative
from .state import _Kind


def _base_cosine(position, length, eta_min, bases):
    factor = 1 + math.cos(math.pi * position / length)
    return tuple(eta_min + (base - eta_min) * factor / 2 for base in bases)


class CosineAnnealingLR(_Chain):
    """Anneal the live rates to ``eta_min`` and rise again after the trough.

    Construction preserves the current rates. Each tick accounts for manual
    edits, including edits at the minimum. The schedule never restarts.

    :param optimizer: Ember optimizer with fixed groups.
    :param T_max: Positive number of ticks to the first trough.
    :param eta_min: Finite nonnegative rate at each trough.
    :raises ValueError: For an invalid duration or minimum.
    """

    _kind = _Kind.COSINE

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0):
        self.T_max = _integer("T_max", T_max)
        self.eta_min = _nonnegative("eta_min", eta_min)
        super().__init__(optimizer)

    def _rates(self, epoch, bases, current, *, explicit):
        n, low = self.T_max, self.eta_min
        if explicit:
            return _base_cosine(epoch, n, low, bases)
        if epoch == 0:
            return tuple(current)
        if (epoch - 1 - n) % (2 * n) == 0:
            rise = 1 - math.cos(math.pi / n)
            return tuple(
                rate + (base - low) * rise / 2 for base, rate in zip(bases, current)
            )
        ratio = (1 + math.cos(math.pi * epoch / n)) / (
            1 + math.cos(math.pi * (epoch - 1) / n)
        )
        return tuple(ratio * (rate - low) + low for rate in current)

    def _configuration(self):
        return {
            "T_max": np.array(self.T_max, np.int64),
            "eta_min": np.array(self.eta_min, np.float64),
        }
