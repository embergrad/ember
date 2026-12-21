"""Cosine annealing with fractional jumps and growing restart cycles."""

import math

import numpy as np

from .base import _Progress, _Schedule
from .lr_cosine import _base_cosine
from .lr_decay import _initial, _integer, _nonnegative
from .state import _Kind


def _jump(epoch, first, multiplier):
    if epoch < first:
        return first, epoch
    if multiplier == 1:
        return first, epoch % first
    # Truncate the host log ratio, including at rounded cycle boundaries.
    n = int(math.log(epoch / first * (multiplier - 1) + 1, multiplier))
    power = multiplier**n
    return first * power, epoch - first * (power - 1) / (multiplier - 1)


class CosineAnnealingWarmRestarts(_Schedule):
    """Restart a cosine curve from the shared initial group rates.

    Construct before capture. Call ``step()`` after an update or pass a
    fractional epoch to jump. The following implicit tick advances the
    fractional position by one, independently of the integer ``last_epoch``.

    :param optimizer: Ember optimizer with fixed groups.
    :param T_0: Positive length of the first cycle.
    :param T_mult: Positive integer multiplier for successive lengths.
    :param eta_min: Finite nonnegative cosine minimum.
    :raises ValueError: For invalid settings or rates.
    """

    _kind = _Kind.WARM_RESTARTS
    _history_keys = ("T_i", "T_cur")

    def __init__(self, optimizer, T_0: int, T_mult: int = 1, eta_min: float = 0.0):
        self.T_0 = _integer("T_0", T_0)
        self.T_mult = _integer("T_mult", T_mult)
        self.eta_min = _nonnegative("eta_min", eta_min)
        bases, _ = _initial(optimizer)
        rates = _base_cosine(0, self.T_0, self.eta_min, bases)
        super().__init__(optimizer, rates, integers=(self.T_0,), floats=(0.0,))

    @property
    def T_i(self) -> int:
        """Length of the current cycle."""
        return self._progress.integers[0]

    @property
    def T_cur(self) -> float:
        """Fractional position within the current cycle."""
        return self._progress.floats[0]

    def step(self, epoch: float | None = None) -> None:
        """Advance one tick or jump to a nonnegative host epoch outside capture.

        :param epoch: Optional absolute epoch, including fractional values.
        :raises ValueError: For invalid rates, epoch or cycle length.
        """
        self._advance(epoch, explicit=False)

    def _advance(self, epoch, *, explicit):
        self._current()
        proposal = self._proposal(
            self._progress, self.optimizer._bases, epoch, explicit=explicit
        )
        self._apply(proposal)

    def _proposal(self, progress, bases, epoch, *, explicit):
        if epoch is None:
            epoch = progress.epoch + 1
            length = progress.integers[0]
            position = progress.floats[0] + 1
            if position >= length:
                position %= length
                length *= self.T_mult
        else:
            epoch = _nonnegative("epoch", epoch)
            if epoch >= 2**63:
                raise ValueError("epoch exceeds signed 64-bit range")
            length, position = _jump(epoch, self.T_0, self.T_mult)
        calls = progress.calls + int(not explicit)
        if max(length, epoch, calls) >= 2**63:
            raise ValueError("restart progress exceeds signed 64-bit range")
        rates = _base_cosine(position, length, self.eta_min, bases)
        return _Progress(math.floor(epoch), calls, rates, (length,), (position,))

    def _configuration(self):
        return {
            "T_0": np.array(self.T_0, np.int64),
            "T_mult": np.array(self.T_mult, np.int64),
            "eta_min": np.array(self.eta_min, np.float64),
            "T_i": np.array(self.T_i, np.int64),
            "T_cur": np.array(self.T_cur, np.float64),
        }

    def _unpack(self, data):
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        length, position = int(data["T_i"]), float(data["T_cur"])
        expected = self.T_0
        if self.T_mult > 1:
            while expected < length:
                expected *= self.T_mult
        if epoch < 0 or calls <= 0 or expected != length or not math.isfinite(position):
            raise ValueError("invalid restart progress")
        if not 0 <= position < length:
            # Near a boundary the log ratio may round into either cycle.
            # Accept an outlying phase only if that exact jump produced it.
            if self.T_mult == 1:
                raise ValueError("invalid restart phase")
            jump = (length - self.T_0) // (self.T_mult - 1) + position
            if (
                math.floor(jump) != epoch
                or _jump(jump, self.T_0, self.T_mult) != (length, position)
            ):
                raise ValueError("invalid restart phase")
        return _Progress(
            epoch, calls, tuple(data["last"].tolist()), (length,), (position,)
        )
