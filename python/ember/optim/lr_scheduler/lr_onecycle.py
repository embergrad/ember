"""One cycle of batch rates and optional inverse momentum."""

import math
from numbers import Integral, Real

import numpy as np

from ..._api import _F32_MAX, _Optimizer
from .base import _Progress, _Schedule
from .state import _Kind


def _count(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError("expected a positive integer update count")
    return int(value)


def _number(value):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError("expected a finite host number")
    return float(value)


def _bounds(value, groups):
    values = value if isinstance(value, (tuple, list)) else (value,) * groups
    if len(values) != groups:
        raise ValueError("expected one bound per optimizer group")
    result = tuple(map(_number, values))
    if not all(0 <= x <= _F32_MAX for x in result):
        raise ValueError("invalid OneCycleLR bound")
    return result


def _interpolate(start, end, pct, cosine):
    if cosine is not None:
        return tuple(b + (a - b) / 2.0 * cosine for a, b in zip(start, end))
    return tuple((b - a) * pct + a for a, b in zip(start, end))


class OneCycleLR(_Schedule):
    """Schedule one cycle of learning rates, starting at update zero.

    Construct before graph capture so SGD and RMSprop can allocate momentum
    buffers. Call ``step()`` outside capture after every completed update or
    replay. Adam and AdamW cycle beta1 without changing beta2. This schedule
    cannot be a child of ``SequentialLR``.

    To resume, construct the scheduler first: it sets rates and momentum.
    For a file written by ``checkpoint.save(..., scheduler=)``, pass the
    scheduler to ``checkpoint.load``. For a separate scheduler file, load the
    model and optimizer first, then call ``load_state_dict`` with the paired
    scheduler state and the returned step. Recapture afterwards.

    :param optimizer: Ember optimizer with fixed groups.
    :param max_lr: Peak rate, scalar or one per group.
    :param total_steps: Number of updates. Takes precedence over epoch counts.
    :param epochs: Number of epochs if ``total_steps`` is omitted.
    :param steps_per_epoch: Updates per epoch if ``total_steps`` is omitted.
    :param pct_start: Fraction spent raising rates, in ``[0, 1)``. Unlike torch,
        Ember rejects 1.0 even in three-phase mode. Phases must have nonzero width.
    :param anneal_strategy: ``'cos'`` for cosine or ``'linear'``.
    :param cycle_momentum: Cycle momentum inversely. Disable for Adagrad.
    :param base_momentum: Momentum at the peak, scalar or one per group.
    :param max_momentum: Initial momentum, scalar or one per group.
    :param div_factor: Divide each peak by this to obtain its initial rate.
    :param final_div_factor: Divide each initial rate by this for its minimum.
    :param three_phase: Return to initial rates before the final decay.
    :raises ValueError: For invalid bounds, counts or phase widths.
    """

    _kind = _Kind.ONE_CYCLE
    _history_keys = ("last_momentum",)

    def __init__(
        self,
        optimizer,
        max_lr,
        total_steps=None,
        epochs=None,
        steps_per_epoch=None,
        pct_start: float = 0.3,
        anneal_strategy: str = "cos",
        cycle_momentum: bool = True,
        base_momentum=0.85,
        max_momentum=0.95,
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        three_phase: bool = False,
    ):
        if not isinstance(optimizer, _Optimizer):
            raise TypeError("expected an Ember optimizer")
        if total_steps is None:
            total_steps = _count(epochs) * _count(steps_per_epoch)
        self.total_steps = _count(total_steps)
        if self.total_steps > 2**63 - 2:
            raise ValueError("update count overflows scheduler state")
        if not isinstance(three_phase, bool) or not isinstance(cycle_momentum, bool):
            raise ValueError("three_phase and cycle_momentum must be bool")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("expected 'cos' or 'linear'")
        self._cos = anneal_strategy == "cos"
        self._pct = _number(pct_start)
        self._div = _number(div_factor)
        self._final_div = _number(final_div_factor)
        if not 0 <= self._pct < 1 or self._div <= 0 or self._final_div <= 0:
            raise ValueError("invalid OneCycleLR fraction or divisor")
        ends = [self._pct * self.total_steps - 1]
        if three_phase:
            ends.append(2 * self._pct * self.total_steps - 2)
        ends.append(self.total_steps - 1)
        if any(a == b for a, b in zip([0.0, *ends], ends)):
            raise ValueError("zero-width OneCycleLR phase")

        n = len(optimizer._settings)
        peak = _bounds(max_lr, n)
        initial = _bounds(tuple(x / self._div for x in peak), n)
        minimum = _bounds(tuple(x / self._final_div for x in initial), n)
        low = high = ()
        if cycle_momentum:
            if "momentum" not in optimizer._keys and "betas" not in optimizer._keys:
                raise ValueError("Adagrad requires cycle_momentum=False")
            low, high = _bounds(base_momentum, n), _bounds(max_momentum, n)
            if "betas" in optimizer._keys and max(*low, *high) >= 1:
                raise ValueError("beta1 must be in [0, 1)")
        self._ends = tuple(ends)
        self._rates = (
            (initial, peak, initial, minimum)
            if three_phase
            else (initial, peak, minimum)
        )
        self._momentum = (high, low, high, high) if three_phase else (high, low, high)
        rates, momentum = self._proposal(0)
        if cycle_momentum and "momentum" in optimizer._keys:
            # Tick one catches a rise from zero even with a fractional peak.
            ticks = {1}
            # Cosine can round to the endpoint on either neighboring tick.
            for end in ends:
                ticks.update((math.floor(end), math.ceil(end)))
            for tick in ticks:
                if 0 < tick < self.total_steps:
                    _, row = self._proposal(tick)
                    if any((a == 0) != (b == 0) for a, b in zip(momentum, row)):
                        raise ValueError(
                            "SGD and RMSprop momentum cannot switch between zero "
                            "and nonzero during a cycle"
                        )
        super().__init__(optimizer, rates, momentum, bases=initial, floats=momentum)

    def _proposal(self, epoch):
        start = 0.0
        for i, end in enumerate(self._ends):
            if epoch <= end or i == len(self._ends) - 1:
                break
            start = end
        pct = (epoch - start) / (end - start)
        cosine = math.cos(math.pi * pct) + 1 if self._cos else None
        return (
            _interpolate(self._rates[i], self._rates[i + 1], pct, cosine),
            _interpolate(self._momentum[i], self._momentum[i + 1], pct, cosine),
        )

    def step(self) -> None:
        """Advance after one update. The last call counts even when torch's
        extrapolation is invalid, in which case all groups keep their settings.

        :raises ValueError: After ``total_steps`` calls or for an invalid update.
        """
        current = self._current()
        epoch = self.last_epoch + 1
        if epoch > self.total_steps:
            raise ValueError("OneCycleLR exceeded total_steps")
        rates, momentum = self._proposal(epoch)
        opt = self.optimizer
        try:
            if opt._started and "momentum" in opt._keys:
                for row, value in zip(opt._settings, momentum):
                    if (row["momentum"] == 0) != (value == 0):
                        raise ValueError(
                            "cannot change momentum buffers after stepping"
                        )
            self._apply(_Progress(epoch, epoch + 1, rates, floats=momentum), momentum)
        except ValueError:
            if epoch != self.total_steps or opt._pending is not None:
                raise
            self._apply(
                _Progress(
                    epoch, epoch + 1, tuple(current), floats=self._progress.floats
                )
            )

    def _configuration(self):
        rows = self.optimizer._settings
        if "betas" in self.optimizer._keys:
            current = [g["betas"][0] for g in rows]
        else:
            current = [g["momentum"] for g in rows if "momentum" in g]
        return {
            "total_steps": np.array(self.total_steps, np.int64),
            "pct_start": np.array(self._pct, np.float64),
            "div_factor": np.array(self._div, np.float64),
            "final_div_factor": np.array(self._final_div, np.float64),
            "cosine": np.array(self._cos, np.uint8),
            "phase_ends": np.array(self._ends, np.float64),
            "phase_rates": np.array(self._rates, np.float64),
            "phase_momentum": np.array(self._momentum, np.float64),
            "current_momentum": np.array(current, np.float64),
            "last_momentum": np.array(self._progress.floats, np.float64),
        }

    def _unpack(self, data):
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        if not 0 <= epoch <= self.total_steps or calls != epoch + 1:
            raise ValueError("invalid OneCycleLR progress")
        if not np.array_equal(data["bases"], self._rates[0]):
            raise ValueError("invalid OneCycleLR bases")
        # Manual edits affect current settings, not the last emitted doubles.
        momentum = tuple(data["last_momentum"].tolist())
        if any(not 0 <= m <= _F32_MAX for m in momentum) or (
            "betas" in self.optimizer._keys and any(m >= 1 for m in momentum)
        ):
            raise ValueError("invalid OneCycleLR momentum history")
        return _Progress(epoch, calls, tuple(data["last"].tolist()), floats=momentum)
