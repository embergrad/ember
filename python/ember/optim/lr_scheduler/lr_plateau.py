"""Reduce group rates after consecutive non-improving validation metrics."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ..._api import _Optimizer, _rate
from .base import _Progress, _Schedule
from .state import _checked, _Kind, _snapshot


@dataclass(frozen=True)
class _PlateauProgress(_Progress):
    best: float
    bad: int
    cooldown: int


def _nonnegative(name, value):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative host number")
    return float(value)


class ReduceLROnPlateau(_Schedule):
    """Reduce rates after more than ``patience`` bad validation epochs.

    Construction consumes no metric. A tie or NaN counts as a bad epoch.
    During cooldown improvements still update the best metric.

    :param optimizer: Ember optimizer with fixed parameter groups.
    :param mode: ``'min'`` for loss or ``'max'`` for a score.
    :param factor: Rate multiplier in [0, 1).
    :param patience: Number of bad epochs to tolerate.
    :param threshold: Nonnegative improvement required to beat the best.
    :param threshold_mode: ``'rel'`` for a fraction or ``'abs'`` for a difference.
    :param cooldown: Epochs to ignore bad metrics after a reduction.
    :param min_lr: Shared floor or one floor per group.
    :param eps: Ignore rate decreases no larger than this amount.
    :raises ValueError: For invalid settings or a mismatched floor count.
    """

    _kind = _Kind.PLATEAU

    def __init__(
        self,
        optimizer,
        mode="min",
        factor=0.1,
        patience=10,
        threshold=1e-4,
        threshold_mode="rel",
        cooldown=0,
        min_lr=0.0,
        eps=1e-8,
    ):
        if not isinstance(optimizer, _Optimizer):
            raise TypeError("expected an Ember optimizer")
        if mode not in ("min", "max") or threshold_mode not in ("rel", "abs"):
            raise ValueError("expected min or max and rel or abs")
        for value in (patience, cooldown):
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or not 0 <= value < 2**63
            ):
                raise ValueError("patience and cooldown must be nonnegative integers")
        self.mode, self.threshold_mode = mode, threshold_mode
        self.patience, self.cooldown = int(patience), int(cooldown)
        self.factor = _nonnegative("factor", factor)
        if self.factor >= 1:
            raise ValueError("factor must be less than one")
        self.threshold = _nonnegative("threshold", threshold)
        self.eps = _nonnegative("eps", eps)
        n = len(optimizer._sizes)
        floors = min_lr if isinstance(min_lr, (list, tuple)) else [min_lr] * n
        if len(floors) != n:
            raise ValueError("expected one min_lr per group")
        self.min_lrs = tuple(_rate(_nonnegative("min_lr", f)) for f in floors)
        self._worst = math.inf if mode == "min" else -math.inf
        super().__init__(optimizer)
        self._progress = _PlateauProgress(0, 1, self._progress.rates, self._worst, 0, 0)

    @property
    def best(self) -> float:
        """Best metric so far, initially the worst infinity for this mode."""
        return self._progress.best

    @property
    def num_bad_epochs(self) -> int:
        """Consecutive bad epochs outside cooldown."""
        return self._progress.bad

    @property
    def cooldown_counter(self) -> int:
        """Remaining cooldown epochs."""
        return self._progress.cooldown

    def step(self, metrics: float) -> None:
        """Record one host metric after validation, outside capture.

        :param metrics: Real host scalar, never a device tensor.
        :raises TypeError: If the metric is not a real host number.
        """
        rates = self._current()
        if not isinstance(metrics, Real) or isinstance(metrics, bool):
            raise TypeError("metrics must be a real host number")
        metric = float(metrics)
        best, bad, remaining = self.best, self.num_bad_epochs, self.cooldown_counter
        delta = self.threshold if self.mode == "max" else -self.threshold
        limit = best * (1 + delta) if self.threshold_mode == "rel" else best + delta
        better = metric < limit if self.mode == "min" else metric > limit
        if better:
            best = metric
        bad = 0 if better or remaining else bad + 1
        remaining = max(0, remaining - 1)
        if bad > self.patience:
            for i, old in enumerate(rates):
                new = max(old * self.factor, self.min_lrs[i])
                if old - new > self.eps:
                    rates[i] = new
            bad, remaining = 0, self.cooldown
        self._apply(
            _PlateauProgress(
                self.last_epoch + 1,
                self._progress.calls + 1,
                tuple(rates),
                best,
                bad,
                remaining,
            )
        )

    def _configuration(self):
        return {
            "mode": np.array(self.mode == "max", np.uint8),
            "threshold_mode": np.array(self.threshold_mode == "rel", np.uint8),
            "patience": np.array(self.patience, np.int64),
            "cooldown": np.array(self.cooldown, np.int64),
            "factor": np.array(self.factor, np.float64),
            "threshold": np.array(self.threshold, np.float64),
            "eps": np.array(self.eps, np.float64),
            "min_lrs": np.array(self.min_lrs, np.float64),
        }

    def state_dict(self, *, step: int) -> dict[str, np.ndarray]:
        """Save rate and metric history after validation.

        :param step: Completed training step paired with the optimizer save.
        :return: Independent numeric arrays in scheduler format v1.
        """
        return {
            **super().state_dict(step=step),
            "best": np.array(self.best, np.float64),
            "num_bad_epochs": np.array(self.num_bad_epochs, np.int64),
            "cooldown_counter": np.array(self.cooldown_counter, np.int64),
        }

    def load_state_dict(self, state, *, step: int) -> None:
        """Restore metric history without consuming a new metric.

        :param state: Numeric arrays from ``state_dict``.
        :param step: Completed training step from the optimizer checkpoint.
        :raises ValueError: For incompatible snapshots or invalid counters.
        """
        expected = _snapshot(self, step, self.optimizer._opt.rates())
        data = dict(state)
        for key, dtype in (
            ("best", np.float64),
            ("num_bad_epochs", np.int64),
            ("cooldown_counter", np.int64),
        ):
            value = data.get(key)
            if (
                not isinstance(value, np.ndarray)
                or value.shape != ()
                or value.dtype != dtype
            ):
                raise ValueError(f"invalid plateau history: {key}")
            expected[key] = value
        _checked(data, expected)
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        best = float(data["best"])
        bad, remaining = int(data["num_bad_epochs"]), int(data["cooldown_counter"])
        if (
            epoch < 0
            or calls != epoch + 1
            or math.isnan(best)
            or (epoch == 0 and best != self._worst)
            or not 0 <= bad <= min(self.patience, epoch)
            or not 0 <= remaining <= self.cooldown
            or (
                remaining
                and (bad or epoch <= self.patience + self.cooldown - remaining)
            )
        ):
            raise ValueError("invalid plateau progress")
        self.optimizer._bases = tuple(data["bases"].tolist())
        self._progress = _PlateauProgress(
            epoch, calls, tuple(data["last"].tolist()), best, bad, remaining
        )
