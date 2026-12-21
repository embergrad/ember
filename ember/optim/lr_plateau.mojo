"""Metric-driven reductions on the host, between validation epochs."""

from std.math import isinf, isnan
from std.memory import bitcast
from std.utils import Variant

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_scheduler import _Progress, _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


@fieldwise_init
struct _History(Movable):
    var best: Float64
    var bad: Int
    var remaining: Int


def _worst(maximize: Bool) -> Float64:
    var infinity = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    return -infinity if maximize else infinity


struct ReduceLROnPlateau(Movable):
    """Reduce current rates after more than `patience` bad validation epochs.
    NaN counts as a bad epoch. Cooldown ignores bad epochs but still records
    improvements. Construction consumes no metric.
    """

    var _schedule: _Schedule
    var _maximize: Bool
    var _relative: Bool
    var _patience: Int
    var _cooldown: Int
    var _threshold: Float64
    var _factor: Float64
    var _eps: Float64
    var _floors: List[Float64]
    var _pending: Optional[_History]
    var last_epoch: Int
    """Number of completed validation epochs."""
    var best: Float64
    """Best metric observed, initially the worst infinity for this mode."""
    var num_bad_epochs: Int
    """Consecutive bad epochs outside cooldown."""
    var cooldown_counter: Int
    """Remaining cooldown epochs."""

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        mode: String = "min",
        factor: Float64 = 0.1,
        patience: Int = 10,
        threshold: Float64 = 1e-4,
        threshold_mode: String = "rel",
        cooldown: Int = 0,
        min_lr: Variant[Float64, List[Float64]] = Float64(0),
        eps: Float64 = 1e-8,
    ) raises:
        """Start at epoch zero without changing rates.

        Args:
            opt: Optimizer with fixed groups.
            mode: `min` for loss or `max` for a score.
            factor: Rate multiplier in [0, 1).
            patience: Number of bad epochs to tolerate.
            threshold: Nonnegative margin required for improvement.
            threshold_mode: `rel` for a fraction or `abs` for a difference.
            cooldown: Epochs to ignore bad metrics after a reduction.
            min_lr: Shared floor or one Float64 floor per group.
            eps: Ignore decreases no larger than this amount.

        Raises:
            For invalid settings, during capture or on device failure.
        """
        if (
            (mode != "min" and mode != "max")
            or (threshold_mode != "rel" and threshold_mode != "abs")
            or patience < 0
            or cooldown < 0
            or not (factor >= 0 and factor < 1)
            or not (threshold >= 0)
            or isinf(threshold)
            or not (eps >= 0)
            or isinf(eps)
        ):
            raise Error("invalid ReduceLROnPlateau configuration")
        self._floors = List[Float64]()
        if min_lr.isa[Float64]():
            for _ in range(opt._table().groups()):
                self._floors.append(min_lr[Float64])
        else:
            self._floors = min_lr[List[Float64]].copy()
        if len(self._floors) != opt._table().groups():
            raise Error("expected one min_lr per group")
        for floor in self._floors:
            if not (floor >= 0) or isinf(type_of(opt._mirror())(floor)):
                raise Error("invalid min_lr")
        self._maximize = mode == "max"
        self._relative = threshold_mode == "rel"
        self._factor = factor
        self._threshold = threshold
        self._eps = eps
        self._patience = patience
        self._cooldown = cooldown
        self.last_epoch = 0
        self.best = _worst(self._maximize)
        self.num_bad_epochs = 0
        self.cooldown_counter = 0
        self._pending = None
        self._schedule = _Schedule(opt)

    def get_last_lr(self) -> List[Float64]:
        """Read rates without changing the metric history.

        Returns:
            A copy of the last emitted rates in group order.
        """
        return self._schedule.progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable], metrics: Float64) raises:
        """Record one metric outside capture after validation.

        Args:
            opt: The original optimizer.
            metrics: Host validation metric.

        Raises:
            On optimizer mismatch, invalid rates, capture or write failure.
        """
        self._schedule.check(opt)
        var rates = opt._rates()
        if not len(opt._table().bases):
            raise Error("restore the paired scheduler state before stepping")
        var delta = self._threshold if self._maximize else -self._threshold
        var limit = (
            _mul_rn(self.best, 1 + delta) if self._relative else self.best
            + delta
        )
        var better = metrics > limit if self._maximize else metrics < limit
        var best = metrics if better else self.best
        var bad = (
            0 if better or self.cooldown_counter else self.num_bad_epochs + 1
        )
        var remaining = max(0, self.cooldown_counter - 1)
        if bad > self._patience:
            for i in range(len(rates)):
                var old = rates[i]
                var new = _mul_rn(old, self._factor)
                if new < self._floors[i]:
                    new = self._floors[i]
                if old - new > self._eps:
                    rates[i] = new
            bad = 0
            remaining = self._cooldown
        var next = _Progress(
            self.last_epoch + 1, self._schedule.progress.calls + 1, rates^
        )
        try:
            self._schedule.apply(opt, next^)
        except e:
            if self._schedule.pending:
                self._pending = _History(best, bad, remaining)
            raise e^
        self._commit(_History(best, bad, remaining))

    def _commit(mut self, history: _History):
        self.last_epoch = self._schedule.progress.epoch
        self.best = history.best
        self.num_bad_epochs = history.bad
        self.cooldown_counter = history.remaining

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish a failed tick without consuming a second metric.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)
        var history = self._pending.take()
        self._commit(history)

    def _integers(self, bad: Int, remaining: Int) -> List[Int]:
        return [
            Int(self._maximize),
            Int(self._relative),
            self._patience,
            self._cooldown,
            bad,
            remaining,
        ]

    def _floats(self, best: Float64) -> List[Float64]:
        var values: List[Float64] = [
            self._factor,
            self._threshold,
            self._eps,
            best,
        ]
        for floor in self._floors:
            values.append(floor)
        return values^

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Save rates and metric history between updates.

        Args:
            opt: The original optimizer.
            step: Completed training step paired with the optimizer save.

        Returns:
            An independent version 1 snapshot.

        Raises:
            On optimizer mismatch, invalid step, capture or incomplete update.
        """
        self._schedule.check(opt)
        if step < 0 or not len(opt._table().bases):
            raise Error("invalid training step or missing scheduler bases")
        return SchedulerState(
            1,
            SchedulerState.PLATEAU,
            step,
            opt._table().kind,
            opt._table().sizes.copy(),
            opt._table().bases.copy(),
            opt._rates(),
            self.get_last_lr(),
            self.last_epoch,
            self._schedule.progress.calls,
            True,
            self._integers(self.num_bad_epochs, self.cooldown_counter),
            self._floats(self.best),
            [],
        )

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Restore after loading the paired optimizer without taking a step.

        Args:
            opt: The original optimizer.
            state: A ReduceLROnPlateau version 1 snapshot.
            step: Training step from the paired checkpoint.

        Raises:
            For incompatible snapshots, capture or an incomplete update.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.PLATEAU)
        if (
            not state.initialized
            or len(state.children)
            or len(state.integers) != 6
            or len(state.floats) != 4 + len(self._floors)
            or state.last_epoch < 0
            or state.calls <= 0
            or state.calls != state.last_epoch + 1
        ):
            raise Error("invalid plateau snapshot")
        var best = state.floats[3]
        var bad = state.integers[4]
        var remaining = state.integers[5]
        if (
            state.integers != self._integers(bad, remaining)
            or state.floats != self._floats(best)
            or isnan(best)
            or (state.last_epoch == 0 and best != _worst(self._maximize))
            or bad < 0
            or bad > min(self._patience, state.last_epoch)
            or remaining < 0
            or remaining > self._cooldown
            or (
                remaining
                and (
                    bad
                    or state.last_epoch - self._patience
                    <= self._cooldown - remaining
                )
            )
        ):
            raise Error("invalid plateau configuration or history")
        opt._set_rates(state.current, [], self._schedule.owner)
        opt._table().bases = state.bases.copy()
        self._schedule.progress = _Progress(
            state.last_epoch, state.calls, state.last.copy()
        )
        self._schedule.pending = None
        self._pending = None
        self._commit(_History(best, bad, remaining))
