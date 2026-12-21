"""Milestone and exponential decay, and the common chainable tick."""

from std.ffi import external_call
from std.math import isinf

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_scheduler import _Progress, _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


def _bases(opt: Some[_Schedulable], current: List[Float64]) -> List[Float64]:
    if len(opt._table().bases):
        return opt._table().bases.copy()
    return current.copy()


def _snapshot(
    schedule: _Schedule,
    opt: Some[_Schedulable],
    step: Int,
    kind: Int,
    var integers: List[Int],
    var floats: List[Float64],
) raises -> SchedulerState:
    schedule.check(opt)
    if step < 0 or not len(opt._table().bases):
        raise Error("invalid training step or missing scheduler bases")
    var current = opt._rates()
    for i in range(len(current)):
        opt._table().check_group_lr(i, current[i])
    return SchedulerState(
        1,
        kind,
        step,
        opt._table().kind,
        opt._table().sizes.copy(),
        opt._table().bases.copy(),
        current^,
        schedule.progress.rates.copy(),
        schedule.progress.epoch,
        schedule.progress.calls,
        True,
        integers^,
        floats^,
        [],
    )


def _restore(
    mut schedule: _Schedule, mut opt: Some[_Schedulable], state: SchedulerState
) raises:
    opt._set_rates(state.current, [], schedule.owner)
    opt._table().bases = state.bases.copy()
    schedule.progress = _Progress(
        state.last_epoch, state.calls, state.last.copy()
    )
    schedule.pending = None


trait _Chain(Movable):
    """Ordinary schedules have one call per epoch, plus initialization."""

    comptime _kind: Int

    def _core(ref self) -> ref[self] _Schedule:
        ...

    def _epoch(ref self) -> ref[self] Int:
        ...

    def _integers(self) -> List[Int]:
        ...

    def _floats(self) -> List[Float64]:
        ...

    def _rates(
        self,
        epoch: Int,
        bases: List[Float64],
        current: List[Float64],
        *,
        explicit: Bool,
    ) raises -> List[Float64]:
        ...

    def get_last_lr(self) -> List[Float64]:
        """Read the most recent rates without advancing.

        Returns:
            A fresh list of Float64 rates in optimizer group order.
        """
        return self._core().progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable]) raises:
        """Advance after a completed epoch or update, outside capture.

        Args:
            opt: The original optimizer.

        Raises:
            For a different optimizer, capture, invalid rates or a failed write.
        """
        self._advance(opt, self._epoch() + 1, False)

    def _advance(
        mut self, mut opt: Some[_Schedulable], epoch: Int, explicit: Bool
    ) raises:
        self._core().check(opt)
        var current = opt._rates()
        if not len(opt._table().bases) or epoch < 0:
            raise Error("restore the paired scheduler state before stepping")
        var rates = self._rates(
            epoch, opt._table().bases, current, explicit=explicit
        )
        var calls = self._core().progress.calls + Int(not explicit)
        self._core().apply(opt, _Progress(epoch, calls, rates^))
        self._epoch() = epoch

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish an interrupted write without repeating the calculation.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._core().recover(opt)
        self._epoch() = self._core().progress.epoch

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Save between updates after scheduling.

        Args:
            opt: The original optimizer.
            step: Completed training step paired with the optimizer save.

        Returns:
            An independent version 1 snapshot.

        Raises:
            For invalid pairing, capture or an incomplete update.
        """
        return _snapshot(
            self._core(),
            opt,
            step,
            Self._kind,
            self._integers(),
            self._floats(),
        )

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Restore after loading the paired optimizer without advancing.

        Args:
            opt: The original optimizer.
            state: A matching version 1 snapshot.
            step: Completed training step from the optimizer checkpoint.

        Raises:
            For an invalid snapshot, capture or an incomplete update.
        """
        self._core().check(opt)
        state._check(opt, step, Self._kind)
        if (
            not state.initialized
            or len(state.children)
            or state.last_epoch < 0
            or state.calls <= 0
            or state.calls - 1 != state.last_epoch
            or state.integers != self._integers()
            or state.floats != self._floats()
        ):
            raise Error("invalid scheduler configuration or progress")
        _restore(self._core(), opt, state)
        self._epoch() = state.last_epoch


def _scale(rates: List[Float64], factor: Float64) -> List[Float64]:
    var result = List[Float64]()
    for rate in rates:
        result.append(_mul_rn(rate, factor))
    return result^


def _power(gamma: Float64, count: Int) -> Float64:
    return 1 if count == 0 else external_call["pow", Float64](
        gamma, Float64(count)
    )


struct MultiStepLR(_Chain):
    """Multiply current rates by `gamma` raised to the number of milestones
    at each tick. A milestone at zero affects the first optimizer update.
    """

    comptime _kind = SchedulerState.MULTI_STEP
    var _schedule: _Schedule
    var _milestones: List[Int]
    var _gamma: Float64
    var last_epoch: Int
    """Most recent completed tick, starting at zero."""

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        milestones: List[Int],
        gamma: Float64 = 0.1,
    ) raises:
        """Apply any epoch-zero decays before capture.

        Args:
            opt: Optimizer with fixed groups.
            milestones: Nonnegative epochs, including repetitions.
            gamma: Finite nonnegative multiplier.

        Raises:
            For invalid settings, capture or device failure.
        """
        var zeros = 0
        for epoch in milestones:
            if epoch < 0:
                raise Error("negative milestone")
            zeros += Int(epoch == 0)
        if not (gamma >= 0) or isinf(gamma):
            raise Error("invalid multiplier")
        self._milestones = milestones.copy()
        self._gamma = gamma
        self.last_epoch = 0
        var current = opt._rates()
        var rates = _scale(current, _power(gamma, zeros))
        var bases = _bases(opt, current)
        self._schedule = _Schedule(opt, rates, [], bases)

    def _core(ref self) -> ref[self] _Schedule:
        return self._schedule

    def _epoch(ref self) -> ref[self] Int:
        return self.last_epoch

    def _integers(self) -> List[Int]:
        return self._milestones.copy()

    def _floats(self) -> List[Float64]:
        return [self._gamma]

    def _rates(
        self,
        epoch: Int,
        bases: List[Float64],
        current: List[Float64],
        *,
        explicit: Bool,
    ) raises -> List[Float64]:
        var count = 0
        for milestone in self._milestones:
            if milestone == epoch or (explicit and milestone < epoch):
                count += 1
        if explicit:
            return _scale(bases, _power(self._gamma, count))
        if count == 0:
            return current.copy()
        return _scale(current, _power(self._gamma, count))


struct ExponentialLR(_Chain):
    """Multiply the current group rates by gamma on each non-initial tick."""

    comptime _kind = SchedulerState.EXPONENTIAL
    var _schedule: _Schedule
    var _gamma: Float64
    var last_epoch: Int
    """Most recent completed tick, starting at zero."""

    def __init__(out self, mut opt: Some[_Schedulable], gamma: Float64) raises:
        """Initialize without changing the rates.

        Args:
            opt: Optimizer with fixed groups.
            gamma: Finite nonnegative multiplier.

        Raises:
            For invalid settings, capture or device failure.
        """
        if not (gamma >= 0) or isinf(gamma):
            raise Error("invalid multiplier")
        self._gamma = gamma
        self.last_epoch = 0
        self._schedule = _Schedule(opt)

    def _core(ref self) -> ref[self] _Schedule:
        return self._schedule

    def _epoch(ref self) -> ref[self] Int:
        return self.last_epoch

    def _integers(self) -> List[Int]:
        return []

    def _floats(self) -> List[Float64]:
        return [self._gamma]

    def _rates(
        self,
        epoch: Int,
        bases: List[Float64],
        current: List[Float64],
        *,
        explicit: Bool,
    ) raises -> List[Float64]:
        if explicit:
            return _scale(bases, _power(self._gamma, epoch))
        return current.copy() if epoch == 0 else _scale(current, self._gamma)
