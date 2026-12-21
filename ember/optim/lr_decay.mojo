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


trait _Chain(Movable):
    """Ordinary schedules have one call per epoch, plus initialization."""

    comptime _kind: Int

    def _core(ref self) -> ref[self] _Schedule:
        ...

    def __getattr__(self, name: StaticString) raises -> Int:
        """Read `last_epoch` from the most recent committed tick.

        Args:
            name: The attribute name.

        Returns:
            The epoch, starting at zero.

        Raises:
            For any other attribute.
        """
        if name != "last_epoch":
            raise Error("unknown scheduler attribute: ", name)
        return self._core().progress.epoch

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
        self._advance(opt, self._core().progress.epoch + 1, False)

    def _advance(
        mut self, mut opt: Some[_Schedulable], epoch: Int, explicit: Bool
    ) raises:
        self._core().check(opt)
        var current = opt._rates()
        if not len(opt._table().bases) or epoch < 0:
            raise Error("restore the paired scheduler state before stepping")
        if self._core().progress.calls == Int.max and not explicit:
            raise Error("scheduler call count exceeds Int range")
        var rates = self._rates(
            epoch, opt._table().bases, current, explicit=explicit
        )
        var calls = self._core().progress.calls + Int(not explicit)
        self._core().apply(opt, _Progress(epoch, calls, rates^))

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish an interrupted write without repeating the calculation.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._core().recover(opt)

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
        return self._core().snapshot(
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
        self._core().restore(
            opt,
            state,
            _Progress(state.last_epoch, state.calls, state.last.copy()),
        )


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

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        milestones: List[Int],
        gamma: Float64 = 0.1,
    ) raises:
        """Apply any epoch-zero decays before capture.

        Args:
            opt: Optimizer with fixed groups.
            milestones: Nonnegative epochs, saved in sorted order with repetitions.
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
        sort(self._milestones)
        self._gamma = gamma
        var current = opt._rates()
        var rates = _scale(current, _power(gamma, zeros))
        var bases = _bases(opt, current)
        self._schedule = _Schedule(opt, rates, [], bases)

    def _core(ref self) -> ref[self] _Schedule:
        return Pointer(to=self._schedule).unsafe_origin_cast[
            origin_of(self)
        ]()[]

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
            if milestone > epoch:
                break
            if explicit or milestone == epoch:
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
        self._schedule = _Schedule(opt)

    def _core(ref self) -> ref[self] _Schedule:
        return Pointer(to=self._schedule).unsafe_origin_cast[
            origin_of(self)
        ]()[]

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
