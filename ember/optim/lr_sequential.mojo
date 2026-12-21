"""Owned sequences of host schedules with a single write per tick."""

from std.memory import ArcPointer, bitcast

from ember.optim import LRScheduler
from ember.optim.lr_cosine import CosineAnnealingLR
from ember.optim.lr_decay import ExponentialLR, MultiStepLR, _Chain
from ember.optim.lr_lambda import LambdaLR, _evaluate
from ember.optim.lr_linear import LinearLR
from ember.optim.lr_restarts import CosineAnnealingWarmRestarts, _grow
from ember.optim.lr_scheduler import StepLR, _Progress, _Schedule, _step_rates
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


def _index(milestones: List[Int], epoch: Int) -> Int:
    var i = 0
    while i < len(milestones) and milestones[i] <= epoch:
        i += 1
    return i


def _local(milestones: List[Int], i: Int, epoch: Int) -> Int:
    var start = 0 if i == 0 else milestones[i - 1]
    var end = epoch if i == len(milestones) else min(epoch, milestones[i] - 1)
    return max(-1, end - start)


def _core(ref child: LRScheduler) raises -> ref[child] _Schedule:
    # The selected field lives inside the variant. Borrow the entire child so
    # its tag cannot change while the caller holds the schedule reference.
    if child.isa[StepLR]():
        return Pointer(to=child[StepLR]._schedule).unsafe_origin_cast[
            origin_of(child)
        ]()[]
    if child.isa[LambdaLR]():
        return Pointer(to=child[LambdaLR]._schedule).unsafe_origin_cast[
            origin_of(child)
        ]()[]
    if child.isa[MultiStepLR]():
        return Pointer(to=child[MultiStepLR]._schedule).unsafe_origin_cast[
            origin_of(child)
        ]()[]
    if child.isa[ExponentialLR]():
        return Pointer(to=child[ExponentialLR]._schedule).unsafe_origin_cast[
            origin_of(child)
        ]()[]
    if child.isa[LinearLR]():
        return Pointer(to=child[LinearLR]._schedule).unsafe_origin_cast[
            origin_of(child)
        ]()[]
    if child.isa[CosineAnnealingLR]():
        return Pointer(
            to=child[CosineAnnealingLR]._schedule
        ).unsafe_origin_cast[origin_of(child)]()[]
    if child.isa[CosineAnnealingWarmRestarts]():
        return Pointer(
            to=child[CosineAnnealingWarmRestarts]._schedule
        ).unsafe_origin_cast[origin_of(child)]()[]
    raise Error("unsupported SequentialLR child")


def _propose(
    child: LRScheduler,
    epoch: Int,
    bases: List[Float64],
    current: List[Float64],
    explicit: Bool,
) raises -> _Progress:
    var rates: List[Float64]
    if child.isa[StepLR]():
        ref s = child[StepLR]
        rates = _step_rates(
            epoch, s._step_size, s._gamma, bases, current, explicit=explicit
        )
    elif child.isa[LambdaLR]():
        rates = _evaluate(child[LambdaLR]._callbacks, bases, epoch)
    elif child.isa[MultiStepLR]():
        rates = child[MultiStepLR]._rates(
            epoch, bases, current, explicit=explicit
        )
    elif child.isa[ExponentialLR]():
        rates = child[ExponentialLR]._rates(
            epoch, bases, current, explicit=explicit
        )
    elif child.isa[LinearLR]():
        rates = child[LinearLR]._rates(epoch, bases, current, explicit=explicit)
    elif child.isa[CosineAnnealingLR]():
        rates = child[CosineAnnealingLR]._rates(
            epoch, bases, current, explicit=explicit
        )
    elif child.isa[CosineAnnealingWarmRestarts]():
        ref restart = child[CosineAnnealingWarmRestarts]
        var jump = Optional[Float64]()
        if epoch == 0:
            jump = Float64(0)
        return restart._proposal(
            restart._schedule.progress, bases, jump, epoch == 0
        )
    else:
        raise Error("unsupported SequentialLR child")
    return _Progress(epoch, epoch + 1, rates^)


def _parent(epoch: Int, index: Int, child: _Progress) -> _Progress:
    var history: List[Int] = [index]
    for x in child.integers:
        history.append(x)
    return _Progress(
        epoch, epoch + 1, child.rates.copy(), history^, child.floats.copy()
    )


def _snapshot(
    child: LRScheduler,
    opt: Some[_Schedulable],
    step: Int,
) raises -> SchedulerState:
    if child.isa[StepLR]():
        return child[StepLR].state_dict(opt, step=step)
    if child.isa[LambdaLR]():
        return child[LambdaLR].state_dict(opt, step=step)
    if child.isa[MultiStepLR]():
        return child[MultiStepLR].state_dict(opt, step=step)
    if child.isa[ExponentialLR]():
        return child[ExponentialLR].state_dict(opt, step=step)
    if child.isa[LinearLR]():
        return child[LinearLR].state_dict(opt, step=step)
    if child.isa[CosineAnnealingLR]():
        return child[CosineAnnealingLR].state_dict(opt, step=step)
    if child.isa[CosineAnnealingWarmRestarts]():
        return child[CosineAnnealingWarmRestarts].state_dict(opt, step=step)
    raise Error("unsupported SequentialLR child")


def _matches(child: Some[_Chain], state: SchedulerState) -> Bool:
    return (
        state.kind == type_of(child)._kind
        and state.integers == child._integers()
        and state.floats == child._floats()
    )


def _matches(schedule: LRScheduler, state: SchedulerState) raises -> Bool:
    if schedule.isa[StepLR]():
        ref step = schedule[StepLR]
        return (
            state.kind == SchedulerState.STEP
            and state.integers == [step._step_size]
            and state.floats == [step._gamma]
        )
    if schedule.isa[LambdaLR]():
        return (
            state.kind == SchedulerState.LAMBDA
            and not len(state.integers)
            and not len(state.floats)
        )
    if schedule.isa[MultiStepLR]():
        return _matches(schedule[MultiStepLR], state)
    if schedule.isa[ExponentialLR]():
        return _matches(schedule[ExponentialLR], state)
    if schedule.isa[LinearLR]():
        return _matches(schedule[LinearLR], state)
    if schedule.isa[CosineAnnealingLR]():
        return _matches(schedule[CosineAnnealingLR], state)
    if not schedule.isa[CosineAnnealingWarmRestarts]():
        raise Error("unsupported SequentialLR child")
    ref child = schedule[CosineAnnealingWarmRestarts]
    # A sequence advances by whole ticks only, even at rounded log boundaries.
    var length = child._T_0
    var position = max(0, state.last_epoch)
    if child._T_mult == 1:
        position %= length
    else:
        while position >= length:
            position -= length
            length = _grow(length, child._T_mult)
    return (
        state.kind == SchedulerState.WARM_RESTARTS
        and state.integers == [child._T_0, child._T_mult, length]
        and state.floats == [child._eta_min, Float64(position)]
    )


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    for i in range(len(a)):
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            return False
    return True


struct SequentialLR(Movable):
    """Own fresh epoch schedules on one optimizer and switch at milestones.
    Equal milestones select the rightmost child, including at zero. The
    `LRScheduler` variant excludes plateau, OneCycle and nested sequences.
    """

    var _schedule: _Schedule
    var _schedulers: List[LRScheduler]
    var _milestones: List[Int]

    def __getattr__(self, name: StaticString) raises -> Int:
        """Read `last_epoch` from the committed transition.

        Args:
            name: The attribute name.

        Returns:
            Last completed sequence epoch, starting at zero.

        Raises:
            For any other attribute.
        """
        if name != "last_epoch":
            raise Error("unknown SequentialLR attribute: ", name)
        return self._schedule.progress.epoch

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        var schedulers: List[LRScheduler],
        var milestones: List[Int],
    ) raises:
        """Initialize only the selected child on the shared base rates.

        Args:
            opt: Optimizer with fixed groups.
            schedulers: Freshly constructed child schedules, in order.
            milestones: Sorted nonnegative switch epochs, one per transition.

        Raises:
            For invalid schedules, capture, callback failure or write failure.
        """
        _ = opt._rates()
        if (
            not len(opt._table().bases)
            or len(schedulers) != len(milestones) + 1
        ):
            raise Error("expected fresh children and one milestone per switch")
        var previous = 0
        for m in milestones:
            if m < previous:
                raise Error("milestones must be nonnegative and sorted")
            previous = m
        for i in range(len(schedulers)):
            ref core = _core(schedulers[i])
            core.check(opt)
            if core.progress.epoch != 0 or core.progress.calls != 1:
                raise Error("expected a fresh child")
            core.progress.epoch = -1
        var active = _index(milestones, 0)
        var bases = opt._table().bases.copy()
        var initial = _propose(schedulers[active], 0, bases, bases, False)
        self._schedule = _Schedule(opt, initial.rates, [], bases)
        self._schedule.progress = _parent(0, active, initial)
        _core(schedulers[active]).progress = initial^
        self._schedulers = schedulers^
        self._milestones = milestones^

    def get_last_lr(self) -> List[Float64]:
        """Inspect the last emitted rates without evaluating any child.

        Returns:
            A copy in group order.
        """
        return self._schedule.progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable]) raises:
        """Advance the active child after an update or replay.

        Args:
            opt: The original optimizer.

        Raises:
            On optimizer mismatch, capture, invalid rates or a failed write.
        """
        self._schedule.check(opt)
        var current = opt._rates()
        if not len(opt._table().bases):
            raise Error("restore the paired scheduler state before stepping")
        if self._schedule.progress.calls == Int.max:
            raise Error("scheduler call count exceeds Int range")
        var epoch = self.last_epoch + 1
        var i = _index(self._milestones, epoch)
        var local = _local(self._milestones, i, epoch)
        var proposal = _propose(
            self._schedulers[i], local, opt._table().bases, current, local == 0
        )
        self._schedule.apply(opt, _parent(epoch, i, proposal))
        _core(self._schedulers[i]).progress = proposal^

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish a failed tick without reevaluating callbacks.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)
        var i = self._schedule.progress.integers[0]
        var local = _local(self._milestones, i, self.last_epoch)
        var history = List[Int]()
        for j in range(1, len(self._schedule.progress.integers)):
            history.append(self._schedule.progress.integers[j])
        _core(self._schedulers[i]).progress = _Progress(
            local,
            local + 1,
            self.get_last_lr(),
            history^,
            self._schedule.progress.floats.copy(),
        )

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Save the sequence and all its children without callback code.

        Args:
            opt: The original optimizer.
            step: Completed training step paired with the optimizer save.

        Returns:
            An independent version 1 snapshot.

        Raises:
            For invalid pairing, capture or an incomplete update.
        """
        var state = self._schedule.snapshot(
            opt, step, SchedulerState.SEQUENTIAL, self._milestones.copy(), []
        )
        for i in range(len(self._schedulers)):
            var saved = _snapshot(self._schedulers[i], opt, step)
            saved.initialized = saved.last_epoch >= 0
            state.children.append(ArcPointer(saved^))
        return state^

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Validate every child before restoring the paired schedule.

        Args:
            opt: The original optimizer.
            state: A SequentialLR version 1 snapshot.
            step: Training step from the paired checkpoint.

        Raises:
            For incompatible snapshots, capture or incomplete updates.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.SEQUENTIAL)
        if (
            not state.initialized
            or state.last_epoch < 0
            or state.calls <= 0
            or state.calls != state.last_epoch + 1
            or state.integers != self._milestones
            or len(state.floats)
            or len(state.children) != len(self._schedulers)
        ):
            raise Error("invalid SequentialLR snapshot")
        var active = _index(self._milestones, state.last_epoch)
        var staged = List[_Progress]()
        for i in range(len(self._schedulers)):
            ref child = self._schedulers[i]
            ref saved = state.children[i][]
            saved._check(opt, step, saved.kind)
            var local = _local(self._milestones, i, state.last_epoch)
            if (
                saved.last_epoch != local
                or saved.initialized != (local >= 0)
                or saved.calls != max(1, local + 1)
                or len(saved.children)
                or not _same(saved.bases, state.bases)
                or not _same(saved.current, state.current)
                or (i == active and not _same(saved.last, state.last))
            ):
                raise Error("invalid SequentialLR child progress")
            if not _matches(child, saved):
                raise Error("mismatched SequentialLR child")
            var progress = _Progress(local, saved.calls, saved.last.copy())
            if saved.kind == SchedulerState.WARM_RESTARTS:
                progress.integers = [saved.integers[2]]
                progress.floats = [saved.floats[1]]
            staged.append(progress^)
        self._schedule.restore(
            opt, state, _parent(state.last_epoch, active, staged[active])
        )
        while len(staged):
            ref core = _core(self._schedulers[len(staged) - 1])
            core.progress = staged.pop()
            core.pending = None
