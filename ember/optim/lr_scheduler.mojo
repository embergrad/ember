"""Explicit host scheduling between optimizer steps or graph replays."""

from std.ffi import external_call
from std.math import isinf
from std.memory import ArcPointer

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable
from ember.tensor._gpu import _OptimizerGuard


def _step_rates(
    epoch: Int,
    interval: Int,
    gamma: Float64,
    bases: List[Float64],
    current: List[Float64],
    *,
    explicit: Bool = False,
) -> List[Float64]:
    if not explicit and (epoch == 0 or epoch % interval != 0):
        return current.copy()
    var factor = gamma
    if explicit:
        var count = epoch // interval
        factor = 1 if count == 0 else external_call["pow", Float64](
            gamma, Float64(count)
        )
    var result = List[Float64]()
    for i in range(len(current)):
        result.append(_mul_rn(bases[i] if explicit else current[i], factor))
    return result^


@fieldwise_init
struct _Progress(Movable):
    var epoch: Int
    var calls: Int
    var rates: List[Float64]
    var integers: List[Int]
    var floats: List[Float64]

    def __init__(out self, epoch: Int, calls: Int, var rates: List[Float64]):
        self = Self(epoch, calls, rates^, [], [])


def _install(
    mut opt: Some[_Schedulable],
    rates: List[Float64],
    momentum: List[Float64],
    bases: List[Float64],
    owner: ArcPointer[Int],
) raises:
    # Construction and restore have no recoverable scheduler tick. Leave
    # incomplete rows with the optimizer, without publishing new bases.
    opt._table().writable()
    try:
        opt._set_rates(rates, momentum, owner)
    except e:
        if opt._table().pending:
            opt._table().pending_owner = None
        raise e^
    opt._table().bases = bases.copy()


struct _Schedule(Movable):
    """Keep both identities alive across moves. No pointer to the optimizer
    itself escapes the call. Only the initiating schedule can finish a tick."""

    var replay_guard: ArcPointer[_OptimizerGuard]
    var owner: ArcPointer[Int]
    var progress: _Progress
    var pending: Optional[_Progress]

    def __init__(out self, mut opt: Some[_Schedulable]) raises:
        var current = opt._rates()
        var bases = opt._table().bases.copy()
        if not len(bases):
            bases = current.copy()
        self = Self(opt, current, [], bases)

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        rates: List[Float64],
        momentum: List[Float64],
        bases: List[Float64],
    ) raises:
        """Commit tick zero once, including optional momentum or beta1. The
        caller supplies the shared bases or OneCycle's replacement bases.
        """
        opt._table().writable()
        if len(bases) != opt._table().groups():
            raise Error("expected one scheduler base per group")
        for base in bases:
            if not (base >= 0) or isinf(type_of(opt._mirror())(base)):
                raise Error("invalid scheduler base")
        var owner = ArcPointer(Int(0))
        _install(opt, rates, momentum, bases, owner)
        self.replay_guard = opt._table().replay_guard
        self.owner = owner
        self.pending = None
        self.progress = _Progress(0, 1, rates.copy())

    def check(self, opt: Some[_Schedulable]) raises:
        if Int(self.replay_guard.ptr()) != Int(opt._table().replay_guard.ptr()):
            raise Error("scheduler belongs to another optimizer")

    def snapshot(
        self,
        opt: Some[_Schedulable],
        step: Int,
        kind: Int,
        var integers: List[Int],
        var floats: List[Float64],
    ) raises -> SchedulerState:
        """Each family packs its configuration and history in the two vectors."""
        self.check(opt)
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
            self.progress.rates.copy(),
            self.progress.epoch,
            self.progress.calls,
            True,
            integers^,
            floats^,
            [],
        )

    def restore(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        var progress: _Progress,
    ) raises:
        """Install a validated snapshot, discarding any pre-restore tick."""
        self.check(opt)
        opt._table().writable()
        self.pending = None
        _install(opt, state.current, [], state.bases, self.owner)
        self.progress = progress^

    def apply(
        mut self,
        mut opt: Some[_Schedulable],
        var next: _Progress,
        momentum: List[Float64] = List[Float64](),
    ) raises:
        self.check(opt)
        opt._table().writable()
        try:
            opt._set_rates(next.rates, momentum, self.owner)
        except e:
            if opt._table().pending:
                self.pending = next^
            raise e^
        self.progress = next^

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        self.check(opt)
        if not self.pending:
            raise Error("no pending scheduler update")
        opt._recover(self.owner)
        self.progress = self.pending.take()


struct StepLR(Movable):
    """Multiply each current group rate by gamma every `step_size` ticks.
    Construct before capture and call `step(opt)` after each completed
    update or epoch, outside capture. Use `opt.set_group_lr_exact` before
    construction to seed a Float64 rate for a Float32 optimizer.
    """

    var _schedule: _Schedule
    var _step_size: Int
    var _gamma: Float64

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
            raise Error("unknown StepLR attribute: ", name)
        return self._schedule.progress.epoch

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        step_size: Int,
        gamma: Float64 = 0.1,
    ) raises:
        """Initialize without decaying the current rates.

        Args:
            opt: An Ember optimizer with fixed groups.
            step_size: Positive number of ticks between decays.
            gamma: Finite nonnegative multiplier.

        Raises:
            For invalid settings, during capture or on device failure.
        """
        if step_size <= 0 or not (gamma >= 0) or isinf(gamma):
            raise Error("invalid StepLR interval or multiplier")
        self._step_size = step_size
        self._gamma = gamma
        self._schedule = _Schedule(opt)

    def get_last_lr(self) -> List[Float64]:
        """Return a copy of the last emitted rates.

        Returns:
            One Float64 per group, in optimizer order.
        """
        return self._schedule.progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable]) raises:
        """Advance one tick after a completed update or epoch.

        Args:
            opt: The original optimizer.

        Raises:
            For a different optimizer, invalid rates, capture or a failed write.
        """
        self._advance(opt, self._schedule.progress.epoch + 1, False)

    def _advance(
        mut self, mut opt: Some[_Schedulable], epoch: Int, explicit: Bool
    ) raises:
        self._schedule.check(opt)
        var current = opt._rates()
        if not len(opt._table().bases) or epoch < 0:
            raise Error("restore the paired scheduler state before stepping")
        var rates = _step_rates(
            epoch,
            self._step_size,
            self._gamma,
            opt._table().bases,
            current,
            explicit=explicit,
        )
        var calls = self._schedule.progress.calls + Int(not explicit)
        self._schedule.apply(opt, _Progress(epoch, calls, rates^))

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish the failed tick without evaluating the decay again.
        If construction failed, `opt.recover()` applies tick zero without
        creating a scheduler. Reset the original rates or restore the
        optimizer before constructing again.
        After an error at a later wait or readback, restore every optimizer
        on that GPU and recapture instead.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)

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
            For a mismatched optimizer, capture, incomplete update or invalid step.
        """
        return self._schedule.snapshot(
            opt, step, SchedulerState.STEP, [self._step_size], [self._gamma]
        )

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Restore after loading the paired optimizer, without ticking.

        Args:
            opt: The original optimizer.
            state: A StepLR version 1 snapshot.
            step: Completed training step from the optimizer checkpoint.

        Raises:
            For an invalid or mismatched snapshot, capture or an incomplete update.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.STEP)
        if (
            not state.initialized
            or len(state.children)
            or state.last_epoch < 0
            or state.calls <= 0
            or state.calls != state.last_epoch + 1
            or state.integers != [self._step_size]
            or state.floats != [self._gamma]
        ):
            raise Error("invalid StepLR configuration or progress")
        self._schedule.restore(
            opt, state, _Progress(state.last_epoch, state.calls, state.last.copy())
        )
