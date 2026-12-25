"""Compose fixed-group schedules without stepping inactive children."""

from bisect import bisect_right
from dataclasses import replace

import numpy as np

from .base import _Progress, _Schedule
from .lr_decay import _integer
from .state import _checked, _Kind, _SEQUENTIAL_KINDS, _snapshot
from .step import _step_rates


def _proposal(child, epoch, bases, current, *, explicit):
    if child._kind == _Kind.STEP:
        rates = _step_rates(
            epoch, child.step_size, child.gamma, bases, current, explicit=explicit
        )
    elif child._kind == _Kind.LAMBDA:
        rates = child._evaluate(epoch, bases)
    elif child._kind == _Kind.WARM_RESTARTS:
        return child._proposal(
            child._progress, bases, 0 if epoch == 0 else None, explicit=epoch == 0
        )
    else:
        rates = child._rates(epoch, bases, current, explicit=explicit)
    return _Progress(epoch, epoch + 1, rates)


class SequentialLR(_Schedule):
    """Run one epoch schedule at a time, restarting at each milestone.

    Construct fresh children on the same optimizer, then advance only the
    sequence. The initial child runs on the shared base rates. Equal milestones
    select the rightmost child, including at epoch zero. Plateau, OneCycle
    and nested sequences are not epoch schedules.

    :param optimizer: Ember optimizer shared by the children.
    :param schedulers: Nonempty sequence of distinct, freshly built schedules.
    :param milestones: Sorted nonnegative switch epochs, one per transition.
    :raises ValueError: For incompatible children or milestones.
    """

    _kind = _Kind.SEQUENTIAL
    _history_keys = ("active",)

    def __init__(self, optimizer, schedulers, milestones):
        children = tuple(schedulers)
        marks = tuple(_integer("milestone", m, 0) for m in milestones)
        if len(children) != len(marks) + 1 or tuple(sorted(marks)) != marks:
            raise ValueError("expected one sorted milestone per transition")
        if len(set(map(id, children))) != len(children):
            raise ValueError("each child must be a distinct schedule")
        for child in children:
            if not isinstance(child, _Schedule) or child._kind not in _SEQUENTIAL_KINDS:
                raise ValueError("SequentialLR requires epoch schedules")
            if (
                child.optimizer is not optimizer
                or child.last_epoch != 0
                or child._progress.calls != 1
            ):
                raise ValueError("expected fresh children on the same optimizer")
        children[0]._current()  # Check capture and restore before any callbacks.
        self._schedulers, self._milestones = children, marks
        active = bisect_right(marks, 0)
        bases = optimizer._bases
        initial = _proposal(children[active], 0, bases, bases, explicit=False)
        super().__init__(
            optimizer,
            initial.rates,
            integers=(active, *initial.integers),
            floats=initial.floats,
        )
        for i, child in enumerate(children):
            child._in_sequence = True
            child._progress = (
                initial if i == active else replace(child._progress, epoch=-1)
            )

    def step(self) -> None:
        """Advance the selected child after an update or replay, outside capture.

        :raises ValueError: If any proposed group rate is invalid.
        """
        current = self._current()
        if self._progress.calls == 2**63 - 1:
            raise ValueError("scheduler call count exceeds signed 64-bit range")
        epoch = self.last_epoch + 1
        index = bisect_right(self._milestones, epoch)
        local = epoch - (self._milestones[index - 1] if index else 0)
        child = self._schedulers[index]
        proposal = _proposal(
            child, local, self.optimizer._bases, current, explicit=local == 0
        )
        self._apply(
            _Progress(
                epoch,
                self._progress.calls + 1,
                proposal.rates,
                (index, *proposal.integers),
                proposal.floats,
            )
        )
        child._progress = proposal

    def recover(self) -> None:
        """Finish the pending tick without calling a child twice.

        :raises RuntimeError: If there is no matching interrupted tick.
        """
        super().recover()
        p = self._progress
        index = p.integers[0]
        local = p.epoch - (self._milestones[index - 1] if index else 0)
        self._schedulers[index]._progress = _Progress(
            local, local + 1, p.rates, p.integers[1:], p.floats
        )

    def _configuration(self):
        return {
            "milestones": np.array(self._milestones, np.int64),
            "active": np.array(self._progress.integers[0], np.int64),
        }

    def state_dict(self, *, step: int) -> dict[str, np.ndarray]:
        """Save the sequence and every child's numeric state.

        :param step: Completed training step paired with the optimizer save.
        :return: Independent arrays with flattened ``child.i.`` keys.
        """
        state = super().state_dict(step=step)
        for i, child in enumerate(self._schedulers):
            data = _snapshot(child, step, state["current"])
            data["initialized"] = np.array(child.last_epoch >= 0, np.uint8)
            state.update({f"child.{i}.{k}": v for k, v in data.items()})
        return state

    def load_state_dict(self, state, *, step: int) -> None:
        """Restore all children after the paired optimizer, without a tick.

        :param state: Numeric arrays returned by ``state_dict``.
        :param step: Training step from the paired checkpoint.
        :raises ValueError: For incompatible settings, children or progress.
        """
        current = self.optimizer._opt.rates()
        expected = _snapshot(self, step, current)
        remaining = dict(state)
        parent = _checked(
            {k: remaining.pop(k, None) for k in expected},
            expected,
            history_keys=self._history_keys,
        )
        epoch, calls = int(parent["last_epoch"]), int(parent["calls"])
        active = bisect_right(self._milestones, epoch)
        if epoch < 0 or calls != epoch + 1 or active != int(parent["active"]):
            raise ValueError("invalid SequentialLR progress")
        staged = []
        for i, child in enumerate(self._schedulers):
            start = self._milestones[i - 1] if i else 0
            end = self._milestones[i] - 1 if i < len(self._milestones) else epoch
            local = max(-1, min(end, epoch) - start)
            template = _snapshot(child, step, current)
            template["initialized"] = np.array(local >= 0, np.uint8)
            data = _checked(
                {k: remaining.pop(f"child.{i}.{k}", None) for k in template},
                template,
                history_keys=child._history_keys,
            )
            if (
                data["bases"].tobytes() != parent["bases"].tobytes()
                or int(data["last_epoch"]) != local
                or int(data["calls"]) != max(1, local + 1)
                or (i == active and data["last"].tobytes() != parent["last"].tobytes())
            ):
                raise ValueError("invalid SequentialLR child progress")
            progress = _Progress(
                local, int(data["calls"]), tuple(data["last"].tolist())
            )
            if child._kind == _Kind.WARM_RESTARTS:
                # Only integer, implicit ticks follow the switch, never log jumps.
                length, position = child.T_0, max(0, local)
                if child.T_mult == 1:
                    position %= length
                else:
                    while position >= length:
                        position -= length
                        length *= child.T_mult
                if int(data["T_i"]) != length or float(data["T_cur"]) != position:
                    raise ValueError("invalid SequentialLR restart phase")
                progress = replace(
                    progress, integers=(length,), floats=(float(position),)
                )
            staged.append(progress)
        if remaining:
            raise ValueError("unexpected SequentialLR state members")
        selected = staged[active]
        self.optimizer._bases = tuple(parent["bases"].tolist())
        self._progress = _Progress(
            epoch, calls, selected.rates, (active, *selected.integers), selected.floats
        )
        for child, progress in zip(self._schedulers, staged):
            child._progress = progress
