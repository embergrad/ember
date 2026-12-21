"""RMSprop, with optional momentum, centering and weight decay."""

from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.optim import rmsprop_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import (
    OptimizerState,
    RMSpropGroup,
    _ALPHA,
    _Groups,
    _LR,
    _RMS_EPS,
    _RMS_KEEP,
    _RMS_MOMENTUM,
    _RMS_WEIGHT_DECAY,
    _independent,
)
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct RMSprop[dtype_: DType](Optimizer):
    """RMSprop (Tieleman and Hinton, 2012), with the update of `torch.optim.RMSprop`.

    ```mojo
    var opt = RMSprop[DType.float32](model.parameters(), lr=1e-2)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Each parameter keeps a running mean of its squared gradient,
    `square_avg = alpha * square_avg + (1 - alpha) * grad * grad`, and
    moves by `lr * grad / (sqrt(square_avg) + eps)`. `weight_decay` adds
    `weight_decay * param` to the gradient first. With `centered`, a
    running mean of the gradient, `grad_avg`, estimates the variance as
    `square_avg - grad_avg * grad_avg`, which replaces `square_avg`. With
    `momentum`, a buffer accumulates
    `momentum * buf + grad / (sqrt(...) + eps)` and the parameter moves by
    `lr * buf`.

    As in torch, each parameter counts the steps in which it had a
    gradient, though no formula depends on the count. Whether a group's
    momentum is 0, and `centered`, decide the buffers and the kernel. They
    can change until the first step, a capture or a loaded state, and are
    fixed after it.

    `1 - alpha` is computed in Float64 from the `alpha` given here and
    rounded once. Python passes its float, so a value such as
    `1 - 2**-26`, which is 1 in float32, keeps its coefficient there.

    Parameters of 16-bit types (bfloat16) keep a float32 master copy here,
    made when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded. The buffers are float32
    too. Load saved weights before creating the optimizer, or the next
    step overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the settings, the buffers and the master copies:
    float64 for float64 parameters, otherwise float32."""

    var _groups: _Groups[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _defaults: RMSpropGroup[Self.state_dtype]
    """The constructor's settings, which `set_groups(sizes, rates)` gives
    each group. Read and change groups with `group` and `set_group`."""
    var _master: List[Tensor[Self.state_dtype]]
    var _square: List[Tensor[Self.state_dtype]]
    """The mean of the squared gradient of each parameter."""
    var _momentum: List[Tensor[Self.state_dtype]]
    """The momentum buffer of each parameter, empty outside groups with
    momentum."""
    var _grad_avg: List[Tensor[Self.state_dtype]]
    """The mean of the gradient of each parameter, empty outside centered
    groups."""
    var _steps: List[Int]
    """The step count of each parameter on the CPU."""
    var _counts: List[Tensor[DType.int64]]
    """Per GPU of the settings table, in its order, the step count of each
    parameter. Empty without parameters on a GPU."""
    var _allocations: Int
    """Test hook: the buffers and count tables that configurations which
    took effect allocated."""
    var _fail_at: Int
    """Test hook: a configuration raises when its new allocations bring
    `_allocations` to this count; -1 for never."""

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype] = 1e-2,
        alpha: Scalar[Self.state_dtype] = 0.99,
        eps: Scalar[Self.state_dtype] = 1e-8,
        weight_decay: Scalar[Self.state_dtype] = 0,
        momentum: Scalar[Self.state_dtype] = 0,
        centered: Bool = False,
    ) raises:
        """Create the optimizer and its zeroed state.

        The defaults are those of `torch.optim.RMSprop`.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            alpha: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
            weight_decay: The weight decay factor, 0 for none.
            momentum: The momentum factor, 0 for none.
            centered: Whether to divide by the centered variance.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "rmsprop: expected parameters and a finite non-negative"
                " learning rate"
            )
        var defaults = RMSpropGroup[Self.state_dtype](
            lr=lr,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            centered=centered,
        )
        self._groups = _Groups[Self.dtype](
            params,
            OptimizerState[Self.dtype].RMSPROP,
            [len(params)],
            defaults._row(),
            [centered],
            [],
        )
        self._master = List[Tensor[Self.state_dtype]]()
        comptime if Self.dtype != Self.state_dtype:
            for p in params:
                self._master.append(p.tensor().cast[Self.state_dtype]())
        self._square = List[Tensor[Self.state_dtype]]()
        self._momentum = List[Tensor[Self.state_dtype]]()
        self._grad_avg = List[Tensor[Self.state_dtype]]()
        self._counts = List[Tensor[DType.int64]]()
        self._defaults = defaults^
        self.params = params^
        self.lr = lr
        self._allocations = 0
        self._fail_at = -1
        self._steps = List[Int](length=len(self.params), fill=0)
        var square = List[Tensor[Self.state_dtype]]()
        var buffers = List[Tensor[Self.state_dtype]]()
        var grad_avg = List[Tensor[Self.state_dtype]]()
        var counts = List[Tensor[DType.int64]]()
        self._allocations = self._stage(
            self._groups, square, buffers, grad_avg, counts
        )
        self._square = square^
        self._momentum = buffers^
        self._grad_avg = grad_avg^
        self._counts = counts^

    @staticmethod
    def _from_rows(
        var params: List[ParamRef[Self.dtype]],
        sizes: List[Int],
        values: List[Scalar[Self.state_dtype]],
        flags: List[Bool],
    ) raises -> Self:
        """The optimizer with these groups, which allocates each buffer
        once. The rows are those of the settings table, with a 1 - alpha
        that the caller may compute more precisely."""
        if len(values) < 6 or len(flags) < 1:
            raise Error("expected one row of settings per group")
        var opt = Self(params^, lr=values[_LR])
        opt._defaults = RMSpropGroup[Self.state_dtype](
            lr=values[_LR],
            alpha=values[_ALPHA],
            eps=values[_RMS_EPS],
            weight_decay=values[_RMS_WEIGHT_DECAY],
            momentum=values[_RMS_MOMENTUM],
            centered=flags[0],
        )
        opt._configure(sizes, values, flags)
        return opt^

    @always_inline
    def _has_momentum(self, i: Int) -> Bool:
        """Whether parameter `i` is in a group with momentum."""
        return self._groups.value(self._groups.slot(i), _RMS_MOMENTUM) != 0

    @always_inline
    def _centered(self, i: Int) -> Bool:
        """Whether parameter `i` is in a centered group."""
        return self._groups.flags[self._groups.slot(i)]

    def _zeros(self, i: Int, mut made: Int) raises -> Tensor[Self.state_dtype]:
        """A new zero buffer for parameter `i`, counted in `made`."""
        ref p = self.params[i]
        var t = Tensor[Self.state_dtype].zeros(p.shape(), p.device())
        made += 1
        if self._allocations + made == self._fail_at:
            raise Error("rmsprop: injected allocation failure")
        return t^

    def _stage(
        self,
        groups: _Groups[Self.dtype],
        mut square: List[Tensor[Self.state_dtype]],
        mut buffers: List[Tensor[Self.state_dtype]],
        mut grad_avg: List[Tensor[Self.state_dtype]],
        mut counts: List[Tensor[DType.int64]],
    ) raises -> Int:
        """Append zero buffers and step counts for `groups`, before the
        first step, and return how many it allocated.

        Buffers that the current groups have and `groups` need too are
        kept: they are zero before the first step, as are the counts.
        Nothing of `self` changes, so a failure leaves it as it was.
        """
        var reuse = len(self._square) == len(self.params)
        var made = 0
        var on_gpu = False
        for i in range(len(self.params)):
            ref p = self.params[i]
            on_gpu = on_gpu or p.device().is_gpu()
            var slot = groups.slot(i)
            if reuse:
                square.append(self._square[i].view())
            else:
                square.append(self._zeros(i, made))
            if groups.value(slot, _RMS_MOMENTUM) == 0:
                buffers.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
            elif reuse and self._has_momentum(i):
                buffers.append(self._momentum[i].view())
            else:
                buffers.append(self._zeros(i, made))
            if not groups.flags[slot]:
                grad_avg.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
            elif reuse and self._centered(i):
                grad_avg.append(self._grad_avg[i].view())
            else:
                grad_avg.append(self._zeros(i, made))
        if on_gpu:
            var keep = len(self._counts) == len(groups.buffers)
            for d in range(len(groups.buffers)):
                if keep:
                    counts.append(self._counts[d].view())
                    continue
                counts.append(
                    Tensor[DType.int64].zeros(
                        [len(self.params)], groups.buffers[d].device()
                    )
                )
                made += 1
                if self._allocations + made == self._fail_at:
                    raise Error("rmsprop: injected allocation failure")
        return made

    def _configure(
        mut self,
        sizes: List[Int],
        values: List[Scalar[Self.state_dtype]],
        flags: List[Bool],
    ) raises:
        """Replace the groups before the first step.

        The new groups, buffers and counts are made first and replace the
        current ones only when they all exist, so a failure, as of an
        allocation, changes nothing.
        """
        if self._groups.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        var table = _Groups[Self.dtype](
            self.params,
            OptimizerState[Self.dtype].RMSPROP,
            sizes,
            values,
            flags,
            [],
        )
        var square = List[Tensor[Self.state_dtype]]()
        var buffers = List[Tensor[Self.state_dtype]]()
        var grad_avg = List[Tensor[Self.state_dtype]]()
        var counts = List[Tensor[DType.int64]]()
        var made = self._stage(table, square, buffers, grad_avg, counts)
        self._groups.replace(table^)
        self._square = square^
        self._momentum = buffers^
        self._grad_avg = grad_avg^
        self._counts = counts^
        self._steps = List[Int](length=len(self.params), fill=0)
        self._allocations += made
        self.lr = values[_LR]

    def _set_row(
        mut self,
        index: Int,
        row: List[Scalar[Self.state_dtype]],
        centered: Bool,
    ) raises:
        """Change a group to a row of the settings table."""
        var flags: List[Bool] = [centered]
        if not self._groups.structural(index, row, flags, []):
            _ = self._groups.update(index, row, flags, [])
        else:
            # Before the first step: momentum or centering starts or stops.
            var lr = self.lr
            var sizes = self._groups.sizes.copy()
            var values = self._groups.values.copy()
            var all_flags = self._groups.flags.copy()
            var columns = self._groups.columns
            for c in range(columns):
                values[index * columns + c] = row[c]
            all_flags[index] = centered
            self._configure(sizes, values, all_flags)
            self.lr = lr
        if index == 0:
            self.lr = row[_LR]

    def set_groups(
        mut self, sizes: List[Int], rates: List[Scalar[Self.state_dtype]]
    ) raises:
        """Partition parameters into consecutive groups before the first step.

        The groups take the other settings from the constructor.

        Args:
            sizes: Positive counts summing to the number of parameters.
            rates: One finite nonnegative learning rate per group.

        Raises:
            For invalid groups, after stepping, during capture or on allocation failure.
        """
        if len(sizes) != len(rates):
            raise Error("expected one learning rate per group")
        var groups = List[RMSpropGroup[Self.state_dtype]]()
        for rate in rates:
            var group = self._defaults.copy()
            group.lr = rate
            groups.append(group^)
        self.set_groups(sizes, groups)

    def set_groups(
        mut self,
        sizes: List[Int],
        groups: List[RMSpropGroup[Self.state_dtype]],
    ) raises:
        """Partition parameters into consecutive groups with their own
        settings, before the first step.

        Args:
            sizes: Positive counts summing to the number of parameters.
            groups: The settings of each group.

        Raises:
            For invalid groups or settings, after stepping, during capture
            or on allocation failure.
        """
        if self._groups.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        if len(sizes) != len(groups):
            raise Error("expected one row of settings per group")
        var values = List[Scalar[Self.state_dtype]]()
        var flags = List[Bool]()
        for ref g in groups:
            values.extend(g._row())
            flags.append(g.centered)
        self._configure(sizes, values, flags)

    def group(self, index: Int) raises -> RMSpropGroup[Self.state_dtype]:
        """Get the settings of a group.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For an invalid group index.
        """
        var row = self._groups.row(index)
        return RMSpropGroup[Self.state_dtype](
            lr=self.lr if index == 0 else row[_LR],
            alpha=row[_ALPHA],
            eps=row[_RMS_EPS],
            weight_decay=row[_RMS_WEIGHT_DECAY],
            momentum=row[_RMS_MOMENTUM],
            centered=self._groups.flags_of(index)[0],
        )

    def set_group(
        mut self, index: Int, group: RMSpropGroup[Self.state_dtype]
    ) raises:
        """Change the settings of a group between steps or graph replays.

        Changes apply on the next eager step and the next replay of a
        captured graph, without recapture.

        Args:
            index: Zero-based group index.
            group: The new settings. `centered`, and whether `momentum` is
                0, can only change before the first step.

        Raises:
            For invalid settings, during capture, for a changed `centered`
            or momentum that starts or stops after the first step, or if a
            device update fails.
        """
        self._set_row(index, group._row(), group.centered)

    def group_lr(self, index: Int) raises -> Scalar[Self.state_dtype]:
        """Get a group learning rate.

        Args:
            index: Zero-based group index.

        Returns:
            The current group rate.

        Raises:
            For an invalid group index.
        """
        if index < 0 or index >= self._groups.groups():
            raise Error("invalid optimizer group index")
        return self.lr if index == 0 else self._groups.value(index, _LR)

    def set_group_lr(mut self, index: Int, lr: Scalar[Self.state_dtype]) raises:
        """Update a group rate between steps or graph replays.

        Args:
            index: Zero-based group index.
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        self._groups.change(index, lr)
        if index == 0:
            self.lr = lr

    def set_lr(mut self, lr: Scalar[Self.state_dtype]) raises:
        """Update all group rates between steps or graph replays.

        Args:
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        for i in range(self._groups.groups()):
            self.set_group_lr(i, lr)

    def state_dict(self) raises -> OptimizerState[Self.dtype]:
        """Snapshot settings and buffers at a step boundary.

        Returns:
            Independent CPU state in parameter order: each parameter's step
            count and `square_avg`, its `momentum_buffer` in groups with
            momentum and its `grad_avg` in centered groups.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](
            self.params, kind=OptimizerState[Self.dtype].RMSPROP
        )
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        self._groups.save(state)
        state.settings[_LR] = self.lr
        state.steps = self._steps.copy()
        for d in range(len(self._counts)):
            var host = self._counts[d].cpu()
            var device = self._counts[d].device()
            for i in range(len(self.params)):
                if self.params[i].device() == device:
                    state.steps[i] = Int(host.load(i))
        for i in range(len(self.params)):
            state.set_buffer(
                "square_avg", i, _independent(self._square[i], Device.cpu())
            )
            if self._has_momentum(i):
                state.set_buffer(
                    "momentum_buffer",
                    i,
                    _independent(self._momentum[i], Device.cpu()),
                )
            if self._centered(i):
                state.set_buffer(
                    "grad_avg", i, _independent(self._grad_avg[i], Device.cpu())
                )
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        The groups take the settings of `state`, including whether they
        have momentum and are centered. Loading counts as the first step.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, kind=OptimizerState[Self.dtype].RMSPROP)
        var restored = self._groups.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        var square = List[Tensor[Self.state_dtype]]()
        var buffers = List[Tensor[Self.state_dtype]]()
        var grad_avg = List[Tensor[Self.state_dtype]]()
        for i in range(len(self.params)):
            var device = self.params[i].device()
            square.append(_independent(state.buffer("square_avg", i), device))
            if state.has_buffer("momentum_buffer", i):
                buffers.append(
                    _independent(state.buffer("momentum_buffer", i), device)
                )
            else:
                buffers.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
            if state.has_buffer("grad_avg", i):
                grad_avg.append(
                    _independent(state.buffer("grad_avg", i), device)
                )
            else:
                grad_avg.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
        var counts = List[Tensor[DType.int64]]()
        for ref table in restored.buffers:
            var host = Tensor[DType.int64].zeros(
                [len(self.params)], Device.cpu()
            )
            for i in range(len(self.params)):
                if self.params[i].device() == table.device():
                    host.store(i, Int64(state.steps[i]))
            counts.append(host.to(table.device()))
        self._master = masters^
        self._square = square^
        self._momentum = buffers^
        self._grad_avg = grad_avg^
        self._steps = state.steps.copy()
        self._counts = counts^
        self._groups.replace(restored^)
        self.lr = state.settings[_LR]

    def step(mut self) raises:
        """Update every parameter that has a gradient with one RMSprop step.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        if self.lr != self._groups.value(0, _LR):
            self._groups.change(0, self.lr)
        self._groups.begin_step()
        spark.push[spark.RMSPROP_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad():
                continue
            p._value._mark_write()
            if p.device().is_gpu():
                self._update_gpu(i)
                continue
            self._steps[i] += 1
            var slot = self._groups.slot(i)
            var momentum = self._groups.value(slot, _RMS_MOMENTUM)
            var centered = self._groups.flags[slot]
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            var square = self._square[i]._gpu_ptr()
            rmsprop_update(
                p.unsafe_ptr(),
                master,
                p.grad_ptr(),
                square,
                self._grad_avg[i]._gpu_ptr() if centered else square,
                self._momentum[i]._gpu_ptr() if momentum != 0 else square,
                p.size(),
                self._groups.value(slot, _LR),
                self._groups.value(slot, _ALPHA),
                self._groups.value(slot, _RMS_EPS),
                self._groups.value(slot, _RMS_WEIGHT_DECAY),
                momentum,
                self._groups.value(slot, _RMS_KEEP),
                centered=centered,
                has_momentum=momentum != 0,
            )

    def _update_gpu(mut self, i: Int) raises:
        """The update of a parameter on the GPU, which reads the group's
        settings there and counts the step."""
        comptime if has_accelerator():
            ref p = self.params[i]
            var slot = self._groups.slot(i)
            var d = self._groups.device_index(p.device())
            var ctx = gpu_context(p.device())
            var row = (
                self._groups.buffers[d]
                ._gpu_ptr()
                .unsafe_offset(slot * self._groups.columns)
            )
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            var step = self._counts[d]._gpu_ptr().unsafe_offset(i)
            var square = self._square[i]._gpu_ptr()
            var centered = self._groups.flags[slot]
            var momentum = self._has_momentum(i)
            var grad_avg = self._grad_avg[i]._gpu_ptr() if centered else square
            var buf = self._momentum[i]._gpu_ptr() if momentum else square
            var value = p._value._gpu_ptr()
            var grad = p._grad._gpu_ptr()
            if centered and momentum:
                gpu_train.rmsprop_update[centered=True, momentum=True](
                    ctx,
                    value,
                    master,
                    grad,
                    square,
                    grad_avg,
                    buf,
                    p.size(),
                    row,
                    step,
                )
            elif centered:
                gpu_train.rmsprop_update[centered=True](
                    ctx,
                    value,
                    master,
                    grad,
                    square,
                    grad_avg,
                    buf,
                    p.size(),
                    row,
                    step,
                )
            elif momentum:
                gpu_train.rmsprop_update[momentum=True](
                    ctx,
                    value,
                    master,
                    grad,
                    square,
                    grad_avg,
                    buf,
                    p.size(),
                    row,
                    step,
                )
            else:
                gpu_train.rmsprop_update(
                    ctx,
                    value,
                    master,
                    grad,
                    square,
                    grad_avg,
                    buf,
                    p.size(),
                    row,
                    step,
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
