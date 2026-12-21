"""Stochastic gradient descent, with optional momentum and weight decay."""

from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.elementwise import axpy
from ember.kernels.cpu.optim import sgd_master, sgd_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import (
    OptimizerState,
    SGDGroup,
    _DAMPENING,
    _Groups,
    _LR,
    _MOMENTUM,
    _SGD_KEEP,
    _SGD_WEIGHT_DECAY,
    _independent,
)
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct SGD[dtype_: DType](Optimizer):
    """Stochastic gradient descent, with the update of `torch.optim.SGD`.

    ```mojo
    var opt = SGD[DType.float32](model.parameters(), lr=0.1, momentum=0.9)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Without momentum or weight decay, each step is `param -= lr * grad`.
    `weight_decay` adds `weight_decay * param` to the gradient first. With
    `momentum`, a buffer per parameter accumulates
    `momentum * buf + (1 - dampening) * grad`, starting as the gradient
    itself in the first step in which the parameter has one, and the
    parameter moves by `lr * buf`, or with `nesterov` by
    `lr * (grad + momentum * buf)`.

    Each parameter in a group with momentum counts the steps in which it
    had a gradient; 0 means that its buffer has not started. Whether a
    group's momentum is 0, and `nesterov`, decide the buffers and the
    kernel. They can change until the first step, a capture or a loaded
    state, and are fixed after it. Every group with `nesterov` needs
    momentum and zero dampening.

    Parameters of 16-bit types (bfloat16) keep a float32 master copy here,
    made when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded, so updates smaller than a
    bfloat16 step are not lost. The buffers are float32 too. Load saved
    weights before creating the optimizer, or the next step overwrites
    them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the settings, the momentum buffers and the
    master copies: float64 for float64 parameters, otherwise float32."""

    var _groups: _Groups[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _defaults: SGDGroup[Self.state_dtype]
    """The constructor's settings, which `set_groups(sizes, rates)` gives
    each group. Read and change groups with `group` and `set_group`."""
    var _master: List[Tensor[Self.state_dtype]]
    var _buffers: List[Tensor[Self.state_dtype]]
    """The momentum buffer of each parameter, empty outside groups with
    momentum."""
    var _steps: List[Int]
    """The momentum step count of each parameter on the CPU."""
    var _counts: List[Tensor[DType.int64]]
    """Per GPU of the settings table, in its order, the momentum step count
    of each parameter. Empty without a group with momentum on a GPU."""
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
        lr: Scalar[Self.state_dtype],
        momentum: Scalar[Self.state_dtype] = 0,
        dampening: Scalar[Self.state_dtype] = 0,
        weight_decay: Scalar[Self.state_dtype] = 0,
        nesterov: Bool = False,
    ) raises:
        """Create the optimizer.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            momentum: The momentum factor, 0 for none.
            dampening: The dampening of the gradient in the momentum buffer.
            weight_decay: The weight decay factor, 0 for none.
            nesterov: Whether to use Nesterov momentum, which needs a
                momentum and zero dampening.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "sgd: expected parameters and a finite non-negative learning"
                " rate"
            )
        var defaults = SGDGroup[Self.state_dtype](
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        self._groups = _Groups[Self.dtype](
            params,
            OptimizerState[Self.dtype].SGD,
            [len(params)],
            defaults._row(),
            [nesterov],
            [],
        )
        self._master = List[Tensor[Self.state_dtype]]()
        comptime if Self.dtype != Self.state_dtype:
            for p in params:
                self._master.append(p.tensor().cast[Self.state_dtype]())
        self._buffers = List[Tensor[Self.state_dtype]]()
        self._steps = List[Int]()
        self._counts = List[Tensor[DType.int64]]()
        self._defaults = defaults^
        self.params = params^
        self.lr = lr
        self._allocations = 0
        self._fail_at = -1
        var buffers = List[Tensor[Self.state_dtype]]()
        var counts = List[Tensor[DType.int64]]()
        self._allocations = self._stage(self._groups, buffers, counts)
        self._buffers = buffers^
        self._counts = counts^
        self._steps = List[Int](length=len(self.params), fill=0)

    @staticmethod
    def _from_rows(
        var params: List[ParamRef[Self.dtype]],
        sizes: List[Int],
        values: List[Scalar[Self.state_dtype]],
        flags: List[Bool],
    ) raises -> Self:
        """The optimizer with these groups, which allocates each buffer
        once. The rows are those of the settings table, with a
        1 - dampening that the caller may compute more precisely."""
        if len(values) < 5 or len(flags) < 1:
            raise Error("expected one row of settings per group")
        var opt = Self(params^, lr=values[_LR])
        opt._defaults = SGDGroup[Self.state_dtype](
            lr=values[_LR],
            momentum=values[_MOMENTUM],
            dampening=values[_DAMPENING],
            weight_decay=values[_SGD_WEIGHT_DECAY],
            nesterov=flags[0],
        )
        opt._configure(sizes, values, flags)
        return opt^

    @always_inline
    def _momentum(self, i: Int) -> Bool:
        """Whether parameter `i` is in a group with momentum."""
        return self._groups.value(self._groups.slot(i), _MOMENTUM) != 0

    def _stage(
        self,
        groups: _Groups[Self.dtype],
        mut buffers: List[Tensor[Self.state_dtype]],
        mut counts: List[Tensor[DType.int64]],
    ) raises -> Int:
        """Append zero buffers and step counts for `groups`, before the
        first step, and return how many it allocated.

        Parameters that need a buffer under the current groups too keep
        theirs, which is zero before the first step, as do the counts.
        Nothing of `self` changes, so a failure leaves it as it was.
        """
        var reuse = len(self._buffers) == len(self.params)
        var made = 0
        var on_gpu = False
        for i in range(len(self.params)):
            ref p = self.params[i]
            if groups.value(groups.slot(i), _MOMENTUM) == 0:
                buffers.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
                continue
            on_gpu = on_gpu or p.device().is_gpu()
            if reuse and self._momentum(i):
                buffers.append(self._buffers[i].view())
                continue
            buffers.append(
                Tensor[Self.state_dtype].zeros(p.shape(), p.device())
            )
            made += 1
            if self._allocations + made == self._fail_at:
                raise Error("sgd: injected allocation failure")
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
                    raise Error("sgd: injected allocation failure")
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
            OptimizerState[Self.dtype].SGD,
            sizes,
            values,
            flags,
            [],
        )
        var buffers = List[Tensor[Self.state_dtype]]()
        var counts = List[Tensor[DType.int64]]()
        var made = self._stage(table, buffers, counts)
        self._groups.replace(table^)
        self._buffers = buffers^
        self._counts = counts^
        self._steps = List[Int](length=len(self.params), fill=0)
        self._allocations += made
        self.lr = values[_LR]

    def _set_row(
        mut self,
        index: Int,
        row: List[Scalar[Self.state_dtype]],
        nesterov: Bool,
    ) raises:
        """Change a group to a row of the settings table."""
        var flags: List[Bool] = [nesterov]
        var structural = self._groups.structural(index, row, flags, [])
        if not structural or (self._groups.value(index, _MOMENTUM) == 0) == (
            row[_MOMENTUM] == 0
        ):
            # The buffers stay; nesterov alone allocates nothing.
            _ = self._groups.update(index, row, flags, [])
        else:
            # Before the first step: buffers start or stop.
            var lr = self.lr
            var sizes = self._groups.sizes.copy()
            var values = self._groups.values.copy()
            var all_flags = self._groups.flags.copy()
            var columns = self._groups.columns
            for c in range(columns):
                values[index * columns + c] = row[c]
            all_flags[index] = nesterov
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
        var groups = List[SGDGroup[Self.state_dtype]]()
        for rate in rates:
            var group = self._defaults.copy()
            group.lr = rate
            groups.append(group^)
        self.set_groups(sizes, groups)

    def set_groups(
        mut self,
        sizes: List[Int],
        groups: List[SGDGroup[Self.state_dtype]],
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
            flags.append(g.nesterov)
        self._configure(sizes, values, flags)

    def group(self, index: Int) raises -> SGDGroup[Self.state_dtype]:
        """Get the settings of a group.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For an invalid group index.
        """
        var row = self._groups.row(index)
        return SGDGroup[Self.state_dtype](
            lr=self.lr if index == 0 else row[_LR],
            momentum=row[_MOMENTUM],
            dampening=row[_DAMPENING],
            weight_decay=row[_SGD_WEIGHT_DECAY],
            nesterov=self._groups.flags_of(index)[0],
        )

    def set_group(
        mut self, index: Int, group: SGDGroup[Self.state_dtype]
    ) raises:
        """Change the settings of a group between steps or graph replays.

        Changes apply on the next eager step and the next replay of a
        captured graph, without recapture.

        Args:
            index: Zero-based group index.
            group: The new settings. `nesterov`, and whether `momentum` is
                0, can only change before the first step.

        Raises:
            For invalid settings, during capture, for a changed `nesterov`
            or momentum that starts or stops after the first step, or if a
            device update fails.
        """
        self._set_row(index, group._row(), group.nesterov)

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
            Independent CPU state in parameter order. Parameters in groups
            with momentum have a step count and a `momentum_buffer`.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](
            self.params, kind=OptimizerState[Self.dtype].SGD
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
            if self._momentum(i):
                state.set_buffer(
                    "momentum_buffer",
                    i,
                    _independent(self._buffers[i], Device.cpu()),
                )
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        The groups take the settings of `state`, including whether they
        have momentum. Loading counts as the first step.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, kind=OptimizerState[Self.dtype].SGD)
        var restored = self._groups.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        var buffers = List[Tensor[Self.state_dtype]]()
        var on_gpu = False
        for i in range(len(self.params)):
            ref p = self.params[i]
            if state.has_buffer("momentum_buffer", i):
                on_gpu = on_gpu or p.device().is_gpu()
                buffers.append(
                    _independent(state.buffer("momentum_buffer", i), p.device())
                )
            else:
                buffers.append(
                    Tensor[Self.state_dtype].zeros([0], Device.cpu())
                )
        var counts = List[Tensor[DType.int64]]()
        if on_gpu:
            for ref table in restored.buffers:
                var host = Tensor[DType.int64].zeros(
                    [len(self.params)], Device.cpu()
                )
                for i in range(len(self.params)):
                    if self.params[i].device() == table.device():
                        host.store(i, Int64(state.steps[i]))
                counts.append(host.to(table.device()))
        self._master = masters^
        self._buffers = buffers^
        self._steps = state.steps.copy()
        self._counts = counts^
        self._groups.replace(restored^)
        self.lr = state.settings[_LR]

    def step(mut self) raises:
        """Update every parameter that has a gradient with one SGD step.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        if self.lr != self._groups.value(0, _LR):
            self._groups.change(0, self.lr)
        self._groups.begin_step()
        spark.push[spark.SGD_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        # Groups with momentum count their steps on the device first, where
        # a count of 1 marks the step that starts a momentum buffer. Plain
        # SGD has no counts and no count kernel.
        if len(self._counts):
            self._count_gpu()
        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad():
                continue
            p._value._mark_write()
            if p.device().is_gpu():
                self._update_gpu(i)
                continue
            var slot = self._groups.slot(i)
            var lr = self._groups.value(slot, _LR)
            var momentum = self._groups.value(slot, _MOMENTUM)
            var decay = self._groups.value(slot, _SGD_WEIGHT_DECAY)
            if momentum == 0 and decay == 0:
                comptime if Self.dtype != Self.state_dtype:
                    sgd_master(
                        p.unsafe_ptr(),
                        self._master[i].unsafe_ptr(),
                        p.grad_ptr(),
                        -lr,
                        p.size(),
                    )
                else:
                    axpy(
                        p.unsafe_ptr(),
                        p.grad_ptr(),
                        rebind[Scalar[Self.dtype]](-lr),
                        p.size(),
                    )
                continue
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            var first = self._steps[i] == 0
            if momentum != 0:
                self._steps[i] += 1
            sgd_update(
                p.unsafe_ptr(),
                master,
                p.grad_ptr(),
                self._buffers[i]._gpu_ptr(),
                p.size(),
                lr,
                momentum,
                self._groups.value(slot, _SGD_KEEP),
                decay,
                has_momentum=momentum != 0,
                first=first,
                nesterov=self._groups.flags[slot],
            )

    def _count_gpu(mut self) raises:
        """Count the momentum steps of GPU parameters with a gradient."""
        comptime if has_accelerator():
            comptime chunk = gpu_train.SGD_COUNT_CHUNK
            var n = len(self.params)
            for d in range(len(self._counts)):
                var device = self._counts[d].device()
                var steps = self._counts[d]._gpu_ptr()
                var first = 0
                while first < n:
                    var size = min(chunk, n - first)
                    var mask = SIMD[DType.uint64, chunk // 64](0)
                    for j in range(size):
                        var i = first + j
                        ref p = self.params[i]
                        if (
                            p.has_grad()
                            and p.device() == device
                            and self._momentum(i)
                        ):
                            mask[j // 64] = mask[j // 64] | (
                                UInt64(1) << UInt64(j % 64)
                            )
                    if mask.reduce_or() != 0:
                        gpu_train.sgd_count(
                            gpu_context(device), steps, first, size, mask
                        )
                    first += chunk

    def _update_gpu(mut self, i: Int) raises:
        """The update of a parameter on the GPU, which reads the group's
        settings there."""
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
            if not self._momentum(i):
                comptime if Self.dtype != Self.state_dtype:
                    gpu_train.sgd_master(
                        ctx,
                        p._value._gpu_ptr(),
                        self._master[i]._gpu_ptr(),
                        p._grad._gpu_ptr(),
                        row,
                        row.unsafe_offset(_SGD_WEIGHT_DECAY),
                        p.size(),
                    )
                else:
                    gpu_train.axpy(
                        ctx,
                        p._value._gpu_ptr(),
                        p._grad._gpu_ptr(),
                        rebind[MutPointer[Scalar[Self.dtype], MutAnyOrigin]](
                            row
                        ),
                        rebind[MutPointer[Scalar[Self.dtype], MutAnyOrigin]](
                            row.unsafe_offset(_SGD_WEIGHT_DECAY)
                        ),
                        p.size(),
                    )
                return
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            var step = self._counts[d]._gpu_ptr().unsafe_offset(i)
            if self._groups.flags[slot]:
                gpu_train.sgd_momentum[nesterov=True](
                    ctx,
                    p._value._gpu_ptr(),
                    master,
                    p._grad._gpu_ptr(),
                    self._buffers[i]._gpu_ptr(),
                    p.size(),
                    row,
                    step,
                )
            else:
                gpu_train.sgd_momentum(
                    ctx,
                    p._value._gpu_ptr(),
                    master,
                    p._grad._gpu_ptr(),
                    self._buffers[i]._gpu_ptr(),
                    p.size(),
                    row,
                    step,
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
