"""Adagrad, with optional learning rate decay and weight decay."""

from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.adagrad import adagrad_update
from ember.kernels.cpu.optim import _mul_rn
import ember.kernels.gpu.adagrad as gpu_adagrad
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import (
    AdagradGroup,
    OptimizerState,
    _ADAGRAD_EPS,
    _ADAGRAD_WEIGHT_DECAY,
    _Groups,
    _LR,
    _LR_DECAY,
    _independent,
)
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct Adagrad[dtype_: DType](Optimizer):
    """Adagrad (Duchi et al., 2011), with the update of `torch.optim.Adagrad`.

    ```mojo
    var opt = Adagrad[DType.float32](model.parameters(), lr=1e-2)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Each parameter keeps the sum of its squared gradients,
    `sum = sum + grad * grad`, which starts at `initial_accumulator_value`,
    and moves by `clr * grad / (sqrt(sum) + eps)`. The learning rate of its
    step t is `clr = lr / (1 + (t - 1) * lr_decay)`. `weight_decay` adds
    `weight_decay * param` to the gradient first. As in torch, each
    parameter counts the steps in which it had a gradient.

    Each step rounds as `torch.optim.Adagrad` does on the CPU, on every
    device. `clr` is computed in Float64 from lr and lr_decay as the caller
    gave them and rounded once, as torch computes it in Python. Python's
    `ember.optim.Adagrad` passes its floats, so a rate such as 0.1 gives
    torch's `clr` there, not that of its float32 rounding. The square
    root is correctly rounded, which torch's float32 one on the CPU is not
    always.

    A group's `initial_accumulator_value` can change until the first step,
    a capture or a loaded state, which refills the sums of its parameters,
    and is fixed after it.

    Parameters of 16-bit types (bfloat16) keep a float32 master copy here,
    made when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded. The sums are float32 too.
    Load saved weights before creating the optimizer, or the next step
    overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the settings, the sums and the master copies:
    float64 for float64 parameters, otherwise float32."""

    var _groups: _Groups[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _defaults: AdagradGroup[Self.state_dtype]
    """The constructor's settings, which `set_groups(sizes, rates)` gives
    each group. Read and change groups with `group` and `set_group`."""
    var _master: List[Tensor[Self.state_dtype]]
    var _sum: List[Tensor[Self.state_dtype]]
    """The sum of the squared gradients of each parameter."""
    var _steps: List[Int]
    """The step count of each parameter on the CPU."""
    var _counts: List[Tensor[DType.float64]]
    """Per GPU of the settings table, in its order, the step count and the
    learning rate of the last step of each parameter, as
    `adagrad_count` writes them. Empty without parameters on a GPU."""
    var _fail_at: Int
    """Test hook: staging the sums raises at its new sum with this
    1-based count; -1 for never."""

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype] = 1e-2,
        lr_decay: Scalar[Self.state_dtype] = 0,
        weight_decay: Scalar[Self.state_dtype] = 0,
        eps: Scalar[Self.state_dtype] = 1e-10,
        initial_accumulator_value: Scalar[Self.state_dtype] = 0,
    ) raises:
        """Create the optimizer and its state.

        The defaults are those of `torch.optim.Adagrad`.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            lr_decay: The learning rate decay.
            weight_decay: The weight decay factor, 0 for none.
            eps: The term added to the denominator.
            initial_accumulator_value: The starting value of each sum.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "adagrad: expected parameters and a finite non-negative"
                " learning rate"
            )
        var defaults = AdagradGroup[Self.state_dtype](
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            eps=eps,
            initial_accumulator_value=initial_accumulator_value,
        )
        self._groups = _Groups[Self.dtype](
            params,
            OptimizerState[Self.dtype].ADAGRAD,
            [len(params)],
            defaults._row(),
            [],
            defaults._host(),
            device_slots=True,
            exact=defaults._exact(),
        )
        comptime S = Self.state_dtype
        self._master = List[Tensor[S]]()
        self._sum = List[Tensor[S]]()
        for p in params:
            var acc = Tensor[S].zeros(p.shape(), p.device())
            if initial_accumulator_value != 0:
                acc.fill(initial_accumulator_value)
            self._sum.append(acc^)
            comptime if Self.dtype != S:
                self._master.append(p.tensor().cast[S]())
        self._counts = List[Tensor[DType.float64]]()
        for ref table in self._groups.buffers:
            self._counts.append(
                Tensor[DType.float64].zeros(
                    [len(params), gpu_adagrad.ADAGRAD_COUNT_COLUMNS],
                    table.device(),
                )
            )
        self._steps = List[Int](length=len(params), fill=0)
        self._defaults = defaults^
        self.params = params^
        self.lr = lr
        self._fail_at = -1

    @staticmethod
    def _from_rows(
        var params: List[ParamRef[Self.dtype]],
        sizes: List[Int],
        values: List[Scalar[Self.state_dtype]],
        host: List[Scalar[Self.state_dtype]],
        exact: List[Float64],
    ) raises -> Self:
        """The optimizer with these groups: rows of the settings table, of
        the host settings and of the Float64 settings, which may be more
        precise than the table, as Python's floats. The first group is
        also the constructor's settings."""
        if len(values) < 4 or len(host) < 1:
            raise Error("expected one row of settings per group")
        var opt = Self(params^, lr=values[_LR])
        opt._configure(sizes, values, host, exact)
        opt._defaults = AdagradGroup[Self.state_dtype](
            lr=values[_LR],
            lr_decay=values[_LR_DECAY],
            weight_decay=values[_ADAGRAD_WEIGHT_DECAY],
            eps=values[_ADAGRAD_EPS],
            initial_accumulator_value=host[0],
        )
        return opt^

    def _staged(
        self,
        groups: _Groups[Self.dtype],
        initial: List[Scalar[Self.state_dtype]],
        index: Int = -1,
    ) raises -> List[Tensor[Self.state_dtype]]:
        """The sums for the partition of `groups` before the first step:
        new ones, filled with `initial` of their group, for the parameters
        in group `index`, or in every group for -1, and the current ones
        elsewhere.

        Nothing of `self` changes, so a failure, as of an allocation or a
        fill, leaves the optimizer as it was, and a retry stages again.
        """
        var sums = List[Tensor[Self.state_dtype]]()
        var made = 0
        for i in range(len(self.params)):
            var slot = groups.slot(i)
            if index != -1 and slot != index:
                sums.append(self._sum[i].view())
                continue
            ref p = self.params[i]
            var acc = Tensor[Self.state_dtype].zeros(p.shape(), p.device())
            made += 1
            if made == self._fail_at:
                raise Error("adagrad: injected failure")
            if initial[slot] != 0:
                acc.fill(initial[slot])
            sums.append(acc^)
        return sums^

    def _configure(
        mut self,
        sizes: List[Int],
        values: List[Scalar[Self.state_dtype]],
        host: List[Scalar[Self.state_dtype]],
        exact: List[Float64],
    ) raises:
        """Replace the groups and the sums before the first step.

        The new groups and sums are made first and replace the current
        ones only when they all exist, so a failure changes nothing.
        """
        if self._groups.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        var table = _Groups[Self.dtype](
            self.params,
            OptimizerState[Self.dtype].ADAGRAD,
            sizes,
            values,
            [],
            host,
            device_slots=True,
            exact=exact,
        )
        var sums = self._staged(table, host)
        self._groups.replace(table^)
        self._sum = sums^
        self.lr = values[_LR]

    def _set_row(
        mut self,
        index: Int,
        row: List[Scalar[Self.state_dtype]],
        host: List[Scalar[Self.state_dtype]],
        exact: List[Float64],
    ) raises:
        """Change a group to a row of the settings table, of the host
        settings and of the Float64 settings.

        A new initial_accumulator_value, before the first step, stages
        the group's new sums before any setting changes, so a failure
        changes nothing and a retry refills them.
        """
        if self._groups.structural(index, row, [], host, exact):
            var initial = self._groups.host.copy()
            initial[index] = host[0]
            var sums = self._staged(self._groups, initial, index)
            _ = self._groups.update(index, row, [], host, exact)
            self._sum = sums^
        else:
            _ = self._groups.update(index, row, [], host, exact)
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
            For invalid groups, after stepping or during capture.
        """
        if len(sizes) != len(rates):
            raise Error("expected one learning rate per group")
        var groups = List[AdagradGroup[Self.state_dtype]]()
        for rate in rates:
            var group = self._defaults.copy()
            group.lr = rate
            groups.append(group^)
        self.set_groups(sizes, groups)

    def set_groups(
        mut self,
        sizes: List[Int],
        groups: List[AdagradGroup[Self.state_dtype]],
    ) raises:
        """Partition parameters into consecutive groups with their own
        settings, before the first step.

        Args:
            sizes: Positive counts summing to the number of parameters.
            groups: The settings of each group.

        Raises:
            For invalid groups or settings, after stepping or during
            capture.
        """
        if len(sizes) != len(groups):
            raise Error("expected one row of settings per group")
        var values = List[Scalar[Self.state_dtype]]()
        var host = List[Scalar[Self.state_dtype]]()
        var exact = List[Float64]()
        for ref g in groups:
            values.extend(g._row())
            host.extend(g._host())
            exact.extend(g._exact())
        self._configure(sizes, values, host, exact)

    def group(self, index: Int) raises -> AdagradGroup[Self.state_dtype]:
        """Get the settings of a group.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For an invalid group index.
        """
        var row = self._groups.row(index)
        return AdagradGroup[Self.state_dtype](
            lr=self.lr if index == 0 else row[_LR],
            lr_decay=row[_LR_DECAY],
            weight_decay=row[_ADAGRAD_WEIGHT_DECAY],
            eps=row[_ADAGRAD_EPS],
            initial_accumulator_value=self._groups.host_of(index)[0],
        )

    def set_group(
        mut self, index: Int, group: AdagradGroup[Self.state_dtype]
    ) raises:
        """Change the settings of a group between steps or graph replays.

        Changes apply on the next eager step and the next replay of a
        captured graph, without recapture.

        Args:
            index: Zero-based group index.
            group: The new settings. `initial_accumulator_value` can only
                change before the first step.

        Raises:
            For invalid settings, during capture, for a changed
            `initial_accumulator_value` after the first step, or if a
            device update fails.
        """
        self._set_row(index, group._row(), group._host(), group._exact())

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
        self._set_group_lr_exact(index, Float64(lr))

    def _set_group_lr_exact(mut self, index: Int, lr: Float64) raises:
        """`set_group_lr` with a Float64 rate, from which the steps compute
        their learning rates."""
        self._groups.change_exact(index, lr)
        if index == 0:
            self.lr = Scalar[Self.state_dtype](lr)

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
        """Snapshot settings and sums at a step boundary.

        Returns:
            Independent CPU state in parameter order: each parameter's step
            count and `sum`.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](
            self.params, kind=OptimizerState[Self.dtype].ADAGRAD
        )
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        self._groups.save(state)
        # A direct write to `lr` that no step applied yet.
        if self.lr != self._groups.value(0, _LR):
            state.settings[_LR] = self.lr
            state.exact[_LR] = Float64(self.lr)
        state.steps = self._steps.copy()
        comptime columns = gpu_adagrad.ADAGRAD_COUNT_COLUMNS
        for d in range(len(self._counts)):
            var host = self._counts[d].cpu()
            var device = self._counts[d].device()
            for i in range(len(self.params)):
                if self.params[i].device() == device:
                    state.steps[i] = Int(host.load(columns * i))
        for i in range(len(self.params)):
            state.set_buffer("sum", i, _independent(self._sum[i], Device.cpu()))
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        The groups take the settings of `state`. Loading counts as the
        first step.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, kind=OptimizerState[Self.dtype].ADAGRAD)
        var restored = self._groups.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        var sums = List[Tensor[Self.state_dtype]]()
        for i in range(len(self.params)):
            sums.append(
                _independent(state.buffer("sum", i), self.params[i].device())
            )
        comptime columns = gpu_adagrad.ADAGRAD_COUNT_COLUMNS
        var counts = List[Tensor[DType.float64]]()
        for ref table in restored.buffers:
            var host = Tensor[DType.float64].zeros(
                [len(self.params), columns], Device.cpu()
            )
            for i in range(len(self.params)):
                if self.params[i].device() == table.device():
                    host.store(columns * i, Float64(state.steps[i]))
            counts.append(host.to(table.device()))
        self._master = masters^
        self._sum = sums^
        self._steps = state.steps.copy()
        self._counts = counts^
        self._groups.replace(restored^)
        self.lr = state.settings[_LR]

    def step(mut self) raises:
        """Update every parameter that has a gradient with one Adagrad step.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        if self.lr != self._groups.value(0, _LR):
            self._groups.change(0, self.lr)
        self._groups.begin_step()
        spark.push[spark.ADAGRAD_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        if len(self._counts):
            self._step_gpu()
        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad() or p.device().is_gpu():
                continue
            p._value._mark_write()
            self._steps[i] += 1
            var slot = self._groups.slot(i)
            # As torch computes it in Python, each operation rounded on its
            # own.
            var clr = self._groups.exact_value(slot, _LR) / (
                1
                + _mul_rn(
                    Float64(self._steps[i] - 1),
                    self._groups.exact_value(slot, _LR_DECAY),
                )
            )
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            adagrad_update(
                p.unsafe_ptr(),
                master,
                p.grad_ptr(),
                self._sum[i]._gpu_ptr(),
                p.size(),
                Scalar[Self.state_dtype](clr),
                self._groups.value(slot, _ADAGRAD_WEIGHT_DECAY),
                self._groups.value(slot, _ADAGRAD_EPS),
            )

    def _step_gpu(mut self) raises:
        """The updates of the parameters on the GPUs, which count their
        steps and compute their learning rates there."""
        comptime if has_accelerator():
            comptime chunk = gpu_adagrad.ADAGRAD_COUNT_CHUNK
            comptime columns = gpu_adagrad.ADAGRAD_COUNT_COLUMNS
            var n = len(self.params)
            for d in range(len(self._counts)):
                var device = self._counts[d].device()
                var ctx = gpu_context(device)
                var first = 0
                while first < n:
                    var size = min(chunk, n - first)
                    var mask = SIMD[DType.uint64, chunk // 64](0)
                    for j in range(size):
                        ref p = self.params[first + j]
                        if p.has_grad() and p.device() == device:
                            mask[j // 64] = mask[j // 64] | (
                                UInt64(1) << UInt64(j % 64)
                            )
                    if mask.reduce_or() != 0:
                        gpu_adagrad.adagrad_count(
                            ctx,
                            self._counts[d]._gpu_ptr(),
                            self._groups.slot_buffers[d]._gpu_ptr(),
                            self._groups.exact_buffers[d]._gpu_ptr(),
                            self._groups.exact_columns,
                            first,
                            size,
                            mask,
                        )
                    first += chunk
            for i in range(n):
                ref p = self.params[i]
                if not p.has_grad() or p.device().is_cpu():
                    continue
                p._value._mark_write()
                var slot = self._groups.slot(i)
                var d = self._groups.device_index(p.device())
                var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                comptime if Self.dtype != Self.state_dtype:
                    master = self._master[i]._gpu_ptr()
                else:
                    master = rebind[
                        MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                    ](p._value._gpu_ptr())
                gpu_adagrad.adagrad_update(
                    gpu_context(p.device()),
                    p._value._gpu_ptr(),
                    master,
                    p._grad._gpu_ptr(),
                    self._sum[i]._gpu_ptr(),
                    p.size(),
                    self._groups.buffers[d]
                    ._gpu_ptr()
                    .unsafe_offset(slot * self._groups.columns),
                    self._counts[d]._gpu_ptr().unsafe_offset(columns * i),
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
