"""The Adam optimizer."""

from std.math import sqrt
from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.optim import adam_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import (
    OptimizerState,
    _ADAM,
    _BETA1,
    _BETA2,
    _EPS,
    _Groups,
    _LR,
    _WEIGHT_DECAY,
    _independent,
)
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct AdamGroup[dtype: DType](Copyable, Movable):
    """The settings of one group of `Adam` parameters.

    The defaults are those of `torch.optim.Adam`.

    Parameters:
        dtype: The element type of the settings: `Adam.state_dtype`.
    """

    var lr: Scalar[Self.dtype]
    """The learning rate."""
    var beta1: Scalar[Self.dtype]
    """The decay rate of the mean of the gradient."""
    var beta2: Scalar[Self.dtype]
    """The decay rate of the mean of the squared gradient."""
    var eps: Scalar[Self.dtype]
    """The term added to the denominator."""
    var weight_decay: Scalar[Self.dtype]
    """The weight decay factor, 0 for none."""
    var decoupled_weight_decay: Bool
    """Whether the decay scales the parameter, as AdamW does, instead of
    adding `weight_decay * param` to the gradient. Fixed after the first
    step."""

    def __init__(
        out self,
        *,
        lr: Scalar[Self.dtype] = 1e-3,
        beta1: Scalar[Self.dtype] = 0.9,
        beta2: Scalar[Self.dtype] = 0.999,
        eps: Scalar[Self.dtype] = 1e-8,
        weight_decay: Scalar[Self.dtype] = 0,
        decoupled_weight_decay: Bool = False,
    ):
        """Create group settings.

        Args:
            lr: The learning rate.
            beta1: The decay rate of the mean of the gradient.
            beta2: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
            weight_decay: The weight decay factor.
            decoupled_weight_decay: Whether to decay the parameter instead
                of the gradient.
        """
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.decoupled_weight_decay = decoupled_weight_decay

    def _row(self) -> List[Scalar[Self.dtype]]:
        return [self.lr, self.beta1, self.beta2, self.eps, self.weight_decay]


struct Adam[dtype_: DType](Optimizer):
    """Adam (Kingma and Ba, 2015), with the update of `torch.optim.Adam`.

    It keeps two running averages per parameter: the mean of the gradient
    (`exp_avg`) and the mean of its square (`exp_avg_sq`). Each parameter
    moves by `lr * exp_avg / (sqrt(exp_avg_sq) + eps)`, with both averages
    corrected for their zero start. As in torch, each parameter counts its
    own steps, and only steps in which it has a gradient count.

    ```mojo
    var opt = Adam[DType.float32](model.parameters(), lr=1e-3)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    With `weight_decay`, each step adds `weight_decay * param` to the
    gradient first. With `decoupled_weight_decay=True` it scales the
    parameter by `1 - lr * weight_decay` instead, as `torch.optim.AdamW`.

    The averages and the update are computed in float32 for 16-bit
    parameters (bfloat16), which also keep a float32 master copy here, made
    when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded. In bfloat16 itself, 0.999
    rounds to 1, so `1 - beta2` would be 0. Load saved weights before
    creating the optimizer, or the next step overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the settings, the averages and the master
    copies: float64 for float64 parameters, otherwise float32."""

    var _groups: _Groups[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _defaults: AdamGroup[Self.state_dtype]
    """The constructor's settings, which `set_groups(sizes, rates)` gives
    each group. Read and change groups with `group` and `set_group`."""
    var _m: List[Tensor[Self.state_dtype]]
    var _v: List[Tensor[Self.state_dtype]]
    var _master: List[Tensor[Self.state_dtype]]
    var _steps: List[Int]
    """The step count of each parameter on the CPU."""
    var _counts: List[Tensor[DType.float64]]
    """On the GPU used, [parameters, 3] Float64 values: the step count and
    the bias corrections of each parameter. A captured step must not take
    them from the host."""

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype] = 1e-3,
        beta1: Scalar[Self.state_dtype] = 0.9,
        beta2: Scalar[Self.state_dtype] = 0.999,
        eps: Scalar[Self.state_dtype] = 1e-8,
        weight_decay: Scalar[Self.state_dtype] = 0,
        decoupled_weight_decay: Bool = False,
    ) raises:
        """Create the optimizer and its zeroed state.

        The defaults are those of `torch.optim.Adam`.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            beta1: The decay rate of the mean of the gradient.
            beta2: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
            weight_decay: The weight decay factor, 0 for none.
            decoupled_weight_decay: Whether the decay scales the parameter
                (AdamW) instead of adding to the gradient.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "adam: expected parameters and a finite non-negative learning"
                " rate"
            )
        var gpu = Device.cpu()
        for p in params:
            if p.device().is_gpu():
                if gpu.is_gpu() and gpu != p.device():
                    raise Error("Adam: parameters on two GPUs")
                gpu = p.device()
        var defaults = AdamGroup[Self.state_dtype](
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            decoupled_weight_decay=decoupled_weight_decay,
        )
        self._groups = _Groups[Self.dtype](
            params,
            _ADAM,
            [len(params)],
            defaults._row(),
            [decoupled_weight_decay],
            device_slots=True,
        )
        comptime S = Self.state_dtype
        self._m = List[Tensor[S]]()
        self._v = List[Tensor[S]]()
        self._master = List[Tensor[S]]()
        self._steps = List[Int]()
        self._counts = List[Tensor[DType.float64]]()
        for p in params:
            self._m.append(Tensor[S].zeros(p.shape(), p.device()))
            self._v.append(Tensor[S].zeros(p.shape(), p.device()))
            self._steps.append(0)
            comptime if Self.dtype != S:
                self._master.append(p.tensor().cast[S]())
        if gpu.is_gpu():
            self._counts.append(
                Tensor[DType.float64].zeros([len(params), 3], gpu)
            )
        self.params = params^
        self.lr = lr
        self._defaults = defaults^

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
        var groups = List[AdamGroup[Self.state_dtype]]()
        for rate in rates:
            var group = self._defaults.copy()
            group.lr = rate
            groups.append(group^)
        self.set_groups(sizes, groups)

    def set_groups(
        mut self,
        sizes: List[Int],
        groups: List[AdamGroup[Self.state_dtype]],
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
            flags.append(g.decoupled_weight_decay)
        var table = _Groups[Self.dtype](
            self.params, _ADAM, sizes, values, flags, device_slots=True
        )
        self._groups = table^
        self.lr = groups[0].lr

    def group(self, index: Int) raises -> AdamGroup[Self.state_dtype]:
        """Get the settings of a group.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For an invalid group index.
        """
        var row = self._groups.row(index)
        return AdamGroup[Self.state_dtype](
            lr=self.lr if index == 0 else row[_LR],
            beta1=row[_BETA1],
            beta2=row[_BETA2],
            eps=row[_EPS],
            weight_decay=row[_WEIGHT_DECAY],
            decoupled_weight_decay=self._groups.flags_of(index)[0],
        )

    def set_group(
        mut self, index: Int, group: AdamGroup[Self.state_dtype]
    ) raises:
        """Change the settings of a group between steps or graph replays.

        Changes apply on the next eager step and the next replay of a
        captured graph, without recapture.

        Args:
            index: Zero-based group index.
            group: The new settings. `decoupled_weight_decay` can only
                change before the first step.

        Raises:
            For invalid settings, during capture, for a changed decay mode
            after the first step or if a device update fails.
        """
        self._groups.update(index, group._row(), [group.decoupled_weight_decay])
        if index == 0:
            self.lr = group.lr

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
            Independent CPU state in parameter order.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](self.params, kind=_ADAM)
        self._groups.save(state)
        state.settings[_LR] = self.lr
        state.steps = self._steps.copy()
        if len(self._counts):
            var counts = self._counts[0].cpu()
            for i in range(len(self.params)):
                if self.params[i].device().is_gpu():
                    state.steps[i] = Int(counts.load(3 * i))
        for i in range(len(self.params)):
            state.exp_avg.append(_independent(self._m[i], Device.cpu()))
            state.exp_avg_sq.append(_independent(self._v[i], Device.cpu()))
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, kind=_ADAM)
        var restored = self._groups.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        var moments = List[Tensor[Self.state_dtype]]()
        var variances = List[Tensor[Self.state_dtype]]()
        for i in range(len(self.params)):
            var device = self.params[i].device()
            moments.append(_independent(state.exp_avg[i], device))
            variances.append(_independent(state.exp_avg_sq[i], device))
        var counts = List[Tensor[DType.float64]]()
        if len(self._counts):
            var counter = Tensor[DType.float64].zeros(
                [len(self.params), 3], Device.cpu()
            )
            for i in range(len(self.params)):
                counter.store(3 * i, Float64(state.steps[i]))
            counts.append(counter.to(self._counts[0].device()))
        self._counts = counts^
        self._m = moments^
        self._v = variances^
        self._steps = state.steps.copy()
        self._master = masters^
        self._groups = restored^
        self.lr = state.settings[_LR]

    def step(mut self) raises:
        """Update every parameter that has a gradient with one Adam step.

        Each parameter counts its own steps for the bias corrections, and
        only steps in which it has a gradient count, as in
        `torch.optim.Adam`.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        spark.push[spark.ADAM_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        if self.lr != self._groups.value(0, _LR):
            self._groups.change(0, self.lr)
        self._groups.started = True
        if len(self._counts) > 0:
            self._step_gpu()

        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad() or p.device().is_gpu():
                continue
            p._value._mark_write()
            self._steps[i] += 1
            var slot = self._groups.slot(i)
            var lr = self._groups.value(slot, _LR)
            var beta1 = self._groups.value(slot, _BETA1)
            var beta2 = self._groups.value(slot, _BETA2)
            # The bias corrections in Float64, as torch computes them in
            # Python.
            var t = Float64(self._steps[i])
            var correction1 = 1 - Float64(beta1) ** t
            var correction2 = 1 - Float64(beta2) ** t
            var decay = self._groups.value(slot, _WEIGHT_DECAY)
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            adam_update(
                p.unsafe_ptr(),
                master,
                p.grad_ptr(),
                self._m[i].unsafe_ptr(),
                self._v[i].unsafe_ptr(),
                p.size(),
                beta1,
                beta2,
                self._groups.value(slot, _EPS),
                Scalar[Self.state_dtype](Float64(lr) / correction1),
                Scalar[Self.state_dtype](sqrt(correction2)),
                lr,
                decay,
                self._groups.flags[slot],
            )

    def _step_gpu(mut self) raises:
        """The update of the parameters on the GPU, with the step counts
        kept there."""
        comptime if has_accelerator():
            comptime chunk = gpu_train.ADAM_COUNT_CHUNK
            var device = self._counts[0].device()
            var ctx = gpu_context(device)
            var counts = self._counts[0]._gpu_ptr()
            var settings = self._groups.buffers[0]._gpu_ptr()
            var n = len(self.params)
            var first = 0
            while first < n:
                var size = min(chunk, n - first)
                var mask = SIMD[DType.uint64, chunk // 64](0)
                for j in range(size):
                    ref p = self.params[first + j]
                    if p.has_grad() and p.device().is_gpu():
                        mask[j // 64] = mask[j // 64] | (
                            UInt64(1) << UInt64(j % 64)
                        )
                if mask.reduce_or() != 0:
                    gpu_train.adam_count(
                        ctx,
                        counts,
                        self._groups.slot_buffers[0]._gpu_ptr(),
                        settings,
                        self._groups.columns,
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
                if p.device() != device:
                    raise Error("Adam: parameters on two GPUs")
                var slot = self._groups.slot(i)
                var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                comptime if Self.dtype != Self.state_dtype:
                    master = self._master[i]._gpu_ptr()
                else:
                    master = rebind[
                        MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                    ](p._value._gpu_ptr())
                var row = settings.unsafe_offset(slot * self._groups.columns)
                if self._groups.flags[slot]:
                    gpu_train.adam_update[decoupled=True](
                        ctx,
                        p._value._gpu_ptr(),
                        master,
                        p._grad._gpu_ptr(),
                        self._m[i]._gpu_ptr(),
                        self._v[i]._gpu_ptr(),
                        p.size(),
                        row,
                        counts.unsafe_offset(3 * i),
                    )
                else:
                    gpu_train.adam_update(
                        ctx,
                        p._value._gpu_ptr(),
                        master,
                        p._grad._gpu_ptr(),
                        self._m[i]._gpu_ptr(),
                        self._v[i]._gpu_ptr(),
                        p.size(),
                        row,
                        counts.unsafe_offset(3 * i),
                    )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
