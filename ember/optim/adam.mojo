"""The Adam optimizer."""

from std.math import isinf, nan
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.optim import _bias_correction, _mul_rn, adam_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import (
    AdamGroup,
    OptimizerState,
    _ADAM_KEEP1,
    _ADAM_KEEP2,
    _BETA1,
    _BETA2,
    _EPS,
    _Groups,
    _LR,
    _WEIGHT_DECAY,
    _adam_row,
    _independent,
)
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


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

    Each step rounds as `torch.optim.Adam` does on the CPU, except for a
    correctly rounded square root (torch's float32 one is sometimes one
    step off) and a correctly rounded `beta**t` (torch's, from the C
    library's `pow`, is one Float64 step off in rare cases), and a
    correctly rounded square root of the second bias correction (torch's
    `pow(x, 0.5)` can move a float32 update by one step), with the
    scalars that torch computes in Python, `1 - beta1`, `1 - beta2`, the
    bias corrections, the step size and `1 - lr * weight_decay`, computed
    in Float64 from the settings given.
    With float32 settings, these are the float32 values: Python's
    `ember.optim.Adam` passes its floats.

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
    """First group rate. Direct writes apply on the next eager step, and
    are checked only there or by `state_dict`, which raise if the rate is
    invalid. `set_lr` and `set_group_lr` check at once and also update
    existing captured graphs."""
    var _defaults: List[Float64]
    """The constructor's settings, as `AdamGroup._exact` gives them, which
    `set_groups(sizes, rates)` gives each group. Read and change groups
    with `group` and `set_group`."""
    var _decoupled: Bool
    """The constructor's `decoupled_weight_decay`."""
    var _m: List[Tensor[Self.state_dtype]]
    var _v: List[Tensor[Self.state_dtype]]
    var _master: List[Tensor[Self.state_dtype]]
    var _steps: List[Int]
    """The step count of each parameter on the CPU."""
    var _counts: List[Tensor[DType.float64]]
    """On the GPU used, [parameters, `gpu_train.ADAM_COUNT_COLUMNS`]
    Float64 values per parameter: the step count, the step size, the
    square root of the second bias correction, the decoupled decay factor
    and the running powers of the betas, written by `adam_count`. A
    captured step must not take them from the host."""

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
            OptimizerState[Self.dtype].ADAM,
            [len(params)],
            defaults._row(),
            [decoupled_weight_decay],
            [],
            device_slots=True,
            exact=defaults._exact(),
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
                Tensor[DType.float64].zeros(
                    [len(params), gpu_train.ADAM_COUNT_COLUMNS], gpu
                )
            )
        self.params = params^
        self.lr = lr
        self._defaults = defaults._exact()
        self._decoupled = decoupled_weight_decay

    @staticmethod
    def _from_exact(
        var params: List[ParamRef[Self.dtype]],
        sizes: List[Int],
        exact: List[Float64],
        flags: List[Bool],
    ) raises -> Self:
        """The optimizer with groups of Float64 settings, as
        `AdamGroup._exact` gives them, row after row. Python passes its
        floats this way, so every scalar comes from them. The first group
        is also the constructor's settings."""
        var opt = Self(params^)
        opt._configure(sizes, exact, flags)
        for c in range(len(opt._defaults)):
            opt._defaults[c] = exact[c]
        opt._decoupled = flags[0]
        return opt^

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
        var exact = List[Float64]()
        var flags = List[Bool]()
        for rate in rates:
            var row = self._defaults.copy()
            row[_LR] = Float64(rate)
            exact.extend(row^)
            flags.append(self._decoupled)
        self._configure(sizes, exact, flags)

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
        if len(sizes) != len(groups):
            raise Error("expected one row of settings per group")
        var exact = List[Float64]()
        var flags = List[Bool]()
        for ref g in groups:
            exact.extend(g._exact())
            flags.append(g.decoupled_weight_decay)
        self._configure(sizes, exact, flags)

    def _configure(
        mut self, sizes: List[Int], exact: List[Float64], flags: List[Bool]
    ) raises:
        """Replace the groups before the first step, from rows of Float64
        settings."""
        if self._groups.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        var columns = len(self._defaults)
        if len(exact) != len(sizes) * columns or len(flags) != len(sizes):
            raise Error("expected one row of settings per group")
        var values = List[Scalar[Self.state_dtype]]()
        for g in range(len(sizes)):
            values.extend(_adam_row[Self.state_dtype](exact, g * columns))
        var table = _Groups[Self.dtype](
            self.params,
            OptimizerState[Self.dtype].ADAM,
            sizes,
            values,
            flags,
            [],
            device_slots=True,
            exact=exact,
        )
        self._groups.replace(table^)
        self.lr = values[_LR]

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
        self._set_group_exact(
            index, group._exact(), group.decoupled_weight_decay
        )

    def _set_group_exact(
        mut self, index: Int, exact: List[Float64], decoupled: Bool
    ) raises:
        """`set_group` with Float64 settings, as `AdamGroup._exact` gives
        them."""
        if len(exact) != len(self._defaults):
            raise Error("invalid optimizer group settings")
        var row = _adam_row[Self.state_dtype](exact, 0)
        # Adam's only structural setting, decoupled_weight_decay, selects
        # the kernel at each step and needs no reallocation.
        _ = self._groups.update(index, row, [decoupled], [], exact)
        if index == 0:
            self.lr = row[_LR]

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
        """`set_group_lr` with a Float64 rate, which the step size uses."""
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
        self._groups.check_lr(Float64(lr))
        for i in range(self._groups.groups()):
            self.set_group_lr(i, lr)

    def state_dict(self) raises -> OptimizerState[Self.dtype]:
        """Snapshot settings and buffers at a step boundary.

        Returns:
            Independent CPU state in parameter order.

        Raises:
            During capture, if a transfer fails, or if a direct write to
            `lr` that no step applied yet is invalid for the first group,
            such as a rate whose step size would not be finite.
        """
        var state = OptimizerState[Self.dtype](
            self.params, kind=OptimizerState[Self.dtype].ADAM
        )
        self._groups.save(state)
        # A direct write to `lr` that no step applied yet. It must pass the
        # checks of the step that would apply it, or the state cannot load.
        if self.lr != self._groups.value(0, _LR):
            self._groups.check_group_lr(0, Float64(self.lr))
            state.settings[_LR] = self.lr
            state.exact[_LR] = Float64(self.lr)
        state.steps = self._steps.copy()
        if len(self._counts):
            var counts = self._counts[0].cpu()
            for i in range(len(self.params)):
                if self.params[i].device().is_gpu():
                    state.steps[i] = Int(
                        counts.load(gpu_train.ADAM_COUNT_COLUMNS * i)
                    )
        for i in range(len(self.params)):
            state.set_buffer(
                "exp_avg", i, _independent(self._m[i], Device.cpu())
            )
            state.set_buffer(
                "exp_avg_sq", i, _independent(self._v[i], Device.cpu())
            )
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
        state._check(self.params, kind=OptimizerState[Self.dtype].ADAM)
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
            moments.append(_independent(state.buffer("exp_avg", i), device))
            variances.append(
                _independent(state.buffer("exp_avg_sq", i), device)
            )
        var counts = List[Tensor[DType.float64]]()
        if len(self._counts):
            comptime columns = gpu_train.ADAM_COUNT_COLUMNS
            var counter = Tensor[DType.float64].zeros(
                [len(self.params), columns], Device.cpu()
            )
            # NaN as the beta of each power, in columns 6 and 9: the next
            # step recomputes it.
            var unknown = nan[DType.float64]()
            for i in range(len(self.params)):
                counter.store(columns * i, Float64(state.steps[i]))
                counter.store(columns * i + 6, unknown)
                counter.store(columns * i + 9, unknown)
            counts.append(counter.to(self._counts[0].device()))
        self._counts = counts^
        self._m = moments^
        self._v = variances^
        self._steps = state.steps.copy()
        self._master = masters^
        self._groups.replace(restored^)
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
        self._groups.begin_step()
        if len(self._counts) > 0:
            self._step_gpu()

        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad() or p.device().is_gpu():
                continue
            p._value._mark_write()
            self._steps[i] += 1
            var slot = self._groups.slot(i)
            var lr = self._groups.exact_value(slot, _LR)
            # The bias corrections and the factors in Float64, as torch
            # computes them in Python, with beta**t correctly rounded as
            # the GPU's `adam_count` rounds it.
            var t = UInt64(self._steps[i])
            var correction1 = _bias_correction(
                self._groups.exact_value(slot, _BETA1), t
            )
            var correction2 = _bias_correction(
                self._groups.exact_value(slot, _BETA2), t
            )
            var factor = 1 - _mul_rn(
                lr, self._groups.exact_value(slot, _WEIGHT_DECAY)
            )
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
                self._groups.value(slot, _BETA2),
                self._groups.value(slot, _EPS),
                self._groups.value(slot, _ADAM_KEEP1),
                self._groups.value(slot, _ADAM_KEEP2),
                Scalar[Self.state_dtype](lr / correction1),
                Scalar[Self.state_dtype](gpu_train._sqrt_rn(correction2)),
                self._groups.value(slot, _WEIGHT_DECAY),
                Scalar[Self.state_dtype](factor),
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
                # The group of the first parameter and where each later
                # group starts, so the kernel does not load the groups.
                comptime B = gpu_train.ADAM_COUNT_BOUNDS
                var first_slot = self._groups.slot(first)
                var bounds = SIMD[DType.int32, B](Int32(chunk))
                var starts = 0
                for j in range(size):
                    ref p = self.params[first + j]
                    if p.has_grad() and p.device().is_gpu():
                        mask[j // 64] = mask[j // 64] | (
                            UInt64(1) << UInt64(j % 64)
                        )
                    if j and first_slot >= 0:
                        var slot = self._groups.slot(first + j)
                        var previous = self._groups.slot(first + j - 1)
                        if slot != previous:
                            if slot != previous + 1 or starts == B:
                                first_slot = -1
                            else:
                                bounds[starts] = Int32(j)
                                starts += 1
                if mask.reduce_or() != 0:
                    gpu_train.adam_count(
                        ctx,
                        counts,
                        self._groups.slot_buffers[0]._gpu_ptr(),
                        self._groups.exact_buffers[0]._gpu_ptr(),
                        self._groups.exact_columns,
                        first,
                        size,
                        mask,
                        first_slot,
                        bounds,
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
                        counts.unsafe_offset(gpu_train.ADAM_COUNT_COLUMNS * i),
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
                        counts.unsafe_offset(gpu_train.ADAM_COUNT_COLUMNS * i),
                    )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)


def AdamW[
    dtype: DType
](
    var params: List[ParamRef[dtype]],
    *,
    lr: Scalar[Adam[dtype].state_dtype] = 1e-3,
    beta1: Scalar[Adam[dtype].state_dtype] = 0.9,
    beta2: Scalar[Adam[dtype].state_dtype] = 0.999,
    eps: Scalar[Adam[dtype].state_dtype] = 1e-8,
    weight_decay: Scalar[Adam[dtype].state_dtype] = 0.01,
) raises -> Adam[dtype]:
    """AdamW (Loshchilov and Hutter, 2019), with the defaults and the update
    of `torch.optim.AdamW`.

    This is `Adam` with `decoupled_weight_decay=True` and a default weight
    decay of 0.01: each step scales the parameter by `1 - lr * weight_decay`
    before the Adam update. It returns a plain `Adam`, whose state has the
    Adam kind, so Adam and AdamW read each other's states and checkpoints.

    ```mojo
    var opt = AdamW[DType.float32](model.parameters(), lr=1e-3)
    ```

    Unlike torch's AdamW class, the result does not force decoupled weight
    decay when it loads a state: `load_state_dict` keeps the state's
    `decoupled_weight_decay` for each group, as Adam does. Python's
    `ember.optim.AdamW` sets it as torch does.

    Parameters:
        dtype: The element type of the parameters.

    Args:
        params: The parameters to update, from the layers' `parameters()`.
        lr: The learning rate.
        beta1: The decay rate of the mean of the gradient.
        beta2: The decay rate of the mean of the squared gradient.
        eps: The term added to the denominator.
        weight_decay: The decoupled weight decay factor, 0 for none.

    Returns:
        An `Adam` optimizer with decoupled weight decay.

    Raises:
        An error for invalid settings or failed state allocation.
    """
    return Adam[dtype](
        params^,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        decoupled_weight_decay=True,
    )
