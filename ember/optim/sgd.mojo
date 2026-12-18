"""Plain stochastic gradient descent."""

from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.elementwise import axpy
from ember.kernels.cpu.optim import sgd_master
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import OptimizerState, _independent, _Rates
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct SGD[dtype_: DType](Optimizer):
    """Stochastic gradient descent: param -= lr * grad.

    ```mojo
    var opt = SGD[DType.float32](model.parameters(), lr=0.1)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Parameters of 16-bit types (bfloat16) keep a float32 master copy here,
    made when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded, so updates smaller than a
    bfloat16 step are not lost. Load saved weights before creating the
    optimizer, or the next step overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the learning rate and of the master copies:
    float64 for float64 parameters, otherwise float32."""

    var _rates: _Rates[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _master: List[Tensor[Self.state_dtype]]

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype],
    ) raises:
        """Create the optimizer.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "sgd: expected parameters and a finite non-negative learning"
                " rate"
            )
        self._master = List[Tensor[Self.state_dtype]]()
        comptime if Self.dtype != Self.state_dtype:
            for p in params:
                self._master.append(p.tensor().cast[Self.state_dtype]())
        self._rates = _Rates[Self.dtype](params, lr, [], [])
        self.params = params^
        self.lr = lr

    def set_groups(
        mut self, sizes: List[Int], rates: List[Scalar[Self.state_dtype]]
    ) raises:
        """Partition parameters into consecutive groups before the first step.

        Args:
            sizes: Positive counts summing to the number of parameters.
            rates: One finite nonnegative learning rate per group.

        Raises:
            For invalid groups, after stepping, during capture or on allocation failure.
        """
        if self._rates.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        var groups = _Rates[Self.dtype](self.params, self.lr, sizes, rates)
        self._rates = groups^
        self.lr = rates[0]

    def group_lr(self, index: Int) raises -> Scalar[Self.state_dtype]:
        """Get a group learning rate.

        Args:
            index: Zero-based group index.

        Returns:
            The current group rate.

        Raises:
            For an invalid group index.
        """
        if index < 0 or index >= len(self._rates.values):
            raise Error("invalid optimizer group index")
        return self.lr if index == 0 else self._rates.values[index]

    def set_group_lr(mut self, index: Int, lr: Scalar[Self.state_dtype]) raises:
        """Update a group rate between steps or graph replays.

        Args:
            index: Zero-based group index.
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        self._rates.change(index, lr)
        if index == 0:
            self.lr = lr

    def set_lr(mut self, lr: Scalar[Self.state_dtype]) raises:
        """Update all group rates between steps or graph replays.

        Args:
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        for i in range(len(self._rates.values)):
            self.set_group_lr(i, lr)

    def state_dict(self) raises -> OptimizerState[Self.dtype]:
        """Snapshot settings and buffers at a step boundary.

        Returns:
            Independent CPU state in parameter order.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](
            self.params, adam=False, lr=self.lr
        )
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        self._rates.save(state)
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, adam=False)
        var restored = self._rates.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        self._master = masters^
        self._rates = restored^
        self.lr = state.lr

    def step(mut self) raises:
        """Update every parameter that has a gradient: param -= lr * grad.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        if self.lr != self._rates.values[0]:
            self._rates.change(0, self.lr)
        self._rates.started = True
        spark.push[spark.SGD_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        comptime if Self.dtype != Self.state_dtype:
            self._step_master()
        else:
            for i in range(len(self.params)):
                ref p = self.params[i]
                if not p.has_grad():
                    continue
                p._value._mark_write()
                if p.device().is_cpu():
                    axpy(
                        p.unsafe_ptr(),
                        p.grad_ptr(),
                        rebind[Scalar[Self.dtype]](
                            -self._rates.values[self._rates.slot(i)]
                        ),
                        p.size(),
                    )
                    continue
                comptime if has_accelerator():
                    gpu_train.axpy(
                        gpu_context(p.device()),
                        p._value._gpu_ptr(),
                        p._grad._gpu_ptr(),
                        rebind[MutPointer[Scalar[Self.dtype], MutAnyOrigin]](
                            self._rates.buffers[
                                self._rates.device_index(p.device())
                            ]
                            ._gpu_ptr()
                            .unsafe_offset(self._rates.slot(i))
                        ),
                        p.size(),
                    )

    def _step_master(mut self) raises:
        """The update of 16-bit parameters through their master copies."""
        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad():
                continue
            p._value._mark_write()
            if p.device().is_cpu():
                sgd_master(
                    p.unsafe_ptr(),
                    self._master[i].unsafe_ptr(),
                    p.grad_ptr(),
                    -self._rates.values[self._rates.slot(i)],
                    p.size(),
                )
                continue
            comptime if has_accelerator():
                gpu_train.sgd_master(
                    gpu_context(p.device()),
                    p._value._gpu_ptr(),
                    self._master[i]._gpu_ptr(),
                    p._grad._gpu_ptr(),
                    self._rates.buffers[self._rates.device_index(p.device())]
                    ._gpu_ptr()
                    .unsafe_offset(self._rates.slot(i)),
                    p.size(),
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
