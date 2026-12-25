"""The tape: values, gradients and the recorded nodes of one step.

The core knows no operations. An operation calls `Tape.record` in its forward
function and `Tape.accumulate` in its backward function. `Tape.backward` runs
the nodes in the reverse order of their recording.
"""

from std.os import abort
from std.atomic import Atomic
from std.ffi import _Global
from std.memory import unsafe_memcpy
from std.sys import size_of

import ember._spark as spark
from ember.kernels.cpu.elementwise import add, binary, binary_inplace
from ember.nn.param import ParamRef
from ember.tensor import Device, Tensor, TensorLayout


comptime BackwardFn[dtype: DType] = def(
    mut Tape[dtype], Int
) raises thin -> None
"""The backward function of an operation.

It gets the tape and the index of its node. It reads the gradient of the
node's output with `Tape.grad` and adds the gradients of the inputs with
`Tape.accumulate`.

Parameters:
    dtype: The element type of the tape.
"""


def _counter() -> Atomic[Int64]:
    return Atomic[Int64](1)


comptime _STEPS = _Global["ember_tape_steps", _counter]


def _next_step() -> Int64:
    try:
        return _STEPS.get_or_create_ptr()[].fetch_add(1)
    except:
        abort("Cannot allocate the tape step counter")


@fieldwise_init
struct Value(Equatable, ImplicitlyCopyable, Writable):
    """A handle to a value on a tape.

    A value is an index into the storage of its tape. It is only valid on the
    tape that made it, until the next `Tape.reset`.
    """

    var id: Int
    """The index of the value on its tape."""

    var _step: Int64

    def __eq__(self, other: Self) -> Bool:
        """Compare two handles.

        Args:
            other: The other handle.

        Returns:
            True if both refer to the same value.
        """
        return self.id == other.id and self._step == other._step

    def write_to(self, mut writer: Some[Writer]):
        """Write the handle as text, e.g. `%3`.

        Args:
            writer: The destination.
        """
        writer.write("%", self.id)


struct Node[dtype: DType](Copyable):
    """One recorded operation.

    Parameters:
        dtype: The element type of the tape.
    """

    var name: String
    """The name of the operation, for summaries, e.g. `linear`."""
    var inputs: List[Value]
    """The inputs, in the order the operation got them."""
    var output: Value
    """The output."""
    var attrs: List[Float64]
    """Scalar settings that the backward function needs, e.g. a slope."""
    var int_attrs: List[Int]
    """Integer data that the backward function needs, e.g. class labels."""
    var keeps: List[Value]
    """The values whose data the backward function reads, e.g. the input of
    a linear layer. Summaries and graphs show them."""
    var _versions: List[Int64]
    var backward: BackwardFn[Self.dtype]
    """The backward function."""
    var takes_uniform: Bool
    """True if the backward function reads `Tape.uniform_grad` of the
    output. For other nodes the tape writes such a gradient out first."""
    var _builtin_relu: Bool
    """Set by the built-in ReLU recorders. Names are user-defined."""

    def __init__(
        out self,
        name: String,
        var inputs: List[Value],
        output: Value,
        backward: BackwardFn[Self.dtype],
        var attrs: List[Float64],
        var int_attrs: List[Int],
        var keeps: List[Value] = [],
        takes_uniform: Bool = False,
    ):
        """Create a node.

        Args:
            name: The name of the operation.
            inputs: The inputs.
            output: The output.
            backward: The backward function.
            attrs: Scalar settings for the backward function.
            int_attrs: Integer data for the backward function.
            keeps: The values whose data the backward function reads.
            takes_uniform: True if the backward function reads
                `Tape.uniform_grad` of the output.
        """
        self.name = name
        self.inputs = inputs^
        self.output = output
        self.backward = backward
        self.attrs = attrs^
        self.int_attrs = int_attrs^
        self.keeps = keeps^
        self._versions = List[Int64]()
        self.takes_uniform = takes_uniform
        self._builtin_relu = False


struct Tape[dtype: DType](Sized):
    """Records the operations of one forward pass and runs them in reverse.

    ```mojo
    var tape = Tape[DType.float32]()
    var x = tape.leaf(x_tensor^, name="x")
    var y = some_op(tape, x)     # forward functions call tape.record
    tape.backward(loss)          # backward functions call tape.accumulate
    print(tape.grad(x))
    tape.reset()                 # before the next step
    ```

    Rules:

    - Backward checks the storage versions of saved values before writing
      gradients. Keep borrowed arrays and raw pointers unchanged until reset.
    - A value needs a gradient if one of the inputs of its operation needs
      one. An operation without such an input records no node, so the
      backward pass does not calculate gradients that nothing uses.
    - The gradients of a value that several operations use add together.
    - The backward pass frees what it no longer needs, as PyTorch does: the
      output of an operation once the last backward function that reads it
      has run, and its gradient once its own backward function has run.
      Inputs, leaves, parameters and the value that `backward` starts from
      stay, and so does a value marked with `retain`. A freed value has no
      elements and no gradient; `shape` still gives its shape.

    Parameters:
        dtype: The element type of all values.
    """

    var _values: List[Tensor[Self.dtype]]
    var _indices: List[Tensor[DType.int64]]
    var _shapes: List[List[Int]]
    var _devices: List[Device]
    var _grads: List[Tensor[Self.dtype]]
    var _has_grad: List[Bool]
    var _uniform: List[Bool]
    var _uniform_value: List[Float64]
    var _got_grad: List[Bool]
    var _needs_grad: List[Bool]
    var _names: List[String]
    var _param_of: List[Int]
    var _params: List[ParamRef[Self.dtype]]
    var _cast_of: List[Int]
    var _cast_params: List[ParamRef[DType.float32]]
    var _is_output: List[Bool]
    var _retained: List[Bool]
    var nodes: List[Node[Self.dtype]]
    """The recorded operations, in the order they ran."""
    var _step: Int64
    var _grad_enabled: Bool
    var _backward_done: Bool
    var _node: Int
    var _unit_seed: Int
    var _held: Int
    var _peak: Int

    def __init__(out self):
        """Create an empty tape."""
        self._values = List[Tensor[Self.dtype]]()
        self._indices = List[Tensor[DType.int64]]()
        self._shapes = List[List[Int]]()
        self._devices = List[Device]()
        self._grads = List[Tensor[Self.dtype]]()
        self._has_grad = List[Bool]()
        self._uniform = List[Bool]()
        self._uniform_value = List[Float64]()
        self._got_grad = List[Bool]()
        self._needs_grad = List[Bool]()
        self._names = List[String]()
        self._param_of = List[Int]()
        self._params = List[ParamRef[Self.dtype]]()
        self._cast_of = List[Int]()
        self._cast_params = List[ParamRef[DType.float32]]()
        self._is_output = List[Bool]()
        self._retained = List[Bool]()
        self.nodes = List[Node[Self.dtype]]()
        self._grad_enabled = True
        self._step = _next_step()
        self._backward_done = False
        self._node = -1
        self._unit_seed = -1
        self._held = 0
        self._peak = 0

    # ===------------------------------------------------------------------=== #
    # Values
    # ===------------------------------------------------------------------=== #

    def _handle(self, index: Int) -> Value:
        return Value(index, self._step)

    def _check(self, v: Value) raises:
        if v._step != self._step or v.id < 0 or v.id >= len(self._values):
            raise Error("Tape: invalid value from another tape or before reset")

    def _add_value(
        mut self, var tensor: Tensor[Self.dtype], needs_grad: Bool, name: String
    ) -> Value:
        self._hold(tensor.size)
        self._shapes.append(tensor.layout.shape.copy())
        self._devices.append(tensor.device())
        self._values.append(tensor^)
        self._grads.append(Tensor[Self.dtype]._allocate(TensorLayout([0])))
        self._has_grad.append(False)
        self._uniform.append(False)
        self._uniform_value.append(0)
        self._got_grad.append(False)
        self._needs_grad.append(needs_grad)
        self._names.append(name)
        self._param_of.append(-1)
        self._cast_of.append(-1)
        self._is_output.append(False)
        self._retained.append(False)
        return self._handle(len(self._values) - 1)

    def _hold(mut self, elements: Int):
        self._held += elements
        self._peak = max(self._peak, self._held)

    def _free(mut self, v: Value):
        """Drop the data of a value that no backward function reads again.

        Its gradient stays until its own operation's backward function has
        run: see `_free_grad`.
        """
        if self._values[v.id].size > 0:
            self._held -= self._values[v.id].size
            self._values[v.id] = Tensor[Self.dtype]._allocate(TensorLayout([0]))

    def _free_grad(mut self, v: Value):
        if self._grads[v.id].size > 0:
            self._held -= self._grads[v.id].size
            self._grads[v.id] = Tensor[Self.dtype]._allocate(TensorLayout([0]))
        self._has_grad[v.id] = False
        self._uniform[v.id] = False

    def input(
        mut self, var tensor: Tensor[Self.dtype], *, name: String = ""
    ) -> Value:
        """Add a value that needs no gradient, e.g. a batch of data.

        Args:
            tensor: The data. A view stays a view: the tape does not copy it.
            name: A name for summaries.

        Returns:
            The handle of the value.
        """
        return self._add_value(tensor^, False, name)

    def leaf(
        mut self, var tensor: Tensor[Self.dtype], *, name: String = ""
    ) -> Value:
        """Add a value that needs a gradient.

        The tape allocates the gradient when the backward pass first reaches
        the value.

        Args:
            tensor: The data. A view stays a view: the tape does not copy it.
            name: A name for summaries.

        Returns:
            The handle of the value.
        """
        return self._add_value(tensor^, True, name)

    def param(mut self, p: ParamRef[Self.dtype], *, name: String = "") -> Value:
        """Add a parameter: a leaf that shares memory with a layer.

        The value is a view of the parameter, and its gradient is the
        parameter's gradient buffer. If the parameter holds no gradient, the
        backward pass overwrites the buffer; otherwise it adds to it, so
        gradients add up over steps until the optimizer's `zero_grad`.

        A parameter that is already on the tape gets its existing value, so a
        layer that is used twice in one step has one gradient.

        Args:
            p: The parameter, from a layer's `parameters()`.
            name: A name for summaries.

        Returns:
            The handle of the value.
        """
        for i in range(len(self._params)):
            if self._params[i].same_as(p):
                for v in range(len(self._param_of)):
                    if self._param_of[v] == i:
                        return self._handle(v)
        self._values.append(p.tensor())
        self._shapes.append(
            self._values[len(self._values) - 1].layout.shape.copy()
        )
        self._devices.append(self._values[len(self._values) - 1].device())
        self._grads.append(p.grad_tensor())
        self._has_grad.append(p.has_grad())
        self._uniform.append(False)
        self._uniform_value.append(0)
        self._got_grad.append(False)
        self._needs_grad.append(p.requires_grad())
        self._names.append(name)
        self._param_of.append(len(self._params))
        self._cast_of.append(-1)
        self._is_output.append(False)
        self._retained.append(False)
        self._params.append(p.copy())
        return self._handle(len(self._values) - 1)

    def param_cast(
        mut self, p: ParamRef[DType.float32], *, name: String = ""
    ) raises -> Value:
        """Add a float32 parameter to a tape of a 16-bit type, as
        `torch.autocast` does: the model and its optimizer stay in float32,
        and the step computes in `dtype`.

        The value is a copy of the parameter rounded to `dtype`, made now
        (on a GPU, queued, so a captured step records it). Its gradient is
        computed in `dtype` and, at the end of the backward pass, widened
        and written to the parameter's gradient buffer: overwriting it if
        the parameter holds no gradient, otherwise adding to it, as `param`
        does. A parameter that is already on the tape gets its existing
        value. On a float32 tape this is `param`.

        Args:
            p: The parameter, from a float32 layer's `parameters()`.
            name: A name for summaries.

        Returns:
            The handle of the value.

        Raises:
            An error if the copy cannot be made.
        """
        comptime if Self.dtype == DType.float32:
            return self.param(rebind[ParamRef[Self.dtype]](p), name=name)
        for i in range(len(self._cast_params)):
            if self._cast_params[i].same_as(p):
                for v in range(len(self._cast_of)):
                    if self._cast_of[v] == i:
                        return self._handle(v)
        var v = self._add_value(
            p.tensor().cast[Self.dtype](), p.requires_grad(), name
        )
        self._cast_of[v.id] = len(self._cast_params)
        self._cast_params.append(p.copy())
        return v

    def _finish_casts(mut self) raises:
        """Write the gradients of the `param_cast` values to their float32
        parameters."""
        for v in range(len(self._cast_of)):
            var i = self._cast_of[v]
            if i < 0 or not self._has_grad[v]:
                continue
            ref p = self._cast_params[i]
            var dst = p.grad_tensor()
            if p.has_grad():
                var wide = self._grads[v].cast[DType.float32]()
                dst.add_(wide)
            else:
                # The first contribution owns the whole parameter gradient.
                self._grads[v]._cast_into(dst)
            p.set_has_grad(True)

    def __getitem__(
        self, v: Value
    ) raises -> ref[self._values[v.id]] Tensor[Self.dtype]:
        """The tensor of a value.

        Args:
            v: The value.

        Returns:
            A reference to the tensor.

        Raises:
            An error for a stale handle, a handle from another tape, or a
            value that the backward pass or an in-place operation freed.
        """
        self._check(v)
        if self._values[v.id].size == 0:
            self._check_freed(v)
        return self._values[v.id]

    def _check_freed(self, v: Value) raises:
        """Raise unless a value without data is empty by its shape."""
        for n in self._shapes[v.id]:
            if n == 0:
                return
        raise Error(
            "Tape: ",
            self.name(v),
            (
                " was freed by backward or an in-place operation; call"
                " retain() before backward to keep it"
            ),
        )

    def shape(self, v: Value) raises -> ref[self._shapes[v.id]] List[Int]:
        """The shape of a value, also after the backward pass freed it.

        Args:
            v: The value.

        Returns:
            A reference to the shape.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        return self._shapes[v.id]

    def retain(mut self, v: Value) raises:
        """Keep a value and its gradient after the backward pass.

        Without this, the backward pass frees the outputs of operations
        and their gradients once it no longer needs them.

        Args:
            v: The value.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        self._retained[v.id] = True

    def needs_grad(self, v: Value) raises -> Bool:
        """Whether the backward pass calculates a gradient for a value.

        Args:
            v: The value.

        Returns:
            True if the value needs a gradient.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        return self._needs_grad[v.id]

    def has_grad(self, v: Value) raises -> Bool:
        """Whether a gradient reached the value in the backward pass.

        Args:
            v: The value.

        Returns:
            True if the value has a gradient.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        return self._has_grad[v.id]

    def grad(
        self, v: Value
    ) raises -> ref[self._grads[v.id]] Tensor[Self.dtype]:
        """The gradient of the loss with respect to a value.

        Args:
            v: The value.

        Returns:
            A reference to the gradient, with the shape of the value.

        Raises:
            An error if no gradient reached the value.
        """
        self._check(v)
        if not self._has_grad[v.id]:
            raise Error("Tape.grad: ", v, " has no gradient")
        if self._uniform[v.id]:
            raise Error(
                "Tape.grad: the gradient of ",
                self.name(v),
                (
                    " is one number; a backward function recorded with"
                    " takes_uniform reads uniform_grad first"
                ),
            )
        return self._grads[v.id]

    def uniform_grad(self, v: Value) raises -> Optional[Float64]:
        """The gradient of a value where it is the same number for every
        element, as below a `sum` or a `mean`: the tape then keeps the
        number and no tensor.

        Only the backward function of a node recorded with
        `takes_uniform=True` sees such a gradient, and it must look here
        before it calls `grad` or `take_grad`. For every other node the
        tape writes the tensor out before the backward function runs, and
        after the backward pass no gradient is left in this form.

        Args:
            v: The value.

        Returns:
            The number, or None if the gradient is a tensor or missing.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        if self._uniform[v.id]:
            return self._uniform_value[v.id]
        return None

    def host_grad(self, v: Value) raises -> Optional[Float64]:
        """The gradient of a one-element value as a number, if the host
        knows it without waiting for a GPU: a uniform gradient, the 1 that
        `backward(loss)` starts from, or a gradient in host memory.

        Args:
            v: A value with one element.

        Returns:
            The gradient, or None if it is on a GPU or missing.

        Raises:
            An error if the gradient cannot be read.
        """
        self._check(v)
        if self._uniform[v.id]:
            return self._uniform_value[v.id]
        if not self._has_grad[v.id]:
            return None
        if v.id == self._unit_seed:
            return 1.0
        if self._grads[v.id].size == 1 and self._devices[v.id].is_cpu():
            return Float64(self._grads[v.id].load(0))
        return None

    def _write_out(mut self, v: Value) raises:
        """Turn a uniform gradient into a tensor."""
        var full = Tensor[Self.dtype].uninitialized(
            self._shapes[v.id], self._devices[v.id]
        )
        full.fill(Scalar[Self.dtype](self._uniform_value[v.id]))
        self._uniform[v.id] = False
        self._held -= self._grads[v.id].size
        self._hold(full.size)
        self._grads[v.id] = full^

    def take_grad(mut self, v: Value) raises -> Tensor[Self.dtype]:
        """The gradient of a node's output, for its backward function to
        overwrite.

        The backward pass frees this gradient after the node. If nothing else
        shares its memory, the result is the gradient itself, without a
        copy: an elementwise backward function can write its result there
        and pass it to `accumulate`. Else the result is a copy. After this
        call, `grad(v)` raises an error.

        Args:
            v: The output of the node whose backward function runs.

        Returns:
            A contiguous tensor with the gradient, that no other tensor uses.

        Raises:
            An error if `v` has no gradient or is not the output of the node
            whose backward function runs.
        """
        self._check(v)
        if self._node < 0 or self.nodes[self._node].output != v:
            raise Error(
                "Tape.take_grad: ",
                self.name(v),
                " is not the output of the running node",
            )
        if not self._has_grad[v.id]:
            raise Error("Tape.take_grad: ", v, " has no gradient")
        if self._uniform[v.id]:
            self._write_out(v)
        ref g = self._grads[v.id]
        if not (self._freeable(v) and g._is_sole_owner() and g.is_contiguous()):
            return g.copy()
        var taken = Tensor[Self.dtype]._allocate(TensorLayout([0]))
        swap(taken, self._grads[v.id])
        self._held -= taken.size
        self._has_grad[v.id] = False
        return taken^

    def grad_buffer(mut self, v: Value) raises -> Tensor[Self.dtype]:
        """The memory for the gradient of a value, for a backward function.

        A backward function can write a gradient here instead of passing a
        new tensor to `accumulate`, e.g. with a matmul's `_into` form. That
        saves an allocation and, for a parameter, a copy. If `has_grad(v)`
        is False, overwrite the buffer; otherwise add to it. Then call
        `set_has_grad(v)`.

        Args:
            v: The value. It must need a gradient.

        Returns:
            A view of the buffer, with the shape of the value. Its contents
            are undefined while `has_grad(v)` is False.

        Raises:
            An error if the value needs no gradient.
        """
        self._check(v)
        if not self._needs_grad[v.id]:
            raise Error(
                "Tape.grad_buffer: ", self.name(v), " needs no gradient"
            )
        if self._uniform[v.id]:
            self._write_out(v)
        if not self._has_grad[v.id] and self._param_of[v.id] < 0:
            if self._grads[v.id].size != self._elements(v.id):
                self._held -= self._grads[v.id].size
                self._grads[v.id] = Tensor[Self.dtype].uninitialized(
                    self._shapes[v.id], self._devices[v.id]
                )
                self._hold(self._grads[v.id].size)
        ref buf = self._grads[v.id]
        return buf.view()

    def grad_in_place(self, v: Value) raises -> Bool:
        """Whether a backward function gains from writing the gradient of a
        value into `grad_buffer(v)`, instead of passing a new tensor to
        `accumulate`.

        True for a parameter: `accumulate` copies a new tensor into the
        buffer of the layer, or adds it. True also for a value whose
        gradient is already a tensor that no other tensor shares: there
        `accumulate` adds the new tensor in a second pass. For the first
        gradient of any other value a new tensor is as good, because it
        becomes the gradient without a copy.

        Args:
            v: The value.

        Returns:
            True if `grad_buffer(v)` is the place to write: overwrite it if
            `has_grad(v)` is False, else add to it, then call
            `set_has_grad(v)`.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        if not self._needs_grad[v.id] or self._uniform[v.id]:
            return False
        if v.id == self._unit_seed:
            return False
        if self._param_of[v.id] >= 0:
            return True
        ref g = self._grads[v.id]
        return self._has_grad[v.id] and g._is_sole_owner() and g.is_contiguous()

    def set_has_grad(mut self, v: Value) raises:
        """Record that the gradient buffer of a value holds its gradient.

        Call this after writing into `grad_buffer(v)`.

        Args:
            v: The value.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        self._has_grad[v.id] = True
        self._got_grad[v.id] = True
        if self._param_of[v.id] >= 0:
            self._params[self._param_of[v.id]].set_has_grad(True)

    def name(self, v: Value) raises -> String:
        """The name of a value for summaries: its own name or its handle.

        Args:
            v: The value.

        Returns:
            The name.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        return self._name(v)

    def _name(self, v: Value) -> String:
        if self._names[v.id]:
            return self._names[v.id]
        return String(v)

    def set_name(mut self, v: Value, name: String) raises:
        """Name a value for summaries and graphs, e.g. `h`.

        Args:
            v: The value.
            name: The name.

        Raises:
            An error for a stale handle or a handle from another tape.
        """
        self._check(v)
        self._names[v.id] = name

    def __len__(self) -> Int:
        """The number of values.

        Returns:
            The number of values on the tape.
        """
        return len(self._values)

    # ===------------------------------------------------------------------=== #
    # Recording and the backward pass
    # ===------------------------------------------------------------------=== #

    def no_grad(
        mut self, body: Some[def(mut Tape[Self.dtype]) raises -> Value]
    ) raises -> Value:
        """Run a forward function without recording gradients.

        Args:
            body: A function that takes this tape and returns a value.

        Returns:
            The result of the function.

        Raises:
            Any error from the function, after restoring the old mode.
        """
        var previous = self._grad_enabled
        self._grad_enabled = False
        try:
            return body(self)
        finally:
            self._grad_enabled = previous

    def record(
        mut self,
        name: String,
        var inputs: List[Value],
        var output: Tensor[Self.dtype],
        backward: BackwardFn[Self.dtype],
        *,
        var attrs: List[Float64] = [],
        var int_attrs: List[Int] = [],
        var keeps: List[Value] = [],
        keep_output: Bool = False,
        takes_uniform: Bool = False,
    ) raises -> Value:
        """Add the output of an operation and, if it needs a gradient, a node.

        Call this at the end of the forward function of an operation.

        Args:
            name: The name of the operation.
            inputs: The inputs of the operation.
            output: The result of the operation.
            backward: The backward function of the operation.
            attrs: Scalar settings for the backward function.
            int_attrs: Integer data for the backward function.
            keeps: The values whose data the backward function reads. The
                backward pass may free the outputs of operations that no
                backward function keeps, so a backward function must not read
                other values; their shapes stay available through `shape`.
            keep_output: True if the backward function reads the output,
                as for `relu`.
            takes_uniform: True if the backward function reads
                `uniform_grad` of the output before `grad` or `take_grad`.
                Without it, the tape writes a uniform gradient out as a
                tensor before the backward function runs.

        Returns:
            The handle of the output.

        Raises:
            An error if `backward` already ran: call `reset` first.
        """
        if self._backward_done:
            raise Error(
                "Tape.record: the backward pass already ran; call reset()"
            )
        var needs = False
        for v in inputs:
            self._check(v)
            needs = needs or self._needs_grad[v.id]
        for v in keeps:
            self._check(v)
        needs = needs and self._grad_enabled
        var out = self._add_value(output^, needs, "")
        self._is_output[out.id] = True
        if keep_output:
            keeps.append(out)
        if needs:
            self.nodes.append(
                Node[Self.dtype](
                    name,
                    inputs^,
                    out,
                    backward,
                    attrs^,
                    int_attrs^,
                    keeps^,
                    takes_uniform,
                )
            )
            ref node = self.nodes[len(self.nodes) - 1]
            for v in node.keeps:
                node._versions.append(self._values[v.id]._version())
        return out

    def _check_saved(self, output: Value) raises:
        # Validate the reachable graph before writing even the seed gradient.
        var live = List[Bool](length=len(self._values), fill=False)
        live[output.id] = True
        for i in reversed(range(len(self.nodes))):
            ref node = self.nodes[i]
            if not live[node.output.id]:
                continue
            for j in range(len(node.keeps)):
                var v = node.keeps[j]
                if self._values[v.id]._version() != node._versions[j]:
                    raise Error(
                        "Tape.backward: saved value ",
                        self._name(v),
                        " was modified after ",
                        node.name,
                    )
            for x in node.inputs:
                live[x.id] = self._needs_grad[x.id]

    def accumulate(mut self, v: Value, var grad: Tensor[Self.dtype]) raises:
        """Add a gradient to a value.

        The first gradient of a value becomes its gradient without a copy,
        except for a parameter, whose buffer gets a copy. Later gradients add
        to it. A value that needs no gradient ignores
        the call.

        Args:
            v: The value.
            grad: The gradient, with the shape of the value.

        Raises:
            An error if the shape or device of `grad` differs from the value.
        """
        self._check(v)
        if not self._needs_grad[v.id]:
            return
        if grad.device() != self._devices[v.id]:
            raise Error("Tape.accumulate: gradient device mismatch")
        if grad.layout.shape != self._shapes[v.id]:
            raise Error(
                "Tape.accumulate: gradient shape ",
                grad.layout,
                " does not match ",
                self.name(v),
                " with shape ",
                TensorLayout(self._shapes[v.id]),
            )
        if not grad.is_contiguous():
            grad = grad.clone()
        if self._backward_done and v.id == self._unit_seed:
            self._unit_seed = -1  # no longer only the 1 it started from
        if self._uniform[v.id]:
            # One number so far: the tensor takes it up.
            grad = grad + Scalar[Self.dtype](self._uniform_value[v.id])
            self._uniform[v.id] = False
            self._has_grad[v.id] = False
        if not self._has_grad[v.id] and self._param_of[v.id] < 0:
            self._held -= self._grads[v.id].size
            self._hold(grad.size)
            self._grads[v.id] = grad^
            self._has_grad[v.id] = True
            self._got_grad[v.id] = True
            return
        ref dst = self._grads[v.id]
        if self._has_grad[v.id] and (
            self._param_of[v.id] >= 0 or dst._is_sole_owner()
        ):
            dst.add_(grad)
        elif self._has_grad[v.id]:
            # The gradient shares memory with another tensor, e.g. a
            # `reshape` view of another value's gradient: do not change it.
            self._grads[v.id] = dst + grad
        else:
            # A parameter's buffer is shared with its layer: copy into it.
            dst.copy_from(grad)
        self.set_has_grad(v)

    def accumulate_uniform(mut self, v: Value, value: Float64) raises:
        """Add a gradient that is the same number for every element, as
        `sum` and `mean` give their input.

        The tape keeps the number. A backward function recorded with
        `takes_uniform=True` reads it with `uniform_grad` and saves the
        write and the read of a tensor of equal elements: 64 MB each for
        16.8 million float32 elements. For other nodes, and for a value
        whose gradient stays readable after the backward pass, the tape
        writes the tensor out.

        A parameter, and a value that already has a tensor as its gradient,
        get the number added to every element at once.

        Args:
            v: The value.
            value: The gradient of every element.

        Raises:
            An error if the tensor for a parameter cannot be written.
        """
        self._check(v)
        if not self._needs_grad[v.id]:
            return
        if self._backward_done and v.id == self._unit_seed:
            self._unit_seed = -1
        if self._uniform[v.id]:
            self._uniform_value[v.id] += value
            return
        if self._has_grad[v.id] or self._param_of[v.id] >= 0:
            var full = Tensor[Self.dtype].uninitialized(
                self._shapes[v.id], self._devices[v.id]
            )
            full.fill(Scalar[Self.dtype](value))
            self.accumulate(v, full^)
            return
        self._uniform[v.id] = True
        self._uniform_value[v.id] = value
        self._has_grad[v.id] = True
        self._got_grad[v.id] = True

    def backward(mut self, loss: Value) raises:
        """Calculate the gradient of a one-element loss for every value.

        Args:
            loss: The loss. It must have exactly one element.

        Raises:
            An error if the loss has more than one element, needs no
            gradient, or if the backward pass already ran.
        """
        self._check(loss)
        if self._values[loss.id].size != 1:
            raise Error(
                "Tape.backward: the loss must have one element, not ",
                self._values[loss.id].size,
            )
        spark.push[spark.BACKWARD]()
        try:
            var seed = Tensor[Self.dtype].uninitialized(
                self._values[loss.id].layout.shape, self._devices[loss.id]
            )
            seed.fill(1)
            # `host_grad` answers 1 for the loss without a read from the GPU.
            self._backward(loss, seed^, True)
        finally:
            spark.pop()

    def backward(mut self, output: Value, var seed: Tensor[Self.dtype]) raises:
        """Run the backward pass from an output with a given gradient.

        Args:
            output: The value to start from.
            seed: The gradient of the output, with its shape.

        Raises:
            An error if the output needs no gradient, if the shapes differ,
            or if the backward pass already ran.
        """
        spark.push[spark.BACKWARD]()
        try:
            self._backward(output, seed^, False)
        finally:
            spark.pop()

    def _backward(
        mut self, output: Value, var seed: Tensor[Self.dtype], unit: Bool
    ) raises:
        if self._backward_done:
            raise Error(
                "Tape.backward: the backward pass already ran; call reset()"
            )
        self._check(output)
        if not self._needs_grad[output.id]:
            raise Error(
                "Tape.backward: ",
                self.name(output),
                " does not depend on a value that needs a gradient",
            )
        self._check_saved(output)
        var fresh = not self._has_grad[output.id]
        self.accumulate(output, seed^)
        self._unit_seed = output.id if unit and fresh else -1
        self._backward_done = True
        self._retained[output.id] = True
        # The node that reads a kept value last in the backward pass: the
        # first one in recording order.
        var last_reader = List[Int](length=len(self._values), fill=-1)
        for i in range(len(self.nodes)):
            for v in self.nodes[i].keeps:
                if last_reader[v.id] == -1:
                    last_reader[v.id] = i
        for v in range(len(self._values)):
            if last_reader[v] == -1 and self._freeable(self._handle(v)):
                self._free(self._handle(v))
        for i in reversed(range(len(self.nodes))):
            var y = self.nodes[i].output
            if self._has_grad[y.id]:
                if self._uniform[y.id] and not self.nodes[i].takes_uniform:
                    self._write_out(y)
                var f = self.nodes[i].backward
                self._node = i
                f(self, i)
                self._node = -1
            if self._freeable(y):
                self._free_grad(y)
            var keeps = self.nodes[i].keeps.copy()
            for v in keeps:
                if last_reader[v.id] == i and self._freeable(v):
                    self._free(v)
        # What stays readable after the pass is a tensor.
        for v in range(len(self._values)):
            if self._uniform[v]:
                self._write_out(self._handle(v))
        self._finish_casts()
        self._indices.clear()

    def _freeable(self, v: Value) -> Bool:
        return self._is_output[v.id] and not self._retained[v.id]

    def reset(mut self):
        """Remove all values, gradients and nodes, for the next step."""
        self._values.clear()
        self._indices.clear()
        self._shapes.clear()
        self._devices.clear()
        self._grads.clear()
        self._has_grad.clear()
        self._uniform.clear()
        self._uniform_value.clear()
        self._got_grad.clear()
        self._needs_grad.clear()
        self._names.clear()
        self._param_of.clear()
        self._params.clear()
        self._cast_of.clear()
        self._cast_params.clear()
        self._is_output.clear()
        self._retained.clear()
        self.nodes.clear()
        self._step = _next_step()
        self._backward_done = False
        self._node = -1
        self._unit_seed = -1
        self._held = 0
        self._peak = 0

    # ===------------------------------------------------------------------=== #
    # Summary
    # ===------------------------------------------------------------------=== #

    def _shape_text(self, v: Value) -> String:
        var out = String("[")
        ref shape = self._shapes[v.id]
        for i in range(len(shape)):
            if i > 0:
                out += ", "
            out += String(shape[i])
        return out + "]"

    def _kept(self) -> List[Bool]:
        var kept = List[Bool](length=len(self._values), fill=False)
        for n in self.nodes:
            for v in n.keeps:
                kept[v.id] = True
        return kept^

    def _produced(self) -> List[Bool]:
        var produced = List[Bool](length=len(self._values), fill=False)
        for n in self.nodes:
            produced[n.output.id] = True
        return produced^

    def _kind(self, v: Value, produced: List[Bool]) -> String:
        if self._param_of[v.id] >= 0 or self._cast_of[v.id] >= 0:
            return "param"
        if produced[v.id]:
            return "op"
        if self._needs_grad[v.id]:
            return "leaf"
        return "input"

    def _elements(self, v: Int) -> Int:
        var n = 1
        for d in self._shapes[v]:
            n *= d
        return n

    def parameter_count(self) -> Int:
        """The number of elements in the parameters on the tape.

        Returns:
            The sum of the sizes of the values that `param` and
            `param_cast` added.
        """
        var count = 0
        for v in range(len(self._values)):
            if self._param_of[v] >= 0 or self._cast_of[v] >= 0:
                count += self._values[v].size
        return count

    def kept_bytes(self) -> Int:
        """The memory of the values that backward functions read.

        Parameters are not counted: they are memory of their layers.

        Returns:
            The bytes of the kept values, each counted once.
        """
        var kept = self._kept()
        var total = 0
        for v in range(len(self._values)):
            if kept[v] and self._param_of[v] < 0:
                total += self._elements(v)
        return total * size_of[Scalar[Self.dtype]]()

    def peak_bytes(self) -> Int:
        """The most memory that values and gradients took at once since the
        last `reset`.

        Parameters and their gradients are not counted: they are memory of
        their layers. A view counts as its own memory.

        Returns:
            The bytes at the peak.
        """
        return self._peak * size_of[Scalar[Self.dtype]]()

    def value_bytes(self) -> Int:
        """The memory of all values recorded on the tape, kept or not.

        This counts the values the step made, also after the backward pass
        freed some of them. Parameters are not counted: they are memory of
        their layers. A view, such as the output of `reshape`, counts as its
        own memory.

        Returns:
            The bytes of the values.
        """
        var total = 0
        for v in range(len(self._values)):
            if self._param_of[v] < 0:
                total += self._elements(v)
        return total * size_of[Scalar[Self.dtype]]()

    def grad_bytes(self) -> Int:
        """The memory of the gradients that the backward pass wrote.

        This counts every gradient of the step, also those that the backward
        pass freed again. `peak_bytes` gives the most memory held at once.

        Returns:
            The bytes of the gradients, including those of the parameters.
        """
        var total = 0
        for v in range(len(self._values)):
            if self._got_grad[v]:
                total += self._elements(v)
        return total * size_of[Scalar[Self.dtype]]()

    def summary(self) -> String:
        """A table of the nodes and a line with totals.

        Each row gives the operation, the names of its inputs, its output
        with the shape, and the values that its backward function keeps. The
        last line gives the number of parameter elements, the memory of the
        kept values and the memory of the gradients:

        ```text
        #  op             inputs                    output              keeps
        0  linear         x, fc1.weight, fc1.bias   %4 [128, 1024]      x, fc1.weight
        1  relu           %4                        h [128, 1024]       h
        ...
        parameters 16,788,490 | kept 9.4 MB | grads 67.2 MB
        ```

        Returns:
            The table as text.
        """
        var rows = List[List[String]]()
        rows.append(["#", "op", "inputs", "output", "keeps"])
        for i in range(len(self.nodes)):
            ref n = self.nodes[i]
            var inputs = String()
            for j in range(len(n.inputs)):
                if j > 0:
                    inputs += ", "
                inputs += self._name(n.inputs[j])
            var keeps = String()
            for j in range(len(n.keeps)):
                if j > 0:
                    keeps += ", "
                keeps += self._name(n.keeps[j])
            rows.append(
                [
                    String(i),
                    n.name,
                    inputs,
                    self._name(n.output) + " " + self._shape_text(n.output),
                    keeps,
                ]
            )
        var widths = List[Int](length=5, fill=0)
        for r in rows:
            for c in range(5):
                widths[c] = max(widths[c], len(r[c].codepoints()))
        var out = String()
        for r in rows:
            var line = String()
            for c in range(5):
                line += r[c]
                if c < 4:
                    line += " " * (widths[c] - len(r[c].codepoints()) + 2)
            out += String(line.rstrip()) + "\n"
        out += String(
            "parameters ",
            _thousands(self.parameter_count()),
            " | kept ",
            _megabytes(self.kept_bytes()),
            " | grads ",
            _megabytes(self.grad_bytes()),
            "\n",
        )
        return out

    def dot(self) -> String:
        """The recorded graph in the DOT language of Graphviz.

        Values are boxes and operations are ellipses. Parameters are orange,
        inputs gray, and values that a backward function keeps have a thick
        border. A dashed edge goes from a kept value to the operation that
        keeps it, if that value is not an input of the operation.

        Returns:
            The graph as text. `dot -Tsvg` draws it.
        """
        var produced = self._produced()
        var kept = self._kept()
        var out = String(
            'digraph tape {\n  rankdir=LR;\n  node [fontname="Helvetica",'
            " fontsize=10];\n"
        )
        for v in range(len(self._values)):
            var kind = self._kind(self._handle(v), produced)
            var style = String("shape=box")
            if kind == "param":
                style += ', style=filled, fillcolor="#fde2c8"'
            elif kind == "input":
                style += ', style=filled, fillcolor="#eeeeee"'
            if kept[v]:
                style += ", penwidth=2"
            out += String(
                "  v",
                v,
                " [",
                style,
                ', label="',
                _dot_escape(self._name(self._handle(v))),
                "\\n",
                self._shape_text(self._handle(v)),
                '"];\n',
            )
        for i in range(len(self.nodes)):
            ref n = self.nodes[i]
            out += String(
                "  n",
                i,
                ' [shape=ellipse, label="',
                _dot_escape(n.name),
                '"];\n',
            )
            for v in n.inputs:
                out += String("  v", v.id, " -> n", i, ";\n")
            out += String("  n", i, " -> v", n.output.id, ";\n")
            for v in n.keeps:
                if v not in n.inputs and v != n.output:
                    out += String("  v", v.id, " -> n", i, " [style=dashed];\n")
        return out + "}\n"

    def write_dot(self, path: String) raises:
        """Write `dot()` to a file.

        Args:
            path: The file, e.g. `tape.dot`.

        Raises:
            An error if the file cannot be written.
        """
        with open(path, "w") as f:
            f.write(self.dot())

    def json(self) -> String:
        """The recorded graph as JSON, for the tape viewer of the docs.

        ```json
        {"dtype": "float32", "values": [{"id": 0, "name": "x",
          "shape": [64, 784], "kind": "input", "kept": true,
          "has_grad": false}, ...],
         "nodes": [{"op": "linear", "inputs": [0, 1, 2], "output": 3,
          "keeps": [0, 1]}, ...]}
        ```

        `kind` is `param`, `leaf` (a gradient, no parameter), `input` (no
        gradient) or `op` (the output of a node).

        Returns:
            The graph as text.
        """
        var produced = self._produced()
        var kept = self._kept()
        var out = String('{"dtype": "', String(Self.dtype), '", "values": [')
        for v in range(len(self._values)):
            if v > 0:
                out += ", "
            out += String(
                '{"id": ',
                v,
                ', "name": "',
                _json_escape(self._name(self._handle(v))),
                '", "shape": ',
                self._shape_text(self._handle(v)),
                ', "kind": "',
                self._kind(self._handle(v), produced),
                '", "kept": ',
                "true" if kept[v] else "false",
                ', "has_grad": ',
                "true" if self._got_grad[v] else "false",
                "}",
            )
        out += '], "nodes": ['
        for i in range(len(self.nodes)):
            ref n = self.nodes[i]
            if i > 0:
                out += ", "
            out += String(
                '{"op": "',
                _json_escape(n.name),
                '", "inputs": ',
                _ids(n.inputs),
                ', "output": ',
                n.output.id,
                ', "keeps": ',
                _ids(n.keeps),
                "}",
            )
        return out + "]}\n"

    def write_json(self, path: String) raises:
        """Write `json()` to a file, e.g. to open it in the tape viewer.

        Args:
            path: The file, e.g. `tape.json`.

        Raises:
            An error if the file cannot be written.
        """
        with open(path, "w") as f:
            f.write(self.json())


def _ids(values: List[Value]) -> String:
    var out = String("[")
    for i in range(len(values)):
        if i > 0:
            out += ", "
        out += String(values[i].id)
    return out + "]"


def _thousands(n: Int) -> String:
    var digits = String(n)
    var out = String()
    var count = digits.byte_length()
    for i in range(count):
        if i > 0 and (count - i) % 3 == 0:
            out += ","
        out += digits[byte=i]
    return out


def _megabytes(bytes: Int) -> String:
    var tenths = (bytes + 50_000) // 100_000
    return String(tenths // 10, ".", tenths % 10, " MB")


def _dot_escape(text: String) -> String:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _json_escape(text: String) -> String:
    return text.replace("\\", "\\\\").replace('"', '\\"')
