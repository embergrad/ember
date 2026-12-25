# Autograd: a tape of nodes, run in reverse

The [operation inventory](../operations.csv) tracks gradient support and the
Python interface. Layers record on the tape and optimizers read gradients from
parameters. Use `summary()`, `write_dot` and `write_json` to
[inspect the graph](../guide/visualize.md).

The forward pass records each operation as a small node on a flat tape. Each node holds a
pointer to its own backward function. The `backward()` function runs the nodes in reverse
order. Each node uses the gradient of its output to calculate the gradients of its inputs.

The core does not know any specific operation. Thus you can add new layers, activations and
losses in their own files.

## The backward pass on the SD19 network

The network is the 16384-1024-10 MLP of the [SD19 experiment](../experiments/sd19.md). Each
batch has 128 images. Black arrows show the forward pass. Teal arrows show gradients. Click
**Next node** to see what each backward function calculates.

<div class="ember-figure" id="ember-graph">
<div class="ember-scroll">
<svg viewBox="0 0 1180 330" role="img" aria-label="Computation graph of the two-layer network. The input x goes through linear, relu, linear and cross-entropy to the loss. Gradients go back from the loss to the weights and biases, but not to the input.">
<defs>
<marker id="af" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ah-ink"/></marker>
<marker id="ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ah-teal"/></marker>
</defs>
<rect class="par" id="pW1" x="150" y="28" width="80" height="54"/>
<text class="t1" x="190" y="52" text-anchor="middle">fc1.W</text><text class="t2" x="190" y="71" text-anchor="middle">1024×16384</text>
<rect class="par" id="pb1" x="244" y="28" width="68" height="54"/>
<text class="t1" x="278" y="52" text-anchor="middle">fc1.b</text><text class="t2" x="278" y="71" text-anchor="middle">1024</text>
<rect class="par" id="pW2" x="676" y="28" width="80" height="54"/>
<text class="t1" x="716" y="52" text-anchor="middle">fc2.W</text><text class="t2" x="716" y="71" text-anchor="middle">10×1024</text>
<rect class="par" id="pb2" x="770" y="28" width="68" height="54"/>
<text class="t1" x="804" y="52" text-anchor="middle">fc2.b</text><text class="t2" x="804" y="71" text-anchor="middle">10</text>
<text class="t1" x="985" y="52" text-anchor="middle">labels</text><text class="t2" x="985" y="71" text-anchor="middle">128 ints</text>
<path class="fw" d="M186 82V148" marker-end="url(#af)"/><path class="fw" d="M274 82V148" marker-end="url(#af)"/>
<path class="fw" d="M712 82V148" marker-end="url(#af)"/><path class="fw" d="M800 82V148" marker-end="url(#af)"/>
<path class="fw" d="M985 80V148" marker-end="url(#af)"/>
<g data-s="5"><path class="bw" d="M198 148V86" marker-end="url(#ab)"/><path class="bw" d="M286 148V86" marker-end="url(#ab)"/><text class="gl" x="206" y="122">dW</text><text class="gl" x="294" y="122">db</text></g>
<g data-s="3"><path class="bw" d="M724 148V86" marker-end="url(#ab)"/><path class="bw" d="M812 148V86" marker-end="url(#ab)"/><text class="gl" x="732" y="122">dW</text><text class="gl" x="820" y="122">db</text></g>
<rect class="box" id="vx" x="16" y="150" width="104" height="60"/>
<text class="t1" x="68" y="176" text-anchor="middle">x</text><text class="t2" x="68" y="196" text-anchor="middle">128×16384</text>
<rect class="op" id="n0" x="150" y="150" width="170" height="60"/>
<text class="t1" x="235" y="176" text-anchor="middle">#0 linear</text><text class="t2" x="235" y="196" text-anchor="middle">matmul_nt + bias</text>
<rect class="box" id="va1" x="350" y="150" width="84" height="60"/>
<text class="t1" x="392" y="176" text-anchor="middle">a1</text><text class="t2" x="392" y="196" text-anchor="middle">128×1024</text>
<rect class="op" id="n1" x="464" y="150" width="88" height="60"/>
<text class="t1" x="508" y="176" text-anchor="middle">#1 relu</text><text class="t2" x="508" y="196" text-anchor="middle">max(0, a)</text>
<rect class="box" id="vh" x="582" y="150" width="84" height="60"/>
<text class="t1" x="624" y="176" text-anchor="middle">h</text><text class="t2" x="624" y="196" text-anchor="middle">128×1024</text>
<rect class="op" id="n2" x="676" y="150" width="170" height="60"/>
<text class="t1" x="761" y="176" text-anchor="middle">#2 linear</text><text class="t2" x="761" y="196" text-anchor="middle">matmul_nt + bias</text>
<rect class="box" id="vz" x="868" y="150" width="70" height="60"/>
<text class="t1" x="903" y="176" text-anchor="middle">z</text><text class="t2" x="903" y="196" text-anchor="middle">128×10</text>
<rect class="op" id="n3" x="958" y="150" width="120" height="60"/>
<text class="t1" x="1018" y="176" text-anchor="middle">#3 cross</text><text class="t2" x="1018" y="196" text-anchor="middle">entropy</text>
<rect class="box" id="vl" x="1098" y="150" width="70" height="60"/>
<text class="t1" x="1133" y="176" text-anchor="middle">loss</text><text class="t2" x="1133" y="196" text-anchor="middle">scalar</text>
<path class="fw" d="M120 166H148" marker-end="url(#af)"/><path class="fw" d="M320 166H348" marker-end="url(#af)"/>
<path class="fw" d="M434 166H462" marker-end="url(#af)"/><path class="fw" d="M552 166H580" marker-end="url(#af)"/>
<path class="fw" d="M666 166H674" marker-end="url(#af)"/><path class="fw" d="M846 166H866" marker-end="url(#af)"/>
<path class="fw" d="M938 166H956" marker-end="url(#af)"/><path class="fw" d="M1078 166H1096" marker-end="url(#af)"/>
<g data-s="1"><text class="gl" x="1133" y="246" text-anchor="middle">dL/dL = 1</text></g>
<g data-s="2"><path class="bw" d="M1096 198H1080"/><path class="bw" d="M958 230V260H903V214" marker-end="url(#ab)"/><text class="gl" x="930" y="280" text-anchor="middle">dz</text></g>
<g data-s="3"><path class="bw" d="M761 212V260H624V214" marker-end="url(#ab)"/><text class="gl" x="692" y="280" text-anchor="middle">dh</text></g>
<g data-s="4"><path class="bw" d="M508 212V260H392V214" marker-end="url(#ab)"/><text class="gl" x="450" y="280" text-anchor="middle">da1</text></g>
<g data-s="5"><path class="bw" d="M235 212V260H90" stroke-dasharray="2 5"/><text class="gl" x="150" y="282" text-anchor="middle">no dx</text><text class="t2" x="150" y="300" text-anchor="middle">x needs no gradient</text></g>
<g data-s="6"><text class="gl" x="494" y="20" text-anchor="middle">optimizer: W ← W − lr · dW for each parameter</text></g>
</svg>
</div>
<div class="ember-controls">
<button id="ember-prev" type="button">Back</button>
<button id="ember-next" type="button">Next node</button>
<button id="ember-reset" type="button">Reset</button>
<span class="ember-step-label" id="ember-count"></span>
</div>
<div class="ember-say" id="ember-say" aria-live="polite"></div>
<table class="ember-tape" id="ember-tape">
<thead><tr><th>Node</th><th>Operation</th><th>Keeps for backward</th><th>Calculates</th></tr></thead>
<tbody>
<tr><td>#0</td><td>linear</td><td>x, fc1.W</td><td>dW1, db1</td></tr>
<tr><td>#1</td><td>relu</td><td>mask a1 &gt; 0</td><td>da1</td></tr>
<tr><td>#2</td><td>linear</td><td>h, fc2.W</td><td>dh, dW2, db2</td></tr>
<tr><td>#3</td><td>cross_entropy</td><td>softmax(z), labels</td><td>dz</td></tr>
</tbody>
</table>
</div>

The forward pass runs nodes #0 to #3. The backward pass runs #3 to #0. The recording order
is already a correct topological order. Thus the backward pass does not need to search the
graph.

## Theory

Backpropagation applies the chain rule in reverse over a recorded program. The record is the
list of the operations in the order that they ran, a Wengert list
([Wengert, 1964](../bibliography.md#wengert-1964)). A tape stores this list.

Reverse mode first runs the program. Then one backward pass moves the derivative of one output
back to all inputs ([Linnainmaa, 1976](../bibliography.md#linnainmaa-1976),
[Rumelhart, Hinton and Williams, 1986](../bibliography.md#rumelhart-1986)). Forward mode gives
the derivative with respect to one input for each pass. The SD19 network has 16,788,490
parameters, so forward mode would need 16.8 million passes for each step. The backward pass
costs a small constant multiple of the forward pass. Sources usually give a limit of 3 to 5
times ([Baur and Strassen, 1983](../bibliography.md#baur-1983),
[Griewank and Walther, 2008](../bibliography.md#griewank-2008)).

Each operation must answer one question. Given the gradient *v* of the loss with respect to
its output, what is the gradient with respect to its inputs? The answer is *v*ᵀ*J*, a
vector-Jacobian product (VJP). The backward pass never makes the full Jacobian *J*. For the
first linear layer, *J* would have 128·1024 × 1024·16384 ≈ 2.2·10¹² entries. Its VJP is only
two matmuls.

### Three rules make the method correct for all graphs

1. **Order.** A node must run after all nodes that use its output. The inputs of an operation
   exist before the operation. Thus the recording order is a topological order, and the
   reverse of the tape is a correct order.
2. **Accumulation.** If two operations use one value, the gradients of that value add
   together (the multivariate chain rule). Thus the backward pass adds to gradient buffers and
   does not overwrite them. Shared weights and residual connections need this rule.
3. **Broadcasting.** The forward pass can broadcast a value, for example a bias that it adds
   to each row. Then the backward pass sums the gradient of that value over the broadcast
   dimensions.

### Memory is the cost

The backward pass needs some intermediate values from the forward pass. A matmul needs its
inputs, ReLU needs a mask, and softmax needs its output. These values are the activation
memory, which increases with network depth.

Checkpointing uses recalculation to decrease this memory. It keeps about √n checkpoints and
calculates the other values again. The cost is about one extra forward pass
([Chen et al., 2016](../bibliography.md#chen-2016)). The revolve algorithm gives the optimal
schedule ([Griewank and Walther, 2000](../bibliography.md#griewank-2000)).

For this network the activations are small. For each batch, x is 8.4 MB and h is 0.5 MB. The
67 MB weight gradient is the largest buffer.

### Freeing during the backward pass

Each operation names the values that its backward function reads (`keeps=`). The backward
pass uses this to free memory, as PyTorch frees its saved tensors:

- At the start, it frees the outputs that no backward function reads, for example the output
  of a convolution that only ReLU uses.
- After each node, it frees the gradient of the node's output, and the values that no later
  node reads.
- Inputs, leaves, parameters and the loss stay. `tape.retain(v)` keeps a value and its
  gradient, as `retain_grad` does in PyTorch. Reading a freed value
  raises an error, but `tape.shape(v)` still gives its shape.

`ag.relu_(tape, x)` overwrites `x` in place, as `torch.relu_`, so a convolution and its ReLU
hold one tensor instead of two. It frees `x`. It raises an error if `x` is an input, a
leaf, a parameter, retained, not contiguous, or kept by a recorded backward function. In
those cases a write to `x` would change a value that the backward pass reads.

The backward pass also reuses gradient memory. The tape frees the gradient of a node's output
after the node. Thus an elementwise backward function (ReLU, sigmoid, tanh, add, reshape) takes
it with `tape.take_grad(y)`, writes its result there and passes it on. `take_grad` gives a copy
instead if the output is retained or another tensor shares the memory. For the same reason,
`accumulate` adds into a gradient in place only if no other tensor shares its memory.

Thus a backward function must read only the values that it keeps. Before freeing, the tape held
1.09 GB at the end of the backward pass for the SD19 CNN at batch 128. That was 545 MB of values
and 545 MB of gradients. With freeing, `relu_` and gradient reuse, the peak is 335 MB. It is in
the backward pass of the last pooling layer, whose input gradient is four times the size of its
output gradient.

### Backward rules for the first operations

| Operation               | Forward                         | Backward (VJP)                                      | Keeps      | Ember kernel                       |
| ----------------------- | ------------------------------- | --------------------------------------------------- | ---------- | ---------------------------------- |
| linear                  | `y = x Wᵀ + b`                  | `dx = dy W`, `dW = dyᵀ x`, `db = Σrows dy`          | x, W       | matmul_nt, matmul, matmul_tn (new) |
| relu                    | `y = max(0, x)`                 | `dx = dy ⊙ [x > 0]`                                 | mask or y  | elementwise                        |
| sigmoid                 | `s = 1 / (1 + e⁻ˣ)`             | `dx = dy ⊙ s(1 − s)`                                | s          | elementwise                        |
| tanh                    | `t = tanh x`                    | `dx = dy ⊙ (1 − t²)`                                | t          | elementwise                        |
| add (broadcast)         | `y = a + b`                     | `da = dy`, `db = Σbroadcast dy`                     | shapes     | reduction                          |
| mul                     | `y = a ⊙ b`                     | `da = dy ⊙ b`, `db = dy ⊙ a`                        | a, b       | elementwise                        |
| softmax + cross-entropy | `L = −mean log softmax(z)[y]`   | `dz = (softmax(z) − onehot(y)) / B`                 | softmax(z) | fused, exists now                  |
| mse                     | `L = mean (ŷ − y)²`             | `dŷ = 2(ŷ − y) / N`                                 | ŷ − y      | elementwise                        |

## How PyTorch does it

PyTorch makes a linked graph while the code runs
([Paszke et al., 2017](../bibliography.md#paszke-2017),
[PyTorch source](../bibliography.md#pytorch-src)). Each operation on a tensor that requires
gradients makes a C++ node, and the output tensor points to this node. `backward()` counts
the dependencies of each node and runs the nodes from a ready queue. The
[table below](#ember-tape-and-pytorch-eager-autograd) compares the two systems item by item.

<figure class="ember-figure">
<div class="ember-scroll">
<svg viewBox="0 0 560 330" role="img" aria-label="PyTorch stores the graph as heap nodes that pointers connect, starting from each tensor. Ember stores the graph as a flat array of nodes that identify values by integer id." style="min-width:480px">
<defs><marker id="ak" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ah-ink"/></marker></defs>
<text class="t1" x="10" y="22">PyTorch: linked nodes on the heap</text>
<rect class="box" x="10" y="40" width="96" height="40"/><text class="t2" x="58" y="65" text-anchor="middle">loss tensor</text>
<rect class="op" x="140" y="40" width="130" height="40"/><text class="t2" x="205" y="65" text-anchor="middle">NllLossBackward0</text>
<rect class="op" x="140" y="110" width="130" height="40"/><text class="t2" x="205" y="135" text-anchor="middle">AddmmBackward0</text>
<rect class="op" x="140" y="180" width="130" height="40"/><text class="t2" x="205" y="205" text-anchor="middle">ReluBackward0</text>
<rect class="op" x="300" y="110" width="120" height="40"/><text class="t2" x="360" y="135" text-anchor="middle">AccumulateGrad</text>
<path class="fw" d="M106 60H138" marker-end="url(#ak)"/><path class="fw" d="M205 80V108" marker-end="url(#ak)"/>
<path class="fw" d="M205 150V178" marker-end="url(#ak)"/><path class="fw" d="M270 130H298" marker-end="url(#ak)"/>
<text class="t2" x="112" y="52">grad_fn</text><text class="t2" x="212" y="98">next_functions</text>
<text class="t1" x="10" y="262">Ember: one array, values by id</text>
<rect class="op" x="10" y="276" width="120" height="40"/><text class="t2" x="70" y="301" text-anchor="middle">#0 linear</text>
<rect class="op" x="140" y="276" width="120" height="40"/><text class="t2" x="200" y="301" text-anchor="middle">#1 relu</text>
<rect class="op" x="270" y="276" width="120" height="40"/><text class="t2" x="330" y="301" text-anchor="middle">#2 linear</text>
<rect class="op" x="400" y="276" width="150" height="40"/><text class="t2" x="475" y="301" text-anchor="middle">#3 cross_entropy</text>
</svg>
</div>
<figcaption>This is the important difference for Mojo. PyTorch stores its graph as objects with virtual <code>apply()</code> methods, and pointers connect the objects. Ember stores one contiguous list. Each entry identifies its inputs by integer id and holds a plain function pointer. This design needs no reference counting and no trait objects.</figcaption>
</figure>

## Ember design

A small core that knows no operations. All code above the core uses two calls. The forward
function calls `tape.record(...)`. The backward function calls `tape.accumulate(...)`. A new
feature never changes the core.

<div class="ember-layers" markdown>
<div><b>Training tools</b> Optimizers (SGD, Adam, RMSprop, Adagrad) that update the parameter list of a model. Gradient tests against torch.autograd.</div>
<div><b>Modules</b> Linear, Conv2d, MaxPool2d, Flatten, Sequential and activations as modules. Modules contain only operations. Each module gives a list of its parameters.</div>
<div><b>Operations</b> A file for each operation. Its forward function calculates and records. Its backward function accumulates. The operations: linear, conv2d, max_pool2d, relu, add, mul, sigmoid, tanh, map, cross_entropy, mse, sum, mean, reshape.</div>
<div class="core"><b>Tape core</b> Value storage by id, parameter leaves, gradient buffers, needs_grad flags, the node list, the backward pass, freeing during the backward pass. Summary and Graphviz output.</div>
<div><b>Kernels</b> Tensor, matmul (NN, NT, TN, and addition into C), convolution, elementwise operations and reductions, for the CPU and for the GPU. Kernels contain no autograd logic.</div>
</div>

### Rules that the core enforces

1. A handle belongs to one tape step. Reset invalidates every handle, even if a new
   value gets the same index. After one backward pass, reset before recording again.
2. Parameters are leaf values that share memory with the module. Their gradients go
   directly into `param.grad`. A parameter that is on the tape twice is one value.
3. The `needs_grad` flag propagates from the leaves. If no input of an operation needs a
   gradient, `record` adds the output but no node. Thus `dx` for the input batch disappears
   without a special case.
4. The first gradient that reaches a value becomes its gradient without a copy. Later
   gradients add to it. Thus no gradient buffer needs zeros first. A backward function can
   also write into `tape.grad_buffer(v)` itself. `linear` does this for the weight gradient.
5. Before writing any gradients, backward checks the storage versions of the
   values saved by reachable nodes. A write through an Ember view of the same
   allocation invalidates the saved value, even for disjoint slices. An unrelated
   branch does not block backward. Writes outside Ember, including through NumPy
   and unsafe pointers, bypass the counter. Keep borrowed data unchanged through reset.

### Reductions and broadcasting

For a sum, backward restores reduced axes of size one and expands the upstream
gradient to the input shape. A mean also divides by the group size. Minima
and maxima split the gradient among ties. Variance and standard deviation
recompute the group statistics from saved inputs. See the [reduction rules](../guide/tensors.md#reductions).

Broadcast addition, multiplication, `expand` and `broadcast_to` use
`sum_to_shape` to sum repeated contributions before accumulating gradients.
For `[2, 1, 3] * [4, 1]`, the first operand receives a sum over axis 1, and
the second receives a sum over axes 0 and 2, restored to shape `[4, 1]`.

### Gradient controls

Gradients from multiple paths add. Parameter gradients also accumulate across
steps until `zero_grad()`. Reset discards the tape's other gradients. Call
`retain()` before backward to keep a particular intermediate and its gradient.

On the tape, `view`, `squeeze`, `unsqueeze`, `permute` and rectangular `slice` share
storage. Backward inverts the axis order or writes the slice gradient into an
otherwise zero tensor. Overlapping slices contribute separately. Tape `reshape`
can share contiguous storage. Tensor `reshape`, `clone` and `transpose` copy.
Use `contiguous()` before an operation that needs dense input.

- `detach` shares data and stops the gradient at that edge.
- Call `requires_grad_(False)` on a parameter between steps to clear its gradient
  and freeze it. Gradients can still pass through the layer to earlier inputs.
  Call `requires_grad_()` to resume tracking on a new step.
- Mojo's `tape.no_grad(body)` calls a function taking the tape and returning a
  value. Python's `with ember.no_grad():` disables recording in the current
  context. Both restore the previous mode on exit, including on errors.

For small deterministic objectives, `ember.autograd.gradcheck[f](input)` in
Mojo compares the gradient of a scalar function of one float32 CPU leaf with
central differences. Python also accepts a tuple of inputs. Use smooth points
and avoid parameters with external state, since the checker runs many forwards.

### The core types

These are in `ember/autograd/tape.mojo`. A value is a `Value` handle, not a bare `Int`, so a
value cannot be mixed up with a shape or an index.

```mojo
comptime BackwardFn[dtype: DType] = def(mut Tape[dtype], Int) raises thin -> None

struct Value(Equatable, ImplicitlyCopyable, Writable):
    var id: Int                     # index into the storage of its tape
    var _step: Int64                # unique to the recording step

struct Node[dtype: DType](Copyable):
    var name: String                # "linear", for summaries and graphs
    var inputs: List[Value]
    var output: Value
    var attrs: List[Float64]        # scalars, e.g. a leaky-ReLU slope
    var int_attrs: List[Int]        # integer data, e.g. class labels
    var backward: BackwardFn[dtype] # plain function pointer

struct Tape[dtype: DType](Sized):
    var nodes: List[Node[dtype]]
    # values, gradients, needs_grad flags and names are private lists

    def input(mut self, var tensor, *, name="") -> Value   # needs no gradient
    def leaf(mut self, var tensor, *, name="") -> Value    # needs a gradient
    def __getitem__(self, v) raises -> ref Tensor                 # the value
    def grad(self, v) raises -> ref Tensor                 # its gradient
    def record(mut self, name, var inputs, var output, backward,
               *, var attrs=[], var int_attrs=[]) raises -> Value
    def accumulate(mut self, v, var grad) raises
    def backward(mut self, loss) raises                    # loss with one element
    def reset(mut self)
    def summary(self) -> String
```

`backward` runs the nodes in reverse order. It skips a node if no gradient reached its
output, for example a branch that the loss does not use.

### To add an operation, write one file

```mojo
# ember/autograd/relu.mojo
from ember.autograd.tape import Tape, Value
from ember.ops.activation import relu as relu_eager, relu_backward

def relu[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    return tape.record("relu", [x], relu_eager(tape[x]), _relu_backward[dtype])

def _relu_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]     # copy the ids first: see below
    var y = tape.nodes[i].output
    tape.accumulate(x, relu_backward(tape[y], tape.grad(y)))
```

The forward function uses the eager operation from `ember.ops`. Thus the autograd version
and the eager version share their kernels.

### Parameters and gradient buffers

[Training a network](../guide/training.md) shows a model and a complete training step.

`Parameter` holds a value, a gradient buffer and a flag that says whether the buffer holds a
gradient. The flag is in its own small allocation, so a `ParamRef` stays valid when the layer
moves into a model. `ParamRef` points to all three. `tape.param(ref)` adds a leaf that
shares the buffers.

`zero_grad()` only clears the flags, as `set_to_none=True` does in PyTorch. The next backward
pass then overwrites the buffer instead of adding to it, so no 67 MB buffer gets zeros in
each SD19 step. `step()` skips a parameter without a gradient.

A backward function gets the buffer with `tape.grad_buffer(v)` and writes into it, e.g.
with `matmul_tn_into(..., accumulate=tape.has_grad(v))`. Then it calls
`tape.set_has_grad(v)`. For the weight of the first SD19 layer, this saves a copy of 67 MB
in each step.

The backward pass of `map` writes each derivative directly into the parameter's buffer.
If the same parameter appears twice, the second derivative adds to the first in the
same loop that computes it. For other values, `tape.grad_in_place(v)` allows this
addition when the tape owns the only reference to a contiguous, dense gradient.
Shared gradients and uniform gradients go through `accumulate`. A unary map can also
reuse its output gradient when the input needs a new gradient.

### Show the graph

`tape.summary()` prints one row for each node: the operation, its inputs, its output and the
values that its backward function keeps. Each operation names these values when it records
(`keeps=` and `keep_output=`). `tape.write_dot(path)` and `tape.write_json(path)`
write files for Graphviz and for the viewer. [Showing the graph](../guide/visualize.md) has the
output for the SD19 network.

### How Mojo affects the design

- Mojo has no trait objects. Thus Ember uses stored `thin` function pointers, not an `Op`
  interface. The type is recursive: a `Node[dtype]` holds a function that takes
  `mut Tape[dtype]`, and the tape holds the nodes. Mojo 1.2 accepts this.
- Module and Optimizer are traits with an associated `dtype`, so a model or a training loop
  can be generic over the element type. Without trait objects, a Sequential of different
  layer types is difficult. Thus models start as plain structs with a `forward` function.
- Values are handles with integer ids, not references. Thus the graph needs no lifetimes and
  no reference counting. A `List` moves its elements when it grows, so a tensor view stays a
  view on the tape.
- `tape[v]` and `tape.grad(v)` borrow the tape immutably. Thus an operation can read two
  values in one expression, for example `tape[a] * tape[b]`.
- A backward function holds the tape mutably. Copy the ids out of the node into local
  variables before you call `tape.grad` or `tape.accumulate`. A field of the node can not
  be an argument of a call on the same tape.
- Mojo destroys a value after its last use. Tensor memory is reference-counted, so views on
  the tape keep their memory alive. `t.unsafe_ptr()` carries the origin of `t`, so Mojo
  keeps `t` alive while a kernel uses the pointer. Before this, the tests found a bug in
  `accumulate`, where a tensor was freed before the kernel that read it.

### Gradients that are one number

Whole-tensor `sum` and `mean` give every element of their input the same gradient. The backward
function of `sum` used to write it as a tensor (`full_by`), which the next backward
function read. That is 64 MB each way for 16.8 million float32 elements, more than the
formula between them.

The tape can hold such a gradient as one Float64. `Tape.accumulate_uniform(v, value)` stores
it, and two such gradients for one value add up as numbers.

- An operation recorded with `takes_uniform=True` reads the number with
  `Tape.uniform_grad(y)` before it calls `grad` or `take_grad`. `ember.autograd.map` and the
  formulas of `ember.compile` do: `map` takes the number as a scalar, so their backward
  pass reads the inputs only.
- Before the backward function of any other node runs, the tape writes the tensor out. The
  same happens for every gradient that is still a number when the pass ends, so `grad(v)`
  of a leaf returns a tensor as before. A parameter gets the number added to its buffer at
  once, and a tensor that arrives for the same value takes the number up.
- `sum` needs the gradient of its own output as a number on the host. `Tape.host_grad`
  gives it when it is a uniform gradient, the 1 that `backward(loss)` starts from, or a
  gradient in host memory. A gradient on a GPU that is not the loss's stays there, and
  `full_by` writes the tensor as before. To read it would wait for the GPU and cannot be
  part of a captured step.

### Mean squared error on the CPU

For contiguous inputs, `mse` reads predictions and targets together, converts
both to Float64 and sums their squared differences without a temporary tensor.
It uses the same four SIMD accumulators and fixed blocks of 65,536 elements
as `sum`. The final loop adds the blocks in order, so the number of workers
does not change the result. Strided inputs keep the scalar loop.

### Extension points

| To add             | Write                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| A new operation    | One file: a forward function that records, a backward function that accumulates, and a gradient test. |
| A new activation   | No file: `map[f, df](tape, x)` with the formula and its derivative, as functions of SIMD vectors. Two and three inputs take one derivative each. Both passes run in one loop or one GPU kernel. From Python, `ember.compile` writes both from a Python function. |
| A new layer        | A Module struct that uses operations and gives a list of its parameters.                       |
| A new loss         | An operation with a scalar output. Use a fused form where it is faster.                        |
| A new optimizer    | A struct that conforms to `Optimizer`. It keeps its own state, for example the Adam moments, and adds its update loop to `kernels/cpu/optim.mojo`. |

## Ember tape and PyTorch eager autograd

| Item                       | PyTorch                                                        | Ember tape                                                            |
| -------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------- |
| When the graph is made     | While the code runs (define-by-run)                            | The same. Normal control flow works.                                  |
| Graph storage              | Heap nodes, connected by pointers, with reference counts       | One array of nodes. Nodes identify values by id.                      |
| Backward dispatch          | A virtual `apply()` for each node class                        | A function pointer in each node                                       |
| Execution order            | Dependency counts and a ready queue                            | Reverse recording order                                               |
| Memory between steps       | An allocator cache. PyTorch makes and frees the graph at each step. | A tape reset frees the values and gradients. Mojo's allocator reuses the memory. |
| Skipped gradients          | requires_grad propagation                                      | needs_grad propagation, the same method                               |
| In-place safety            | Version counters raise an error                                | Rule: a recorded value does not change until the step ends            |
| Freeing in backward        | Saved tensors and gradients go when the graph is freed          | Each value and gradient goes after the last node that reads it        |
| Higher-order derivatives   | Yes, with `create_graph`                                       | Not planned                                                           |
| Hooks                      | Tensor hooks and module hooks                                  | Later, as an optional callback for each node                          |
| Fusion and memory planning | Through `torch.compile` and AOTAutograd                        | Fused operations, written by hand, and `map` for a formula of the user, fused by the Mojo compiler. |
| Devices                    | CPU and accelerators, one thread for each device               | CPU and GPU. Each backward function dispatches on the device of its tensors. |

The two systems use the same algorithm. The tape does not support higher-order derivatives or
in-place changes. In exchange, it does no allocation for each operation, and its backward pass
needs no scheduling.

## Sources

This design combines the sources in the [bibliography](../bibliography.md#automatic-differentiation).
It does not copy one of them. The tape as an array of nodes that identify their parents by
index is also in [Rufflewind's tutorial](../bibliography.md#rufflewind-2016). The Mojo-specific
choices (stored `thin` function pointers, the five layers) are Ember's own.
