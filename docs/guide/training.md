# Training a network

This page builds a 784-128-10 multilayer perceptron and trains it with SGD. The code comes
from [`examples/training.mojo`](https://github.com/nico-byte/ember/blob/master/examples/training.mojo).
The version that trains on real data is
[`experiments/mnist/train.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train.mojo).

## The model

Use `import ember.nn.functional as F` for operations that take a tape and
explicit inputs. The [Python API](../getting-started/python.md) uses the same
names and infers the tape from its inputs.

```mojo
--8<-- "examples/training.mojo:model"
```

`Linear[F32](784, 128)` makes a weight of shape [128, 784] with Xavier-uniform values, and a
bias of shape [1, 128] with zeros. Both are `Parameter`s: a value and a gradient buffer.

A model implements the `Module` trait: `__call__` applies the layers on a tape, and
`parameters()` collects their parameters. `fc1(tape, x)` records the layer on the tape. For
evaluation without a tape, `fc1.forward(batch)` takes and returns tensors.

For a plain stack of layers, `Sequential` saves the struct. It holds the layers of `ember.nn`:
`Linear`, `Conv2d`, `MaxPool2d`, `ReLU`, `Sigmoid`, `Tanh` and `Flatten`.

```mojo
from ember.nn import Linear, ReLU, Sequential, seed

seed(42)  # the same weights on every run
var model = Sequential[F32]()
model.append(Linear[F32](784, 128))
model.append(ReLU[F32](inplace=True))
model.append(Linear[F32](128, 10))
var logits = model(tape, x)          # on a tape
var out = model.forward(batch)       # without a tape
```

A layer of your own needs a model struct, as above: `Sequential` stores its layers in a
`Variant`, so it only knows the layers of `ember.nn`.
[A convolutional network](cnn.md) shows the layers for images.

## One training step

The tape records each operation of the forward pass. `tape.backward(loss)` then runs the
backward functions in reverse order:

```mojo
--8<-- "examples/training.mojo:step"
```

The steps of `train_step`:

| Call                          | Effect                                                              |
| ----------------------------- | ------------------------------------------------------------------- |
| `opt.zero_grad()`             | Forgets the gradients of the last step.                              |
| `tape.input(x.view())`        | Adds the batch, which needs no gradient. `view()` avoids a copy.     |
| `model(tape, ...)`            | Records the layers. Each `Linear` adds its parameters to the tape.  |
| `tape.backward(loss)`         | Writes the gradients into the parameters' gradient buffers.          |
| `opt.step()`                  | Updates each parameter that has a gradient.                          |
| `tape.reset()`                | Removes the recorded values for the next step.                       |

The optimizer gets the parameters once, before the first step:

```mojo
var model = MLP()
var opt = SGD[F32](model.parameters(), lr=0.1)
var tape = Tape[F32]()
```

`parameters()` returns references to the parameters of each layer, not copies. They are
reference-counted: the memory of a parameter lives as long as the layer, an optimizer or a
tape refers to it. Change a parameter in place, e.g. with
`layer.bias.value.rand()`. Do not assign a new tensor to `value` or `grad`: the references
would then point to the old memory.

Without `zero_grad()`, the gradients of the next backward pass add to the current ones, as
in PyTorch. A layer that a model uses twice in one step gets one gradient, the sum of both
uses.

To train with Adam instead, create `Adam[F32](model.parameters(), lr=1e-3)` and change the
type of `opt` in `train_step`. The defaults of `lr`, `beta1`, `beta2` and `eps` are those
of `torch.optim.Adam`. Adam keeps two running averages for each parameter, so it uses twice
the memory of the parameters.

For AdamW, call `AdamW[F32](model.parameters(), lr=1e-3)`. This function returns an `Adam`
with `decoupled_weight_decay=True` and the defaults of `torch.optim.AdamW`, including
`weight_decay=0.01`, so `opt` keeps the type `Adam[F32]`. Unlike torch's AdamW class, the
result keeps the `decoupled_weight_decay` of each group when it loads a state, as any Adam
does. Python's `ember.optim.AdamW` is a class that sets it as torch does.

!!! tip "No gradient for the images"
    The batch is an `input`, not a `leaf`. Thus no operation calculates its gradient: the
    first layer skips the matmul for dx without a special case.

## Parameter groups and gradient clipping

Starting in 0.5.2, SGD and Adam can divide the parameter list into
consecutive groups. Configure them before stepping or recording a graph.
The MLP above has two parameters per layer, a weight followed by a bias.

```mojo
from ember.nn.utils import clip_grad_norm_, clip_grad_value_

var params = model.parameters()
var opt = SGD[F32](params, lr=0.01)
opt.set_groups([2, 2], [Float32(0.01), Float32(0.1)])

# Inside the step, after tape.backward(loss)
var original_norm = clip_grad_norm_(params, 1.0)
opt.step()

# Between steps or graph replays
opt.set_group_lr(1, 0.05)
```

Group sizes must be positive and cover each parameter once. Use
`opt.group_lr(1)` to read the second rate or `opt.set_lr(0.01)` to change
every group.

Adam groups can also differ in betas, epsilon and weight decay. Pass one
`AdamGroup` per group, or rates only to take the other settings from the
constructor. `set_group` changes a group between steps or graph replays.

```mojo
from ember.optim import Adam, AdamGroup

var adam = Adam[F32](params, lr=1e-3, weight_decay=0.01)
adam.set_groups(
    [2, 2],
    [AdamGroup[F32](lr=1e-3, weight_decay=0.01), AdamGroup[F32](lr=1e-3)],
)
var bias = adam.group(1)
bias.beta2 = 0.99
adam.set_group(1, bias)
```

Weight decay adds `weight_decay * param` to the gradient, as in
`torch.optim.Adam`. With `decoupled_weight_decay=True`, the update scales
the parameter by `1 - lr * weight_decay` instead, as in `torch.optim.AdamW`.
`set_group` can change the mode until the first step, a capture or a
loaded state, and it is fixed after that. As in PyTorch, each parameter
counts its own steps, and only steps in which it has a gradient count
toward its bias correction. Adam rounds each operation as
`torch.optim.Adam` does on the CPU, with a correctly rounded square root.
It computes `1 - beta1`, `1 - beta2`, the bias corrections and the step
size in Float64 from the settings as given: from Python, the float values;
from Mojo, the `Scalar` values (float32 for a float32 or 16-bit model).
`beta**step` is correctly rounded before the subtraction, so in rare cases
it differs by one Float64 step from torch's, which comes from the C
library's `pow`. Only a power within a factor of 1 + 2**-1993 of a
rounding midpoint could round otherwise: Ember tries 2048-bit bounds,
then rounds down, one Float64 step low, the same way on every device. No
such power is known. The square root of the second bias correction
`1 - beta2**step` is also correctly rounded, while torch takes the C
library's `pow(x, 0.5)`, so a float32 update can differ by one float32
step in rare cases: from Python, with `lr=1`, `betas=(0.0,
5.960464399823451e-08)` and a gradient of 0.75, the first step takes a
parameter of 0 to -1.0, and torch to -1.0000001192092896. The CPU and
the GPU give the same bits, so a state resumes on either. The agreement
with torch ends after step 2**24 of a parameter, where torch's float32
step counter stops and its bias corrections with it. Ember keeps counting
exactly, but a state loads only with step counts below 2**53, so a
parameter that reaches 2**53 steps gives a snapshot that cannot be
loaded. Settings whose step size `lr / (1 - beta1)` or decoupled factor
`1 - lr * weight_decay` would not be finite in the state dtype raise when
they are given, not at the step as in torch. A float32 step size that
rounds to the largest float32 is accepted, while torch raises for any
step size above it, 3.4028234663852886e38. In Mojo, a direct write to
`opt.lr` is checked only by the next step or `state_dict()`, which raise
if it is invalid; `set_lr` and `set_group_lr` check it at once.

SGD takes `momentum`, `dampening`, `weight_decay` and `nesterov`, with the
update of `torch.optim.SGD`, and `SGDGroup` for each group. Whether a
group's momentum is 0, and `nesterov`, decide its buffers and kernel.
`set_group` can change them until the first step, a capture or a loaded
state, and they are fixed after that. The other settings, including
momentum between nonzero values, can change between steps or replays.
Every group with `nesterov` needs a momentum and zero dampening.

```mojo
from ember.optim import SGD, SGDGroup

var sgd = SGD[F32](params, lr=0.1, momentum=0.9, weight_decay=1e-4)
sgd.set_groups(
    [2, 2],
    [
        SGDGroup[F32](lr=0.1, momentum=0.9, nesterov=True),
        SGDGroup[F32](lr=0.1),
    ],
)
```

RMSprop takes `alpha`, `eps`, `weight_decay`, `momentum` and `centered`,
with the defaults and the update of `torch.optim.RMSprop`, and
`RMSpropGroup` for each group. Whether a group's momentum is 0, and
`centered`, decide its buffers and kernel, with the same rules as for
SGD. Each parameter counts the steps in which it had a gradient.

```mojo
from ember.optim import RMSprop, RMSpropGroup

var rms = RMSprop[F32](params, lr=1e-2)
rms.set_groups(
    [2, 2],
    [
        RMSpropGroup[F32](lr=1e-2, momentum=0.9, centered=True),
        RMSpropGroup[F32](lr=1e-2, alpha=0.9),
    ],
)
```

In Mojo, `1 - alpha` is computed from the `alpha` given, which is
float32 for float32 parameters. Python computes it from its float, as
torch does. The coefficients can differ in the last bit, and entirely for
an `alpha` such as `1 - 2**-26` that is 1 in float32.

RMSprop rounds each operation as torch does on the CPU, on every device,
so a run resumed on another device continues the same way. torch on CUDA
multiplies in another order, and its results differ from Ember's by a
few hundred ulps. A centered group subtracts the squared mean from the
squared average. Where they cancel, the difference can fall below 0 and
the step produces NaN, exactly where torch on the CPU does.

Adagrad takes `lr_decay`, `weight_decay`, `eps` and
`initial_accumulator_value`, with the defaults and the update of
`torch.optim.Adagrad`, and `AdagradGroup` for each group. Each parameter
counts the steps in which it had a gradient, and its step t uses the rate
`lr / (1 + (t - 1) * lr_decay)`. A group's `initial_accumulator_value`
fills the sums of its parameters and can change until the first step, a
capture or a loaded state. torch fills every sum with the optimizer's
value and ignores the groups'.

```mojo
from ember.optim import Adagrad, AdagradGroup

var ada = Adagrad[F32](params, lr=1e-2)
ada.set_groups(
    [2, 2],
    [
        AdagradGroup[F32](lr=1e-2, lr_decay=1e-4),
        AdagradGroup[F32](lr=1e-2, initial_accumulator_value=0.1),
    ],
)
```

Adagrad rounds each operation as torch does on the CPU, on every device,
with a correctly rounded square root, so its results equal those of
torch's default CUDA implementation bit for bit, up to step 2**24 of a
parameter, where torch's float32 step counter stops and Ember's keeps
counting. torch with an explicit `foreach=False` rounds differently on
CUDA. torch's float32 square root on the CPU is sometimes one float32
step off. It computes each step's rate in Float64
from `lr` and `lr_decay` as given and rounds it once, as torch does in
Python: from Python, the float values; from Mojo, the `Scalar` values
(float32 for a float32 or 16-bit model). A rate such as 0.1, which
float32 cannot hold, thus gives torch's rates only from Python.

Norm clipping computes one L2 norm across the supplied gradients, then
multiplies them by `min(1, max_norm / (norm + 1e-6))`. The returned scalar
tensor stays on the same device. Alternatively, `clip_grad_value_(params, 0.5)`
clamps each gradient element to `[-0.5, 0.5]`. Both operations skip frozen
parameters and missing gradients. Pass distinct parameters on one device
and a finite nonnegative limit.

## On the GPU

Create the layers on the GPU and move each batch there. Everything else stays the same:
[`examples/training_gpu.mojo`](https://github.com/nico-byte/ember/blob/master/examples/training_gpu.mojo)
trains the MLP above on the GPU.

```mojo
--8<-- "examples/training_gpu.mojo:model"
```

The weights are drawn on the CPU and copied, so a model starts from the same weights on both
devices. On the GPU, `cross_entropy` takes the labels as an `int32` tensor on the same device.
A `List[Int]` works too, but Ember copies it to the GPU at each step.

```mojo
--8<-- "examples/training_gpu.mojo:eager"
```

### Capturing the step

Each operation launches one or more GPU kernels, and each launch costs the CPU a few
microseconds. For a small model those launches take longer than the kernels. `capture` runs the
host code of a step once and records its GPU work without running it. Each `replay()` then
runs all of it with one call:

```mojo
--8<-- "examples/training_gpu.mojo:capture"
```

A replay repeats the GPU work of the recorded step, on the same memory. Not the host code:

- Inputs and outputs are tensors created before the capture. Fill the inputs with
  `copy_from` before each replay, and copy the loss into an output inside the step.
- Shapes, clipping limits and the set of parameters with gradients are fixed
  at capture. SGD, Adam and RMSprop read group rates from device memory on
  replay. Update rates between replays with `set_lr` or `set_group_lr`. A
  direct write to `opt.lr` updates the first group at the next eager step.
  RMSprop reads its other numeric settings there too, so `set_group` can
  change `alpha`, `eps`, `weight_decay` and a nonzero `momentum` between
  replays. `centered`, and whether momentum is 0, are fixed at capture.
  Adagrad likewise reads `lr`, `lr_decay`, `weight_decay` and `eps` on
  replay, and counts each parameter's steps on the GPU.
- The step cannot copy to or from the host: `to()`, `cpu()` and `item()` raise an error while
  it records.
- The graph keeps the memory of the tensors that the step uses. A replay is valid after the
  model, the optimizer and the tape are gone.

See [step capture](../performance/gpu-training.md#step-capture) for implementation details
and [training results](../performance/results.md) for throughput and accuracy.

### In bfloat16

A `Tape[DType.bfloat16]` computes the step in bfloat16 while the model and the optimizer stay
float32, as `torch.autocast` does. Add each float32 parameter with `param_cast` instead of
a call of the layer, and cast the input. The `__call__` of a layer takes a tape of the layer's
type, so write the network with the functions of `ember.nn.functional`:

```mojo
var tape = Tape[DType.bfloat16]()
var x = tape.input(batch.cast[DType.bfloat16]())
var w = tape.param_cast(ParamRef(layer.weight))
var b = tape.param_cast(ParamRef(layer.bias))
var logits = F.linear(tape, x, w, b)
var loss = F.cross_entropy(tape, logits, labels)
tape.backward(loss)  # writes float32 gradients into layer.weight and layer.bias
opt.step()  # an SGD[DType.float32] or Adam[DType.float32]
```

See [mixed-precision training](../performance/gpu-training.md#mixed-precision-training)
for accumulation and rounding rules. The [benchmark reports](../performance/results.md)
compare training throughput and accuracy at each precision.

## The training loop

The MNIST example keeps the images as bytes and calls `train_step` for each batch. For each
step, `gather_rows` reads the shuffled rows, converts them to float32 and normalizes them into
a fixed batch buffer:

```mojo
gather_rows(batch_x, train_x, rows, scale=SCALE, shift=SHIFT)
```

The dataset needs a quarter of the memory of float32, and the batch takes less time to build.
Reuse the buffers between steps. A new allocation for each batch costs time.

```sh
make mnist-data
make mnist
```

## Compare with PyTorch

Each experiment has a `train_torch.py` with the same model, batch size and
learning rate. Run it to compare the loss curve and the time per epoch:

```sh
uv run python experiments/mnist/train_torch.py
```
