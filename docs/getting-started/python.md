# Use Ember from Python

The package `ember-mojo` gives Python programs Ember on NumPy arrays: the matmul, and
training with layers, a tape for the gradients and optimizers. The
[Python reference](../reference/python.md) lists every name with its signature.

```sh
pip install ember-mojo
```

The basic training loop requires **Ember 0.4.0 or later**. See
[Moving from 0.3.x](#moving-from-03x) for the import changes.
`matmul_tn` and [training checkpoints](../guide/save-load.md) target
the 0.5.0 API. Check the [bindings page](../python-bindings.md) for
differences between the current source and the latest release.
To install a local checkout, run `pip install .` from the repository root.

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)  # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)  # a @ w.T, with no copy of w.T
```

## Matrix products

| Function          | Result                                                                          |
| ----------------- | ------------------------------------------------------------------------------- |
| `matmul(a, b)`    | `a @ b`, with the shape rules of `numpy.matmul`: 1D, 2D, batches, broadcasting. |
| `matmul_nt(a, b)` | `a @ b.T` for 2D arrays.                                                        |
| `matmul_tn(a, b)` | `a.T @ b` for 2D arrays.                                                        |

- These functions accept float32 and float64 arrays, and lists. Other dtypes cause a
  `TypeError`.
- The result is float64 if an operand is float64. Else it is float32.
- Shapes that do not fit cause a `ValueError`.
- `out=` reuses an array for the result. For example, `ember.matmul_tn(a, b, out=c)` writes
  into `c` and returns it. `c` must be a writeable C-contiguous array with the shape and
  the dtype of the result, and must not overlap an operand. Reuse avoids first-write page faults.

## Training

```python
import numpy as np
import ember

model = ember.nn.Sequential(
    ember.nn.Conv2d(1, 32, 3, padding=1),
    ember.nn.ReLU(inplace=True),
    ember.nn.MaxPool2d(2),
    ember.nn.Flatten(),
    ember.nn.Linear(32 * 14 * 14, 10),
)
opt = ember.optim.SGD(model.parameters(), lr=0.05)
tape = ember.autograd.Tape()

for images, labels in batches:  # float32 [64, 1, 28, 28] and int labels [64]
    loss = ember.nn.functional.cross_entropy(model(tape.input(images)), labels)
    tape.backward(loss)
    opt.step()
    opt.zero_grad()
    tape.reset()

predictions = model(test_images).argmax(axis=1)  # on arrays: no tape
```

### Schedule the learning rate

With Ember 0.5.4 or later, build a scheduler once, then call it after the
optimizer. For example, to halve the rate every three epochs, put the
batch loop above inside an epoch loop:

```python
from ember.optim.lr_scheduler import StepLR

schedule = StepLR(opt, step_size=3, gamma=0.5)
for epoch in range(6):
    for images, labels in batches:
        opt.zero_grad()
        loss = ember.nn.functional.cross_entropy(model(tape.input(images)), labels)
        tape.backward(loss)
        opt.step()
        tape.reset()
    schedule.step()
```

With `lr=0.05`, the first three epochs use 0.05 and the next three use
0.025. For a per-update schedule such as `OneCycleLR`, move the scheduler
call just after `opt.step()` inside the loop. See [all ten schedules](../guide/training.md#choose-a-schedule),
[warm-up followed by cosine](../guide/training.md#warm-up-then-follow-a-cosine)
and [how to save and resume a schedule](../guide/save-load.md#resume-a-schedule).

## Moving from 0.3.x

Use `from ember import nn` and `import ember.nn.functional as F`. Python and
Mojo share the same training namespaces. In Mojo, pass the tape as the first
argument to functions such as `F.linear(tape, x, w, b)`. In Python, the input
value carries the tape. See [How autograd works](../autograd/design.md) and
[Python bindings](../python-bindings.md).

| 0.3.x Python | 0.4.0 Python | PyTorch |
| --- | --- | --- |
| `ember.Linear`, `ember.Parameter` | `nn.Linear`, `nn.Parameter` | `torch.nn.Linear`, `torch.nn.Parameter` |
| `ember.linear`, `ember.cross_entropy` | `F.linear`, `F.cross_entropy` | `torch.nn.functional.linear`, `torch.nn.functional.cross_entropy` |
| `ember.mse` | `F.mse_loss` | `torch.nn.functional.mse_loss` |
| `ember.Adam`, `ember.SGD` | `ember.optim.Adam`, `ember.optim.SGD` | `torch.optim.Adam`, `torch.optim.SGD` |
| `ember.Tape`, `ember.Value` | `ember.autograd.Tape`, `ember.autograd.Value` | PyTorch records operations implicitly. |

The old training names are removed. Tensor operations such as `ember.matmul`
and `ember.relu` stay at the top level. Use a layer to own the parameters or
pass them directly to a function. These calls use the same weights and bias.

```python
import numpy as np
from ember import nn
import ember.nn.functional as F

x = np.ones((2, 128), dtype=np.float32)
layer = nn.Linear(128, 10)
np.testing.assert_allclose(layer(x), F.linear(x, layer.weight, layer.bias))
```

## Moving from 0.5.2

Adam now rounds as `torch.optim.Adam` does on the CPU, so its results
differ from 0.5.2's in the last bits. 0.5.2 Adam states and checkpoints
still load, but continue with the new rounding. Each parameter now counts
its own steps, and only steps in which it has a gradient count toward its
bias correction, as in PyTorch. See
[optimizer state](../guide/save-load.md#optimizer-state-format) and
[Moving to 0.5.3](../project/moving-to-0.5.3.md).

## Training API

| Name | What it is |
| --- | --- |
| `ember.autograd.Tape(dtype="float32")` | Records the operations of one step. `"bfloat16"` computes it in bfloat16 with float32 parameters, as `torch.autocast`. `input(array)` adds data, `leaf(array)` a value that gets a gradient, `backward(loss)` calculates the gradients, `reset()` clears the tape for the next step. `summary()` and `memory()` describe the step. |
| `ember.autograd.Value` | A tensor on a tape. Supports broadcast `x + y` and `x * y`, [axis reductions](../guide/tensors.md#reductions), `x.expand(...)`, `x.reshape(...)`, `x.flatten()`, `x.relu()`, `x.relu_()`, `x.numpy()`, `x.item()`, `x.grad`, `x.shape`, `x.retain()`. |
| `F.relu`, `F.sigmoid`, `F.tanh`, `F.linear`, `F.conv2d`, `F.max_pool2d` | The tape records them on a `Value`. On an array they run directly and return an array. |
| `F.gelu(input)`, `F.silu(input)`, `F.leaky_relu(input)`, `F.elu(input)`, `F.softplus(input)` | [Activations](../guide/activations.md) with their options. They run on a `Value` or an array, like `F.relu`. |
| `F.relu_` | Applies ReLU in place to a value on a tape. |
| `F.cross_entropy(logits, labels)`, `F.nll_loss(input, target)`, `F.binary_cross_entropy_with_logits(input, target)`, `F.l1_loss(input, target)`, `F.huber_loss(input, target)`, `F.kl_div(input, target)`, `F.mse_loss(prediction, target)` | [Losses](../guide/losses.md). On arrays they return a float, or an array with `reduction="none"`. |
| `nn.CrossEntropyLoss`, `nn.NLLLoss`, `nn.BCEWithLogitsLoss`, `nn.MSELoss`, `nn.L1Loss`, `nn.HuberLoss`, `nn.KLDivLoss` | The same losses as modules that [keep their options](../guide/losses.md#set-the-options-once). Call them as `criterion(input, target)`. |
| `nn.Linear`, `nn.Conv2d` | Layers with the initialization of the Mojo layers: Xavier-uniform and He-uniform weights, zero biases. `weight` and `bias` are `Parameter`s. |
| `nn.ReLU`, `nn.GELU`, `nn.SiLU`, `nn.LeakyReLU`, `nn.ELU`, `nn.Softplus`, `nn.Sigmoid`, `nn.Tanh`, `nn.MaxPool2d`, `nn.Flatten`, `nn.Sequential` | Building blocks for models. `ReLU(inplace=True)` uses `relu_` on a tape. |
| `nn.Module` | Base class for your own models: write `forward` with the arguments it needs, and `model(...)` passes all of them on. `parameters()`, `state_dict()` and `load_state_dict()` work on sub-modules too. [Save and load a model](../guide/save-load.md) shows them. |
| `nn.Parameter` | A trainable tensor. `numpy()`, `grad`, `shape`, `assign(array)`. |
| `ember.optim.SGD(params, lr)`, `ember.optim.Adam(params, lr, betas, eps)`, `ember.optim.AdamW(params, lr, betas, eps, weight_decay)`, `ember.optim.RMSprop(params, lr, alpha, eps)`, `ember.optim.Adagrad(params, lr, lr_decay)` | Optimizers. `step()`, `zero_grad()` and `scale_lr(factor)`. |
| `seed(n)` | Seeds the initialization of new layers. |
| `Tensor(array, device, dtype=...)`, `Tensor.zeros(shape, dtype, device)` | CPU or GPU data in float32, int32, int64 or bool. Integers default to int32, and one that does not fit raises `OverflowError`. Use `cast(dtype)` or `to(device, dtype=...)` for conversions. |
| `zeros`, `ones`, `full`, `arange`, `rand`, `randn`, `zeros_like` | Create tensors directly. See [tensor operations](../guide/tensors.md#masks-indexing-and-matrix-products) for indexing, masks and gradients. |
| `gpu_count()`, `capture(step)`, `StepGraph` | The GPUs Ember can use, and a training step recorded once to `replay()`. See [Training on a GPU](#training-on-a-gpu). |
| `data.BatchPipeline`, `gpu.PinnedBuffer`, `gpu.Stream`, `gpu.Event` | [Overlap training uploads](../guide/pipeline.md) using reusable input slots. |
| `data.GroupedStep`, `data.GroupedStepError` | [Upload several mini-batches together](../guide/grouped.md) and read their losses once, still with one update per mini-batch. Needs a GPU. |
| `ember.onnx.export(model, input_shape, path)`, `ember.onnx.load(path)` | [Exchange `Sequential` models](../guide/onnx.md) with other runtimes. Needs `pip install "ember-mojo[onnx]"`. |
| `set_float32_matmul_precision(p)`, `get_float32_matmul_precision()` | `"high"` (or `"medium"`) runs float32 matrix products on the GPU in TF32 on tensor cores. `"highest"`, the default, keeps them in float32. As in PyTorch. |

Rules of the tape:

- `tape.input(array)` uses a float32 C-contiguous array without a copy. Do not change it before
  `reset()`.
- The backward pass frees intermediate values and gradients as soon as nothing needs them. The
  inputs, leaves, parameters and the loss stay readable. Call `retain()` on another value
  before `backward` to read it afterwards.
- After `reset()`, the values of the step can no longer be used.
- Parameter gradients add up over steps until `opt.zero_grad()`.

### Controlling and checking gradients

```python
import ember
import numpy as np

a = np.array([[0.2, 0.3], [0.4, -0.5]], dtype=np.float32)
tape = ember.autograd.Tape()
x = tape.leaf(a)
with ember.no_grad():
    target = x.tanh()
loss = (x.T * target).sum()
loss.backward()
np.testing.assert_allclose(x.grad, np.tanh(a).T, atol=1e-6)

assert ember.autograd.gradcheck(lambda v: (v.T * v).mean(), a)
```

Use `x.detach()` to stop gradients through a single value. To freeze a layer
between steps, call `layer.requires_grad_(False)`. This clears its accumulated
gradients. Call `layer.requires_grad_()` before the next step to unfreeze it.
See [gradient controls](../autograd/design.md#gradient-controls) for the
storage and mutation rules.

**`p.grad` is a copy.** You can write to the array, but the optimizer doesn't see the
change. To change a gradient before `opt.step()`, write to `p.grad_tensor()`, which shares
the parameter's gradient buffer:

```python
p = ember.nn.Parameter(np.ones(3, dtype=np.float32))
opt = ember.optim.SGD([p], lr=0.1)
tape = ember.autograd.Tape()
tape.backward(tape.param(p).sum())
p.grad[:] = 0  # changes only a copy
p.grad_tensor().copy_from(np.array([1, 0, 2], dtype=np.float32))
opt.step()
np.testing.assert_allclose(p.numpy(), [0.9, 1.0, 0.8])
```

The next backward pass can reuse the buffer, so call `grad_tensor()` again after each one.

## Training on a GPU

Create the layers with `device="gpu"` and put the batches in `ember.Tensor`s on the GPU.
The rest of the step stays as above:

```python
model = ember.nn.Sequential(
    ember.nn.Linear(784, 128, device="gpu"),
    ember.nn.ReLU(),
    ember.nn.Linear(128, 10, device="gpu"),
)
opt = ember.optim.Adam(model.parameters(), lr=1e-3)
tape = ember.autograd.Tape()

for images, labels in batches:  # float32 [64, 784] and int labels [64]
    x = ember.Tensor(images, device="gpu")
    y = ember.Tensor(labels, device="gpu")  # integer arrays become int32
    loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    tape.backward(loss)
    opt.step()
    opt.zero_grad()
    print(loss.item())
    tape.reset()
```

- Devices are strings: `"cpu"`, `"gpu"` (the first GPU) or `"gpu:N"`. `"cuda"` works too.
- The weights are drawn on the CPU and copied, so `ember.seed(n)` gives the same model on
  both devices.
- `numpy()`, `item()` and `grad` copy from the GPU and wait for it. `Parameter.assign`,
  `state_dict()` and `load_state_dict()` work on GPU layers.
- `cross_entropy` and `mse` also take NumPy labels and targets. Ember copies them to the
  GPU at each call.
- Layers called on a NumPy array still run on the CPU, with a copy of the GPU weights. An
  `ember.Tensor` is not an array: pass it to `tape.input()`.
- `ember.set_float32_matmul_precision("high")` lets GPU products use tensor
  cores in TF32, as `torch.set_float32_matmul_precision` does. Rounding can affect
  results. The setting also covers the forward pass of convolutions with at least
  256 inputs per output (channels x kernel). A captured step keeps the
  precision it was recorded with.
- `ember.autograd.Tape("bfloat16")` computes the step in bfloat16, as `torch.autocast` does. The
  layers, their gradients and the optimizer stay float32. The tape rounds parameters and
  inputs as they enter it, and products sum in float32. `numpy()`, `item()` and `grad`
  return float32. Matrix products run on bfloat16 tensor cores. See
  [benchmark results](../performance/results.md) for mixed-precision throughput and accuracy.

### Capturing the step

Each GPU kernel launch involves Python and driver work. For small models
that overhead can dominate the step. `ember.capture(step)` calls
`step()` once and records its GPU work instead of running it. `replay()` then runs all of it
with one call, without Python:

```python
x = ember.Tensor.zeros((64, 784), device="gpu")
y = ember.Tensor.zeros((64,), dtype="int32", device="gpu")
loss_out = ember.Tensor.zeros((), device="gpu")

def step():
    opt.zero_grad()
    loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    tape.backward(loss)
    opt.step()
    loss_out.copy_from(loss)  # a copy on the GPU, recorded with the step
    tape.reset()

graph = ember.capture(step)
for images, labels in batches:
    x.copy_from(images)  # new inputs before each replay
    y.copy_from(labels)
    graph.replay()
    print(loss_out.item())
```

Only the GPU work is replayed, not the Python code:

- Inputs and outputs are tensors made before the capture. Fill the inputs with `copy_from`
  before each replay. Copy the loss into an output inside the step.
- Shapes, clipping limits and which parameters get gradients are fixed at capture. A
  last batch of another size needs its own capture, or eager steps.
- All five optimizers read learning rates on each replay. Assign
  `opt.lr = 1e-4` between steps to update all groups, including both slots
  of a captured pipeline. This preserves Adam's running averages.
- Build a scheduler before `ember.capture(step)`. For a per-update schedule,
  call `schedule.step()` after `graph.replay()`, outside `step`. Capture
  consumes no update. Rate changes need no new capture, but loading optimizer
  state invalidates graphs that recorded its step. Recapture both slots.
- The step cannot copy between the host and the GPU: `numpy()`, `item()` and NumPy inputs
  raise an error while it is recorded.
- The graph keeps the memory of the tensors that the step uses. A replay is valid after the
  model, the optimizer and the tape are gone.

See [training results](../performance/results.md) for measured throughput with batch transfers.

### Finish the epoch with a shorter batch

A captured step has a fixed batch size. Write the step as a function of its inputs, replay
it for the full batches, and call the same function directly for a shorter last batch:

```python
def train_step(x, y):
    opt.zero_grad()
    loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    tape.backward(loss)
    opt.step()
    loss_out.copy_from(loss)
    tape.reset()

graph = ember.capture(lambda: train_step(x, y))
for images, labels in batches:
    if len(images) == x.shape[0]:
        x.copy_from(images)
        y.copy_from(labels)
        graph.replay()
    else:
        train_step(ember.Tensor(images, device="gpu"), ember.Tensor(labels, device="gpu"))
```

Both paths update the same weights and optimizer state. The graph stays valid for the next
epoch. The loss is the mean over the shorter batch, so each of its rows counts more.

### Inference on the GPU

Turn off recording with `ember.no_grad()`, and keep the data on the GPU with `tape.input`:

```python
model.eval()
with ember.no_grad():
    scores = model(tape.input(ember.Tensor(images, device="gpu"))).numpy()
tape.reset()
model.train()
```

Ember doesn't turn off recording for you: `model.eval()` only changes how layers behave.
Any batch size works, because this code isn't captured.

## Parameter groups and gradient clipping

In 0.5.2 and later, pass SGD or Adam an ordered collection of groups to
train some parameters at a different rate. Each group inherits the
optimizer rate unless it supplies its own. For example, for a linear
layer with a bias:

```python
layer = ember.nn.Linear(8, 2)
opt = ember.optim.Adam([
    {"params": [layer.weight]},
    {"params": [layer.bias], "lr": 0.002},
], lr=0.001)

# Between steps or replays, adjust only the bias rate.
opt.param_groups[1]["lr"] = 0.0005
```

Each parameter belongs to exactly one group. Group membership stays fixed.
Learning rates must be finite and nonnegative. Assigning to `opt.lr` sets
every rate. Reading it works while all groups have the same rate and raises
`RuntimeError` otherwise. Read `opt.param_groups[i]["lr"]` then.

To halve all rates and keep their ratios, call `opt.scale_lr(0.5)`. Rates of
0.10 and 0.02 become 0.05 and 0.01. The factor must be finite and greater
than 0. The base rates of a scheduler do not change, so `StepLR` continues
from the scaled rates, and `LambdaLR` replaces them at its next step.

Adam groups also accept `betas`, `eps`, `weight_decay` and
`decoupled_weight_decay`, with the names and meanings of
`torch.optim.Adam`. Missing keys take the optimizer's arguments. Assign
`lr`, `betas`, `eps` or `weight_decay` through `opt.param_groups[i]`
between steps or replays. `decoupled_weight_decay=True` gives the update
of `torch.optim.AdamW`. It can change until the first step and is fixed
after it.

`ember.optim.AdamW` is Adam with `decoupled_weight_decay=True` and a
default `weight_decay` of 0.01, as `torch.optim.AdamW`. Like torch's, its
constructor has no `decoupled_weight_decay` argument, a group can still
set `"decoupled_weight_decay": False`, and loading a state or a checkpoint
sets `decoupled_weight_decay` to `True` in every group. States and
checkpoints name its kind Adam, so Adam and AdamW load each other's; Adam
keeps the flags it loads.

On every device, Adam rounds as torch does on the CPU, with its scalars
computed in double from the settings as given. Three exceptions: Ember's
float32 square root is correctly rounded, while torch's CPU one is
sometimes one float32 step off. Ember's `beta**step` is correctly
rounded, while torch's, from the C library's `pow`, is one double step
off in rare cases. Only a power within a factor of 1 + 2**-1993 of a
rounding midpoint could round otherwise: Ember tries 2048-bit bounds,
then rounds down, one double step low, the same way on every device. No
such power is known. Ember's square root of the second bias correction
`1 - beta2**step` is correctly rounded, while torch takes the C
library's `pow(x, 0.5)`, so a float32 update can differ by one float32
step in rare cases. With `lr=1`, `betas=(0.0, 5.960464399823451e-08)` and
a gradient of 0.75, the first step takes a parameter of 0 to -1.0 in
Ember and to -1.0000001192092896 in torch. The CPU and the GPU give the
same bits. The agreement ends after 16,777,216 (2**24) steps of a
parameter: torch's default step counter is a float32, which stops
counting there, so its bias corrections stay at that step. Ember counts
on exactly, but a state loads only with step counts below 2**53, so a
parameter that reaches 2**53 steps gives a state that cannot be loaded.

Adam raises `ValueError` as soon as it gets settings whose step size
`lr / (1 - beta1)` or decoupled factor `1 - lr * weight_decay` would not
be finite in float32. Torch raises at the step instead, and lets the
decay factor become `-inf`. Ember accepts a step size that rounds to the
largest float32, below 2**128 - 2**103, while torch raises for any step
size above the largest float32, 3.4028234663852886e38.

```python
opt = ember.optim.Adam([
    {"params": [layer.weight], "weight_decay": 0.01},
    {"params": [layer.bias]},
], lr=0.001, decoupled_weight_decay=True)
opt.param_groups[0]["betas"] = (0.9, 0.99)
```

SGD groups accept `momentum`, `dampening`, `weight_decay` and `nesterov`,
as in `torch.optim.SGD`. A group's `nesterov`, and whether its momentum is
0, can change until the first step and are fixed after it. Every group
with `nesterov` needs a momentum and zero dampening.

```python
opt = ember.optim.SGD([
    {"params": [layer.weight], "weight_decay": 1e-4},
    {"params": [layer.bias]},
], lr=0.1, momentum=0.9, nesterov=True)
opt.param_groups[0]["momentum"] = 0.95
```

RMSprop groups accept `alpha`, `eps`, `weight_decay`, `momentum` and
`centered`, with the defaults of `torch.optim.RMSprop`. A group's
`centered`, and whether its momentum is 0, can change until the first
step and are fixed after it.

```python
opt = ember.optim.RMSprop([
    {"params": [layer.weight], "centered": True, "momentum": 0.9},
    {"params": [layer.bias]},
], lr=0.01)
opt.param_groups[1]["alpha"] = 0.9
```

On every device, RMSprop rounds as torch does on the CPU. Results differ
from torch on CUDA by a few hundred ulps. A centered group can produce NaN
when the squared mean cancels the squared average, exactly where torch on
the CPU does.

Adagrad groups accept `lr_decay`, `weight_decay`, `eps` and
`initial_accumulator_value`, with the defaults of `torch.optim.Adagrad`.
Step t of a parameter uses the rate `lr / (1 + (t - 1) * lr_decay)`,
computed in double from these floats as torch computes it. Each group's
`initial_accumulator_value` fills the sums of its own parameters; torch
fills every sum with the optimizer's value and ignores the groups'. It can
change until the first step and is fixed after it.

```python
opt = ember.optim.Adagrad([
    {"params": [layer.weight], "lr_decay": 1e-4},
    {"params": [layer.bias], "initial_accumulator_value": 0.1},
], lr=0.01)
opt.param_groups[0]["eps"] = 1e-8
```

On every device, Adagrad rounds as torch does on the CPU, with a
correctly rounded square root. Its results equal those of torch's
default CUDA implementation bit for bit. An explicit `foreach=False`
rounds differently: from 0 with a gradient of 0.1 and the default
settings, Ember and torch's default give -0.010000000707805157, and
`foreach=False` gives -0.009999999776482582. torch's float32 square root on the CPU is sometimes one float32 step
off, so parameters can differ from torch's on the CPU in the last bits.
The bitwise agreement also ends after 16,777,216 (2**24) steps of a
parameter: torch's default step counter is a float32, which stops
counting there, so its `lr_decay` rate stays at that step. Ember counts
on exactly, up to 2**53, and keeps lowering the rate.

`opt.state_dict()` writes [format version 3](../guide/save-load.md#optimizer-state-format),
with the settings of each group, the `step` of each parameter, the
`exp_avg` and `exp_avg_sq` of each Adam parameter, the
`momentum_buffer` of each SGD parameter in a group with momentum, and the
`square_avg` of each RMSprop parameter with the `momentum_buffer` and
`grad_avg` its group needs, and the `sum` of each Adagrad parameter.
`load_state_dict` and `ember.checkpoint.load` also accept 0.5.2 SGD and
Adam states.
Those record only the learning rate and Adam's betas and epsilon, so the
groups keep their other settings, and SGD momentum starts fresh.

To bound the global L2 norm, call
`norm = ember.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`
after backward and before `opt.step()`. The scalar tensor holds the original
norm on the model's device. Use `norm.item()` outside capture if needed.
To clamp individual values instead, call
`ember.nn.utils.clip_grad_value_(model.parameters(), 0.5)`.
See [clipping semantics](../guide/training.md#parameter-groups-and-gradient-clipping).

## Your own formulas

The tape has few operations from Python: a `Value` adds and multiplies, and there are
the [activations](../guide/activations.md) of `nn.functional`. Another activation or
loss term written with NumPy runs one loop, and makes one temporary array, for each
operation, and it has no gradient.

`ember.compile` turns a Python function into one loop, or one GPU kernel, with its
derivative:

```python
import numpy as np
import ember

@ember.compile
def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))

@ember.compile
def huber(prediction, target, delta=1.0):
    d = abs(prediction - target)
    return np.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))

y = gelu(array)                               # a float32 array
loss = huber(model(tape.input(x)), targets, 0.5).mean()   # on the tape
tape.backward(loss)
```

- On arrays the function returns a new float32 array, or writes into `out=`, which may
  be one of the inputs. On Values it records one operation on the tape, on the device of
  the Values, and returns a Value. An array beside a Value joins the tape as an input, a
  `Parameter` as a parameter.
- The derivative comes from the formula. `compile` works it out for each input, and the
  backward pass runs a loop or kernel for each input that needs a gradient. It can
  write directly into a parameter's gradient buffer. With seven arguments, adding to
  an existing gradient takes a separate pass because the arguments and the output
  gradient fill all eight input slots.
- A formula can contain `+ - * / **`, comparisons, `&`, `|` and `~` between
  conditions, `abs`, NumPy's `exp`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `tanh`,
  `maximum`, `minimum`, `where`, `clip`, `square` and `sign`, and `ember.relu`,
  `ember.sigmoid` and `ember.tanh`. Return one expression to use the formula on a tape.
- A single-result formula takes arrays or Values of one shape and numbers,
  at most seven together. A number, such as `delta` above, is a value of the loop: it can
  change at every call. A string, a bool or `None` selects a formula: each value compiles
  its own.
- The function runs once, with placeholders instead of data. Python's `if` cannot
  branch on the elements (use `np.where`), and a variable from outside the function is
  fixed at the value it had at the first call.
- The first call compiles a formula. A bfloat16 tape compiles its own form.
  Later processes reuse the cache in `~/.cache/ember-mojo/compiled` or `EMBER_COMPILE_CACHE`.
  A new version of the package compiles the formulas again. A process that sees no GPU keeps
  its own copies. Set `EMBER_COMPILE_CACHE` per machine if machines share a home directory.
- `fn.source(*args)` returns the Mojo code that a call compiles.

See [fused formulas](../experiments/fused.md) for the benchmark workloads.

How it works: `compile` calls the function once with objects that record each operation
instead of computing it. From that expression `compile` writes a Mojo module with the
formula and its derivatives as [`map`](../guide/tensors.md#a-formula-in-one-pass) formulas.
It builds the module with the Mojo compiler that the package depends on, and loads it as a
second extension module. That module records on the tape of the main extension through the
tape's address, and it launches through the same GPU context. Thus a
[captured step](#capturing-the-step) records a compiled formula as any other operation.

Both modules are built from the same Mojo sources. The cache key contains a hash of them.

### Update a parameter and its state together

This section requires Ember 0.5.1 or later.

Return a tuple of two to four expressions to compute all the results in one
pass. Each element sees the original values of every input. For example,
momentum updates the velocity and uses the new velocity to update the weight.

```python
import numpy as np
import ember

@ember.compile
def momentum(weight, velocity, gradient, lr):
    v = 0.9 * velocity + gradient
    return weight - lr * v, v

device = "cpu"  # or "gpu"
p = ember.nn.Parameter(np.array([1.0, 2.0], dtype=np.float32), device=device)
velocity = ember.Tensor.zeros(p.shape, device=device)
tape = ember.autograd.Tape()
w = tape.param(p)
tape.backward((w * w).sum())
g = p.grad_tensor()
if g is not None:
    momentum(p, velocity, g, 0.1, out=(p, velocity))

np.testing.assert_allclose(p.numpy(), [0.8, 1.6])
np.testing.assert_allclose(velocity.numpy(), [2.0, 4.0])
```

`p.grad_tensor()` returns a writable float32 view on the same device, even
after mixed-precision training. It returns `None` if no gradient is present.
The view keeps the memory alive, but the next backward pass can overwrite
or accumulate into it. Clear gradients between steps with the optimizer's
`zero_grad()` and obtain a fresh view after backward. Use `p.grad` for a NumPy
snapshot.

- Pass up to 12 inputs including numbers. All tensor inputs must have the
  same shape. Tuple formulas have no backward rule. Run updates after
  backward, outside the tape.
- For resident data, use contiguous float32 `Tensor` or `Parameter` objects
  on one device. Pass the first tensor arguments in order as `out=`, one per
  result. Output buffers must be disjoint from one another and from the
  remaining inputs. The call returns the supplied tuple.
- With NumPy inputs, omit `out=` for fresh float32 arrays or supply a tuple
  of writable, contiguous float32 arrays. Keep NumPy and resident inputs in
  separate calls. Neither form broadcasts arrays.
- Before [GPU capture](#capturing-the-step), warm up the formula on scratch
  buffers. Replays use the same storage and scalar learning rate. Recapture
  after changing a scalar or replacing any of the buffers.

See the [Mojo version](../guide/tensors.md#a-formula-with-several-results)
for the equivalent `map_` update.

## The first import compiles the kernel

The package contains the Mojo source of Ember, not compiled code. The first
`import ember` compiles it for the CPU of your machine, and for its GPU if Mojo finds one.
The compiled file goes into a cache, so later imports are fast. A new version of the package
compiles again.

If Mojo finds no GPU at the first import, for example in `docker build` or in a container started
without the GPU, that file runs on the CPU only. Mojo looks for the GPU with NVIDIA's management
library, `libnvidia-ml.so.1`, so a container needs that library too. The first later import that sees an
NVIDIA GPU compiles it once more. Processes that are already running stay on the CPU. If Ember
cannot replace the file, it warns and names it. A container starts from its image each time, so
import Ember with the GPU visible once and save the image, or every new container compiles again.

This method has two advantages:

- The kernel uses the vector instructions of your CPU, for example AVX-512 or NEON.
- One wheel works on all platforms that Mojo supports.

The disadvantage is the size: the `mojo` and `max` packages that contain the compiler need
about 1 GB.

## Copies

The functions read the NumPy arrays in place. They make a copy of an input only when it is
not C-contiguous or does not have the result dtype. The result is a new array, unless
`out=` names one.

## Speed

See the [results index](../performance/results.md) for training comparisons.

### Run a whole CPU training loop on a runtime thread

If your model has its own `forward`, try passing the entire loop to
`ember.run`. This pays for one hand-off across all the steps, including the
loss and optimizer. For example, given a model, optimizer and batches:

```python
def train(batches):
    tape = ember.autograd.Tape()
    for x, y in batches:
        opt.zero_grad()
        loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        opt.step()
        tape.reset()
    return model

trained = ember.run(train, batches)
```

The caller waits and gets the return value or exception. Keep calls that
require the main Python thread, such as installing signal handlers, outside
`train`. Other Python threads can still use Ember, but their CPU kernels run
serially while the loop owns the worker pool. A nested or concurrent
`ember.run` calls its function directly.

On the worker, a compiled formula that reads five or more arrays can split
the loop across cores from 65,536 elements. For example, a normalization
can read the input, mean, variance, scale and bias in one pass. Calling
the same formula directly keeps the usual threshold of 262,144 elements.

Measure the whole loop with and without the wrapper. Small models often have
too little parallel work to benefit. For GPU training, see [capturing the
step](#capturing-the-step).

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon.
- Python 3.10 to 3.14.
- For the GPU: a GPU that Mojo supports, with its driver. We have tested an NVIDIA RTX 5060 Ti
  (Linux under WSL 2) and an A100-SXM4-80GB (Linux).
