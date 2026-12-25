# Training a network

This page builds a 784-128-10 multilayer perceptron and trains it with SGD. The code comes
from [`examples/training.mojo`](https://github.com/embergrad/ember/blob/master/examples/training.mojo).
The version that trains on real data is
[`experiments/mnist/train.mojo`](https://github.com/embergrad/ember/blob/master/experiments/mnist/train.mojo).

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
`parameters()` collects their parameters. `dtype` is the type of the parameters, and the
inferred `d` is the type of the tape, so the same model also trains
[in bfloat16](#in-bfloat16). `fc1(tape, x)` records the layer on the tape. For evaluation
without a tape, `fc1.forward(batch)` takes and returns tensors.

For a plain stack of layers, `Sequential` saves the struct. It holds the layers of `ember.nn`:
`Linear`, `Conv2d`, `MaxPool2d`, `Flatten` and the [activations](activations.md) `ReLU`,
`GELU`, `SiLU`, `LeakyReLU`, `ELU`, `Softplus`, `Sigmoid` and `Tanh`.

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

## Choose a loss

`F.cross_entropy` takes raw scores and one class index per row. In Ember 0.5.5 or later it
can also ignore padding, weight the classes, smooth the labels and return one loss per row.
See [Losses](losses.md) for examples and the differences from PyTorch.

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
`opt.lr` is checked by the next optimizer step, scheduler step or
`state_dict()`; `set_lr` and `set_group_lr` check it at once.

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
(float32 for a float32 or 16-bit model). To supply a rate such as 0.1
without rounding it to float32 first, use `set_group_lr_exact` below.

Norm clipping computes one L2 norm across the supplied gradients, then
multiplies them by `min(1, max_norm / (norm + 1e-6))`. The returned scalar
tensor stays on the same device. Alternatively, `clip_grad_value_(params, 0.5)`
clamps each gradient element to `[-0.5, 0.5]`. Both operations skip frozen
parameters and missing gradients. Pass distinct parameters on one device
and a finite nonnegative limit.

## Learning-rate schedulers

In Ember 0.5.4, build a scheduler after setting up the optimizer's groups
and before the first update. **Update the parameters first, then advance
the scheduler.** Construction sets the rate for update 1. Each call to
the scheduler prepares the rate for the next update.

For example, halve the rate every three updates. Updates 1 to 3 use 0.1,
updates 4 to 6 use 0.05 and update 7 uses 0.025.

=== "Mojo"

    ```mojo
    from ember.optim import SGD, StepLR

    var opt = SGD[F32](model.parameters(), lr=0.1)
    opt.set_group_lr_exact(0, 0.1)
    var schedule = StepLR(opt, step_size=3, gamma=0.5)

    # For each batch, after tape.backward(loss):
    opt.step()
    schedule.step(opt)
    ```

    Pass the original optimizer to `step`. A different optimizer with
    identical groups raises an error. If you use `train_step` above, it
    already calls `opt.step()`. Call `schedule.step(opt)` after it returns.

=== "Python"

    ```python
    from ember.optim import SGD
    from ember.optim.lr_scheduler import StepLR

    opt = SGD(model.parameters(), lr=0.1)
    schedule = StepLR(opt, step_size=3, gamma=0.5)

    # For each batch, after tape.backward(loss):
    opt.step()
    schedule.step()
    ```

    The scheduler keeps the optimizer you passed to its constructor.

`last_epoch` starts at zero. A tick is one call to the scheduler, so its
unit depends on where you make the call. To halve the rate every three
**epochs**, move the scheduler call outside the batch loop. For a schedule
per update, skip accumulation microbatches and skipped updates. Ember
doesn't wrap `opt.step()` or warn if you call the two in the wrong order.

### Choose a schedule

Each name below is also the class name in `torch.optim.lr_scheduler`
(PyTorch 2.15.0). Import it from `ember.optim` in Mojo or
`ember.optim.lr_scheduler` in Python. The links give both signatures.

| Scheduler | When to use it |
| --- | --- |
| [`StepLR`](../reference/optim/steplr.md) | Multiply the current rates by `gamma` every `step_size` ticks. |
| [`MultiStepLR`](../reference/optim/multisteplr.md) | Decay at chosen `milestones`. With `[0, 4, 4]`, apply `gamma` at construction and `gamma**2` at tick 4. |
| [`ExponentialLR`](../reference/optim/exponentiallr.md) | Multiply the current rates by `gamma` on every tick after construction. |
| [`LinearLR`](../reference/optim/linearlr.md) | Start at `start_factor` times the rate, reach `end_factor` over `total_iters` ticks, then hold. |
| [`CosineAnnealingLR`](../reference/optim/cosineannealinglr.md) | Follow a cosine to `eta_min` at `T_max`. The next tick raises the rate again. |
| [`CosineAnnealingWarmRestarts`](../reference/optim/cosineannealingwarmrestarts.md) | Restart from the base rates after `T_0` ticks. Multiply the cycle length by `T_mult` at each restart. |
| [`LambdaLR`](../reference/optim/lambdalr.md) | Multiply the base rates by a function of the tick, starting at zero. Supply one host function or one per group. |
| [`ReduceLROnPlateau`](../reference/optim/reducelronplateau.md) | Lower rates when a validation metric stops improving. |
| [`SequentialLR`](../reference/optim/sequentiallr.md) | Switch between schedules at milestones, for example from warm-up to cosine. |
| [`OneCycleLR`](../reference/optim/onecyclelr.md) | Raise then lower rates over a fixed number of updates, cycling momentum in the opposite direction by default. |

Only warm restarts take an explicit epoch. For example, `schedule.step(2.5)`
in Python or `schedule.step(opt, 2.5)` in Mojo jumps to the middle of the
third epoch. `last_epoch` reads 2 and the next ordinary tick advances the
position by one, keeping the fraction. Ember omits PyTorch's deprecated
`step(epoch)` on the other classes. To resume, [restore scheduler state](save-load.md#resume-a-schedule)
instead of passing `last_epoch` to a constructor.

### Warm up, then follow a cosine

Build fresh children on the same optimizer and step **only the sequence**.
It resets the groups to their shared base rates and starts the active
child at tick zero. Give one sorted, nonnegative milestone per switch.
If several fall on the same tick, the last switch wins, even at zero.

=== "Mojo"

    ```mojo
    from ember.optim import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

    var children = List[LRScheduler]()
    children.append(LRScheduler(LinearLR(opt, start_factor=0.25, total_iters=3)))
    children.append(LRScheduler(CosineAnnealingLR(opt, T_max=4)))
    var schedule = SequentialLR(opt, children^, [3])
    ```

=== "Python"

    ```python
    from ember.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    warmup = LinearLR(opt, start_factor=0.25, total_iters=3)
    cosine = CosineAnnealingLR(opt, T_max=4)
    schedule = SequentialLR(opt, [warmup, cosine], milestones=[3])
    ```

With a base rate of 0.1 and one tick per update, the first three updates
use 0.025, 0.05 and 0.075. After update 3, the sequence switches to cosine
at its local tick zero. Update 4 uses 0.1, update 8 uses the minimum of
zero and update 9 has a positive rate again. A sequence cannot contain
another sequence, `ReduceLROnPlateau` or `OneCycleLR`.

### Step after validation

For a loss, use `ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)`.
After each validation pass, call `schedule.step(loss)` in Python or
`schedule.step(opt, loss)` in Mojo with a **host number**. For losses
0.4, 0.41, 0.42, the first sets the best value, the second uses up the
patience and the third halves the rate. Use `mode="max"` for accuracy.

An improvement must beat the threshold. NaN counts as a bad result.
During `cooldown` only improvements count. `min_lr` sets a shared floor
or one per group, and the decrease must exceed `eps`.

### Run one cycle per training run

For 100 updates, use `OneCycleLR(opt, max_lr=0.1, total_steps=100)`
in Python or `OneCycleLR(opt, max_lr=Float64(0.1), total_steps=100)` in
Mojo. Alternatively, give `epochs` and `steps_per_epoch`. Count actual
optimizer updates and advance once after each. With the defaults, the
initial rate is the peak divided by 25 and the minimum is the initial
rate divided by 10,000. Use a list of peaks for different groups.

Construct the cycle before the first step or capture so SGD and RMSprop
can allocate momentum buffers. Their momentum cannot switch between zero
and nonzero later. Adam and AdamW cycle `beta1` and keep `beta2` fixed.
For Adagrad, set `cycle_momentum=False`.

Ember rejects zero-width phases and `pct_start=1.0`. The 100 updates use
indices 0 to 99. Call `step` after update 100 too. If PyTorch's extrapolation
would give invalid settings, such as a negative rate with linear decay,
Ember counts the call and keeps the last valid settings for **all** groups.
A further call raises an error.

### Read and change group rates

`schedule.get_last_lr()` returns a copy of the last rates the scheduler
set, in group order. It never advances the schedule or calls a `LambdaLR`
function. To log the rate actually used, read the optimizer **before**
the update, especially if you edit rates by hand.

- In Python, `opt.param_groups[1]["lr"] = 0.02` changes just the second
  group. Assigning `opt.lr` changes all groups. Reading it raises
  `RuntimeError` if the groups have different rates. `opt.scale_lr(0.5)`
  halves every rate and keeps the ratios.
- In Mojo, use `opt.group_lr_exact(1)` and `opt.set_group_lr_exact(1, 0.02)`.
  The `opt.lr` field mirrors only the first group.
- In Mojo, `opt.scale_lr(0.5)` halves the current rate of every group and keeps
  their ratios. Rates of 0.10 and 0.02 become 0.05 and 0.01. The factor must be
  finite and greater than 0. If one group's new rate is invalid, no rate changes.

`scale_lr` does not change the base rates of a scheduler. `StepLR` decays the
scaled rates. `LambdaLR` and other schedules that compute each rate from the base
replace them at the next tick.

`StepLR` applies its next decay to the edited rate. In contrast,
`LambdaLR(opt, lambda t: 1 / (1 + t))` in Python computes each new rate
from the original base. Return a host multiplier and leave the optimizer
unchanged inside the callback. Group membership stays fixed and all
rates must be finite and nonnegative.

Schedulers compute rates in Float64 on the host, following PyTorch 2.15.0's
order of operations. Compare rate bits on the same host: system math
libraries can round powers, cosines and logarithms differently. Python
keeps the input float. In Mojo, `SGD[F32](..., lr=0.1)` and `RMSprop[F32]`
round to Float32 first. For Python's starting bits, call
`set_group_lr_exact` for each group **before** constructing the scheduler,
as in the first example. Use it also for edits too small to change a
Float32 value.

## Share a value between branches

When two branches use the same value, their gradients add. Call `detach` to
stop the gradient of one branch. The other branch still sends back its full
gradient, and the loss does not change. The code comes from
[`examples/branches.py`](https://github.com/embergrad/ember/blob/master/examples/branches.py)
and [`examples/branches.mojo`](https://github.com/embergrad/ember/blob/master/examples/branches.mojo).

=== "Python"

    ```python
    --8<-- "examples/branches.py:scalar"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/branches.mojo:detach"
    ```

    The Mojo example continues with the same loss, `2 * first - 5 * second`.

With `p = 2` and an input of 3, the shared value is 6 and the loss is -18:

| Gradient flows through | Gradient of `p` |
| --- | --- |
| Both branches | 6 - 15 = -9 |
| The first only | 6 |
| The second only | -15 |

As in PyTorch, the detached value shares its data with the original. Do not
overwrite either one before `backward`.

A common use is a second head that observes a network without changing how
its shared layers learn. Here `probe` trains on the output of the encoder,
but only the loss of `head` reaches the encoder:

```python
--8<-- "examples/branches.py:model"
```

Remove `.detach()` to train the encoder on the sum of both gradients. To stop
a whole layer from learning instead, freeze its parameters with
[`requires_grad_(False)`](../autograd/design.md#gradient-controls).

## On the GPU

Create the layers on the GPU and move each batch there. Everything else stays the same:
[`examples/training_gpu.mojo`](https://github.com/embergrad/ember/blob/master/examples/training_gpu.mojo)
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
  at capture. All five optimizers read group rates from device memory on
  replay. Update rates between replays with `set_lr` or `set_group_lr`. A
  direct write to `opt.lr` takes effect at the next eager step or scheduler
  tick, not on replay alone.
  RMSprop reads its other numeric settings there too, so `set_group` can
  change `alpha`, `eps`, `weight_decay` and a nonzero `momentum` between
  replays. `centered`, and whether momentum is 0, are fixed at capture.
  Adagrad likewise reads `lr`, `lr_decay`, `weight_decay` and `eps` on
  replay, and counts each parameter's steps on the GPU.
- The step cannot copy to or from the host: `to()`, `cpu()` and `item()` raise an error while
  it records.
- The graph keeps the memory of the tensors that the step uses. A replay is valid after the
  model, the optimizer and the tape are gone.

Build the scheduler before capture and advance it **outside capture**.
For a per-update schedule, call `graph.replay()` instead of `opt.step()`,
then `schedule.step(opt)` on the same stream. Recording the graph consumes
no tick. A rate change needs no recapture. Restoring the optimizer does:
graphs that recorded its step reject replay after a restore.

If queuing a GPU settings write fails, the optimizer blocks steps,
snapshots and replay. The recovery call depends on which write failed:

- During a scheduler tick, call `schedule.recover(opt)` in Mojo or
  `schedule.recover()` in Python to finish the tick without repeating it.
- During a manual rate change or scheduler construction, call `opt.recover()`.
  After a failed constructor, recovery applies the tick-zero rates without
  creating a scheduler. Reset the original rates or restore the optimizer
  before constructing the scheduler again.

If a later wait or readback reports a device error, restore **every
optimizer on that GPU** and recapture their graphs.

See [step capture](../performance/gpu-training.md#step-capture) for implementation details
and [training results](../performance/results.md) for throughput and accuracy.

### In bfloat16

A `Tape[DType.bfloat16]` computes the step in bfloat16 while the model and the optimizer stay
float32, as `torch.autocast` does. Call the same float32 model and cast the input:

```mojo
var tape = Tape[DType.bfloat16]()
var x = tape.input(batch.cast[DType.bfloat16]())
var logits = model(tape, x)  # the MLP from above, unchanged
var loss = F.cross_entropy(tape, logits, labels)
tape.backward(loss)  # writes float32 gradients into the parameters of the model
opt.step()  # an SGD[DType.float32] or Adam[DType.float32]
```

The layers of `ember.nn` run on a tape of their own type, and float32 layers also run on a
bfloat16 tape. For any other pair, a layer or a `Sequential` raises an error before it records
an operation. If your module holds a float32 `Parameter` itself, add it with
`tape.param_cast(ParamRef(self.weight))`, which works on both tapes.

In Python, pass the dtype to the tape.
This step trains the two heads from [Share a value between branches](#share-a-value-between-branches):

```python
--8<-- "examples/branches.py:train"
```

`detach` works the same way on a bfloat16 tape. In Mojo, copy the loss to a
float32 output with a cast:

```mojo
--8<-- "examples/branches.mojo:mixed"
```

The branches compute in bfloat16, so their gradients round before they reach
the float32 parameter. Losses and weights therefore differ slightly from a
float32 run. Unlike `torch.autocast`, which picks a dtype for each operation,
Ember casts values as they enter the tape.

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
