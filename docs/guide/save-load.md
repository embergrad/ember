# Save and load a model

An Ember Python module can save its parameters and persistent buffers
as NumPy arrays. Build the same architecture before restoring them.

## Save

```python
import numpy as np
import ember

def build(device="cpu"):
    return ember.nn.Sequential(
        ember.nn.Conv2d(1, 8, 3, padding=1, device=device),
        ember.nn.ReLU(),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(8 * 14 * 14, 10, device=device),
    )

model = build()
# ... train the model ...
np.savez("model.npz", **model.state_dict(named=True))
```

The returned arrays are independent host copies. Each parameter uses
its attribute path, with numeric components for `Sequential` positions.

```python
{k: v.shape for k, v in model.state_dict(named=True).items()}
# {'0.weight': (8, 1, 3, 3), '0.bias': (8,), '4.weight': (10, 1568), '4.bias': (1, 10)}
```

For compatibility `state_dict()` keeps the positional keys `p0`, `p1`, …
in `parameters()` order and prefixes buffer paths with `buffer.`.
For new model files use `named=True` to detect renamed layers on load.

## Load

```python
model = build()  # the same layers in the same order
with np.load("model.npz", allow_pickle=False) as arrays:
    model.load_state_dict(arrays, named=True)
```

Ember checks the complete set of keys, shapes and dtypes before writing
any values. Matching names do not verify what a custom forward pass does.
With no `named` argument, loading tries positional keys first, then
attribute paths. Pass `named=True` explicitly when parameter attributes
themselves are named `p0`, `p1`, etc.

## Buffers and mode

```python
model.register_buffer("updates", ember.Tensor([0], dtype="int64"))
model.register_buffer("scratch", ember.Tensor.zeros((4,)), persistent=False)
print(list(dict(model.named_parameters())))  # 0.weight, 0.bias, 4.weight, 4.bias
print(list(dict(model.named_buffers())))     # updates, scratch
model.eval()
assert not model.training and not model[0].training
model.train()
```

Buffers move with their module. The optimizer only sees parameters.
Only persistent buffers belong in model files. Register the same
persistent buffers before loading. Traversal follows attribute insertion
order, descends through lists, tuples and dictionaries, and keeps the
first path to each shared object. Recreate shared references in the
destination model. `train()` and `eval()` set `training` recursively for
custom layers. Use `ember.no_grad()` separately to turn off recording.

## On the GPU

`state_dict()` copies the parameters of a GPU model to the host, and `load_state_dict` copies
arrays to the GPU. Thus one file works for both devices:

```python
gpu_model = build().to("gpu", dtype="float32")
with np.load("model.npz", allow_pickle=False) as arrays:
    gpu_model.load_state_dict(arrays, named=True)
```

Move the module before building an optimizer, using a tape or capturing
a graph. The Python objects keep their identities but the native storage
changes. Active optimizers or outstanding gradients prevent parameter
movement. Python parameters use float32 master weights. Mixed precision
uses `ember.autograd.Tape("bfloat16")`. Integer and boolean buffers keep
their dtypes across moves.

## One parameter

`numpy()` and `assign` do the same for one parameter:

```python
w = model[0].weight.numpy()  # a copy
model[0].weight.assign(w * 0.5)  # the same shape, or a ValueError
```

Model arrays alone omit optimizer history, training mode and random
state. Ember does not read PyTorch checkpoint files. To exchange a model
with other tools, use [ONNX](onnx.md).

## Resume Python training

Save after completing an update and finishing queued device work. The
step is a caller-provided count of completed updates. Adam stores its own
internal counter separately. Build the same model on the desired device
before constructing the new optimizer.

```python
model = build()
opt = ember.optim.Adam(model.parameters(), lr=0.001)
# ... finish 50 updates ...
ember.checkpoint.save("run.npz", model, opt, step=50)

restored = build()
new_opt = ember.optim.Adam(restored.parameters(), lr=0.001)
completed = ember.checkpoint.load("run.npz", restored, new_opt)
assert completed == 50
```

The archive holds named weights, persistent buffers, per-module training
flags, parameter trainability, SGD, Adam, RMSprop or Adagrad state and
Ember's host RNG.
The loader checks the format, RNG algorithm, ordered module paths and
qualified class names, parameter order, array shapes and dtypes before
applying the state. Keep custom classes at stable import paths across
processes. Moving a class from `__main__` to an importable module changes
its identity. Recreate other constructor choices, such as strides, yourself.
The file contains numeric arrays only and loads with pickling disabled.
Use archives from trusted runs. Validation does not authenticate a file.

With parameter groups (0.5.2 onward), reconstruct the same ordered groups
before loading. The optimizer restores the settings of each group and
rejects changes to group sizes. The [optimizer state format](#optimizer-state-format)
lists the entries.

Restart with a new tape and recapture any GPU graphs, including both
pipeline slots. Resume at the next batch. Save your data cursor,
augmentation and sampler RNGs, Python and NumPy generators and other
application state separately. Pass a learning-rate scheduler to
[save it in the same file](#resume-a-schedule). Gradients, pending transfers
and transient buffers are outside this format.

`ember.get_rng_state()` returns a copy of the 11 unsigned 32-bit Philox
words. Pass it to `ember.set_rng_state(state)` to repeat subsequent draws
from `rand`, `randn` and layer initialization. These operations share
Mojo's process-wide stream. Avoid concurrent draws while saving or
restoring. See the [toolchain dependency](../mojo-limitations.md#random-state).

Legacy positional model archives with duplicate entries for a tied
parameter still load when all copies agree byte for byte.

## Evaluate a checkpoint

Pass only the model to load its weights. **You need neither the optimizer nor the
scheduler**, even if the file contains them:

```python
model = build()
completed = ember.checkpoint.load("run.npz", model)
model.eval()
```

This restores the weights and persistent buffers. Training modes, frozen parameters and
Ember's random state stay as they are. To continue training, pass the optimizer too.

## Resume a schedule

Pass the [scheduler](training.md#learning-rate-schedulers) to
`ember.checkpoint.save` and `load` to keep it **in the same file** as the
model and optimizer. Save after the update and any scheduler call due at that
point. `step` counts completed updates: after two epochs of 25 updates each
it is 50, even if `schedule.last_epoch` is only 2.

The code below comes from
[`examples/resume.py`](https://github.com/embergrad/ember/blob/master/examples/resume.py).
It calls the scheduler after each update. Updates 1 to 4 use the rates 0.1
and 0.02, and updates 5 to 8 use 0.05 and 0.01. Build the model, the
optimizer groups and the scheduler in one function, so that a new process
repeats the same setup:

```python
--8<-- "examples/resume.py:build"
```

Save between updates:

```python
--8<-- "examples/resume.py:save"
```

Each save replaces its file only when the new one is complete, so a crash
during a save leaves an earlier file intact. Give each save a new name and
keep the previous one too: a power failure can still damage the newest.

In the new process, build all three objects **before loading**. Constructors
such as `OneCycleLR` set rates and momentum. Loading replaces those initial
settings with the ones used at the save point.

```python
--8<-- "examples/resume.py:load"
```

Resume **without another scheduler call**. The saved schedule already
contains the last one:

| Saved after | Rates of the next update | When the rates change |
| --- | --- | --- |
| Update 3 | 0.1 and 0.02 | After update 4, in the resumed run |
| Update 4 and its scheduler call | 0.05 and 0.01 | Already done, and saved in the file |

Capture GPU graphs **after loading**. A graph that recorded the optimizer
step before a restore raises an error on replay. An ordinary rate change
needs no new capture.

```python
--8<-- "examples/resume.py:train"
```

The example resumes from both saves in a new process, on the CPU and with a
captured GPU step. It compares the rates and losses of the remaining
updates, the final weights, momentum buffers, scheduler state and random
state with a run that never stopped. They must match bit for bit. Expect
this only on the same device with the same versions and settings.

The checkpoint restores Ember's random stream, so `ember.randn` continues
where it stopped. Restore these parts yourself:

- The position in your data. In the example, `completed` selects the batch.
- The generators of NumPy, Python and other libraries.
- `LambdaLR` functions and any state they use.

**Ember cannot tell whether a `LambdaLR` function changed.** The file does not
contain the functions. A run resumed with a different function loads without
an error and follows the new function from the next scheduler call.

Loading checks the step, optimizer kind, ordered group sizes, rates, momentum
and schedule configuration, including the children of `SequentialLR`. It
raises a `ValueError` for a mismatch or a damaged file. This happens **before
anything changes**: the model, optimizer, scheduler and random state stay as
they were. The checks cannot tell two runs with identical configurations
apart. If you pass the optimizer, loading also raises a `ValueError` if the
file has a scheduler and you pass none, or the reverse. Otherwise training
could continue with the wrong rates. With `SequentialLR`, pass the sequence: both calls
refuse one of its children. Ember 0.5.7 and earlier cannot read a file that
contains a scheduler. Files saved without one keep their layout.

### Load a separate scheduler file

Ember 0.5.7 and earlier saved the scheduler in its own file. These pairs still
load. Restore the checkpoint without `scheduler=` and then the schedule, with
the step that `load` returned:

```python
model, opt, schedule = build(device)
completed = ember.checkpoint.load("update-3.npz", model, opt)
with np.load("update-3-lr.npz", allow_pickle=False) as state:
    schedule.load_state_dict(state, step=completed)
```

The next `ember.checkpoint.save` with `scheduler=schedule` writes one file. To
keep writing pairs, for example for 0.5.7, leave out `scheduler=` and save
`schedule.state_dict(step=completed)` with `np.savez`.

**If a separate schedule fails to load, load both files again or stop.** The
checkpoint has already restored the optimizer and its rates, so `opt.step()`
would keep training without the schedule. A mismatch raises a `ValueError`, a
damaged file a `ValueError` or `zipfile.BadZipFile`, and a missing one a
`FileNotFoundError`.

### Start a new schedule

To replace the schedule, restore the optimizer first and then construct the
new scheduler. If the file contains a scheduler, load it with that one, then
call `opt.load_state_dict(opt.state_dict())` so that the new schedule does not
take over its base rates. This call copies the optimizer buffers to the host
and back, and GPU graphs must be recaptured afterwards. Optimizer state v3
keeps the current rates but no scheduler progress or PyTorch `initial_lr`. The
restored rates become the new bases unless the schedule supplies its own, as
`OneCycleLR` does.

## Optimizer state format

`opt.state_dict()` and the `optimizer.` entries of a checkpoint use format
version 3. `G` is the number of groups and `i` the position of a parameter
in the optimizer. Every kind writes these entries.

| Key | dtype and shape | Value |
| --- | --------------- | ----- |
| `version` | int64 `[]` | 3 |
| `kind` | int64 `[]` | 0 SGD, 1 Adam (including AdamW), 2 RMSprop, 3 Adagrad |
| `group_sizes` | int64 `[G]` | The number of consecutive parameters in each group |
| `shape.{i}` | int64 `[ndim]` | The shape of parameter `i` |
| `step.{i}` | int64 `[]` | The completed steps of parameter `i`, below 2**53 |

Group settings use the names of `torch.optim`. Each setting is float64
`[G]` unless the table says otherwise. Buffers are float32 arrays with the
shape of their parameter, named `{buffer}.{i}`.

| Kind | Group settings | Structural | Buffers of each parameter |
| ---- | -------------- | ---------- | ------------------------- |
| SGD | `lr`, `momentum`, `dampening`, `weight_decay`, bool `nesterov` | `nesterov`, whether `momentum` is 0 | `momentum_buffer` where `momentum` is not 0 |
| Adam | `lr`, `betas` `[G, 2]`, `eps`, `weight_decay`, bool `decoupled_weight_decay` | `decoupled_weight_decay` | `exp_avg`, `exp_avg_sq` |
| RMSprop | `lr`, `alpha`, `eps`, `weight_decay`, `momentum`, bool `centered` | `centered`, whether `momentum` is 0 | `square_avg`; `momentum_buffer` where `momentum` is not 0; `grad_avg` where `centered` |
| Adagrad | `lr`, `lr_decay`, `weight_decay`, `eps`, `initial_accumulator_value` | `initial_accumulator_value`, which is host-only | `sum` |

Structural settings select the kernel or decide which buffers exist. They
can change until the first step and are fixed after it. A step, a graph
capture and a loaded state each count as the first step. Host-only
settings are used only to allocate buffers and do not reach the GPU.
A parameter has exactly the buffers that the settings of its group call
for. Loading derives the expected entries from the group settings and
rejects missing or extra ones.

`step.{i}` counts the steps in which parameter `i` had a gradient. Adam,
RMSprop and Adagrad count every such step, as `state[p]["step"]` in torch.
SGD counts only in groups with momentum. There, step 0 means that the
momentum buffer has not started, so the next step ignores `dampening`.
Without momentum, SGD's steps stay 0.

The buffers have torch's names. Where `step.{i}` is 0, torch has no state
for the parameter yet. Ember writes zeros there, except for Adagrad, whose
`sum` starts at `initial_accumulator_value` in both. Ember differs from
torch in two ways. torch reads structural settings at every step, while
Ember fixes them at the first step. Changing `momentum` between nonzero
values is allowed later, but not to or from 0. Adagrad fills the sums of
each group with that group's `initial_accumulator_value`, where torch uses
the optimizer's for every group.

Ember 0.5.2 wrote versions 1 and 2, and both still load. Version 1 has one
group and a scalar `lr`. Version 2 adds `group_sizes` and `lr` `[G]`. Their
Adam state shares the scalars `beta1`, `beta2`, `eps` and `steps` across
all groups and parameters, and names the buffers `m.{i}` and `v.{i}`.
Loading gives every parameter the shared step count and every SGD
parameter step 0. These versions record no other settings, so each group
keeps its current ones: Adam its `weight_decay` and
`decoupled_weight_decay`, SGD its `momentum`, `dampening`, `weight_decay`
and `nesterov`. SGD momentum starts fresh, with zero buffers. SGD
continues bit for bit as in 0.5.2. Adam loads the stored moments and steps
exactly but continues with 0.5.3's rounding, which follows torch, not bit
for bit as 0.5.2 would have. RMSprop state exists only in version 3.
Checkpoints name the optimizer by its kind (`"SGD"`, `"Adam"` or
`"RMSprop"`), as 0.5.2 did. AdamW has the Adam kind, so Adam and AdamW
read each other's states and files. Python's `ember.optim.AdamW`, like
`torch.optim.AdamW`, sets `decoupled_weight_decay` to `True` in every
group when it loads, also from Adam states without it and from 0.5.2
files. An Adam keeps the loaded flags. Mojo's `AdamW` returns an `Adam`,
which keeps them too.

Adagrad state, like RMSprop's, exists only in version 3, and checkpoints
name it `"Adagrad"`.

## Mojo snapshots between steps

`Linear`, `Conv2d` and `Sequential` provide `named_parameters()`. The first
path to a tied parameter wins. Use `Buffers[dtype]` for named tensors in a
custom model. For a float32 model and its optimizer, keep these typed,
in-memory snapshots together.

```mojo
from ember.nn import Buffers, ModuleState, get_rng_state, set_rng_state

var buffers = Buffers[DType.float32]()
# For a custom model, call buffers.register_buffer("mean", running_mean).
var saved = ModuleState[DType.float32](
    model.named_parameters(), buffers.named_buffers()
)
var optimizer_state = optimizer.state_dict()
var rng = get_rng_state()

# At the next step boundary, with the original layout and devices
saved.restore(model.named_parameters(), buffers.named_buffers())
optimizer.load_state_dict(optimizer_state)
set_rng_state(rng)
```

With a scheduler, take a `SchedulerState` alongside the optimizer snapshot.
Keep the completed update count with the pair. Pass the original optimizer
to both scheduler calls. This code comes from
[`examples/resume.mojo`](https://github.com/embergrad/ember/blob/master/examples/resume.mojo):

```mojo
--8<-- "examples/resume.mojo:save"
```

To go back to that point, restore all four before the next update:

```mojo
--8<-- "examples/resume.mojo:restore"
```

To restore into new objects instead, build the same model, optimizer groups
and scheduler first, as in the [Python example](#resume-a-schedule). Mojo
keeps these snapshots in memory. To continue in a new process, use the
Python checkpoint.

For native SGD and RMSprop, the optimizer snapshot alone can retain only
the precision of its stored rates. The paired scheduler snapshot restores
the Float64 rates used for scheduling.

An `OptimizerState` holds the same entries as the
[format](#optimizer-state-format). Read `state.kind` against
`OptimizerState[dtype].SGD` or `.ADAM`, a group with `state.adam_group(0)`,
a step with `state.steps[i]` and a buffer with `state.buffer("exp_avg", i)`.
16-bit parameters also keep their float32 master copies in `state.master`.

Restore into contiguous tensors with the same ordered names and shapes.
Save mode, trainability and the data cursor separately. Use `model.eval()`
or `model.train()` to set the mode recursively. Custom Mojo modules
explicitly forward these calls to their children.

`model.to[DType.float64](Device.cpu())` returns a new typed model with
independent storage, preserved parameter ties and fresh gradients.
Convert custom buffers separately with `buffers.to[DType.float64](Device.cpu())`.
Build the optimizer and capture graphs after conversion.
