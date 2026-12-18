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
state. Ember does not read PyTorch checkpoint files.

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
flags, parameter trainability, SGD or Adam state and Ember's host RNG.
The loader checks the format, RNG algorithm, ordered module paths and
qualified class names, parameter order, array shapes and dtypes before
applying the state. Keep custom classes at stable import paths across
processes. Moving a class from `__main__` to an importable module changes
its identity. Recreate other constructor choices, such as strides, yourself.
The file contains numeric arrays only and loads with pickling disabled.
Use archives from trusted runs. Validation does not authenticate a file.

With parameter groups (0.5.2 onward), reconstruct the same ordered groups
before loading. The optimizer restores each rate and rejects changes to
group sizes. Single-group optimizers retain the original scalar-rate format.

Restart with a new tape and recapture any GPU graphs, including both
pipeline slots. Resume at the next batch. Save your data cursor,
augmentation and sampler RNGs, Python and NumPy generators, scheduler
state and other application state separately. Gradients, pending transfers
and transient buffers are outside this format.

`ember.get_rng_state()` returns a copy of the 11 unsigned 32-bit Philox
words. Pass it to `ember.set_rng_state(state)` to repeat subsequent draws
from `rand`, `randn` and layer initialization. These operations share
Mojo's process-wide stream. Avoid concurrent draws while saving or
restoring. See the [toolchain dependency](../mojo-limitations.md#random-state).

Legacy positional model archives with duplicate entries for a tied
parameter still load when all copies agree byte for byte.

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

Restore into contiguous tensors with the same ordered names and shapes.
Save mode, trainability and the data cursor separately. Use `model.eval()`
or `model.train()` to set the mode recursively. Custom Mojo modules
explicitly forward these calls to their children.

`model.to[DType.float64](Device.cpu())` returns a new typed model with
independent storage, preserved parameter ties and fresh gradients.
Convert custom buffers separately with `buffers.to[DType.float64](Device.cpu())`.
Build the optimizer and capture graphs after conversion.
