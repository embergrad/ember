# ember-mojo

Fast matrix products and neural network training for NumPy arrays, on the CPU and on a
GPU, with an API like PyTorch's. It is [Ember](https://github.com/nico-byte/ember), a tensor, autograd and
neural network library written in [Mojo](https://mojolang.org).

```sh
pip install ember-mojo
```

In 0.4.0 the training API moves into `ember.nn`, `ember.nn.functional`,
`ember.optim` and `ember.autograd`. The 0.3.x top-level training names are removed.

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)  # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)  # a @ w.T, with no copy of w.T
```

On NVIDIA GPUs, Ember chooses kernels automatically. The RTX 5060 Ti and
A100-SXM4-80GB have profiles for BF16 convolutions. Other GPUs use the
general heuristics. See [GPU profiles and benchmarks](https://github.com/nico-byte/ember/blob/master/docs/performance/gpu-tuning.md)
to measure a device from a source checkout.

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

Layers: `Linear`, `Conv2d`, `MaxPool2d`, `ReLU` (also in place), `Sigmoid`, `Tanh`,
`Flatten`, `Sequential`, and `Module` for your own models. Losses: `cross_entropy`, `mse`.
Optimizers: `SGD`, `Adam`. The gradients come from a tape: `tape.input(array)` adds data,
`tape.backward(loss)` calculates the gradients, `tape.reset()` starts the next step. The
backward pass frees each intermediate value as soon as it is not needed.

See the [Python guide](https://nico-byte.github.io/ember/getting-started/python/) for the full API.

## Parameter groups and gradient clipping in 0.5.2

Give SGD or Adam an ordered list of groups to use different learning rates.
Each parameter must appear once. This example sets the bias learning rate
to twice the weight learning rate.

```python
layer = ember.nn.Linear(8, 2)
opt = ember.optim.Adam([
    {"params": [layer.weight], "lr": 0.001},
    {"params": [layer.bias], "lr": 0.002},
])
```

Set `opt.param_groups[1]["lr"] = 0.0005` between steps or CUDA graph
replays to change only the bias rate. Assigning to `opt.lr` changes every
group. Restore checkpoints with the original group order and sizes.

After `tape.backward(loss)` and before `opt.step()`, use
`ember.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)` to limit the
global L2 norm or `ember.nn.utils.clip_grad_value_(layer.parameters(), 0.5)`
to clamp individual gradients. The norm helper returns the original norm
as a tensor on the same device.

## Training state in the 0.5.0 API

Use `model.named_parameters()` and `model.named_buffers()` to inspect a model.
`model.train()` and `model.eval()` set child modes recursively. Move the
model to its target device before constructing the optimizer. Master weights
remain float32 when using a BF16 tape.

Call `ember.checkpoint.save("run.npz", model, opt, step=completed)` between
updates. Recreate the same model and optimizer in parameter order, then
call `completed = ember.checkpoint.load("run.npz", model, opt)`. The numeric
archive contains weights, persistent buffers, training and freeze flags,
SGD or Adam state and Ember's host RNG. Keep external random generators
and data order separately. Use a fresh tape and recapture any GPU graphs.
See the [checkpoint guide](https://nico-byte.github.io/ember/guide/save-load/).

## Training on a GPU

Create the layers with `device="gpu"` and put the batches in `ember.Tensor`s on the GPU.
The rest of the step stays the same:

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
    y = ember.Tensor(labels, device="gpu")
    loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    tape.backward(loss)
    opt.step()
    opt.zero_grad()
    print(loss.item())
    tape.reset()
```

The GPU kernels are Ember's own, written in Mojo. For small models the launches cost more
than the kernels, so `ember.capture(step)` records the GPU work of one step, and
`replay()` runs it with one call:

```python
x = ember.Tensor.zeros((64, 784), device="gpu")
y = ember.Tensor.zeros((64,), dtype="int32", device="gpu")
loss_out = ember.Tensor.zeros((), device="gpu")


def step():
    opt.zero_grad()
    loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    tape.backward(loss)
    opt.step()
    loss_out.copy_from(loss)
    tape.reset()


graph = ember.capture(step)
for images, labels in batches:
    x.copy_from(images)
    y.copy_from(labels)
    graph.replay()
    print(loss_out.item())
```


- `ember.autograd.Tape("bfloat16")` computes the step in bfloat16 on tensor cores, as
  `torch.autocast` does. The weights and the optimizer stay float32.
- `ember.set_float32_matmul_precision("high")` lets float32 products use tensor cores in
  TF32, as in PyTorch.

## Your own formulas

`ember.compile` turns a Python function of NumPy operations into one loop, or one GPU
kernel, and works out its derivative:

```python
@ember.compile
def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


y = gelu(array)                 # on an array: a new float32 array, or out=
h = gelu(tape.input(x))         # on a Value: one operation on the tape, CPU or GPU
```

The first call compiles the formula. Later runs reuse the cached result.

Since 0.5.1, the API also accepts a tuple of two to four expressions
outside the tape. Use `out=(weight, velocity)` to update a parameter and its
state in one pass, reading the gradient on the same device with `weight.grad_tensor()`.

In a Spark-instrumented build of 0.5.1 or later, GPU launches from the
example above appear as `compile.gelu` in both the forward and backward
passes. Use `@ember.compile(name="adam")` to label a tuple update
`compile.adam`. An unnamed lambda uses `compile.formula`. Labels include
the prefix and must fit in 1024 UTF-8 bytes. Captured graphs keep their
replay label. The first call registers the name even on a disk cache hit.
An older collector without `spark_register_name` requires rebuilding the
instrumented target. Ordinary wheels need no collector and emit no profiling calls.

## How it works

The package contains the Mojo source of Ember. The first `import ember` compiles it for the CPU
of your machine, for example with AVX-512 on a recent x86 CPU or NEON on Apple silicon. It also
compiles for the GPU if Mojo finds one. Later imports use the
compiled file from a cache.

The functions read the NumPy arrays in place and write the result into a new array, or into
the array that `out=` names. There is no copy when the inputs are C-contiguous and have the
result dtype.

### Optional Mojo SDK for generic maps

Ember 0.5.1 can run the same multi-output formulas with
either the generated Mojo functions or one generic implementation that infers
the number of inputs and outputs. The default installation still uses
`mojo==1.2.0` and `max==26.7.0`. Installing the optional SDK leaves that default
in place.

On Linux x86-64 with glibc 2.35 or later, run these commands from the Ember
checkout in a fresh environment. The SDK lock below targets Python 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --link-mode copy --no-build --require-hashes \
  -r 'https://github.com/nico-byte/modular/releases/download/mojo/v1.2.0%2Bember.5/requirements-linux-x86_64-py312.txt'
uv pip install --python .venv/bin/python --link-mode copy .
.venv/bin/ember-build include
.venv/bin/ember-sdk exec ember-build include
.venv/bin/ember-sdk exec python -c "import ember; print(ember.gpu_count())"
```

`ember-build include` prints the selected Mojo source directory without
compiling the Python extension. With `EMBER_MAP_BACKEND=auto` (the default),
`ember-sdk exec` activates Mojo 1.2.0+ember.5 and selects generic maps.
Use `EMBER_MAP_BACKEND=generated` with that command to compare the generated
functions under the same compiler. Setting `EMBER_MAP_BACKEND=generic` requires
a compatible active SDK and fails if it is missing.

Start a new process to change the selection. SDK runs build a separate copy
of the native extension under `${XDG_CACHE_HOME:-$HOME/.cache}/ember-mojo/sdk`.
The first import and first call of each formula may recompile when you switch
compilers or map implementations.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon. These are the
  platforms of the Mojo compiler.
- Python 3.10 to 3.14.
- The `mojo` and `max` packages, about 1 GB. pip installs them as dependencies.
- For the GPU: a GPU that Mojo supports, with its driver. We have tested an NVIDIA RTX 5060 Ti
  (Linux under WSL 2) and an A100-SXM4-80GB (Linux).

## Matrix products

| Function             | Result                                                                   |
| -------------------- | ------------------------------------------------------------------------ |
| `matmul(a, b)`       | `a @ b`, with the shape rules of `numpy.matmul` (1D, 2D, batches, broadcasting). |
| `matmul_nt(a, b)`    | `a @ b.T` for 2D arrays.                                                 |
| `matmul_tn(a, b)`    | `a.T @ b` for 2D arrays.                                                 |

All three accept float32 and float64 arrays. The result is float64 if an operand is float64.
`out=` writes the result into an array you give, which saves the page faults of a new
array for a large result.

## Reductions and broadcasting

Float32 tensors support broadcast arithmetic and reductions over one or
more axes. On the tape, addition, multiplication and expanded views sum
gradients back to each input shape. See the [reduction rules](https://nico-byte.github.io/ember/guide/tensors/#reductions).

## Performance

See the [versioned benchmark results](https://nico-byte.github.io/ember/performance/results/) for training speed and accuracy by model,
GPU, precision and execution mode.

## License

Apache License 2.0. See [LICENSE](https://github.com/nico-byte/ember/blob/master/LICENSE).
