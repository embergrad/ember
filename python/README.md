# ember-mojo

Fast matrix products and neural network training for NumPy arrays, on the CPU and on a
GPU, with an API like PyTorch's. It is [Ember](https://github.com/nico-byte/ember), a tensor, autograd and
neural network library written in [Mojo](https://mojolang.org).

```sh
pip install ember-mojo
```

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)  # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)  # a @ w.T, with no copy of w.T
```

On NVIDIA GPUs, Ember chooses kernels automatically. The RTX 5060 Ti has a
tuned profile for matrix products and BF16 convolutions. Other GPUs use the
general heuristics. See [GPU profiles and benchmarks](https://github.com/nico-byte/ember/blob/master/docs/performance/gpu-tuning.md)
to measure a device from a source checkout.

## Training

```python
import numpy as np
import ember

model = ember.Sequential(
    ember.Conv2d(1, 32, 3, padding=1),
    ember.ReLU(inplace=True),
    ember.MaxPool2d(2),
    ember.Flatten(),
    ember.Linear(32 * 14 * 14, 10),
)
opt = ember.SGD(model.parameters(), lr=0.05)
tape = ember.Tape()

for images, labels in batches:  # float32 [64, 1, 28, 28] and int labels [64]
    loss = ember.cross_entropy(model(tape.input(images)), labels)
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

A small CNN on MNIST trains at 3.3 to 3.5 s per epoch from Python. The same model written
in Mojo takes 3.1 to 3.4 s. The [guide](https://nico-byte.github.io/ember/getting-started/python/)
explains the difference and lists the whole API.

## Training on a GPU

Create the layers with `device="gpu"` and put the batches in `ember.Tensor`s on the GPU.
The rest of the step stays the same:

```python
model = ember.Sequential(
    ember.Linear(784, 128, device="gpu"),
    ember.ReLU(),
    ember.Linear(128, 10, device="gpu"),
)
opt = ember.Adam(model.parameters(), lr=1e-3)
tape = ember.Tape()

for images, labels in batches:  # float32 [64, 784] and int labels [64]
    x = ember.Tensor(images, device="gpu")
    y = ember.Tensor(labels, device="gpu")
    loss = ember.cross_entropy(model(tape.input(x)), y)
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
    loss = ember.cross_entropy(model(tape.input(x)), y)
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

On an RTX 5060 Ti, a step of an MLP (784-128-10, batch 64) takes 0.21 to 0.29 ms eager
and 0.07 to 0.09 ms captured. PyTorch takes 0.57 ms eager and 0.09 ms with a CUDA graph.

- `ember.Tape("bfloat16")` computes the step in bfloat16 on tensor cores, as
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

For 1,048,576 elements on the CPU this GELU takes 0.10 ms, against 37 ms for the same
function in NumPy. The first call of a formula compiles it, about 5 seconds. A cache
keeps the result for later runs.

## How it works

The package contains the Mojo source of Ember. The first `import ember` compiles it for the CPU
of your machine, for example with AVX-512 on a recent x86 CPU or NEON on Apple silicon. It also
compiles for the GPU if Mojo finds one. This takes about 10 seconds. Later imports use the
compiled file from a cache.

The functions read the NumPy arrays in place and write the result into a new array, or into
the array that `out=` names. There is no copy when the inputs are C-contiguous and have the
result dtype.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon. These are the
  platforms of the Mojo compiler.
- Python 3.10 to 3.14.
- The `mojo` and `max` packages, about 1 GB. pip installs them as dependencies.
- For the GPU: a GPU that Mojo supports, with its driver. The only tested GPU is an NVIDIA RTX
  5060 Ti (Linux under WSL 2).

## Matrix products

| Function             | Result                                                                   |
| -------------------- | ------------------------------------------------------------------------ |
| `matmul(a, b)`       | `a @ b`, with the shape rules of `numpy.matmul` (1D, 2D, batches, broadcasting). |
| `matmul_nt(a, b)`    | `a @ b.T` for 2D arrays.                                                 |

Both accept float32 and float64 arrays. The result is float64 if an operand is float64.
`out=` writes the result into an array you give, which saves the page faults of a new
array for a large result.

## Speed

Mean GFLOP/s for square float32 matrices on a Ryzen 7 9850X3D (8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | ------------: |
| 200-1000  |   590 |              400 |           533 |
| 1000-2400 |  1348 |             1029 |           771 |
| 2400-4000 |  1585 |             1375 |           973 |

The [documentation](https://nico-byte.github.io/ember/) gives the method and more results.

## License

Apache License 2.0. See [LICENSE](https://github.com/nico-byte/ember/blob/master/LICENSE).
