# Use Ember from Python

The package `ember-mojo` gives Python programs Ember on NumPy arrays: the matmul, and
training with layers, a tape for the gradients and optimizers. The
[Python reference](../reference/python.md) lists every name with its signature.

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

## Matrix products

| Function          | Result                                                                          |
| ----------------- | ------------------------------------------------------------------------------- |
| `matmul(a, b)`    | `a @ b`, with the shape rules of `numpy.matmul`: 1D, 2D, batches, broadcasting. |
| `matmul_nt(a, b)` | `a @ b.T` for 2D arrays.                                                        |

- Both functions accept float32 and float64 arrays, and lists. Other dtypes cause a
  `TypeError`.
- The result is float64 if an operand is float64. Else it is float32.
- Shapes that do not fit cause a `ValueError`.
- `out=` gives both functions an array for the result: `ember.matmul(a, b, out=c)` writes
  into `c` and returns it. `c` must be a writeable C-contiguous array with the shape and
  the dtype of the result, and must not overlap an operand. A new array of
  64 MB or more costs more than a thin product that fills it. The system maps its pages
  at the first write. `[4096, 64] @ [64, 4096]` takes 2.9 to 4.1 ms into a new
  array and 1.3 ms into `out=`. With a 256 MB result the times are 19.4 ms and 8.5 ms. A
  square product of 2048 is 3 % faster or the same.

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

The training API follows PyTorch, on a tape as in the Mojo library (see
[How autograd works](../autograd/design.md)). Every Python name wraps a Mojo name of the
same name, for example `ember.Sequential` wraps `ember.nn.Sequential` and `ember.Tape`
wraps `ember.autograd.Tape`. The [Python bindings](../python-bindings.md) page lists them.
Everything is float32.

| Name | What it is |
| --- | --- |
| `Tape(dtype="float32")` | Records the operations of one step. `"bfloat16"` computes it in bfloat16 with float32 parameters, as `torch.autocast`. `input(array)` adds data, `leaf(array)` a value that gets a gradient, `backward(loss)` calculates the gradients, `reset()` clears the tape for the next step. `summary()` and `memory()` describe the step. |
| `Value` | A tensor on a tape. `x + y`, `x * y`, `x.sum()`, `x.mean()`, `x.reshape(...)`, `x.flatten()`, `x.relu()`, `x.relu_()`, `x.numpy()`, `x.item()`, `x.grad`, `x.shape`, `x.retain()`. |
| `relu`, `relu_`, `sigmoid`, `tanh`, `linear`, `conv2d`, `max_pool2d` | The tape records them on a `Value`. On an array they run directly and return an array. |
| `cross_entropy(logits, labels)`, `mse(prediction, target)` | Losses. On arrays they return a float. |
| `Linear`, `Conv2d` | Layers with the initialization of the Mojo layers: Xavier-uniform and He-uniform weights, zero biases. `weight` and `bias` are `Parameter`s. |
| `ReLU`, `Sigmoid`, `Tanh`, `MaxPool2d`, `Flatten`, `Sequential` | Building blocks for models. `ReLU(inplace=True)` uses `relu_` on a tape. |
| `Module` | Base class for your own models: set `forward(x)`. `parameters()`, `state_dict()` and `load_state_dict()` work on sub-modules too. [Save and load a model](../guide/save-load.md) shows them. |
| `Parameter` | A trainable tensor. `numpy()`, `grad`, `shape`, `assign(array)`. |
| `SGD(params, lr)`, `Adam(params, lr, betas, eps)` | Optimizers. `step()` and `zero_grad()`. |
| `seed(n)` | Seeds the initialization of new layers. |
| `Tensor(array, device)`, `Tensor.zeros(shape, dtype, device)` | Data on the CPU or a GPU, float32 or int32. `numpy()`, `item()`, `to(device)`, `copy_from(src)`, `shape`, `dtype`, `device`. |
| `gpu_count()`, `capture(step)`, `StepGraph` | The GPUs Ember can use, and a training step recorded once to `replay()`. See [Training on a GPU](#training-on-a-gpu). |
| `set_float32_matmul_precision(p)`, `get_float32_matmul_precision()` | `"high"` (or `"medium"`) runs float32 matrix products on the GPU in TF32 on tensor cores. `"highest"`, the default, keeps them in float32. As in PyTorch. |

Rules of the tape:

- `tape.input(array)` uses a float32 C-contiguous array without a copy. Do not change it before
  `reset()`.
- The backward pass frees intermediate values and gradients as soon as nothing needs them. The
  inputs, leaves, parameters and the loss stay readable. Call `retain()` on another value
  before `backward` to read it afterwards.
- After `reset()`, the values of the step can no longer be used.
- Parameter gradients add up over steps until `opt.zero_grad()`.

## Training on a GPU

Create the layers with `device="gpu"` and put the batches in `ember.Tensor`s on the GPU.
The rest of the step stays as above:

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
    y = ember.Tensor(labels, device="gpu")  # integer arrays become int32
    loss = ember.cross_entropy(model(tape.input(x)), y)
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
- `ember.set_float32_matmul_precision("high")` lets matrix products on the GPU use tensor
  cores in TF32, as `torch.set_float32_matmul_precision` does. Large products take about a
  quarter less time, and results differ from float32 by about 1e-4 relative. It also covers
  the forward pass of convolutions with at least 256 inputs per output (channels x kernel).
  The other convolution passes are faster in float32 and stay there. A captured step keeps the
  precision it was recorded with.
- `ember.Tape("bfloat16")` computes the step in bfloat16, as `torch.autocast` does. The
  layers, their gradients and the optimizer stay float32. The tape rounds parameters and
  inputs as they enter it, and products sum in float32. `numpy()`, `item()` and `grad`
  return float32. Matrix products run on bfloat16 tensor cores. See
  [Mixed-precision training](../performance/gpu-training.md#mixed-precision-training) for what
  it gains.

### Capturing the step

Each operation launches GPU kernels, and each launch costs a few microseconds of Python and
driver time. For small models that takes longer than the kernels. `ember.capture(step)` calls
`step()` once and records its GPU work instead of running it. `replay()` then runs all of it
with one call, without Python:

```python
x = ember.Tensor.zeros((64, 784), device="gpu")
y = ember.Tensor.zeros((64,), dtype="int32", device="gpu")
loss_out = ember.Tensor.zeros((), device="gpu")


def step():
    opt.zero_grad()
    loss = ember.cross_entropy(model(tape.input(x)), y)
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
- Shapes, the learning rate and which parameters get gradients are fixed at the capture. A
  last batch of another size needs its own capture, or eager steps.
- The step cannot copy between the host and the GPU: `numpy()`, `item()` and NumPy inputs
  raise an error while it is recorded.
- The graph keeps the memory of the tensors that the step uses. A replay is valid after the
  model, the optimizer and the tape are gone.

Milliseconds per step on an RTX 5060 Ti, with the loss read after each step, best of 3 rounds
of 300 steps. Times vary by up to 30% between runs. The models are those of
[Step capture](../performance/gpu-training.md#step-capture):

| Model | Batch | Python eager | Python captured | PyTorch eager | PyTorch CUDA graph |
| ----- | ----: | -----------: | --------------: | ------------: | -----------------: |
| MLP 784-128-10 | 64 | 0.21 to 0.29 | 0.074 to 0.092 | 0.57 | 0.090 |
| | 256 | 0.28 to 0.30 | 0.090 to 0.093 | 0.56 | 0.090 |
| MNIST CNN | 64 | 0.73 to 0.80 | 0.43 to 0.46 | 1.01 | 0.55 |
| | 256 | 1.86 to 1.91 | 1.66 to 1.68 | 2.33 | 2.18 |

Copying a new batch into the step's inputs from NumPy adds 0.06 to 0.17 ms: each copy waits
until it is done.

## Your own formulas

The tape has few operations from Python: a `Value` adds and multiplies, and there are
`relu`, `sigmoid` and `tanh`. Another activation or loss term written with NumPy runs one
loop, and makes one temporary array, for each operation, and it has no gradient.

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
  `ember.sigmoid` and `ember.tanh`. It returns one expression of its arguments.
- Arguments are arrays or Values of one shape (there is no broadcasting) and numbers,
  at most seven together. A number, such as `delta` above, is a value of the loop: it can
  change at every call. A string, a bool or `None` selects a formula: each value compiles
  its own.
- The function runs once, with placeholders instead of data. Python's `if` cannot
  branch on the elements (use `np.where`), and a variable from outside the function is
  fixed at the value it had at the first call.
- The first call of a formula compiles it, about 5 s. A tape of `"bfloat16"` compiles
  its own form. `compile` keeps the result in `~/.cache/ember-mojo/compiled` (or the
  directory in `EMBER_COMPILE_CACHE`), about 0.5 MB each. A later process loads it in
  under 1 ms.
  A new version of the package compiles the formulas again.
- `fn.source(*args)` returns the Mojo code that a call compiles.

Microseconds per call on arrays, on a Ryzen 7 9850X3D, against the same function without
`compile` (NumPy 2.5):

| Formula | Elements | NumPy | `ember.compile` | With `out=` |
| ------- | -------: | ----: | --------------: | ----------: |
| GELU | 65,536 | 2,336 | 13.9 | 13.7 |
| Squareplus | 65,536 | 27.5 | 8.9 | 8.9 |
| Huber terms | 65,536 | 68.0 | 10.8 | 10.6 |
| Focal terms | 65,536 | 156.5 | 51.8 | 51.6 |
| GELU | 1,048,576 | 37,032 | 96.9 | 97.9 |
| Squareplus | 1,048,576 | 505.5 | 82.7 | 80.7 |
| Huber terms | 1,048,576 | 2,056 | 102.9 | 101.0 |
| Focal terms | 1,048,576 | 2,285 | 273.0 | 266.9 |
| GELU | 16,777,216 | 622,331 | 3,278 | 1,375 |
| Squareplus | 16,777,216 | 21,715 | 4,602 | 1,329 |
| Huber terms | 16,777,216 | 53,086 | 6,291 | 2,748 |
| Focal terms | 16,777,216 | 117,180 | 6,664 | 3,343 |

- NumPy takes 35 ns per element for this GELU, nearly all of it for `x**3`. NumPy
  computes that with the general power (37 ms for 1,048,576 elements, against 0.13 ms for
  `x * x * x`). `compile` writes the products for the exponents 2, 3 and 4, and a square
  root for 0.5.
- For 16.8 million elements a new result array costs more than the formula: its 64 MB are
  mapped page by page at the first write. `out=` reuses an array.
- A call on an array of 64 elements takes 4.5 µs.

The next numbers are for the forward and the backward pass of `gelu(p).sum()` on a tape, for a
parameter `p` of 65,536, 1,048,576 and 16,777,216 elements. They take 33 µs, 315 µs and 5.7 ms
on the CPU, and 47 µs, 66 µs and 1.23 ms on an RTX 5060 Ti. [The fused formulas
experiment](../experiments/fused.md) has the same formulas in Mojo and in PyTorch.

How it works: `compile` calls the function once with objects that record each operation
instead of computing it. From that expression `compile` writes a Mojo module with the
formula and its derivatives as [`map`](../guide/tensors.md#a-formula-in-one-pass) formulas.
It builds the module with the Mojo compiler that the package depends on, and loads it as a
second extension module. That module records on the tape of the main extension through the
tape's address, and it launches through the same GPU context. Thus a
[captured step](#capturing-the-step) records a compiled formula as any other operation.

Both modules are built from the same Mojo sources. The cache key contains a hash of them.

## The first import compiles the kernel

The package contains the Mojo source of Ember, not compiled code. The first
`import ember` compiles it for the CPU of your machine, and for its GPU if Mojo finds one. This takes about 10 s.
The compiled file goes into a cache, so later imports are fast. A new version of the package
compiles again.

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

Best of 5 runs for square float32 matrices on a Ryzen 7 9850X3D, called from Python:

| Size | `ember.matmul` | NumPy (OpenBLAS) |
| ---: | ------------------: | ---------------: |
|  256 |      231 GFLOP/s    |     117 GFLOP/s  |
| 1024 |      746 GFLOP/s    |     520 GFLOP/s  |
| 2048 |     1917 GFLOP/s    |    1577 GFLOP/s  |
| 3000 |     1633 GFLOP/s    |    1660 GFLOP/s  |

The cost of the Python call is small compared with the product.

The MNIST CNN of [experiments/mnist](../experiments/mnist.md), trained from Python with
[`experiments/mnist/train_cnn.py`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train_cnn.py),
takes 3.3 to 3.5 s per epoch. The same model in Mojo takes 3.1 to 3.4 s under `mojo run`
(measured on 2026-12-12). Ember 0.3.0 takes 3.9 to 4.2 s from Python: it does not have the
changes that the next section describes. The
[experiments table](https://github.com/nico-byte/ember/blob/master/experiments/README.md#results)
has the times of the other models.

### The cost of a parallel region

Python only passes value ids, and the work is in the Mojo kernels. The difference comes from
the threads. A kernel divides its work with `parallelize`. The cost of one such region
depends on the thread that calls `parallelize`. For a region without work, in a program made
with `mojo build`, from inside a task and from `main`:

| Tasks | From a thread of the Mojo runtime | From another thread |
| ----: | --------------------------------: | ------------------: |
|     2 |                        2.1–2.3 µs |        12.5–16.2 µs |
|     4 |                        2.3–2.6 µs |        20.3–25.8 µs |
|     8 |                        4.1–4.7 µs |        25.1–26.2 µs |

A thread of the runtime runs one of the tasks itself. Another thread runs none: all tasks go
to the pool, and the caller waits for them. Under `mojo run`, `main` is a thread of the
runtime. The thread that runs Python is not. `main` of a program made with `mojo build` is
not one either.

One step of the CNN, from the second epoch, and the time of the third epoch. Each row has
the range of its runs: two for the `mojo build` rows, four to eight for the others.

| Program                                      | Forward        | Backward       | Optimizer | Epoch       |
| -------------------------------------------- | -------------: | -------------: | --------: | ----------: |
| Mojo, `mojo run`                             | 1,138–1,219 µs | 2,052–2,210 µs |  34–37 µs | 3.09–3.36 s |
| Mojo, `mojo build`                           | 1,484–1,521 µs | 2,452–2,527 µs |  73–77 µs | 3.63–3.80 s |
| Mojo, `mojo build`, loop on a runtime thread | 1,107–1,181 µs | 1,996–2,123 µs |  31–36 µs | 3.13–3.16 s |
| Python, before these changes                 | 1,558–1,680 µs | 2,426–2,653 µs |  75–87 µs | 3.88–4.15 s |
| Python, now                                  | 1,248–1,273 µs | 2,157–2,204 µs |  77–81 µs | 3.29–3.53 s |

All times are from a Ryzen 7 9850X3D under WSL 2. The cost on other systems is not measured.

### Large steps run on a thread of the runtime

On the CPU, the extension gives two parts of a large step to a thread of the runtime
(`_on_runtime_thread` in `python/ember/_ext.mojo`). Each part costs one hand-off, and all
regions inside it are then the cheap kind.

- **The backward pass.** `tape.backward` is one call, so the whole pass goes there.
- **The layers of a `Sequential`.** `Sequential` gives each row of built-in layers to the
  extension in one call (`Tape.chain`). The extension reads the layers and their parameters
  first, and then records them as the layers do it call by call. A module of your own, or a
  subclass of a layer, runs itself between two rows. A model that you write as a `Module`
  with its own `forward` does not use this path.

The tape, the losses and the parameters stay the same bit for bit. The check trained three
models: a CNN with SGD, an MLP with Adam and an MLP in bfloat16.

The runtime thread does not hold Python's lock (the GIL). The Python thread holds it and
waits. This is safe because the work does not use a Python object. The backward pass frees
the outputs of operations, never an input, and only an input holds a NumPy array.

A hand-off is not free. It wakes the threads of the runtime, and the two hand-offs of a step
cost about 110 µs together. A step with few parallel regions loses more than it gains. With
a hand-off in every step, a 16-32-4 MLP took 129 µs per step and not 18 µs. The 784-128-10
MLP of MNIST took 282 µs and not 162 µs.

So the extension counts the large values of a step. A large value has 262,144 elements or
more, and parameters count too. From that size an elementwise loop uses threads. A step with
two or more large values goes to a runtime thread. The count of the step before decides for
the layers, because their values do not exist yet.

Steps of 13 models, in µs, before these changes and with the rule (two runs each):

| Model                          | Large values | Before      | Now         |
| ------------------------------ | -----------: | ----------: | ----------: |
| MLP 16-32-4, batch 8           |            0 |          18 |          17 |
| MLP 784-128-10, batch 64       |            0 |     162–164 |     165     |
| MLP 784-256-10, batch 64       |            0 |     268–283 |     276–283 |
| MLP 784-512-10, batch 64       |            1 |     438–450 |     429–478 |
| MLP 784-1024-10, batch 64      |            1 |     564–579 |     575–601 |
| MLP 784-512-512-10, batch 64   |            2 |     797–826 |     730–751 |
| MLP 784-128-10, batch 256      |            0 |     401–416 |     416–424 |
| MLP 784-2048-10, batch 256     |            3 | 2,433–2,439 | 2,355–2,359 |
| CNN 8-16, 12 x 12, batch 16    |            0 |         267 |     255–257 |
| CNN 8-16, 28 x 28, batch 16    |            0 |     842–850 |     827–838 |
| CNN 32-64, 28 x 28, batch 16   |            2 | 1,995–2,006 | 1,911–1,949 |
| CNN 8-16, 28 x 28, batch 64    |            1 | 2,671–2,676 | 2,655–2,686 |
| CNN 32-64, 28 x 28, batch 64   |            4 | 4,095–4,167 | 3,396–3,503 |

The rule misses one case of these: the CNN 8-16 at batch 64 has one large value and stays on
the Python thread. With a hand-off it took 2,515 to 2,534 µs, 5 % less.

A call with one region gains nothing, because the hand-off costs one expensive region. The
optimizer step of the MNIST CNN is such a call: with a hand-off it took 82 µs, without it
74 to 77 µs. It stays on the Python thread.

### Run a whole CPU training loop on a runtime thread

If your model has its own `forward`, try passing the entire loop to
`ember.run`. This pays for one hand-off across all the steps, including the
loss and optimizer. For example, given a model, optimizer and batches:

```python
def train(batches):
    tape = ember.Tape()
    for x, y in batches:
        opt.zero_grad()
        loss = ember.cross_entropy(model(tape.input(x)), y)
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

On the Ryzen 7 9850X3D under WSL 2, the following are median CPU step times
in µs with SGD. Six rounds alternated the order of the two loops. Each
timed block ran 100 to 600 steps, with the hand-off outside the timer.

| Model | Batch | Direct | Inside `ember.run` |
| --- | ---: | ---: | ---: |
| MLP 784-128-10 | 64 | 164 | 164 |
| MLP 784-256-10 | 64 | 281 | 171 |
| CNN 32-64, 28 x 28, `Sequential` | 64 | 3,349 | 3,208 |
| Same CNN, custom `forward` | 64 | 3,737 | 3,333 |

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon.
- Python 3.10 to 3.14.
- For the GPU: a GPU that Mojo supports, with its driver. The only tested GPU is an NVIDIA RTX
  5060 Ti (Linux under WSL 2).
