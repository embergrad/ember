# Historical Python benchmarks

These measurements predate the unified GPU training suite. Exact builds were
not recorded for every test. Use the [results index](../results.md) for
versioned training comparisons.

## Step capture

Milliseconds per step on an RTX 5060 Ti, with the loss read after each step, best of 3 rounds
of 300 steps. Times vary by up to 30% between runs. The models are those of
[Step capture](../gpu-training.md#step-capture):

| Model | Batch | Python eager | Python captured | PyTorch eager | PyTorch CUDA graph |
| ----- | ----: | -----------: | --------------: | ------------: | -----------------: |
| MLP 784-128-10 | 64 | 0.21 to 0.29 | 0.074 to 0.092 | 0.57 | 0.090 |
| | 256 | 0.28 to 0.30 | 0.090 to 0.093 | 0.56 | 0.090 |
| MNIST CNN | 64 | 0.73 to 0.80 | 0.43 to 0.46 | 1.01 | 0.55 |
| | 256 | 1.86 to 1.91 | 1.66 to 1.68 | 2.33 | 2.18 |

Copying a new batch into the step's inputs from NumPy adds 0.06 to 0.17 ms: each copy waits
until it is done.

## Fused formulas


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
experiment](../../experiments/fused.md) has the same formulas in Mojo and in PyTorch.

## Speed

Best of 5 runs for square float32 matrices on a Ryzen 7 9850X3D, called from Python:

| Size | `ember.matmul` | NumPy (OpenBLAS) |
| ---: | ------------------: | ---------------: |
|  256 |      231 GFLOP/s    |     117 GFLOP/s  |
| 1024 |      746 GFLOP/s    |     520 GFLOP/s  |
| 2048 |     1917 GFLOP/s    |    1577 GFLOP/s  |
| 3000 |     1633 GFLOP/s    |    1660 GFLOP/s  |

The cost of the Python call is small compared with the product.

The MNIST CNN of [experiments/mnist](../../experiments/mnist.md), trained from Python with
[`experiments/mnist/train_cnn.py`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train_cnn.py),
takes 3.3 to 3.5 s per epoch. The same model in Mojo takes 3.1 to 3.4 s under `mojo run`
(measured on 2026-12-12). Ember 0.3.0 takes 3.9 to 4.2 s from Python: it does not have the
changes that the next section describes. The
[experiments table](cpu.md)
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

### CPU loop timings

On the Ryzen 7 9850X3D under WSL 2, the following are median CPU step times
in µs with SGD. Six rounds alternated the order of the two loops. Each
timed block ran 100 to 600 steps, with the hand-off outside the timer.

| Model | Batch | Direct | Inside `ember.run` |
| --- | ---: | ---: | ---: |
| MLP 784-128-10 | 64 | 164 | 164 |
| MLP 784-256-10 | 64 | 281 | 171 |
| CNN 32-64, 28 x 28, `Sequential` | 64 | 3,349 | 3,208 |
| Same CNN, custom `forward` | 64 | 3,737 | 3,333 |
