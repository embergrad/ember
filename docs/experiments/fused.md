# Fused formulas

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](../performance/results.md) for comparisons by GPU and build.

[`experiments/fused/fused.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/fused/fused.mojo)
times formulas that a model or a training loop computes for every element: activations, loss
terms, a normalization and an optimizer step. Each is written twice. As tensor operators it
runs one loop, and writes one temporary tensor, for each operator. As a
[`map`](../guide/tensors.md#a-formula-in-one-pass) call it runs one loop, or one GPU kernel.

[`fused_torch.py`](https://github.com/nico-byte/ember/blob/master/experiments/fused/fused_torch.py)
times the same formulas in PyTorch in three forms:

- as operators,
- as the built-in function, where PyTorch has one,
- as the operators through `torch.compile`, which fuses them when the program runs.

[`fused_compile.py`](https://github.com/nico-byte/ember/blob/master/experiments/fused/fused_compile.py)
times four of them from Python: as NumPy operations and through
[`ember.compile`](../getting-started/python.md#your-own-formulas), which turns the Python
function into a `map` formula.

## The formulas

| Formula | Reads | Per element |
| ------- | ----- | ----------- |
| GELU, tanh form | 1 tensor | `0.5 x (1 + tanh(0.798 (x + 0.0447 x³)))` |
| SiLU | 1 tensor | `x sigmoid(x)` |
| Mish | 1 tensor | `x tanh(log(1 + eˣ))`, computed as `x u / (u + 2)` with `u = eˣ (eˣ + 2)` |
| Squareplus | 1 tensor, 1 scalar | `(x + sqrt(x² + b)) / 2` |
| Huber loss terms | 2 tensors, 1 scalar | `d² / 2` if `d < delta`, else `delta (d - delta / 2)`, with `d = abs(p - t)` |
| Focal loss terms | 2 tensors, 1 scalar | `alpha_t (1 - p_t)² ce` from a logit and a target: a sigmoid, an `exp` and a `log` |
| Normalization | 5 tensors, 1 scalar | `(x - mean) / sqrt(variance + eps) * gamma + beta` |
| AdamW step | 4 tensors, 5 scalars | Both moments and the parameters, in place: one formula with three results |
| GELU with gradient | 1 tensor | The forward and the backward pass of `sum(gelu(x))` on the tape |

The scalars (`b`, `delta`, `alpha`, `eps`, the learning rate) are variables of the program,
not constants of the formula: `map` passes them to the loop. A formula in Mojo:

```mojo
def huber[
    w: Int
](p: SIMD[F32, w], t: SIMD[F32, w], delta: SIMD[F32, w]) -> SIMD[F32, w]:
    var d = abs(p - t)
    return d.lt(delta).select(0.5 * d * d, delta * (d - 0.5 * delta))


var losses = map[huber](predictions, targets, delta)
```

Ember's operators cannot express Mish, the Huber terms or the focal terms: it has no `exp`,
`log`, `abs` or comparison for tensors. The square roots of the operator forms are
`x ** 0.5`, which runs the square root. For these, `map` is the only form, and the table has
no operator time. The gradient case uses `ember.autograd.map[gelu, gelu_grad]`, which takes
the derivative as a second formula.

## Run

```sh
make fused                                             # all sizes, CPU and GPU
uv run mojo run -I . -D N=1048576 experiments/fused/fused.mojo
uv run python experiments/fused/fused_torch.py          # or with the element count
uv run python experiments/fused/fused_compile.py        # needs the installed package
uv run mojo build -I . experiments/fused/adam.mojo -o adam && ./adam
```

The last line is a second program: [an optimizer as a formula](#an-optimizer-as-a-formula).

Both programs print a table of two numbers. The first is microseconds per call, as the best
of 8 rounds of about 20 ms after 0.5 s of calls that do not count. The second is the largest
error of the fused result against the formula in float64 over 4,096 elements. The inputs are
random float32 values.

The warm-up matters on the GPU. While the CPU makes the inputs of a case, the GPU slows
its clock. For the first 0.3 s after that, a call took up to twice as long. The
normalization measured 2,062 µs with two warm-up rounds and 1,013 µs with 0.5 s.

## Results

The tables compare Ember at this commit with PyTorch 2.15, measured on 2026-12-12. The
machine has an RTX 5060 Ti and a Ryzen 7 9850X3D (8 cores, 8 threads in both libraries)
under WSL2. The unit is microseconds per call.

Ember's numbers are from a binary made with `mojo build`. `mojo run` gives lower CPU times
for loops that use more than one thread. The AdamW step at 1,048,576 elements took 44 µs
under `mojo run` and 82 µs in the binary. The CPU times at 65,536 and at 16.8 million
elements were the same in both.

### GPU

16,777,216 elements (64 MB per tensor):

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 3,778 | 364 | 3,976 | 398 | 399 |
| SiLU | 895 | 364 | 973 | 371 | 367 |
| Mish | | 364 | 3,072 | 368 | 368 |
| Squareplus | 1,984 | 363 | 2,004 | | 371 |
| Huber terms | | 530 | 3,310 | 608 | 530 |
| Focal terms | | 527 | 9,745 | | 532 |
| Normalization | 2,847 | 1,013 | 2,854 | | 1,020 |
| AdamW step | 5,413 | 1,273 | 5,575 | 3,223 | 1,278 |
| GELU with gradient | | 855 | 10,640 | 859 | |

1,048,576 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 71.6 | 7.7 | 110.6 | 7.5 | 14.1 |
| SiLU | 23.8 | 7.9 | 17.8 | 8.0 | 12.5 |
| Mish | | 10.7 | 62.4 | 10.9 | 12.7 |
| Squareplus | 39.5 | 8.0 | 40.0 | | 12.6 |
| Huber terms | | 8.1 | 65.3 | 10.2 | 12.5 |
| Focal terms | | 9.5 | 236.2 | | 13.6 |
| Normalization | 44.9 | 12.6 | 60.1 | | 13.9 |
| AdamW step | 154.1 | 16.6 | 145.0 | 72.2 | 18.8 |
| GELU with gradient | | 54.3 | 538.0 | 236.9 | |

65,536 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 55.3 | 6.1 | 55.2 | 6.2 | 12.2 |
| SiLU | 12.2 | 13.8 | 13.0 | 6.3 | 13.5 |
| Mish | | 5.7 | 45.8 | 7.3 | 12.0 |
| Squareplus | 30.2 | 6.2 | 32.0 | | 12.5 |
| Huber terms | | 6.0 | 52.5 | 7.1 | 12.5 |
| Focal terms | | 7.1 | 139.0 | | 15.0 |
| Normalization | 35.5 | 6.8 | 40.0 | | 13.9 |
| AdamW step | 76.3 | 6.5 | 93.4 | 44.3 | 13.9 |
| GELU with gradient | | 36.0 | 385.7 | 237.0 | |

What the numbers show:

- A fused formula is bound by memory, whatever it computes. For 16.8 million elements,
  GELU, SiLU, Mish and Squareplus all take 364 µs: one 64 MB read and one write at
  370 GB/s. Two input tensors take 530 µs and five take 1,013 µs. The operators read and
  write memory once per operation, so the focal terms cost PyTorch 9.7 ms.
- `map` is as fast as the kernel `torch.compile` generates, and as PyTorch's built-in
  functions, within 2 % at the large size. Mojo compiles the formula with the program.
  PyTorch compiles it at the first call.
- Small tensors are bound by the launch. One call takes about 6 µs in Ember and in
  PyTorch's built-in functions, and 12 µs through `torch.compile`. Times below 20 µs vary
  between runs: SiLU at 65,536 elements measured 6.7, 7.2 and 13.8 µs in three runs.
- The AdamW step is one formula with three results. One kernel reads the four tensors
  once and writes three: 1,273 µs, as the kernel of `torch.compile` (1,278 µs). As three
  formulas, one for each tensor it updates, the step took 1,753 µs. The in-place calls
  that `torch.optim.AdamW` makes take 3,223 µs. At 65,536 elements the step is one launch
  instead of three: 6.5 µs against 19.2 µs.
- The gradient case is as fast as PyTorch's built-in GELU at the large size. It is 3 to 7
  times faster at the small sizes, where it is four launches. Three runs at 1,048,576
  elements took 54 to 84 µs. Both passes of the formula are one kernel each in both libraries.
  The gradient of `sum` is one number for all elements: the tape keeps it as a number, and
  the backward formula takes it as a scalar. When `sum` wrote it as a tensor of ones
  (64 MB), which the backward formula then read, the case took 1,295 µs.

### CPU

16,777,216 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 21,890 | 1,512 | 84,854 | 10,067 | 9,538 |
| SiLU | 5,092 | 1,835 | 17,860 | 8,139 | 8,019 |
| Mish | | 1,408 | 63,120 | 13,441 | 8,548 |
| Squareplus | 9,515 | 1,361 | 42,295 | | 7,995 |
| Huber terms | | 3,079 | 66,756 | 8,911 | 8,804 |
| Focal terms | | 3,060 | 202,766 | | 11,230 |
| Normalization | 17,010 | 6,948 | 54,570 | | 12,228 |
| AdamW step | 38,310 | 6,098 | 115,601 | 25,049 | 25,990 |
| GELU with gradient | | 2,889 | 191,147 | 20,706 | |

1,048,576 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 550.4 | 78.0 | 3,401.8 | 194.0 | 205.3 |
| SiLU | 136.9 | 71.7 | 52.2 | 51.7 | 56.6 |
| Mish | | 76.2 | 1,707.4 | 398.6 | 70.0 |
| Squareplus | 307.7 | 58.8 | 125.6 | | 25.8 |
| Huber terms | | 72.8 | 1,549.5 | 24.4 | 35.9 |
| Focal terms | | 244.6 | 6,610.6 | | 280.7 |
| Normalization | 372.4 | 103.0 | 1,196.7 | | 66.4 |
| AdamW step | 870.5 | 82.4 | 3,176.3 | 136.5 | 70.0 |
| GELU with gradient | | 220.1 | 2,056.7 | 374.0 | |

65,536 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 30.7 | 9.1 | 54.8 | 11.8 | 27.1 |
| SiLU | 10.7 | 8.0 | 12.7 | 10.9 | 9.3 |
| Mish | | 9.1 | 35.0 | 83.0 | 9.7 |
| Squareplus | 14.1 | 4.1 | 22.6 | | 7.9 |
| Huber terms | | 3.7 | 97.7 | 5.8 | 7.9 |
| Focal terms | | 43.8 | 109.9 | | 23.3 |
| Normalization | 27.7 | 10.8 | 30.5 | | 8.5 |
| AdamW step | 46.4 | 6.6 | 63.3 | 31.9 | 9.5 |
| GELU with gradient | | 25.7 | 169.7 | 67.8 | |

What the numbers show:

- At 16.8 million elements, `map` is 2 to 7 times faster than PyTorch in any form.
  PyTorch's time is the new 64 MB result: the first write to each of its pages is a page
  fault. `torch.sigmoid(x)` takes 8.4 ms and `torch.sigmoid(x, out=y)` 1.4 ms. Ember asks
  for transparent huge pages for buffers of 2 MiB and more. Thus its new result has 32
  pages instead of 16,384.
- At 1 million elements, `torch.compile` is up to 2.3 times faster for cheap formulas
  (Squareplus, Huber). One Ember formula takes 59 to 103 µs there, whatever it computes,
  except the focal terms. The loop runs as 4 tasks, and it costs 5 to 30 µs to wake their
  threads ([no thread pool in Mojo 1.2](../roadmap.md)). PyTorch's pool is already running.
- At 65,536 elements the loop runs on the calling thread, and `map` is faster than
  `torch.compile` for six of the eight formulas. The normalization is 27 % slower.
- The time of `torch.compile` for the AdamW step at 1 million elements differs between
  runs of the program. Four runs gave 70, 77, 1,032 and 1,035 µs. The table has the lowest.
  The cause is not known.
- The focal terms are 1.9 times slower than `torch.compile` at 65,536 elements and
  faster from 1 million. The formula computes two `exp` and a `log`, 0.67 ns per element
  on the one thread that a loop of this size gets. With the library's `log` it took
  51.5 µs at 65,536 elements and 365 µs at 1 million, where that function does not get
  faster with threads. Ember's own `log` takes 43.8 µs and 245 µs
  ([measurements](../performance/gpu-elementwise.md#log)).
- The operator forms of Squareplus, the normalization and AdamW contain `x ** 0.5`,
  which runs the square root. As the general power, 10 ns per element, Squareplus took
  668 µs at 65,536 elements and 33.5 ms at 16.8 million.
- The gradient case is 1.7 to 7 times faster than PyTorch's built-in. At 1 million elements it
  took 889 µs. `sum`, then a single-threaded float64 loop, took 440 of them. A part of the rest
  went into a tensor of ones as the gradient of the sum. `sum` now adds blocks on all cores
  (29 µs), and its gradient stays one number.

### An optimizer as a formula

`experiments/fused/adam.mojo` compares the built-in `Adam` with the same step as one formula
with three results. The formula has the operations of the built-in step in the same order.
The program computes the bias corrections on the host and passes them as scalars:

```mojo
--8<-- "experiments/fused/adam.mojo:formula"
```

```mojo
--8<-- "experiments/fused/adam.mojo:step"
```

One parameter with a gradient, microseconds per step, from a binary made with `mojo build`:

| Elements | CPU, `Adam.step()` | CPU, formula | GPU, `Adam.step()` | GPU, formula |
| -------- | -----------------: | -----------: | -----------------: | -----------: |
| 65,536 | 8.5 | 8.4 | 13.3 | 6.4 |
| 1,048,576 | 79.0 | 79.2 | 21.1 | 16.2 |
| 16,777,216 | 6,014 | 5,993 | 1,272 | 1,271 |

- The formula is as fast as the built-in step. Two runs of each cell differed by up to 3 %.
- On the GPU the built-in step is two launches: a kernel for the step count, then the
  update. The formula is one. This is the difference at the two small sizes.
- After three steps the parameters of the two forms differ by at most 6e-8.
- The built-in `Adam` keeps its step count on the GPU, so it works in a
  [captured step](../performance/gpu-training.md#step-capture). The scalars of a formula are host values:
  a captured step keeps those of the capture. A formula whose scalars change at each step,
  as the bias corrections here, cannot run in a captured step.

### From Python

`fused_compile.py` on the CPU, with the installed package: the function as NumPy operations
on float32 arrays, through `ember.compile` with a new result array, and with `out=`.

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

- `ember.compile` runs the loop that `map` runs in Mojo. With `out=`, the times at
  16.8 million elements are those of the Mojo table above. At 65,536 elements a call takes
  5 to 8 µs longer than in Mojo, and at 1 million 20 to 28 µs longer. The cause of the
  second difference is not known.
- A new result array of 64 MB costs more than the formula: NumPy's allocation is
  mapped page by page at the first write.
- NumPy's GELU is slow because of `x**3`, which NumPy 2.5 computes with the general
  power: 35 ns per element, against 0.13 ns for `x * x * x`. `compile` writes the product.

### Gradient writes

The backward pass of Mojo's `map` can write the derivative directly into a parameter's
gradient buffer. How much does skipping the copy save over a full training step?
The table gives median times in milliseconds for the forward pass, backward pass
and SGD update together, with 16,777,216 float32 elements. Each of 12 rounds ran
both versions in the same process on a Ryzen 7 9850X3D or an RTX 5060 Ti.

| Loss | CPU, copy | CPU, direct | GPU, copy | GPU, direct |
| --- | ---: | ---: | ---: | ---: |
| `sum(gelu(p))` | 10.37 | 7.77 | 1.87 | 1.45 |
| `mean((x * gamma + beta - t)²)` | 33.61 | 29.18 | 5.58 | 4.53 |

The savings depend on the size of the buffer. At 65,536 elements the CPU time
for the GELU step fell from 31.3 to 28.8 µs.

### Accuracy

The largest error against float64, relative to the larger of 1 and the value:

| | Ember, `map` | `torch.compile` |
| --- | ---: | ---: |
| The eight formulas | 0.3e-7 to 4.6e-7 | 0.6e-7 to 3.7e-7 |
| The GELU gradient | 1.7e-6 to 2.4e-6 | 3.0e-7 to 3.4e-7 (operators) |

The GELU gradient contains `1 - tanh(u)²`, which cancels near 1. For inputs near 4 that
multiplies the error of `tanh` by up to 10. The error of `tanh` is up to 4.8 ulp in Ember
(see [the GPU kernels page](../performance/gpu-elementwise.md#tanh)).
