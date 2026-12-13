# Training on the GPU

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

A training step runs on the GPU when its layers are created there, e.g.
`Linear[F32](784, 128, device=Device.gpu())`. Ember draws the weights on the CPU, from the same
random numbers as for a layer on the CPU, and copies them. The tape allocates each gradient on
the device of its value, and each backward function dispatches on the device of its tensors. The
kernels that matrix products and convolutions do not cover are in `train.mojo`:

The numbers on this page are from the machine and the software that the
[overview](gpu-kernels.md) names.

| Kernel | Used by |
| ------ | ------- |
| `add_rows` | The bias of `linear`, `add` with a row, and `Linear.forward`. |
| `scale`, `fill_scaled` | Backward functions that scale by the gradient of a loss: `cross_entropy`, `mse`, `sum`, `mean`. |
| `axpy` | `SGD.step`. |
| `adam_count`, `adam_update` | `Adam.step`. |
| `cross_entropy` | The softmax cross-entropy and its gradient, one warp per row, labels in an `int32` tensor. |

None of them reads, on the host, a value that changes from step to step. The gradient of the
loss stays a one-element tensor on the GPU, and `scale` reads it when it runs. Adam keeps its
step count, and the bias corrections computed from it, in three Float64 values on the GPU:
`adam_count` advances them before the updates. So a step gives the same results run eagerly
or replayed from a capture, which `test/training_gpu_test.mojo` checks with SGD and Adam.

With the same start, the losses on the GPU match the CPU to 1e-6 over the steps of the tests,
and the weights to 3e-7.

## Step capture

A training step of the MNIST MLP launches 21 kernels. Most take 2 to 10 µs, and each launch
costs the CPU about 6 µs. `capture(device, body)` runs the body of a step once, while the GPU's
context records its work into a CUDA graph instead of running it (`DeviceGraph.create` and
`DeviceGraphBuilder.recording_context()` in `max.gpu.host`). `StepGraph.replay()` then submits
the whole step with one call. The first replay runs the recorded step for the first time.

Ember's operations do not know about the capture. While the body runs, `gpu_context`
returns the recording context instead of the GPU's own: every launch, copy and allocation goes
into the graph. A replay repeats that GPU work with the same addresses:

- Buffers allocated during the recording belong to the graph. Freed ones are not handed to other
  tensors afterwards. A test showed this: a buffer allocated and dropped during the recording
  kept its address free while new buffers were allocated between replays.
- Memory from before the recording that the step uses stays alive with the graph: the
  parameters, their gradients, the optimizer state, the inputs. Each time GPU code takes the
  address of a tensor during the recording, the graph gets a share of that tensor's memory.
  Before this, the graph had only the addresses. Mojo destroys a value after its last use.
  Thus a model that the code did not use after `capture` went away at once, and the next new
  GPU tensor got its memory. Each replay then wrote weights into that tensor: a data set made
  after the capture gave an infinite loss at the second step.
- The inputs are tensors created before the capture. `copy_from` overwrites them between
  replays. The step copies the loss to a tensor that was also created before.
- The host code of the body, including the tape's bookkeeping, runs only once. What it
  decided is fixed: shapes, kernel choices, the learning rate passed to a kernel.
- Copies between the host and the GPU raise an error during the recording, since they would
  wait for the GPU: `to`, `cpu`, and `copy_from` with a host tensor.

To record and instantiate a step takes about 2 ms. The table gives milliseconds per step, with
the loss read on the host after each step, as the best of 3 rounds of 300 steps. Wall times on
this card vary by up to 30% between runs:

| Model | Batch | Ember eager | Ember captured | PyTorch eager | PyTorch CUDA graph |
| ----- | ----: | ----------: | -------------: | ------------: | -----------------: |
| MLP 784-128-10 | 64 | 0.17 | 0.058 | 0.69 | 0.078 |
| | 256 | 0.18 | 0.073 to 0.093 | 0.56 | 0.090 to 0.121 |
| CNN of the MNIST experiment | 64 | 0.73 | 0.42 to 0.47 | 1.08 | 0.58 |
| | 256 | 1.79 | 1.60 to 1.68 | 2.35 | 2.15 |

A copy of a new batch from the host into the step's input tensors adds 0.06 to 0.14 ms. Each
`copy_from` from the host waits until the copy is done.

Most of this time is not the wait. The table gives the µs that the copies of the images and
the labels add to the MLP step. Each number is the best of 40 rounds of 200 steps. The variants
ran in turn in one process, and each range is that of 4 to 6 runs. The last column compares
each round with the same round of `copy_from` and gives the range of the medians:

| Source of the batch | Batch 64 | Batch 256 | Step time against `copy_from` |
| ------------------- | -------: | --------: | ----------------------------- |
| Host memory, a wait after each copy (`copy_from`) | 49 to 59 | 95 to 131 | |
| Host memory, no wait | 52 to 65 | 104 to 123 | 1 to 21% shorter |
| Page-locked host memory, no wait | 55 to 78 | 92 to 101 | 25% shorter to 11% longer |
| Only the labels, page-locked, no wait | 41 to 54 | 44 to 61 | |
| A data set on the GPU | 17 to 24 | 19 to 25 | 26 to 43% shorter |

One copy of 256 bytes from the host already adds 41 to 54 µs. The step has to wait for the
copy on the GPU, with or without a wait on the host. Without the waits the step was shorter in
the median, but not in its best round. Two runs of the same code differ by 3 to 7% in this
comparison. PyTorch pays a similar price on this machine. With `copy_` from page-locked memory
and `non_blocking=True`, a step of this size is 43 to 46 µs longer at batch 64. At batch 256 it
is 69 to 70 µs longer.

Ember keeps the wait. Without it, the GPU only gets the right data if the driver copies the
source before the call returns. The CUDA driver does this for host memory that is not
page-locked. In a test with 450 copies of 196 KiB to 64 MiB, no copy had wrong data when the
source changed at once. A version that first copied the source to staging memory of its own
does not depend on the driver. Its step was 1 to 14% shorter in the median. In the best round
at batch 256 it was 10 to 14% longer.

A data set that is on the GPU costs the least. A copy between two tensors on the same GPU does
not wait, and a contiguous slice of the data set is a valid source. Here `x`, `labels` and
`graph` are those of the captured step in [Training a network](../guide/training.md):

```mojo
--8<-- "docs/snippets/training_gpu.mojo:dataset"
--8<-- "docs/snippets/training_gpu.mojo:batches"
```

The MLP step at batch 256 first replayed 42% slower than PyTorch's graph. Its kernels took
114 µs against 98 µs for PyTorch's. Almost all of the gap was in the matrix products of the
first layer. Their tile choice was not tuned on these shapes (see [Tile sizes and split
K](gpu-matmul.md#tile-sizes-and-split-k)). With the new rules they take 68 µs.

## Mixed-precision training

`Tape[DType.bfloat16]` computes a step in bfloat16, as `torch.autocast` does. The model, its
gradients and the optimizer stay in float32. `Tape.param_cast` adds a float32 parameter as a
bfloat16 copy, rounded to nearest by a cast kernel queued on the stream. At the end of the
backward pass the tape widens the bfloat16 gradient and writes it, or adds it, to the
parameter's float32 gradient. Products and convolutions sum in float32, as do the reductions:
`sum_rows` (the bias gradient of `linear`), `channel_sums` (that of `conv2d`), and the softmax
of the cross-entropy.

The tape is of one type, so the casts happen as values enter it. In PyTorch, autocast picks a
type per operation, and keeps the softmax of the loss in float32. In Python, `Tape("bfloat16")`
uses `param_cast` for every parameter, and casts inputs and the values it returns.

The optimizers can also hold 16-bit parameters themselves (`SGD[DType.bfloat16]`). They then
keep a float32 master copy of each, update it, and round it into the parameter. Their state,
settings and Adam's moments are float32 for 16-bit parameters. The reason is that
`beta2 = 0.999` rounds to 1 in bfloat16. That makes `1 - beta2` zero, and Adam's denominator and
its first step NaN.

The table gives milliseconds per captured step, in the same loop as in [Step
capture](#step-capture) (no copy of a new batch). PyTorch's float32 has TF32 off and its
bfloat16 uses `torch.autocast`, both as CUDA graphs:

| Model | Batch | Ember float32 | Ember bfloat16 | PyTorch float32 | PyTorch bfloat16 |
| ----- | ----: | ------------: | -------------: | --------------: | ---------------: |
| MLP 784-128-10 | 64 | 0.039 | 0.047 | 0.079 | 0.065 |
| | 256 | 0.051 | 0.052 | 0.077 | 0.066 |
| CNN of the MNIST experiment | 64 | 0.34 | 0.22 | 0.53 | 0.43 |
| | 256 | 1.42 | 0.65 | 2.10 | 1.23 |

The MLP is too small to gain from bfloat16: its step is bound by launches, and the casts add
some. The CNN step takes 35% less time in bfloat16 at batch 64, and 54% less at batch 256. That
is 49% and 47% less time than PyTorch's bfloat16 step.

The convolutions of the CNN run in bfloat16 on Ember's own kernels ([Convolutions in
bfloat16](gpu-tensor-cores.md#convolutions-in-bfloat16)). Before, Ember widened them to
float32. The step at batch 256 then took 1.32 ms, 7% longer than PyTorch's. About 700,000 cycles
of it (16%) were about 40 casts.

The next table gives the cycles of all kernels of one bfloat16 step of the CNN, in thousands,
from `ncu`. The step is not captured. Each number is the difference of two profiles of a
process, one with 5 steps and one with 3, divided by 2. PyTorch has `cudnn.benchmark` on. Each
number is the lower of two measurements:

| Batch | Caches | Ember | PyTorch | Ember against PyTorch |
| ----: | ------ | ----: | ------: | --------------------: |
| 64 | cold | 1008 | 1809 | -44% |
| | warm | 784 | 1339 | -41% |
| 256 | cold | 2469 | 3691 | -33% |
| | warm | 2074 | 3556 | -42% |

Ember starts 68 kernels a step and PyTorch 73. PyTorch's two measurements differ by up to 20%,
and Ember's by up to 6%.

A profile of that step also showed the bias gradient of the convolutions, `channel_sums`, at
475,000 cycles. It added in Float64, which a consumer GPU runs at 1/64 of the float32 rate. Each
thread now adds in float32 and the block in Float64. That takes 315,000 cycles in float32 steps,
and 260,000 in bfloat16 steps, which read 2 bytes per element.

A thread adds a chunk's images times a 256th of the plane, which is thousands of elements when
there are many channels. Thus it keeps the rounding error of every add in a second float32 sum
(TwoSum) and adds that at the end. The result is the Float64 sum rounded once. Without it the
sums of 1024 x 256 x 28 x 28 equal elements were off by 3e-5, 530 units in the last place. With
it the kernel takes 0.2 to 2.6% more cycles.

On the CPU the same sums of 16-bit elements were added in bfloat16, which stops growing at 256
times the size of its elements. 200,704 halves came to 4,224 instead of 100,352. They are added
in float32 now, as on the GPU, and so is the rest of a 16-bit convolution on the CPU ([Long
sums](matmul-design.md#long-sums)).

With the same start, 3 steps of the test network in bfloat16 give losses within 2% of float32,
and SGD weights within 0.02. Captured and eager bfloat16 steps agree to 1e-6
(`test/training_gpu_test.mojo`). Adam moves a weight by up to the learning rate per step,
whatever the size of its gradient. Thus the test compares its weights by their mean difference.
That is 0.0009 after the 3 steps, 6% of how far they moved, against 0.012 with the gradients of
wrong labels. `test/bfloat16_test.mojo` checks three things:

- the products, vector products, channel sums and convolution gradients of a batch on the CPU,
- every tape operation in bfloat16 on both devices against float32 (the limit is 2.5% of a
  tensor's largest element, and the worst case is 0.9%),
- `SGD` and `Adam` on bfloat16 parameters, whose weights after 50 steps are those of the float32
  run, rounded.
