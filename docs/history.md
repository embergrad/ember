# History

This page lists the finished work and what each part showed, with the numbers. The
[roadmap](roadmap.md) gives what comes next. The numbers are for one machine (8-core Ryzen 7
9850X3D, WSL2) and, for the GPU, an RTX 5060 Ti. Each number is from the time of the work. The
pages on [the matmul](performance/matmul-design.md), [the GPU kernels](performance/gpu-kernels.md)
and the [autograd design](autograd/design.md) describe the code as it is now.

## Autograd in six stages

Ember added automatic differentiation in six stages, as the [autograd design](autograd/design.md)
describes.

| Stage                       | Contents                                                                                                       | Complete when                                                                 | State       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------- |
| 1. Tape core                | `Tape`, `Value`, `Node`, record, accumulate, the backward pass, needs_grad, reset, summary.                     | The gradients of a chain of operations match torch.autograd.                  | Complete    |
| 2. First operations         | linear, relu, add (with bias broadcasting), mul, sigmoid, tanh, cross_entropy, mse, sum, mean, reshape. One file each, but `sum` and `mean` share one. | Each operation passes a gradient test against torch.                   | Complete    |
| 3. Kernels                  | `matmul_tn` for weight gradients. A matmul that adds into C. Elementwise operations, SGD and Adam on all cores. A row sum for bias gradients. | The SD19 step is faster with the hand-written backward functions of that time. | Complete, see below |
| 4. Modules and optimizers   | `Parameter` (value and gradient), Module trait, Linear on the tape, `opt.step()` and `zero_grad()`. MNIST and SD19 use the tape. Then the hand-written backward functions and `step(*grads)` are removed. | Accuracy is the same as now. Epoch time does not increase. | Complete, see below |
| 5. Speed                    | Measure where a tape step spends its time. A thread grid for the matmul that balances the blocks and packs less. | An SD19 epoch is faster than with the hand-written version.                   | Complete, see below |
| 6. Visualization            | Kept tensors and totals in `summary()`. `write_dot` output, and a page that draws a recorded tape.             | The graph of any model shows correctly.                                       | Complete, see below |

### Why the operations come before the kernels

Stages 1 and 2 tested the design: does each gradient match torch? The kernels of that time
were correct, so they were sufficient for this. The kernels of stage 3 made the steps faster.
Speed was a condition only from stage 4, when the experiments moved to the tape.

### What stage 3 showed

The kernels are in: `matmul_tn`, the `accumulate` option of the `_into` forms, and elementwise,
SGD and Adam loops on all cores. In an A/B test with three epochs of SD19 (two rounds), the
epochs took 4.6 to 5.2 s, against 4.9 to 5.0 s before. Loss and accuracy were the same in
every epoch.

The gain is small because the step is limited by memory bandwidth, not by the number of
threads. The SGD update moves 200 MB for each step. A fused update, W += (−lr · dy)ᵀ x in
one accumulating GEMM, does not write the gradient. In a benchmark it decreases the weight
gradient and the update from 6.2 ms to 3.6 ms. It only works for plain SGD, and the optimizer
would no longer see the gradient. Thus Ember does not use it: see the [roadmap](roadmap.md#not-planned) and the
[SD19 page](experiments/sd19.md#where-the-time-goes).

### What stage 4 showed

MNIST and SD19 train on the tape. The hand-written `Linear.backward`, `backward_params` and
`step(*grads)` are removed. In an A/B test against the hand-written version, loss and test
accuracy were the same in every epoch of both experiments. The epoch times:

| Experiment | Hand-written      | Tape              |
| ---------- | ----------------: | ----------------: |
| MNIST      | 0.15 to 0.17 s    | 0.15 to 0.16 s    |
| SD19       | 4.7 to 5.7 s      | 4.9 to 5.3 s      |

At first, the MNIST epoch took 0.19 s on the tape. A step takes about 160 µs, so fixed costs
count. `linear` adds the bias row by row with `binary`, and `parallel_vectorize` asked for
the number of cores before it checked the size. Small loops now return before that call.

### What stage 5 showed

The plan for this stage was to reuse the buffers of the last step in `reset()` and to fuse
the bias and the activation. A profile of one step showed that this cannot help:

| Step  | Kernels alone | Tape step | Overhead of the tape |
| ----- | ------------: | --------: | -------------------: |
| MNIST | 132 µs        | 142 µs    | about 5 µs, with the 5 µs SGD step excluded |
| SD19  | 10.1 ms       | 10.1 ms   | `reset()` takes 4 µs |

The time is in the matmuls. The forward matmul of SD19 ran at 1180 GFLOP/s, against 1640
GFLOP/s for a square product with the same number of operations. Its thread grid was the
cause: 4 x 4 blocks for 13 column panels, and each column of the weight packed four times.
The new grid rule estimates the time of each grid and picks 1 x 13 for this product. The
[matmul design](performance/matmul-design.md) describes the rule.

The SD19 epochs in an A/B test, three rounds of three epochs:

| Version                  | Median epoch | Mean epoch |
| ------------------------ | -----------: | ---------: |
| Hand-written (`88deeec`) | 5.06 s       | 5.05 s     |
| Tape, old grid           | 5.09 s       | 5.27 s     |
| Tape, new grid           | 4.70 s       | 4.83 s     |

Loss and accuracy were the same in every epoch: the grid changes which thread calculates a
block, not the order of the sums. Buffer reuse and the fused bias and activation are not
done. They would save at most the few microseconds of overhead above.

### What stage 6 showed

`summary()` gives the kept values and three totals, `write_dot` writes Graphviz, and
`write_json` writes a file for the [tape viewer](guide/visualize.md). Each operation now
names the values its backward function reads. A test compares the summary of a small network
with its exact text, and checks the DOT and JSON output.

The viewer was checked with the SD19 tape and with a graph that has a skip connection, a
layer used twice and long names. An edge that skips columns arcs above the rows, so it does
not run behind the boxes between its ends.

Two bugs came up while writing the snippet and the tests. Both are the same problem: the
tape holds views, and Mojo frees a value after its last use.

- A script that records one step and does not use the model after it frees the parameters
  before the backward pass writes their gradients. Tensor memory is now reference-counted:
  views, slices, NumPy views and `ParamRef`s keep it alive, so the tape keeps everything it
  recorded. `unsafe_ptr()` returns a pointer that carries the tensor's origin, so Mojo keeps
  the tensor alive while the pointer is used. The kernels take pointers of any origin.
- A test from stage 1 wrote to a tensor after its last use. It corrupted the heap silently,
  because each test file runs in its own process. All test files now pass in one process too.

## Convolutions and memory

After autograd, Ember gained `conv2d`, `max_pool2d` and two CNN experiments, then cut the memory of a step and
sped up the convolution. The numbers are for one machine (8-core Ryzen 7 9850X3D, WSL2).

| Work | Result |
| ---- | ------ |
| Byte images, converted per batch. NumPy views instead of copies | SD19 MLP: 1.4 GB process memory, against 1.7 GB for PyTorch. |
| Conv split by images across cores, each core in 1 MB chunks | MNIST CNN: 9.1 s to 4.4 s per epoch. |
| The backward pass frees values and gradients after their last use, with `retain`, `shape` and `peak_bytes` | SD19 CNN, batch 128: the tape peak fell from 1.09 GB to 545 MB. |
| `relu_` overwrites its input | Peak 411 MB. |
| Elementwise backward functions reuse the output gradient (`take_grad`) | Peak 335 MB, set by the last pooling layer. Process memory 1.60 GB, against 2.07 GB for PyTorch. |
| im2col and col2im as one shifted copy of the plane. One pass for all conv gradients | MNIST CNN: 4.25 s to 3.46 s per epoch, against 3.12 s for PyTorch. |

Buffer reuse across steps was measured and dropped. Mojo's allocator already reuses the
memory, so a step has almost no page faults. The kernel's share of the CPU time is 2 to 5 %.

## CPU scaling

| Work | Result |
| ---- | ------ |
| Inference benchmark: `benchmark_inference.mojo` and `.py`, median µs per layer at any batch (`-D BATCH=n`) | Batch 1: MNIST CNN 70 µs against 80–112 µs for PyTorch, SD19 CNN 450 µs against 490–620 µs. |
| Elementwise loops, `gather` and the conv split use the physical cores | A parallel region with 15 workers cost 300 µs even when empty, with 8 about 5–30 µs. SD19 batch 64: `relu3` 387 to 115 µs, `pool1` 701 to 323 µs. |
| Linear layers with 1 to 4 rows use dot products split by columns, not the GEMM | Batch 1: `fc1` 66 to 11 µs (MNIST), 381 to 61 µs (SD19). |
| Conv splits each image into bands of output rows when the batch has fewer images than cores. It does the same when one image's im2col buffer is larger than 1 MB | Batch-1 conv uses all cores. SD19 `conv2`: 210 to 124 µs. The scratch memory of a core no longer grows with the image. |
| Tensors of 2 MiB or more ask Linux for transparent huge pages | The SD19 forward at batch 64 took 15.6–22.5 ms, depending on how many page faults the heap layout caused (80,000 to 1,000,000). Now 13.3–17 ms with about 6,000. A cache of freed buffers was slower (18.2 ms) and held 40 MB more. |
| The trainers memory-map their image files (`mmap_mode="r"`) | The page cache holds the images, so the system can reclaim them and a dataset larger than the RAM trains. |
| `sum` adds blocks of 65,536 elements on all cores, each with four Float64 vectors, and then the block sums in order | One Float64 loop took 7.2 ms for 16.8 million float32 elements and 440 µs for 1 million: each addition waited for the one before. Now 130 µs and 29 µs. The blocks do not depend on the core count, so neither does the result. Threads start from 1 million elements per task: below that one thread is faster. |
| `x ** 0.5` and `Tensor.sqrt()` run the square root, `x ** 2` a product | The general power takes 10 ns per element on the CPU: 653 µs for 65,536 elements, against 3.5 µs for the root. PyTorch makes the same exchange. On the GPU the power was no slower. |
| `log` for formulas (`ember.kernels.cpu.activation.log`), within 0.76 ulp | The library's float32 `log` does not get faster with threads on the CPU (524,288 elements: 289 µs, against 102 µs). On the GPU it is 40,000 ulp off next to 1. [Measurements](performance/gpu-elementwise.md#log). |
| The gradient below `sum` and `mean` stays one number (`Tape.accumulate_uniform`). `map` reads it as a scalar | `sum(gelu(x))` forward and backward for 16.8 million elements: 1,295 µs to 855 µs on the GPU, where PyTorch takes 859 µs. On the CPU it went from 13.2 ms to 2.9 ms, together with the faster `sum`. The backward pass no longer writes and reads 64 MB of equal elements. |
| NumPy views check the array's type through `__array_interface__` | `str(array.dtype)` is Python code in NumPy and took 2.5 µs of each view. `ember.tanh` of 64 elements from Python: 7.9 µs to 3.1 µs. |

Two planned steps turned out differently:

- **Conv initialization.** The SD19 CNN's first epoch had a loss of 0.49 against 0.33 for
  PyTorch. Started from the same weights on the same batches, Ember and PyTorch give the
  same loss to four digits for the first steps. The running mean after 300 steps
  differs by 0.0003. The gap comes from the random initial weights. At this learning rate
  the first steps spike (a loss of 40 at step 2), and the size of the spikes depends on
  the draw.
- **Thread pool.** Workers that spin between parallel regions need to call a region's
  closure from a thread that already exists. Mojo 1.2 cannot turn a closure into a runtime
  function pointer ("capturing closures cannot be materialized as runtime values"), so
  this waits for the language. `parallelize` costs 5–30 µs per region on 8 cores. That
  keeps small layers such as the MNIST ReLUs at batch 64 2.7 to 4 times slower than
  PyTorch's. The cost depends on the calling thread: 2 to 5 µs from a thread of the Mojo
  runtime, 12 to 26 µs from another thread. This is why Python and a `mojo build` program
  were 17 to 28 % slower than `mojo run` on the MNIST CNN. From Python, a large step now
  runs its layers and its backward pass on a thread of the runtime. The first version did
  this for every step, and small models became slower: the 784-128-10 MLP took 240 µs per
  step and not 161 µs. See
  [the cost of a parallel region](performance/results/python.md#the-cost-of-a-parallel-region).

## The GPU backend

The plan was that a GPU backend can keep most of the tape and none of the CPU kernels.

| Part | On the GPU |
| ---- | ---------- |
| Tape, `keeps`, freeing in the backward pass, `relu_`, `take_grad`, `peak_bytes` | Kept. GPU memory is scarcer than RAM, so the freeing matters more. |
| Byte images converted per batch | Kept. Copying bytes moves 4 times less data over PCIe than float32. |
| The same graph at every step | Lets a step be captured once and replayed, which removes the launch cost of each kernel. It does on the GPU what a CPU thread pool would do. |
| im2col, the cache-tuned GEMM, the split across cores and bands | Not used. GPU kernels are new code. |

The work had five steps. [How the GPU kernels work](performance/gpu-kernels.md) describes the
kernels as they are now.

1. **A tensor that knows its device.** A tensor's shared buffer records its `Device`,
   so views and slices keep it. `Tensor.to(device)`, `.cpu()` and `.gpu()` copy explicitly.
   `Tensor.zeros(shape, device)`, `fill` and `copy()` work on the GPU. Host code reads
   memory only through `unsafe_ptr()` and a few accessors, which stop the process with a
   message for a GPU tensor. On the CPU the check costs nothing measurable. Ember compiles
   its GPU code only when Mojo finds a GPU, so it still builds on machines without one.
   Not done: an operation that does not support a device stops the process. It does not
   raise an error. See the [known limits](roadmap.md#known-limits).
2. **A caching allocator.** The plan was a pool for freed buffers, because GPU allocation is
   slow. Ember did not write one: Mojo's device context allocates each buffer. A captured
   step makes its buffers once, during the recording.
3. **Elementwise kernels, reductions and pooling.** Simple and memory-bound: a first test of
   the device dispatch. The elementwise kernels are in `ember.kernels.gpu.elementwise`: the
   tensor operators (`+ - * / **`, with a tensor or a scalar), `relu`, `relu_`,
   `relu_backward`, `sigmoid` and `tanh` run on the device of their input. They apply the
   CPU's SIMD formulas, 4 elements per thread, and agree with the CPU to 2.5e-6 relative
   (`**`) or better. On the RTX 5060 Ti a large `add` moves 340-350 GB/s, 78 % of the
   memory's 448 GB/s. A small one cost about 15 µs then, mostly to allocate the output. Tensors on two devices, or a failed launch, stop the process: these
   operators cannot raise.

   `ember.ops.sum` (accumulated in Float64) and `sum_rows`
   (the bias gradient) run on either device, and so do `max_pool2d` and
   `max_pool2d_backward`, which raise an error for inputs on two devices. None uses atomics,
   so each result is the same on every run. Pooling matches the CPU exactly, ties included.
   `sum_rows` adds the rows in chunks, so it differs from the CPU by rounding (1.2e-5
   relative over 131,072 rows). On SD19-sized inputs (64 x 16 x 128 x 128):

   | Operation | CPU | GPU | GPU bandwidth |
   | --------- | --: | --: | ------------: |
   | `max_pool2d` | 341 µs | 187 µs | 450 GB/s |
   | `max_pool2d_backward` | 2207 µs | 408 µs | 370 GB/s |
   | `sum` | 130 µs | 172 µs | 390 GB/s |
   | `sum_rows`, 131,072 x 128 | 731 µs | 190 µs | 353 GB/s |

   Against PyTorch 2.15 (CUDA 13.2) on the same card, elementwise operations, `sum` and
   `sum_rows` run within 3% of it. Max pooling is 1.7x faster forward and 1.8x
   backward. Elementwise kernels use 16-byte loads when every pointer is 16-byte aligned,
   as new buffers are. Misaligned views use 4-byte loads.
4. **Matmul and convolution, as structured kernels.** Modular's [Structured Mojo
   Kernels](https://www.modular.com/blog/structured-mojo-kernels-part-1-peak-performance-half-the-code)
   series (four parts, March to April 2026) splits a GPU kernel into three parts with fixed
   interfaces: [TileIO, TilePipeline and
   TileOp](https://www.modular.com/blog/structured-mojo-kernels-part-2-the-three-pillars).
   TileIO moves tiles from memory to shared memory, TilePipeline synchronizes the producers and
   consumers of a tile, and TileOp runs the matrix instructions. A convolution is then a matmul
   with a different loader. The loader computes the im2col addresses while it loads, so the
   im2col matrix is never written to memory. That is about 130 new lines instead of a separate
   kernel of about 870 ([part
   3](https://www.modular.com/blog/structured-mojo-kernels-part-3-composition-in-practice)).

   Part 4 recommends starting with [a portable kernel and specializing
   it](https://www.modular.com/blog/structured-mojo-kernels-part-4-portability-and-the-road-ahead)
   for each GPU family. Ember follows the same order: first a portable kernel with the same
   three-part split, then specialized parts where a profile shows the need.

   The result: `matmul` and the three passes of `conv2d` run on the GPU with Ember's own float32
   SIMT kernels. One tiled kernel serves both. Operand types say where each element is (the
   copies, TileIO). A `cp.async` pipeline of 2 to 6 stages overlaps them with the
   multiplications (TilePipeline). Each thread multiplies an 8 x 16 or smaller block of
   results (TileOp). Convolutions with 1 to 4 input channels use direct kernels for the passes
   whose products have too few rows or columns.

   On an RTX 5060 Ti the measured matrix products take at most 5.1% longer than cuBLAS (with
   TF32 off). The measured convolution passes take at most 1.1% longer than cuDNN, and most of
   them 20 to 55% less. [Matrix product](performance/gpu-matmul.md)
   has the numbers.

   Float32 products can also run on tensor cores in TF32, and bfloat16 products in bfloat16.
   [Tensor cores (TF32)](performance/gpu-tensor-cores.md#tensor-cores-tf32) and
   [Tensor cores (bfloat16)](performance/gpu-tensor-cores.md#tensor-cores-bfloat16) have the
   numbers. bfloat16 convolutions with a kernel 3 columns wide and stride 1 also run on the
   tensor cores in bfloat16. Their threads load whole windows into registers and shift the
   kernel columns out of them ([Convolutions in
   bfloat16](performance/gpu-tensor-cores.md#convolutions-in-bfloat16)).
5. **Step capture.** Every operation of a training step runs on the GPU, including the
   loss and the optimizers. `capture` records a step as a CUDA graph to replay. Captured
   steps of the MNIST MLP and CNN run as fast as PyTorch's CUDA graphs or up to a quarter faster.
   [Step capture](performance/gpu-training.md#step-capture) has the numbers.

Limits of the series for Ember:

- The results are for data-center GPUs: NVIDIA Blackwell (B200), and AMD MI300X and MI355X.
  The series gives no AMD speed numbers and nothing for consumer GPUs or for CPUs.
- The posts call TileIO, TilePipeline and TileOp "pattern names, not library APIs". The
  structs that implement them are in Modular's open-source kernel library. The posts do not
  say whether those structs are a stable interface. Ember copies the split, not the structs,
  unless they become a stable API.
- Attention is future work there. Ember plans it for
  [version 0.9](roadmap.md#09-the-transformer).
