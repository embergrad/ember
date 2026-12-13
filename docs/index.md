# Ember

Ember is a tensor and neural network library written in [Mojo](https://mojolang.org).
Build models in Mojo or Python, pass in NumPy arrays, and train with automatic
differentiation. Ember implements its own SIMD kernels for CPUs and CUDA kernels
for NVIDIA GPUs, including tensor core matrix products and BF16 convolutions.

Explore the [GPU kernel benchmarks](performance/gpu-kernels.md) or
[measure a GPU and contribute a profile](performance/gpu-tuning.md).

```mojo
--8<-- "docs/snippets/quickstart.mojo:matmul"
```

## What Ember contains

- **`Tensor[dtype]`**: an N-dimensional row-major tensor on the CPU or on a GPU, with
  elementwise arithmetic, transposes, reshapes, 2D views and a copy from NumPy.
- **`map`**: a formula over the elements of up to eight tensors and scalars, compiled into
  one loop or one GPU kernel.
- **`matmul`**: matrix products with the semantics of `torch.matmul`, including
  batches and broadcasting.
- **`matmul_nt`**: `a @ b.T` without a copy of `b.T`.
- **`autograd.Tape`**: reverse-mode automatic differentiation. The forward pass records each
  operation on a tape. `tape.backward(loss)` runs the backward functions in reverse order.
- **`nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.Sequential`, `nn.Module`**: layers and
  models whose parameters the tape trains.
- **`optim.SGD`, `optim.Adam`**: optimizers that update the parameters of the layers.
- **GPU kernels**: every operation of a training step runs on the GPU. `capture` records a
  step once and replays it with one call. Float32 products can run on tensor cores in TF32,
  and a tape can compute a step in bfloat16.
- **Python**: `pip install ember-mojo` gives the same training API on NumPy arrays.
  `ember.compile` turns a Python function into one loop or one GPU kernel.

The [autograd design](autograd/design.md) describes how the tape works, and the
[training guide](guide/training.md) shows a complete training step.
[How the GPU kernels work](performance/gpu-kernels.md) describes the kernels, and
[Use Ember from Python](getting-started/python.md) the Python package.

## Headline numbers

Mean GFLOP/s for square float32 matrices on a Ryzen 7 9850X3D (8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | ------------: |
| 200-1000  |   590 |              400 |           533 |
| 1000-2400 |  1348 |             1029 |           771 |
| 2400-4000 |  1585 |             1375 |           973 |

The [benchmarks page](performance/benchmarks.md) gives the method, more libraries and the
full curve. A 16384-1024-10 network on [NIST SD19 digits](experiments/sd19.md) trains in
4.1 s per epoch in 1.4 GB with Ember. PyTorch takes 13.4 s and 1.7 GB.

## Where to go next

<div class="grid cards" markdown>

- **[Install](getting-started/install.md)**: get Mojo 1.2 and run the tests.
- **[Quickstart](getting-started/quickstart.md)**: tensors, matmul and a layer in five minutes.
- **[The GPU](guide/gpu.md)**: devices, tensor cores and how to measure time.
- **[Use Ember from Python](getting-started/python.md)**: training, the GPU and your own formulas.
- **[How the matmul works](performance/matmul-design.md)**: tiles, packing, caches, threads.
- **[How the GPU kernels work](performance/gpu-kernels.md)**: the kernels and their speed.
- **[Roadmap](roadmap.md)**: the road to version 1.0 and the known limits.
- **[API reference](reference/index.md)**: every public type and function.

</div>
