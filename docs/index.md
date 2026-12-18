# Ember

Ember is a tensor and neural network library written in [Mojo](https://mojolang.org).
Build models in Mojo or Python, pass in NumPy arrays, and train with automatic
differentiation. Ember implements its own SIMD kernels for CPUs and CUDA kernels
for NVIDIA GPUs, including tensor core matrix products and BF16 convolutions.

Explore the [benchmark results](performance/results.md) or
[measure a GPU and contribute a profile](performance/gpu-tuning.md).

```mojo
--8<-- "examples/quickstart.mojo:matmul"
```

## What Ember contains

- **`Tensor[dtype]`**: an N-dimensional row-major tensor on the CPU or on a GPU, with
  elementwise arithmetic, transposes, reshapes, 2D views and a copy from NumPy.
- **`map`** compiles an elementwise formula into one loop or one GPU kernel.
  A single result takes up to eight inputs, two to four results up to twelve.
- **`matmul`**: matrix products with the semantics of `torch.matmul`, including
  batches and broadcasting.
- **`matmul_nt`** and **`matmul_tn`** compute `a @ b.T` and `a.T @ b`
  without materializing the transpose.
- **`autograd.Tape`**: reverse-mode automatic differentiation. The forward pass records each
  operation on a tape. `tape.backward(loss)` runs the backward functions in reverse order.
- **`nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.Sequential`, `nn.Module`**: layers and
  models whose parameters the tape trains.
- **`optim.SGD`, `optim.Adam`** support [parameter groups](guide/training.md#parameter-groups-and-gradient-clipping)
  from 0.5.2. Change rates between GPU graph replays and clip gradients
  by global L2 norm or element value before each update.
- **[Training state](guide/save-load.md)** in the 0.5.0 API includes named
  parameters, persistent buffers, recursive training modes, optimizer history
  and Ember's random stream. Python saves numeric NPZ checkpoints. Mojo uses
  typed in-memory snapshots. Keep the data cursor and sampler state separately.
- **GPU kernels**: `capture` records a
  step once and replays it with one call. Float32 products can run on tensor cores in TF32,
  and a tape can compute a step in bfloat16.
- **Python**: `pip install ember-mojo` provides training on NumPy arrays.
  `ember.compile` turns a Python function into one loop or one GPU kernel.
  The 0.5.1 API adds [tuple formulas for parameter updates](getting-started/python.md#update-a-parameter-and-its-state-together).
  Python modules keep float32 master weights. Move them before optimizer
  construction and recapture training graphs after restoring a checkpoint.

The [autograd design](autograd/design.md) describes how the tape works, and the
[training guide](guide/training.md) shows a complete training step.
[How the GPU kernels work](performance/gpu-kernels.md) describes the kernels, and
[Use Ember from Python](getting-started/python.md) the Python package.

## Performance

Compare [training results by device and software version](performance/results.md).
Each report includes the execution modes, accuracy and underlying measurements.
The [GPU playbook](performance/gpu-playbook.md) explains how to reproduce a run.

## Where to go next

<div class="grid cards" markdown>

- **[Install](getting-started/install.md)**: get Mojo 1.2 and run the tests.
- **[Quickstart](getting-started/quickstart.md)**: tensors, matmul and a layer in five minutes.
- **[The GPU](guide/gpu.md)**: devices, tensor cores and how to measure time.
- **[Use Ember from Python](getting-started/python.md)**: training, the GPU and your own formulas.
- **[How the matmul works](performance/matmul-design.md)**: tiles, packing, caches, threads.
- **[How the GPU kernels work](performance/gpu-kernels.md)** covers dispatch, memory access and kernel design.
- **[Roadmap](roadmap.md)**: the road to version 1.0 and the known limits.
- **[API reference](reference/index.md)**: every public type and function.

</div>
