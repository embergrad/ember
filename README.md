# Ember 🔥

Ember is a tensor and neural network library written in [Mojo](https://mojolang.org).
Build models in Mojo or Python, pass in NumPy arrays, and train with automatic
differentiation. Ember implements its own SIMD kernels for CPUs and CUDA kernels
for NVIDIA GPUs, including tensor core matrix products and BF16 convolutions.

[GPU benchmarks](https://nico-byte.github.io/ember/performance/results/) ·
[Contribute a GPU profile](docs/performance/gpu-tuning.md) |
[GPU rental playbook](docs/performance/gpu-playbook.md)

**Documentation: [nico-byte.github.io/ember](https://nico-byte.github.io/ember/)**

Requires **Mojo 1.3.0** and MAX 26.8.0 (pinned in `pyproject.toml`) and Linux or macOS.
On Windows, use WSL. Ember 0.5.3 was the last release for Mojo 1.2.0.

0.5.4 adds ten learning-rate schedulers in Mojo and Python: `StepLR`,
`MultiStepLR`, `ExponentialLR`, `LinearLR`, `CosineAnnealingLR`,
`CosineAnnealingWarmRestarts`, `LambdaLR`, `ReduceLROnPlateau`, `SequentialLR`
and `OneCycleLR`, which also cycles momentum. They compute rates on the host,
also update captured CUDA graphs, and match PyTorch 2.15.0's rates on the same
machine. Checkpoints and saved files are unchanged; a scheduler saves its own
state with `state_dict(step=...)`. Unlike PyTorch, only warm restarts take
`step(epoch)`, and a scheduler resumes from saved state, not `last_epoch`.

Coming from 0.5.3, 0.5.4 also moves to Mojo 1.3.0 and MAX 26.8.0. A native
Mojo program that loads triton through Python, for example with a torch
optimizer's `step()`, crashes under Mojo 1.3.0 unless it sets
`sys.modules['triton'] = None` before importing torch. Python programs are not
affected. See [Moving to 0.5.4](docs/project/moving-to-0.5.4.md).

## From Python

```sh
pip install ember-mojo
```

The training step below requires **Ember 0.4.0 or later**. Upgrading from 0.3.x?
See the [Python migration guide](docs/getting-started/python.md#moving-from-03x)
for the new layer, loss and optimizer imports.

```python
import numpy as np
import ember
from ember import nn
import ember.nn.functional as F

rng = np.random.default_rng(42)
x = rng.random((64, 784), dtype=np.float32)
labels = rng.integers(10, size=64, dtype=np.int64)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = ember.optim.Adam(model.parameters(), lr=1e-3)
tape = ember.autograd.Tape()
loss = F.cross_entropy(model(tape.input(x)), labels)
tape.backward(loss)
opt.step()
opt.zero_grad()
tape.reset()
```

The first import compiles the native extension and can take several minutes. See
[Use Ember from Python](https://nico-byte.github.io/ember/getting-started/python/).

### Training state in the 0.5.0 API

Modules track named parameters and registered buffers. `train()` and `eval()`
set the mode of child layers recursively. Move the model to its device before
building the optimizer. Python uses float32 master weights and supports a
BF16 tape for mixed precision.

```python
ember.checkpoint.save("run.npz", model, opt, step=1)
# In a new process, first recreate the model and optimizer in the same order.
completed = ember.checkpoint.load("run.npz", model, opt)
```

[Training checkpoints](docs/guide/save-load.md) include persistent buffers,
training and freeze flags, SGD or Adam state and Ember's random stream.
Save sampler and external RNG state separately. Recreate tapes and recapture
GPU graphs after loading. Mojo provides typed in-memory snapshots.
[Overlapping input uploads](docs/guide/pipeline.md) is opt-in through
`ember.data.BatchPipeline`.

## GPU tuning

Ember selects a kernel using the operation, tensor shape and GPU. The RTX 5060 Ti
and A100-SXM4-80GB have measured profiles. Other devices use the existing general heuristics.
Training never runs a tuning sweep. See the [developer guide](docs/performance/gpu-tuning.md)
for measurements, supported settings and instructions for testing another card.

## What's in it

- `Tensor[dtype]`: an N-D tensor with broadcasting, strided views and axis reductions. NumPy arrays come in through `ember.interop`: `from_numpy` copies, `numpy_view`
  does not.
- `map` compiles an elementwise formula into one loop or one GPU kernel.
  A single result takes up to eight inputs, two to four results up to twelve.
- `matmul` with `torch.matmul` semantics (1-D, 2-D, batched, broadcasting).
  `matmul_nt` and `matmul_tn` compute `a @ b.T` and `a.T @ b` without materializing
  the transpose.
- `autograd.Tape`: reverse-mode automatic differentiation. The forward pass records each
  operation on a tape, and `tape.backward(loss)` writes the gradients into the parameters.
- `nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.ReLU` (also in place), `nn.Sigmoid`,
  `nn.Tanh`, `nn.Flatten`, `nn.Sequential` and the `nn.Module` trait for models. MSE and
  cross-entropy losses.
- `optim.SGD` with momentum, `optim.Adam`, `optim.AdamW`, `optim.RMSprop` and
  `optim.Adagrad` follow the updates of `torch.optim`, with
  [parameter groups and gradient clipping](docs/guide/training.md#parameter-groups-and-gradient-clipping).
  Change a group's settings between CUDA graph replays without recapturing. See
  [Moving to 0.5.3](docs/project/moving-to-0.5.3.md).
- Python bindings for training on NumPy arrays (`pip install ember-mojo`).
- `ember.compile` in Python compiles a NumPy formula and derives its gradient
  for the tape. The 0.5.1 API also supports [fused parameter
  and state updates](docs/getting-started/python.md#update-a-parameter-and-its-state-together).

```mojo
from ember import Tensor, matmul
from ember.nn import Linear

def main() raises:
    var a = Tensor[DType.float32](64, 128)
    var b = Tensor[DType.float32](128, 32)
    a.rand()
    b.rand()
    var c = matmul(a, b)  # [64, 32]

    var layer = Linear[DType.float32](128, 10)
    var y = layer.forward(a)  # [64, 10]
```

## Usage

Browse the [runnable examples](examples/), [model experiments](experiments/README.md),
[YOLO-style object detector](experiments/yolo/README.md)
and [benchmark suite](benchmarks/README.md).

```sh
uv sync
make test         # compare matmul, layers and gradients against torch
make run          # run the Mojo quickstart
make bench        # GFLOP/s sweep, written to build/benchmarks/matmul_cpu.svg
make bench-gpu    # the same sweep on the GPU, written to build/benchmarks/matmul_gpu.svg
make bench-inference BATCH=64  # per-layer CNN inference
make benchmark-list            # list GPU suite cases
make test-benchmarks           # check benchmark tools and report validation
make mnist-data && make mnist
make sd19-data && make sd19
make test-python  # build the ember-mojo wheel and test it in a clean environment
make docs-serve   # this documentation at http://127.0.0.1:8000
```

## Performance

See the [versioned benchmark results](https://nico-byte.github.io/ember/performance/results/) for training throughput, accuracy and memory by GPU, model and precision.
Each report identifies the Ember and PyTorch builds and includes eager, CUDA graph
and compiled PyTorch baselines. To reproduce a run, see [experiments](experiments).

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).

## License

Ember is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 nico-byte. The
[NOTICE](NOTICE) file credits the code it adapts.
