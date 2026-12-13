# Ember 🔥

A small PyTorch-style tensor library written in [Mojo](https://mojolang.org), built around a
blocked, SIMD-vectorized and parallel matmul kernel.

**Documentation: [nico-byte.github.io/ember](https://nico-byte.github.io/ember/)**

Requires **Mojo 1.2.0** (pinned in `pyproject.toml`) and Linux or macOS. On Windows, use WSL.

## From Python

```sh
pip install ember-mojo
```

```python
import numpy as np, ember
c = ember.matmul(a, b)      # a @ b for float32/float64 arrays
y = ember.matmul_nt(a, w)   # a @ w.T without copying w.T

# Training: layers, a tape for the gradients, and an optimizer
model = ember.Sequential(ember.Linear(784, 128), ember.ReLU(), ember.Linear(128, 10))
opt = ember.Adam(model.parameters(), lr=1e-3)
tape = ember.Tape()
loss = ember.cross_entropy(model(tape.input(x)), labels)
tape.backward(loss); opt.step(); opt.zero_grad(); tape.reset()
```

The first import compiles Ember for your CPU (a few seconds). See
[Use Ember from Python](https://nico-byte.github.io/ember/getting-started/python/).

## What's in it

- `Tensor[dtype]`: an N-D row-major tensor with elementwise arithmetic, transposes, reshapes,
  2D views. NumPy arrays come in through `ember.interop`: `from_numpy` copies, `numpy_view`
  does not.
- `map`: a formula over the elements of up to eight tensors and scalars, compiled into one
  loop or one GPU kernel, with no temporary tensors.
- `matmul` with `torch.matmul` semantics (1-D, 2-D, batched, broadcasting), and `matmul_nt`
  for `a @ b.T` without copying `b.T`.
- `autograd.Tape`: reverse-mode automatic differentiation. The forward pass records each
  operation on a tape, and `tape.backward(loss)` writes the gradients into the parameters.
- `nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.ReLU` (also in place), `nn.Sigmoid`,
  `nn.Tanh`, `nn.Flatten`, `nn.Sequential` and the `nn.Module` trait for models. MSE and
  cross-entropy losses. `optim.SGD` and `optim.Adam`
  update the parameters from their gradients.
- The same training API from Python, on NumPy arrays (`pip install ember-mojo`).
- `ember.compile` in Python: a function of NumPy operations becomes one loop or one GPU
  kernel, with its derivative, on arrays and on the tape.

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

```sh
uv sync
make test         # compare matmul, layers and gradients against torch
make run          # matmul timings vs numpy/torch, plus a Linear demo
make bench        # GFLOP/s sweep, written to benchmark_results.svg
make bench-gpu    # the same sweep on the GPU, written to benchmark_gpu_results.svg
make mnist-data && make mnist
make sd19-data && make sd19
make test-python  # build the ember-mojo wheel and test it in a clean environment
make docs-serve   # this documentation at http://127.0.0.1:8000
```

## Performance

Mean GFLOP/s for square float32 matmuls on a Ryzen 7 9850X3D (Zen 5, 8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | NumPy (BLIS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | -----------: | ------------: |
| 200-1000  |   590 |              400 |          417 |           533 |
| 1000-2400 |  1348 |             1029 |         1060 |           771 |
| 2400-4000 |  1585 |             1375 |         1179 |           973 |

A 16384-1024-10 MLP on 128 x 128 NIST SD19 digits trains at 4.1 s per epoch in 1.4 GB with
Ember. PyTorch takes 13.4 s and 1.7 GB. A CNN on the same digits trains at 40 s against 132 s.
[`experiments/`](experiments) has all four models with their results. See [Benchmarks](https://nico-byte.github.io/ember/performance/benchmarks/)
for the method and a comparison with zentorch, and
[How the matmul works](https://nico-byte.github.io/ember/performance/matmul-design/)
for the kernel.

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).

## License

Ember is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 nico-byte. The
[NOTICE](NOTICE) file credits the code it adapts.
