# Ember 🔥

Ember is a neural network framework written in [Mojo](https://mojolang.org).
You can write everything from the training loop to the GPU kernels in Mojo,
or build models in Python with NumPy. Both APIs use the same Mojo engine
for automatic differentiation and training on CPUs and NVIDIA GPUs.

Ember aims to make training in Mojo familiar to PyTorch users. Our
[performance goal](docs/roadmap.md) is to train five reference models on
CPU and GPU within 5% of PyTorch’s time while using less memory.

[Documentation](https://embergrad.github.io/ember/) ·
[Training guide](https://embergrad.github.io/ember/guide/training/) ·
[API reference](https://embergrad.github.io/ember/reference/) ·
[Examples](examples/)

## Install

```sh
pip install ember-mojo
```

Ember pins Mojo 1.3.0 and MAX 26.8.0. Use Linux, macOS or WSL 2.
The first `import ember` compiles the native extension and can take a few
minutes. For native Mojo, follow the [setup guide](docs/getting-started/install.md).

## GPU training over 30 epochs

On one RTX 5060 Ti, Ember’s median MNIST training time was **11–18% lower**
than PyTorch’s across two sets of five paired runs. On SD19, Ember took
**5.6–11.3% less time** across two pairs of runs. PyTorch’s median test
accuracy was 0.05 percentage points higher on MNIST and 0.03 points higher
on SD19.

Both Python APIs used FP32, identical starting weights and the same shuffled
batches (seed 42). We alternated which framework ran first within each set.
The tables show medians across all ten MNIST pairs and both SD19 pairs,
with the full range of total times in parentheses. Test accuracy and
training cross-entropy are from epoch 30.

### MNIST MLP

784 → 128 → 10, ReLU, batch 64, SGD at 0.1.

| Framework | Time/epoch | Total (range) | Test accuracy | Training loss |
| :--- | ---: | ---: | ---: | ---: |
| Ember | 0.195 s | 5.86 s (5.51–7.92) | 98.03% | 0.001296 |
| PyTorch | 0.236 s | 7.09 s (6.34–7.84) | 98.08% | 0.001294 |

Ember finished first in nine of ten pairs, taking up to 25.4% less time
than PyTorch. In the remaining pair, Ember took 15.6% more time. We don’t
know why some Ember runs took longer.

### NIST SD19 CNN

128 × 128 digits, three convolution and pooling blocks (16, 32, 64 channels),
a 128-unit hidden layer, batch 128, SGD at 0.02.

| Framework | Time/epoch | Total (range) | Test accuracy | Training loss |
| :--- | ---: | ---: | ---: | ---: |
| Ember | 6.277 s | 188.32 s (181.36–195.29) | 95.72% | 0.000417 |
| PyTorch | 6.853 s | 205.60 s (204.39–206.81) | 95.75% | 0.000361 |

**Test system (December 2026):** NVIDIA GeForce RTX 5060 Ti (16 GB), AMD
Ryzen 7 9850X3D, Ubuntu on WSL 2, driver 621.40, Mojo 1.3.0, MAX 26.8.0
and PyTorch 2.15.0+cu132.

Ember used CUDA graphs and a [kernel profile tuned for this card](docs/performance/gpu-tuning.md).
We used the fastest PyTorch settings we tested for each model: CUDA graphs
with cuDNN autotuning off for MNIST, and `torch.compile(mode="reduce-overhead")`
with autotuning on for SD19.

<details>
<summary>How we chose the settings and timed training</summary>

We tried both PyTorch modes above with cuDNN autotuning on and off, twice per
setting. We chose the lowest median training time over 30 epochs on MNIST
and three on SD19, then ran fresh 30-epoch comparisons on both.

The [comparison runner](benchmarks/readme.py) used the models and training steps from
[`train_gpu.py`](benchmarks/train_gpu.py). It kept each dataset in RAM
(60,000 training and 10,000 test images), warmed up for three steps, then
created a fresh model and recaptured any CUDA graph. We dropped the last
partial batch. Times include batch preparation, transfers and a synchronized
loss read per step. They exclude setup, warmup and evaluation. WSL driver
overhead varies.

To rerun both models on an NVIDIA GPU, start at the root of a Git checkout.
The runner selects the PyTorch modes above and defaults to 30 epochs.
Append `--epochs 1` to a training command for a quick check.

```sh
uv sync --frozen
make mnist-data sd19-data
uv run --frozen python benchmarks/readme.py mnist torch
uv run --frozen python benchmarks/readme.py sd19 torch
```

For the matching Ember runs, build the wheel from the same checkout:

```sh
make wheel
wheel=$(ls -t dist/*.whl | head -1)
uv run --frozen --with "$wheel" python benchmarks/readme.py mnist ember
uv run --frozen --with "$wheel" python benchmarks/readme.py sd19 ember
```

Repeat each pair, alternating which framework runs first, then compare
medians rather than relying on a single run.

The [GPU benchmark reports](https://embergrad.github.io/ember/performance/results/)
cover earlier releases and other execution modes.

</details>

## GPU matrix multiplication

The [matrix benchmark](benchmarks/matmul/gpu.mojo) measures square matrix
products separately from training. We grouped [two sweeps](benchmarks/matmul/rtx-5060-ti.csv)
by precision and side length (200–999, 1,000–2,399 and 2,400–3,999).
Ember averaged 5.5% more GFLOP/s for FP32 below 1,000. PyTorch averaged
1–9% more in the other five groups.

The right axes show throughput as a percentage of the estimated peak at the
median GPU clock measured under load in both sweeps. For FP32, 4,608 cores
× 2 FLOP per cycle × 2.812 GHz gives about 25,900 GFLOP/s. We use the same
peak for dense TF32, following [HMC’s estimate](https://hmc-tech.com/gpus/nvidia-geforce-rtx-5060-ti-16gb)
that FP32 and dense TF32 have equal throughput at the same clock.

![Ember and PyTorch matrix throughput in GFLOP/s and percent of peak by matrix size for FP32 and TF32](benchmarks/matmul/rtx-5060-ti.svg)

[Apache License 2.0](LICENSE) · [Credits](NOTICE)
