# NVIDIA A100-SXM4-80GB / Ember 0.3.9 / PyTorch 2.15.0+cu132

**Official release** based on v0.3.9 at `12914abbda8e9df7a717378438c1f22c83f19885`. 29 GPU tests passed. The GPU used the matched profile.

Benchmark suite 1.0. Started 2026-12-14 UTC. Measured with the [official Ember 0.3.9 wheel](https://github.com/nico-byte/ember/releases/tag/v0.3.9) on a rented NVIDIA A100-SXM4-80GB at a 400 W power limit. The host used an AMD EPYC 7513 with 8 OpenMP and MKL threads. The default case order followed a BF16 smoke test. Compiler caches were shared across processes.

Compute capability 8.0, 108 SMs, driver 615.71.09, PyTorch CUDA 13.2, cuDNN 92600, Mojo 1.2.0, Python 3.12.3 and NumPy 2.3.4.

## Findings

On the SD19 CNN, Ember eager reached 27,954 images/s in BF16. PyTorch
reached 25,211 with `reduce-overhead` at the same final accuracy of 94.79%.
Compiled PyTorch led on this model in FP32 and TF32. On the MNIST CNN,
Ember graph replay led in all three precisions.

The SD19 MLP completed all 1,404 FP32 training steps under graph replay.
The best FP32 throughputs differed by less than 1%. Several MLP ranges
overlap. The two steady epochs in a single run cannot establish a reliable
winner for close results.

The container reported a CPU memory placement warning from the allocator
(`mbind`). All GPU tests passed and all modes met the accuracy threshold.
The rental denied Nsight hardware counter access. Kernel comparisons use
synchronized warm timings.

## Steady training throughput

One completed run per measured mode, 3 epochs each. Values are median images per second after excluding the first epoch and epochs with additional compiler events. Parentheses give the observed range across those epochs. Each side uses its fastest mode within one percentage point of eager PyTorch final accuracy or better. Accuracy is shown as Ember / PyTorch. Ratios above 1 favor Ember. A dash means no eligible Ember mode.

| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP FP32 | 64 | graph **329,022** (325,872–332,173) | graph **303,298** (293,594–313,001) | 1.08x | 97.41 / 97.41 |
| MNIST MLP TF32 | 64 | graph **324,828** (290,409–359,246) | graph **324,160** (297,170–351,150) | 1.00x | 97.42 / 97.40 |
| MNIST MLP BF16 | 64 | graph **297,260** (287,628–306,892) | graph **290,624** (257,111–324,138) | 1.02x | 97.42 / 97.40 |
| MNIST CNN FP32 | 64 | graph **122,703** (120,754–124,651) | graph **105,817** (104,691–106,943) | 1.16x | 98.92 / 98.95 |
| MNIST CNN TF32 | 64 | graph **126,208** (124,850–127,566) | graph **122,253** (120,233–124,273) | 1.03x | 98.87 / 98.87 |
| MNIST CNN BF16 | 64 | graph **152,201** (148,304–156,098) | graph **123,196** (122,672–123,720) | 1.24x | 98.82 / 98.89 |
| SD19 MLP FP32 | 128 | graph **56,228** (56,027–56,428) | graph **56,573** (56,407–56,738) | 0.99x | 90.70 / 90.65 |
| SD19 MLP TF32 | 128 | graph **74,114** (67,303–80,925) | graph **71,456** (66,073–76,839) | 1.04x | 90.67 / 90.70 |
| SD19 MLP BF16 | 128 | graph **63,215** (61,784–64,647) | graph **68,072** (67,096–69,048) | 0.93x | 90.69 / 90.60 |
| SD19 CNN FP32 | 128 | graph **16,421** (16,136–16,706) | max-autotune **18,321** (18,193–18,449) | 0.90x | 94.71 / 94.78 |
| SD19 CNN TF32 | 128 | graph **17,219** (17,034–17,403) | reduce-overhead **21,413** (21,211–21,615) | 0.80x | 94.84 / 94.85 |
| SD19 CNN BF16 | 128 | eager **27,954** (27,444–28,463) | reduce-overhead **25,211** (25,055–25,367) | 1.11x | 94.79 / 94.79 |

## Matched modes and compiled PyTorch

Each ratio divides Ember throughput by PyTorch throughput. The last column compares Ember graph replay with the fastest eligible compiled PyTorch model. A dash indicates an accuracy exclusion.

| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |
| --- | ---: | ---: | --- | ---: |
| MNIST MLP FP32 | 2.43x | 1.08x | max-autotune | 4.11x |
| MNIST MLP TF32 | 2.20x | 1.00x | max-autotune | 3.97x |
| MNIST MLP BF16 | 2.46x | 1.02x | reduce-overhead | 4.08x |
| MNIST CNN FP32 | 2.04x | 1.16x | max-autotune | 1.79x |
| MNIST CNN TF32 | 3.06x | 1.03x | max-autotune | 1.73x |
| MNIST CNN BF16 | 2.43x | 1.24x | max-autotune | 2.14x |
| SD19 MLP FP32 | 1.05x | 0.99x | default | 1.06x |
| SD19 MLP TF32 | 1.10x | 1.04x | max-autotune | 1.32x |
| SD19 MLP BF16 | 1.11x | 0.93x | reduce-overhead | 1.15x |
| SD19 CNN FP32 | 1.10x | 1.08x | max-autotune | 0.90x |
| SD19 CNN TF32 | 0.92x | 0.94x | reduce-overhead | 0.80x |
| SD19 CNN BF16 | 1.39x | 1.30x | reduce-overhead | 1.09x |

## Kernel measurements

The [18 paired comparisons](comparison.json) used Ember's general settings
and its shipped A100 profile on the same GPU. Each comparison ran three
rounds in both orders. The table gives median microseconds per call for
the four BF16 cases targeted by this profile. Each used a batch of 64,
32 input channels, 14 × 14 pixels and 64 output channels.

| Operation | General (µs) | A100 (µs) | Speedup |
| --- | ---: | ---: | ---: |
| 1 × 1 forward | 26.97 | 9.13 | 2.95× |
| 1 × 1 weight gradient | 58.51 | 18.56 | 3.15× |
| 3 × 3 stride-2 forward | 33.01 | 9.92 | 3.33× |
| 3 × 3 stride-2 weight gradient | 44.42 | 24.64 | 1.80× |

The [tuning sweep](card.report.json) covered all 12 settings and selected
the [existing profile](card.json) unchanged. These ratios compare two Ember
builds and describe individual operations.

## Fused formulas

The [Ember timings](fused-ember.csv) and [PyTorch timings](fused-torch.csv)
cover nine formulas at three sizes per framework. At 16,777,216 elements
Ember's fused normalization took 226.0 µs and compiled PyTorch took
238.5 µs. For SiLU the same comparison was 82.0 µs versus 81.9 µs.
Blank cells indicate implementations the benchmark did not time.

## How to read this run

The timer includes CPU batch preparation, copies, forward and backward passes, SGD and reading the loss. Evaluation and initial setup are separate. PyTorch compile modes compile the model with eager SGD. Small differences need a repeat in reverse order. Mode selection is specific to each row.

- [Mode table](summary.csv) includes step time, setup, first step, compilation, loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks and includes other GPU activity.
- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.
- [Epoch records](epochs.jsonl) give the individual measurements.
- [Environment](metadata.json) identifies the platform, checkout, installed Ember source and training script hashes. The checkout identifies the base of the harness.
- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).
