# NVIDIA GeForce RTX 5060 Ti / Ember 0.4.1 / PyTorch 2.15.0+cu132

**Official release** based on v0.4.1 at `5f4607c88d9270df78315391cec659502f6ae6c3`. 38 GPU tests passed. The GPU used the matched profile.

Benchmark suite 1.0. Started 2026-12-14 UTC. Measured with the [official Ember 0.4.1 wheel](https://github.com/nico-byte/ember/releases/tag/v0.4.1) on an RTX 5060 Ti (16 GB) under WSL2 with an AMD Ryzen 7 9850X3D. Processes shared compiler caches. Each mode started training from scratch after the initial three-epoch attempt, in the same case order.

Compute capability 12.0, 36 SMs, driver 621.40, PyTorch CUDA 13.2, cuDNN 92600, Mojo 1.2.0, Python 3.12.13 and NumPy 2.3.4.

## Findings

All 84 modes completed ten epochs and met the accuracy threshold. Each
throughput estimate uses nine steady epochs. Ember led all six CNN comparisons
in this run, from 1.04× to 1.68× the fastest qualifying PyTorch mode. On the
SD19 BF16 CNN both reached 95.73% accuracy. Ember processed 19,927 images/s
and compiled PyTorch processed 11,889. PyTorch led the SD19 FP32 and TF32
MLPs. Close MLP results have overlapping ranges.

The initial three-epoch run had a PyTorch process failure after the MNIST
BF16 CNN reduce-overhead case. The results here come entirely from the
independent ten-epoch run. The two windows below use that same run.

## Steady training throughput

One completed run per measured mode, 10 epochs each. Values are median images per second after excluding the first epoch and epochs with additional compiler events. Parentheses give the observed range across those epochs. Each side uses its fastest mode within one percentage point of eager PyTorch final accuracy or better. Accuracy is shown as Ember / PyTorch. Ratios above 1 favor Ember. A dash means no eligible Ember mode.

| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP FP32 | 64 | graph **231,389** (176,494–321,616) | graph **200,647** (153,595–289,096) | 1.15x | 97.87 / 97.86 |
| MNIST MLP TF32 | 64 | graph **270,427** (198,153–357,377) | graph **232,207** (209,401–369,547) | 1.16x | 97.85 / 97.89 |
| MNIST MLP BF16 | 64 | graph **268,382** (198,339–372,822) | graph **263,574** (238,890–301,139) | 1.02x | 97.90 / 97.85 |
| MNIST CNN FP32 | 64 | graph **99,121** (95,155–104,867) | graph **81,323** (78,147–84,438) | 1.22x | 99.16 / 99.10 |
| MNIST CNN TF32 | 64 | graph **111,624** (100,382–114,595) | graph **94,906** (87,684–99,735) | 1.18x | 99.15 / 99.11 |
| MNIST CNN BF16 | 64 | graph **149,319** (130,303–162,288) | graph **92,371** (89,543–97,555) | 1.62x | 99.11 / 99.18 |
| SD19 MLP FP32 | 128 | graph **47,482** (45,866–48,648) | max-autotune **49,714** (46,570–51,096) | 0.96x | 92.27 / 92.38 |
| SD19 MLP TF32 | 128 | graph **54,682** (52,441–56,499) | graph **56,722** (51,773–57,923) | 0.96x | 92.27 / 92.30 |
| SD19 MLP BF16 | 128 | graph **49,724** (47,373–51,012) | graph **48,927** (46,846–50,809) | 1.02x | 92.33 / 92.29 |
| SD19 CNN FP32 | 128 | graph **8,945** (8,902–9,609) | reduce-overhead **8,597** (8,058–8,639) | 1.04x | 95.53 / 95.66 |
| SD19 CNN TF32 | 128 | graph **10,651** (10,190–10,714) | max-autotune **8,785** (8,672–8,906) | 1.21x | 95.50 / 95.36 |
| SD19 CNN BF16 | 128 | graph **19,927** (19,492–20,292) | compile **11,889** (11,555–12,293) | 1.68x | 95.73 / 95.73 |

## What changes after epoch three?

These CNN comparisons use the same ten-epoch run and hold the execution
mode fixed at each framework’s fastest qualifying mode over the full run.
The early window uses epochs 2–3. The longer window includes those same
epochs and extends through epoch 10. Both columns show median images/s.
The last columns show test accuracy at the end of each window.

| CNN | Framework | Mode | Epochs 2–3 | Epochs 2–10 | Accuracy at 3 | Accuracy at 10 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MNIST FP32 | Ember | graph | 101,994 | 99,121 | 98.89% | 99.16% |
| MNIST FP32 | PyTorch | graph | 81,261 | 81,323 | 98.93% | 99.10% |
| MNIST TF32 | Ember | graph | 107,489 | 111,624 | 98.83% | 99.15% |
| MNIST TF32 | PyTorch | graph | 90,557 | 94,906 | 98.89% | 99.11% |
| MNIST BF16 | Ember | graph | 132,790 | 149,319 | 98.86% | 99.11% |
| MNIST BF16 | PyTorch | graph | 94,711 | 92,371 | 98.80% | 99.18% |
| SD19 FP32 | Ember | graph | 8,919 | 8,945 | 94.64% | 95.53% |
| SD19 FP32 | PyTorch | reduce-overhead | 8,349 | 8,597 | 94.63% | 95.66% |
| SD19 TF32 | Ember | graph | 10,667 | 10,651 | 94.92% | 95.50% |
| SD19 TF32 | PyTorch | max-autotune | 8,773 | 8,785 | 94.94% | 95.36% |
| SD19 BF16 | Ember | graph | 20,110 | 19,927 | 94.81% | 95.73% |
| SD19 BF16 | PyTorch | compile | 12,091 | 11,889 | 94.90% | 95.73% |

## Matched modes and compiled PyTorch

Each ratio divides Ember throughput by PyTorch throughput. The last column compares Ember graph replay with the fastest eligible compiled PyTorch model. A dash indicates an accuracy exclusion.

| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |
| --- | ---: | ---: | --- | ---: |
| MNIST MLP FP32 | 1.50x | 1.15x | reduce-overhead | 3.25x |
| MNIST MLP TF32 | 1.65x | 1.16x | reduce-overhead | 3.66x |
| MNIST MLP BF16 | 1.59x | 1.02x | max-autotune | 4.13x |
| MNIST CNN FP32 | 1.37x | 1.22x | max-autotune | 1.49x |
| MNIST CNN TF32 | 1.15x | 1.18x | reduce-overhead | 1.58x |
| MNIST CNN BF16 | 1.32x | 1.62x | max-autotune | 2.39x |
| SD19 MLP FP32 | 1.02x | 1.04x | max-autotune | 0.96x |
| SD19 MLP TF32 | 0.98x | 0.96x | reduce-overhead | 1.05x |
| SD19 MLP BF16 | 1.06x | 1.02x | reduce-overhead | 1.08x |
| SD19 CNN FP32 | 1.43x | 1.43x | reduce-overhead | 1.04x |
| SD19 CNN TF32 | 1.43x | 1.44x | max-autotune | 1.21x |
| SD19 CNN BF16 | 1.73x | 1.77x | default | 1.68x |

## Kernel and fusion checks

The [18 kernel comparisons](comparison.json) time Ember 0.4.0 and 0.4.1
in both orders over three rounds. Ratios divide new time by old time,
so lower is faster. We [repeated eight cases](repeat.json) where either
the pooled or paired ratio exceeded 1.05. Each repeat used eight pairs
across four CPU affinities, dropping the first 12 of 36 samples per process.

Three paired geometric means still exceeded 1.05. The TF32 matrix product
with transposed right operand (64 × 3136 × 128) took 9.0% longer, the 3×3
input gradient took 7.8% longer and the 1×1 weight gradient took 7.0% longer.
These synchronized timings include host dispatch. The five
[captured weight-gradient medians](graph.json) were within 1.6% of 0.4.0.
The ordinary timing differences remain open for investigation.

The [Ember](fused-ember.csv) and [PyTorch](fused-torch.csv) fused operation
measurements cover nine formulas at three sizes each. Times are in microseconds.

## How to read this run

The timer includes CPU batch preparation, copies, forward and backward passes, SGD and reading the loss. Evaluation and initial setup are separate. PyTorch compile modes compile the model with eager SGD. Small differences need a repeat in reverse order. Mode selection is specific to each row.

- [Mode table](summary.csv) includes step time, setup, first step, compilation, loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks and includes other GPU activity.
- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.
- [Epoch records](epochs.jsonl) give the individual measurements.
- [Environment](metadata.json) identifies the platform, checkout, installed Ember source and training script hashes. The checkout identifies the base of the harness.
- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).
