# NVIDIA GeForce RTX 5060 Ti / Ember 0.4.0 / PyTorch 2.15.0+cu132

**Official release** based on v0.4.0 at `786db6689d1019948e2b9b9e8e94282855d12c53`. 36 GPU tests passed. The GPU used the matched profile.

Benchmark suite 1.0. Started 2026-12-14 UTC. Measured with the [official Ember 0.4.0 wheel](https://github.com/nico-byte/ember/releases/tag/v0.4.0) on a GeForce RTX 5060 Ti (16 GB) under WSL2 with an AMD Ryzen 7 9850X3D. The default case order followed a BF16 smoke test. Processes shared compiler caches.

Compute capability 12.0, 36 SMs, driver 621.40, PyTorch CUDA 13.2, cuDNN 92600, Mojo 1.2.0, Python 3.12.13 and NumPy 2.3.4.

## Findings

Ember graph replay had the highest measured throughput in all six CNN
comparisons, ranging from 1.14× to 1.56× the fastest qualifying PyTorch
mode. On the SD19 CNN in BF16, Ember processed 19,997 images/s at 94.81%
accuracy and PyTorch max-autotune processed 12,780 at 94.90%.

PyTorch led five of six MLP comparisons. The largest gap was on the MNIST
MLP in BF16, where both used graph replay and Ember reached 75% of PyTorch
throughput. The MNIST TF32 MLP ranges overlap. The SD19 FP32 MLP completed
all 1,404 steps under Ember graph replay and reached 90.70% accuracy.

All 84 modes met the accuracy threshold. PyTorch reported insufficient SMs
for GEMM autotuning in 12 runs. Each mode has only two steady epochs,
so small differences need repeated measurements.

## Steady training throughput

One completed run per measured mode, 3 epochs each. Values are median images per second after excluding the first epoch and epochs with additional compiler events. Parentheses give the observed range across those epochs. Each side uses its fastest mode within one percentage point of eager PyTorch final accuracy or better. Accuracy is shown as Ember / PyTorch. Ratios above 1 favor Ember. A dash means no eligible Ember mode.

| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP FP32 | 64 | graph **271,922** (257,990–285,855) | graph **215,800** (193,280–238,319) | 1.26x | 97.47 / 97.39 |
| MNIST MLP TF32 | 64 | graph **238,322** (219,772–256,872) | graph **245,831** (223,250–268,413) | 0.97x | 97.44 / 97.43 |
| MNIST MLP BF16 | 64 | graph **216,388** (215,655–217,120) | graph **288,781** (271,850–305,713) | 0.75x | 97.40 / 97.37 |
| MNIST CNN FP32 | 64 | graph **94,847** (92,120–97,574) | graph **79,612** (79,592–79,632) | 1.19x | 98.89 / 98.84 |
| MNIST CNN TF32 | 64 | graph **101,315** (100,190–102,441) | graph **88,768** (87,821–89,715) | 1.14x | 98.83 / 98.83 |
| MNIST CNN BF16 | 64 | graph **122,560** (120,510–124,611) | graph **91,673** (89,682–93,665) | 1.34x | 98.86 / 98.80 |
| SD19 MLP FP32 | 128 | graph **44,932** (44,629–45,236) | max-autotune **48,578** (48,420–48,737) | 0.92x | 90.70 / 90.74 |
| SD19 MLP TF32 | 128 | graph **52,332** (51,142–53,522) | graph **55,935** (54,699–57,172) | 0.94x | 90.67 / 90.67 |
| SD19 MLP BF16 | 128 | graph **40,564** (40,255–40,872) | graph **46,985** (46,563–47,406) | 0.86x | 90.71 / 90.69 |
| SD19 CNN FP32 | 128 | graph **9,250** (9,186–9,313) | max-autotune **7,548** (7,495–7,601) | 1.23x | 94.64 / 94.79 |
| SD19 CNN TF32 | 128 | graph **9,275** (9,229–9,321) | reduce-overhead **7,670** (7,660–7,680) | 1.21x | 94.92 / 94.99 |
| SD19 CNN BF16 | 128 | graph **19,997** (19,886–20,107) | max-autotune **12,780** (12,730–12,830) | 1.56x | 94.81 / 94.90 |

## Matched modes and compiled PyTorch

Each ratio divides Ember throughput by PyTorch throughput. The last column compares Ember graph replay with the fastest eligible compiled PyTorch model. A dash indicates an accuracy exclusion.

| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |
| --- | ---: | ---: | --- | ---: |
| MNIST MLP FP32 | 2.25x | 1.26x | max-autotune | 3.80x |
| MNIST MLP TF32 | 1.11x | 0.97x | reduce-overhead | 3.49x |
| MNIST MLP BF16 | 1.42x | 0.75x | reduce-overhead | 3.24x |
| MNIST CNN FP32 | 1.44x | 1.19x | reduce-overhead | 1.53x |
| MNIST CNN TF32 | 1.27x | 1.14x | max-autotune | 1.49x |
| MNIST CNN BF16 | 1.42x | 1.34x | max-autotune | 2.03x |
| SD19 MLP FP32 | 1.02x | 1.03x | max-autotune | 0.92x |
| SD19 MLP TF32 | 1.00x | 0.94x | max-autotune | 1.02x |
| SD19 MLP BF16 | 0.89x | 0.86x | reduce-overhead | 0.89x |
| SD19 CNN FP32 | 1.44x | 1.45x | max-autotune | 1.23x |
| SD19 CNN TF32 | 1.45x | 1.45x | reduce-overhead | 1.21x |
| SD19 CNN BF16 | 1.68x | 1.75x | max-autotune | 1.56x |

## How to read this run

The timer includes CPU batch preparation, copies, forward and backward passes, SGD and reading the loss. Evaluation and initial setup are separate. PyTorch compile modes compile the model with eager SGD. Small differences need a repeat in reverse order. Mode selection is specific to each row.

- [Mode table](summary.csv) includes step time, setup, first step, compilation, loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks and includes other GPU activity.
- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.
- [Epoch records](epochs.jsonl) give the individual measurements.
- [Environment](metadata.json) identifies the platform, checkout, installed Ember source and training script hashes. The checkout identifies the base of the harness.
- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).

## Graph replay checks against Ember 0.3.8

Several rows were slower than the [previous RTX report](../2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132/index.md).
We rechecked all MNIST workloads and the SD19 FP32 CNN using the same
training script and environment, alternating verified wheels in the order
0.3.8, 0.4.0, 0.4.0, 0.3.8. Each fresh process ran three epochs without the
memory sampler. The table shows the median of the two per-run medians
for epochs 2 and 3, in images/s. These [extra epochs](graph-repeats.jsonl)
are separate from the suite above.

| Workload | 0.3.8 | 0.4.0 | Throughput change |
| --- | ---: | ---: | ---: |
| MNIST MLP FP32 | 286,351 | 274,586 | −4.1% |
| MNIST MLP TF32 | 261,374 | 288,450 | +10.4% |
| MNIST MLP BF16 | 259,203 | 242,892 | −6.3% |
| MNIST CNN FP32 | 113,571 | 112,327 | −1.1% |
| MNIST CNN TF32 | 118,144 | 118,567 | +0.4% |
| MNIST CNN BF16 | 136,361 | 143,825 | +5.5% |
| SD19 CNN FP32 | 10,553 | 10,558 | +0.04% |

The largest CNN drops from the earlier report did not recur. MLP results
varied widely. For example, the two 0.3.8 MNIST BF16 MLP runs measured
209,075 and 309,331 images/s. Both 0.4.0 runs fell inside that range.
This sample leaves the effect of the release on MLP throughput uncertain.

## Fused operations

The [Ember timings](fused-ember.csv) and [PyTorch timings](fused-torch.csv)
cover nine formulas at three sizes per framework. Timings are in microseconds.
Empty cells indicate an unavailable comparison. Ember's speedup column
compares its own operator sequence with `map`.

## Kernel checks against Ember 0.3.9

The [18 kernel comparisons](comparison.json) use synchronized warm timings
in microseconds. Each round ran 0.3.9, 0.4.0, 0.4.0 and 0.3.9 in that order.
The reported ratio divides 0.4.0 time by 0.3.9 time, so lower is faster.
The first pass pooled samples from three rounds.

We [repeated six shapes](followup.json) whose initial ratios fell outside
0.90–1.05. Each of two rounds used 60 samples per process and 500 calls per
sample. We discarded the first 20 samples and took the median of process
medians. The 5×5 input gradient and stride-2 weight gradient initially
took 51% and 223% longer. On repeat they took 2.3% and 5.5% less time.

Two shapes still exceeded +5%. A [longer check](sustained.json) used three
rounds, 100 samples of 1,000 calls per process and 30 discarded samples.
The 1×1 forward result changed direction, from +7.3% to −10.6%.
The BF16 5×5 weight gradient (batch 8, 9 input channels, 11×11,
17 output channels, stride 1, padding 1) remained slower at 23.63 µs
versus 20.98 µs (+12.7%). Process medians varied from 15.87 to 26.32 µs
on 0.3.9 and 15.88 to 27.51 µs on 0.4.0. This case warrants further
investigation before drawing conclusions about the cause.
