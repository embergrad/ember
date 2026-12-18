# NVIDIA GeForce RTX 5060 Ti / Ember 0.5.0 / PyTorch 2.15.0+cu132

**Official release** based on v0.5.0 at `a0359c25e845762cb239a6fc89aa2e77c9735ef5`. 39 GPU tests passed. The GPU used the matched profile.

Benchmark suite 1.2 started on 2026-12-18 UTC under WSL 2 on an AMD Ryzen 7 9850X3D with a 16 GB RTX 5060 Ti. The run used the [official 0.5.0 wheel](https://github.com/nico-byte/ember/releases/tag/v0.5.0) and stock Mojo 1.2.0. Inductor used three compilation workers and a fresh cache shared across the suite.

Compute capability 12.0, 36 SMs, driver 621.40, PyTorch CUDA 13.2, cuDNN 92600, Mojo 1.2.0, Python 3.12.13 and NumPy 2.3.4.

## Findings

Ember graph replay led all six CNN comparisons at 1.17× to 1.75× the
throughput of the fastest qualifying PyTorch mode. The largest gap was on
the SD19 CNN in BF16. Ember processed 22,209 images/s at 94.83% accuracy
and PyTorch reduce-overhead processed 12,666 at 94.90%.

PyTorch led five of six MLP comparisons. Its largest leads were on the
MNIST MLP in FP32 and BF16, where Ember reached 67% of PyTorch graph
throughput. The SD19 TF32 MLP ranges overlap.

All 84 modes met the accuracy threshold. Each run has just two steady
epochs. Small differences and wide ranges warrant a repeat in reverse
order. The suite also covered 54 fused GPU cases and 18 paired kernels.
The optional tuning sweep was omitted.

## Steady training throughput

One completed run per measured mode, 3 epochs each. Values are median images per second after excluding the first epoch and epochs with additional compiler events. Parentheses give the observed range across those epochs. Each side uses its fastest mode within one percentage point of eager PyTorch final accuracy or better. Accuracy is shown as Ember / PyTorch. Ratios above 1 favor Ember. A dash means no eligible Ember mode.

| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP FP32 | 64 | graph **199,151** (186,352–211,950) | graph **296,659** (255,296–338,023) | 0.67x | 97.41 / 97.39 |
| MNIST MLP TF32 | 64 | graph **350,722** (341,759–359,685) | graph **331,560** (329,227–333,892) | 1.06x | 97.39 / 97.43 |
| MNIST MLP BF16 | 64 | graph **224,118** (195,123–253,113) | graph **335,207** (298,057–372,358) | 0.67x | 97.45 / 97.37 |
| MNIST CNN FP32 | 64 | graph **107,998** (107,552–108,444) | graph **80,162** (79,203–81,120) | 1.35x | 98.96 / 98.90 |
| MNIST CNN TF32 | 64 | graph **110,121** (108,929–111,313) | graph **94,338** (94,175–94,500) | 1.17x | 98.87 / 98.93 |
| MNIST CNN BF16 | 64 | graph **129,828** (118,285–141,370) | graph **91,578** (89,439–93,717) | 1.42x | 98.90 / 98.80 |
| SD19 MLP FP32 | 128 | graph **44,737** (43,355–46,118) | max-autotune **46,512** (46,215–46,810) | 0.96x | 90.66 / 90.74 |
| SD19 MLP TF32 | 128 | graph **55,536** (55,358–55,714) | graph **56,104** (53,927–58,281) | 0.99x | 90.66 / 90.67 |
| SD19 MLP BF16 | 128 | graph **49,658** (49,586–49,730) | graph **52,570** (52,373–52,768) | 0.94x | 90.69 / 90.69 |
| SD19 CNN FP32 | 128 | graph **10,381** (10,306–10,456) | reduce-overhead **8,615** (8,612–8,617) | 1.21x | 94.80 / 94.78 |
| SD19 CNN TF32 | 128 | graph **10,535** (10,331–10,739) | compile **8,648** (8,436–8,860) | 1.22x | 94.91 / 94.84 |
| SD19 CNN BF16 | 128 | graph **22,209** (21,774–22,645) | reduce-overhead **12,666** (12,620–12,713) | 1.75x | 94.83 / 94.90 |

## Matched modes and compiled PyTorch

Each ratio divides Ember throughput by PyTorch throughput. The last column compares Ember graph replay with the fastest eligible compiled PyTorch model. A dash indicates an accuracy exclusion.

| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |
| --- | ---: | ---: | --- | ---: |
| MNIST MLP FP32 | 1.51x | 0.67x | reduce-overhead | 2.99x |
| MNIST MLP TF32 | 1.97x | 1.06x | reduce-overhead | 5.56x |
| MNIST MLP BF16 | 1.52x | 0.67x | max-autotune | 3.66x |
| MNIST CNN FP32 | 1.45x | 1.35x | reduce-overhead | 1.90x |
| MNIST CNN TF32 | 1.55x | 1.17x | max-autotune | 1.67x |
| MNIST CNN BF16 | 1.19x | 1.42x | max-autotune | 2.34x |
| SD19 MLP FP32 | 1.03x | 1.04x | max-autotune | 0.96x |
| SD19 MLP TF32 | 1.10x | 0.99x | max-autotune | 1.11x |
| SD19 MLP BF16 | 1.05x | 0.94x | reduce-overhead | 1.03x |
| SD19 CNN FP32 | 1.46x | 1.45x | reduce-overhead | 1.21x |
| SD19 CNN TF32 | 1.43x | 1.41x | default | 1.22x |
| SD19 CNN BF16 | 1.97x | 2.04x | reduce-overhead | 1.75x |

## How to read this run

The timer includes CPU batch preparation, copies, forward and backward passes, SGD and reading the loss. Evaluation and initial setup are separate. PyTorch compile modes compile the model with eager SGD. Small differences need a repeat in reverse order. Mode selection is specific to each row.

- [Mode table](summary.csv) includes step time, setup, first step, compilation, loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks and includes other GPU activity.
- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.
- [Epoch records](epochs.jsonl) give the individual measurements.
- [Environment](metadata.json) identifies the platform, checkout, installed Ember source and training script hashes. The checkout identifies the base of the harness.
- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).

PyTorch reported insufficient SMs for GEMM autotuning in all 12 max-autotune runs. The requested modes ran with that limitation. See the warning column in the mode table.

## Fused operations

[Ember](fused-ember.csv) and [PyTorch](fused-torch.csv) each ran nine formulas
at three sizes. Times are in microseconds. The Ember speedup column compares
its operator sequence with `map`. Empty cells mean the comparison was unavailable.

PyTorch compiled time divided by Ember `map` time had a geometric mean of
1.88× at 65,536 elements, 1.29× at 1,048,576, and 0.96× at 16,777,216.
Each mean includes eight formulas. GELU with gradient has no compiled entry.
The AdamW comparison includes an in-place update for Ember and out-of-place
results for the compiled PyTorch formula.

## Kernel checks against Ember 0.4.6

We built both versions with the same 0.5.0 harness. The [18 initial kernel
comparisons](comparison.json) measure synchronized time in microseconds.
Ratios divide 0.5.0 time by 0.4.6 time, so lower is faster. We pooled samples
from three rounds in the order 0.4.6, 0.5.0, 0.5.0, 0.4.6. Five shapes took
more than 5% longer.

For the [nine shapes outside 0.90–1.05](followup.json) we reversed the order
and ran two rounds with 60 samples of 500 calls per process. We discarded
the first 20 samples and took the median of process medians. Only the 5×5
weight gradient with nine input channels remained above 1.05 among the
original five alerts. The 1×1 forward and stride-2 weight gradient changed
from apparent gains to slowdowns.

The [four shapes still outside 0.90–1.05](sustained.json) ran three more
rounds in the original order with 100 samples of 1,000 calls per process,
discarding the first 30 samples. The 1×1 forward and stride-2 weight
gradient took 2.8% and 3.9% longer, and the nine-channel 5×5 weight
gradient took 5.1% less time.

The 1×1 BF16 weight gradient (batch 64, 32 input channels, 14×14, 64
output channels) took 22.88 µs versus 21.46 µs (+6.6%). The previous
checks gave +29.0% and −13.0%. All three pairs that ran 0.4.6 first
showed more than 5% slowdown, while none of the reverse-order pairs did.
The new RGB path requires three input channels and cannot apply to any
of these four shapes.

### Separating launch variability from device work

Comparing **0.5.0 with itself** on the 1×1 weight gradient gave
[direct timings](hostcontrol.json) of 21.66 and 20.02 µs with individual
pair ratios from 0.745 to 1.206. The [same-build graph control](graphcontrol.json)
measured 8.90 µs on both sides, with ratios from 0.998 to 1.003.

The controls and [cross-release graph checks](graphpaired.json) alternated
ABBA and BAAB twice for 16 processes per comparison. Each process took
60 samples of 500 calls, directly or via five replays of a 100-call graph.
We dropped the first 20 samples and compared medians of process medians.

| BF16 weight gradient | 0.4.6 µs/call | 0.5.0 µs/call | Ratio before rounding times |
| --- | ---: | ---: | ---: |
| 1×1 | 8.91 | 8.89 | 0.9983 |
| 3×3 stride 2 | 12.21 | 12.22 | 1.0007 |
| 5×5, nine input channels | 9.50 | 9.49 | 0.9996 |

Eight separate [Spark dispatch traces](dispatch.json) covered these
gradients and the 1×1 forward pass. Across 126 launches the two builds
used the same kernel sequences and matching GPU binary hashes. The graph
checks show no device regression on these three gradients. Direct-call
timings remain inconclusive because the same binary varied so widely.
