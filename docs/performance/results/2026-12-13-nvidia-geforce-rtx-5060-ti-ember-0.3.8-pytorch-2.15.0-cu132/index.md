# NVIDIA GeForce RTX 5060 Ti / Ember 0.3.8 / PyTorch 2.15.0+cu132

Started 2026-12-13 UTC. Measured on a Ryzen 7 9850X3D under WSL 2 with the [Ember v0.3.8 release wheel](https://github.com/nico-byte/ember/releases/tag/v0.3.8). Its SHA-256 matches the [PyPI distribution](https://pypi.org/project/ember-mojo/0.3.8/). The environment file records the wheel and dataset hashes. All 84 cases ran in the default order on a desktop GPU without clearing compiler caches.

Compute capability 12.0, 36 SMs, driver 621.40, PyTorch CUDA 13.2, cuDNN 92600, Mojo 1.2.0, Python 3.12.13 and NumPy 2.5.5.

## Findings

Ember had higher median throughput in all six CNN comparisons. PyTorch led
in all three SD19 MLP comparisons. The FP32 SD19 MLP completed all 1,404
training steps with graph replay and matched Ember eager loss and accuracy
in every epoch.

Treat small differences with caution. This run has two steady epochs per
mode and one execution order. The ranges show variation within the run
and cannot establish repeatability across sessions. Small MNIST workloads
are particularly sensitive to host and GPU scheduling. Compiler caches may
affect setup times and the amount of autotuning performed.

## Steady training throughput

One completed run per measured mode, 3 epochs each. Values are median images per second after excluding the first epoch and epochs with additional compiler events. Parentheses give the observed range across those epochs. Each side uses its fastest mode within one percentage point of eager PyTorch final accuracy or better. Accuracy is shown as Ember / PyTorch. Ratios above 1 favor Ember. A dash means no eligible Ember mode.

| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP FP32 | 64 | graph **349,240** (347,797–350,683) | graph **215,593** (206,469–224,717) | 1.62x | 97.47 / 97.39 |
| MNIST MLP TF32 | 64 | graph **252,642** (236,477–268,806) | graph **282,229** (260,201–304,257) | 0.90x | 97.44 / 97.43 |
| MNIST MLP BF16 | 64 | graph **217,995** (208,383–227,606) | graph **213,676** (199,953–227,399) | 1.02x | 97.40 / 97.37 |
| MNIST CNN FP32 | 64 | graph **114,658** (114,522–114,795) | graph **81,023** (78,687–83,360) | 1.42x | 98.89 / 98.86 |
| MNIST CNN TF32 | 64 | graph **116,377** (116,088–116,667) | graph **94,459** (93,502–95,417) | 1.23x | 98.83 / 98.89 |
| MNIST CNN BF16 | 64 | graph **148,093** (142,721–153,464) | graph **98,389** (96,875–99,904) | 1.51x | 98.86 / 98.80 |
| SD19 MLP FP32 | 128 | graph **47,932** (47,135–48,729) | reduce-overhead **49,505** (48,869–50,140) | 0.97x | 90.70 / 90.70 |
| SD19 MLP TF32 | 128 | graph **56,306** (56,240–56,371) | graph **57,368** (56,088–58,647) | 0.98x | 90.67 / 90.67 |
| SD19 MLP BF16 | 128 | graph **43,847** (43,469–44,225) | graph **50,180** (49,127–51,233) | 0.87x | 90.71 / 90.69 |
| SD19 CNN FP32 | 128 | graph **10,298** (10,291–10,304) | max-autotune **8,382** (8,373–8,391) | 1.23x | 94.64 / 94.82 |
| SD19 CNN TF32 | 128 | graph **10,354** (10,331–10,376) | max-autotune **8,536** (8,511–8,561) | 1.21x | 94.92 / 94.82 |
| SD19 CNN BF16 | 128 | graph **19,410** (19,239–19,581) | reduce-overhead **12,349** (12,283–12,416) | 1.57x | 94.81 / 94.90 |

## Matched modes and compiled PyTorch

Each ratio divides Ember throughput by PyTorch throughput. The last column compares Ember graph replay with the fastest eligible compiled PyTorch model. A dash indicates an accuracy exclusion.

| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |
| --- | ---: | ---: | --- | ---: |
| MNIST MLP FP32 | 1.37x | 1.62x | max-autotune | 4.67x |
| MNIST MLP TF32 | 1.11x | 0.90x | max-autotune | 3.24x |
| MNIST MLP BF16 | 1.59x | 1.02x | max-autotune | 2.94x |
| MNIST CNN FP32 | 1.27x | 1.42x | reduce-overhead | 1.73x |
| MNIST CNN TF32 | 1.11x | 1.23x | max-autotune | 1.56x |
| MNIST CNN BF16 | 1.37x | 1.51x | reduce-overhead | 2.32x |
| SD19 MLP FP32 | 1.03x | 1.04x | reduce-overhead | 0.97x |
| SD19 MLP TF32 | 1.00x | 0.98x | max-autotune | 1.06x |
| SD19 MLP BF16 | 0.91x | 0.87x | max-autotune | 0.93x |
| SD19 CNN FP32 | 1.45x | 1.44x | max-autotune | 1.23x |
| SD19 CNN TF32 | 1.44x | 1.44x | max-autotune | 1.21x |
| SD19 CNN BF16 | 1.71x | 1.76x | reduce-overhead | 1.57x |

## How to read this run

The timer includes CPU batch preparation, copies, forward and backward passes, SGD and reading the loss. Evaluation and initial setup are separate. PyTorch compile modes compile the model with eager SGD. Small differences need a repeat in reverse order. Mode selection is specific to each row.

- [Mode table](summary.csv) includes step time, setup, first step, compilation, loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks and includes other GPU activity.
- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.
- [Epoch records](epochs.jsonl) give the individual measurements.
- [Environment](metadata.json) identifies the platform, checkout, installed Ember source and training script hashes. The checkout identifies the base of the harness.
- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).
