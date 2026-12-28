# Ember 0.6.0

Ember 0.6.0 adds a class for every loss function, learning-rate scaling across parameter
groups, and checkpoints that include the scheduler. Several GPU operations are faster on an
RTX 5090.

**Eight of the 220 performance checks against 0.5.7.post1 are undecided, and five of them can't
rule out a slowdown above 5%.** No check confirmed a regression. One of 91 convolution shapes in a
separate RTX 5090 comparison is undecided too. All nine are listed below.

## Before you upgrade

- **If you wrote your own Mojo `Module`, change the signature of its `__call__`.** The old one no
  longer compiles.
- Reading a value that the backward pass freed now raises an error in Python and Mojo. Call `retain`
  before `backward` to keep it.
- In Python, reading `opt.lr` raises an error when parameter groups have different rates.
- In Python, integers that don't fit an integer tensor raise `OverflowError` instead of wrapping.

[Moving to 0.6.0](https://embergrad.github.io/ember/project/moving-to-0.6.0/) shows each change
with code. Checkpoints from 0.5.7 still load. Ember 0.5.7 can't read a checkpoint that contains a
scheduler.

## Fixes

Ember now compiles its GPU code when a GPU becomes visible after a first import without one.
Before, `ember.gpu_count()` stayed 0. Formulas from `ember.compile` that were first built without a
GPU no longer fail when you run them on one.

## Speed on an RTX 5090

We timed 0.6.0 against 0.5.7.post1 on one rented NVIDIA GeForce RTX 5090 with driver 595.91.07,
Mojo 1.3.0 and MAX 26.8.0. The 220 checks are 196 timings with a limit of 5% and 24 peaks of GPU
memory with a limit of 10%. Each result accounts for the noise between runs of the same build.

193 checks stayed within their limit, including every memory peak. 19 were faster and 8 are
undecided. These are the main changes in median time:

| Faster in 0.6.0 | Change in median time |
| --- | ---: |
| Convolution 64-32-14-64, five shape settings | −7.95% to −73.26% |
| Convolution 8-9-11-17-5-1-1-2, kernel | −34.19% |
| Convolution 8-9-11-17-5-1-1-2, weight gradient | −35.22% |
| Huber loss, eager and CUDA graph | −21.59% and −17.14% |
| L1 loss, eager and CUDA graph | −21.57% and −16.53% |
| Detach and multiply, eager | −10.59% and −9.36% |
| SD19 CNN training in BF16, eager and CUDA graph | −9.54% and −8.01% |
| MNIST CNN training in BF16, CUDA graph | −8.83% |

### The eight undecided checks

**The measured verdict of the comparison is `UNVERIFIED`**, because these eight checks are undecided.
We accepted these eight as named exceptions for this release.

Positive numbers mean that 0.6.0 took longer. The median is as measured. The interval holds the middle
eight of ten paired changes, corrected for the noise between runs of the same build. **It is neither a
confidence interval nor a ceiling**: single runs can fall outside it. Where it reaches above +5%, a
slowdown of that size is possible.

| Check | Median change | Interval | Slowdown above 5% possible |
| --- | ---: | ---: | --- |
| `scheduler.eager.sgd-fp32-4099` | +1.70% | +0.50% to +23.65% | Yes |
| `decay.eager.adamw-fp32-65539` | +0.91% | −1.39% to +12.81% | Yes |
| `transfer.pipeline-overlap` | +0.18% | −1.57% to +10.52% | Yes |
| `step1.eager.sgd-fp32-65539` | +0.15% | −3.86% to +10.12% | Yes |
| `training.mnist-mlp-fp32-ember-eager` | +0.51% | −0.02% to +5.01% | Yes, barely |
| `bfmix.eager.sgd-fp32-4099` | +0.03% | −7.92% to +0.73% | No |
| `training.mnist-cnn-tf32-ember-eager` | +0.02% | −7.02% to +0.35% | No |
| `scheduler.graph.sgd-fp32-4099` | −0.32% | −13.24% to +0.48% | No |

### The undecided shape of the RTX 5090 profile

0.6.0 selects its own BF16 convolution settings on the RTX 5090. We compared 91 shapes
in two builds that differ only in these settings: 47 were faster and 43 stayed within 5%. **Shape
8-9-11-17-1-1-0-0 is undecided** because runs of the same build varied too much. The profile
therefore did not pass its own rule, which requires a result for every shape.

### What these timings don't cover

- **We couldn't verify that nobody else used the rented machine.** The provider listed it as a whole
  host, but the system we rented could not confirm that. It could use 15.36 CPU cores.
- The two fixes above came after the timings. We did not time their new import, repair and caching code.
- We did not time 0.6.0 with the optional 1.3.0+ember.1 SDK. All timings use the official Mojo 1.3.0.
  The native and Python test suites passed with that SDK on CPU and GPU.
- We make no speed claim for the RTX 5060 Ti or any other card.
- We timed commit [`4f4a8b8`](https://github.com/embergrad/ember/commit/4f4a8b8264da2b7ce272541fd4e1204a77c86455).
  The release adds the two fixes above, documentation, tests and release tooling. Its kernels and
  benchmark code are the same.
