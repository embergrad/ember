# Detector comparison on RTX 5060 Ti

With Adam, Ember sustained **17,936 images/s** in training, 2.14× PyTorch
eager and 1.76× compiled PyTorch. Inference throughput was within 1% of
compiled PyTorch. Across the three backends, test mAP50 was 2.41–2.78%
with Adam and below 0.25% with SGD. Detection quality remains poor.

## Protocol

Measured 2026-12-16 on a GeForce RTX 5060 Ti in WSL2. Ember reported
0.4.6 from a development build with the GPU family changes in `fa6d9f2`.
Mojo 1.2.0, MAX 26.7.0, PyTorch 2.15.0+cu132, cuDNN 92600, Triton 3.9.0,
Python 3.12.13 and NumPy 2.3.4. See [run instructions](README.md#run-locally).

All modes loaded the same twelve FP32 arrays from an Ember CPU model.
Seed 42 fixed the initialization and each epoch's sample permutation.
Each epoch covered all 8,192 training images in 64 batches of 128, for
1,600 updates per run. All used BF16 computation,
FP32 master parameters and the same dense targets and weights. Floating
point reduction order, autocast and compiler fusion can change rounding.

- Ember captured forward, loss, backward and the optimizer in a training graph and
  used a separate forward-only inference graph.
- PyTorch eager used contiguous NCHW inputs and parameters.
- Compiled PyTorch used channels-last image and weight buffers, Inductor
  `reduce-overhead`, static shapes and `fullgraph=True`. The forward and
  loss were compiled together with generated backward and an eager optimizer.
  Inference compiled separately. Dynamo reported two unique graphs,
  zero graph breaks and zero CUDA graph skips.

The first experiment used plain SGD at 0.03. After observing the weak
results we ran a validation-only Adam pilot and then a separate comparison
at 0.001 with β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸ and no weight decay. Both
experiments used identical initialization and sample order. Each mode
evaluated its final weights once on the same held-out split. The second
comparison is exploratory because the split had already been used for SGD.

## SGD timing

| Metric | Ember graph | PyTorch eager | PyTorch compiled CL |
| --- | ---: | ---: | ---: |
| Setup (s) | 0.69 | 1.77 | 1.93 |
| First validation inference call (ms) | 4.05 | 497.18 | 6,002.59 |
| First training call (ms) | 6.46 | 351.31 | 6,342.62 |
| First training epoch (s) | 0.50 | 1.35 | 7.32 |
| All training epochs (s) | 11.20 | 24.43 | 26.14 |
| Wall through checkpoint (s) | 13.38 | 28.27 | 35.67 |
| Warm training, images/s | 18,365 | 8,518 | 10,449 |
| Warm training call, mean ms/batch | 5.86 | 13.75 | 10.96 |
| Warm inference call, mean ms/batch | 3.65 | 5.66 | 4.05 |
| Warm inference, images/s | 35,035 | 22,612 | 31,608 |

Training calls include synchronous transfers of host FP32 images, targets
and weights, the update, and host loss and logits. Training throughput uses
epochs 2–25 including data gathering and finiteness checks. Inference times
cover a batch of FP32 NCHW images on the host through FP32 logits returned
to the host. They include layout conversion and synchronization, excluding
input preparation, loss, decoding and NMS. Warm inference aggregates the
48 validation batches after initialization.

The wall timer starts inside the trainer before loading datasets and
frameworks and ends after the final checkpoint. It includes all validation
passes and CPU postprocessing. Interpreter startup, initial archive export
and the held-out evaluation are excluded. Dynamo callbacks totaled 4.39 s
during initial validation and 3.37 s in training. These durations are part
of first-use costs. The first calls also include runtime setup.

Spark sampled GPU state at a requested 250 ms cadence. The runs had 55,
116 and 148 samples respectively, with observed device-wide VRAM maxima
of 3,624, 3,820 and 3,889 MiB. Short-lived peaks can fall between samples.
There was one run per mode and optimizer, in the order shown. GPU clocks and filesystem
caching can affect results.

## SGD learning

Validation mAP50 is expressed in percent. Loss is the mean over the
epoch's training batches. Each pair is loss / validation mAP50.

| Epoch | Ember graph | PyTorch eager | PyTorch compiled CL |
| --- | ---: | ---: | ---: |
| 0 | – / 0.00055% | – / 0.00052% | – / 0.00052% |
| 1 | 3.088 / 0.0043% | 3.090 / 0.0044% | 3.089 / 0.0043% |
| 5 | 2.724 / 0.0023% | 2.723 / 0.0022% | 2.725 / 0.0020% |
| 10 | 2.651 / 0.0396% | 2.651 / 0.0854% | 2.650 / 0.0271% |
| 15 | 2.603 / 0.3283% | 2.603 / 0.3685% | 2.604 / 0.3544% |
| 20 | 2.579 / 0.0508% | 2.578 / 0.1090% | 2.580 / 0.0526% |
| 25 | 2.545 / 0.6741% | 2.543 / 0.5460% | 2.545 / 0.5010% |

The final weights were saved and evaluated once on 1,024 held-out images
with 2,701 annotated boxes. Precision and recall use score ≥ 0.1. mAP50
uses the full score ranking after NMS. See [metric details](DATA.md).

| Mode | mAP50 | Precision | Recall | Correct / predicted |
| --- | ---: | ---: | ---: | ---: |
| Ember graph | 0.187% | 0.459% | 1.518% | 41 / 8,939 |
| PyTorch eager | 0.242% | 0.426% | 1.370% | 37 / 8,688 |
| PyTorch compiled CL | 0.178% | 0.405% | 1.259% | 34 / 8,389 |

All losses fell and validation scores rose from initialization. The large
epoch-to-epoch swings and small counts of correct detections make accuracy
rankings unreliable. Each model predicted thousands of false positives.
This subset uses its own annotation filters and evaluation rules.

## Adam follow-up

The same timers, validation cadence and score threshold apply. Each run
started in a fresh process. The compiled run used new caches.

| Metric | Ember graph | PyTorch eager | PyTorch compiled CL |
| --- | ---: | ---: | ---: |
| Setup (s) | 0.65 | 1.84 | 2.02 |
| First validation inference call (ms) | 4.15 | 497.13 | 4,526.89 |
| First training call (ms) | 5.86 | 438.05 | 6,052.75 |
| First training epoch (s) | 0.49 | 1.44 | 7.02 |
| All training epochs (s) | 11.45 | 24.86 | 26.33 |
| Wall through checkpoint (s) | 13.58 | 28.76 | 34.43 |
| Warm training, images/s | 17,936 | 8,394 | 10,185 |
| Warm training call, mean ms/batch | 5.99 | 13.94 | 10.98 |
| Warm inference call, mean ms/batch | 3.77 | 5.58 | 3.80 |
| Warm inference, images/s | 33,930 | 22,947 | 33,641 |

The compiled run reported two unique graphs, zero graph breaks and zero
CUDA graph skips. Dynamo callbacks totaled 3.02 s during initial validation
and 3.11 s in training. Spark recorded 56, 118 and 143 samples respectively.
Device-wide VRAM peaked at 3,544, 3,968 and 3,877 MiB in those samples.

| Epoch | Ember loss / val mAP50 | Eager loss / val mAP50 | Compiled CL loss / val mAP50 |
| --- | ---: | ---: | ---: |
| 0 | – / 0.00055% | – / 0.00052% | – / 0.00052% |
| 1 | 2.891 / 0.0011% | 2.890 / 0.0013% | 2.890 / 0.0010% |
| 5 | 2.509 / 0.5105% | 2.506 / 0.5589% | 2.508 / 0.6438% |
| 10 | 2.336 / 1.4050% | 2.323 / 1.2368% | 2.339 / 1.0033% |
| 15 | 2.113 / 3.0650% | 2.096 / 2.7699% | 2.106 / 3.1559% |
| 20 | 1.866 / 4.2600% | 1.838 / 4.3911% | 1.869 / 3.7432% |
| 25 | 1.653 / 3.9929% | 1.622 / 3.5795% | 1.630 / 4.0476% |

| Mode | Test mAP50 | Precision | Recall | Correct / predicted |
| --- | ---: | ---: | ---: | ---: |
| Ember graph | 2.683% | 1.772% | 16.253% | 439 / 24,773 |
| PyTorch eager | 2.411% | 1.611% | 16.031% | 433 / 26,875 |
| PyTorch compiled CL | 2.777% | 1.807% | 16.512% | 446 / 24,681 |

Adam improved recall, but fewer than two predictions per hundred were
correct at this threshold. Ember and eager PyTorch both reached higher
validation mAP50 at epoch 20 than at the fixed endpoint.

## Provenance

Local run groups `yolo-v1` (SGD) and `yolo-adam-v1` (Adam). The SGD runs
preceded adding optimizer selection. Their settings remain the defaults.
Initial parameter SHA-256
`c6ad620c973118a9ee5998cba17fe3e05fb93d5760eec7ee6d303badfeb1c934`.
Ember extension SHA-256
`1e9a4d342e7052ecfe89d25c006a9cfee83ea25f98c6c37bdde9ff1f811cf53b`.
The [validator](compare.py) checks checkpoint arrays, settings, split
and permutation hashes, step counts, compiler counters and GPU identity.
