# OI-20 core transfer controls

The new path uses the same standard Ember extension for synchronous training and
`--pipeline`. The latter runs `ember.data.BatchPipeline` with pinned host inputs,
a separate upload stream and explicit GPU events. Validation and held-out
evaluation remain synchronous. No experiment-specific compiler flags or CUDA
linker options were used for the candidate.

## Setup

This is a local regression check on one GeForce RTX 5060 Ti in WSL,
Mojo 1.2.0 and the OI-20 128px BF16 CNN, seed 42. The [earlier
comparison](TORCH_PIPELINE.md) provides the pre-migration measurements.
The two historical binaries were the stock and private upload builds used at
`0708f0c`. Both worked from snapshots outside the checkout. The candidate
wheel was built with `uv build --wheel` and installed into an empty directory.
All 97 Python and Mojo source files matched the checkout byte for byte.
The compiled extension (SHA-256 prefix `795042bd38eb`) was reused across
the candidate tests. The wheel itself contains source only.

## Warm controls

Each process ran `profile_overlap.py` with `--mode ember`, the same exported
seed-42 initialization, 48 warmup steps and the same epoch-one order.
For untraced controls set the module constant `STEPS` to 256 before calling
`main`. Run legacy A and candidate B in ABBA then BAAB order independently
for each protocol. Each window includes input preparation, copies, graph
replay and metric readback. The 16 windows agreed exactly on batch order,
initial, warmed and final parameter hashes, loss and accuracy.

| Training path | Legacy median ms/step (range) | Core median ms/step (range) |
| --- | ---: | ---: |
| Synchronous | 7.012 (6.694–7.465) | 7.063 (6.750–7.228) |
| Double buffered | 4.167 (4.153–4.217) | 4.173 (4.150–4.227) |

Both paths were within 1% in these interleaved controls. Mean step time
changed by −0.28% for sync and +0.11% for double buffering. Differences
of this size inside overlapping ranges do not establish an improvement
or regression. Median SM clock above 50% GPU utilization was 2,842 MHz.

For a separate [Spark trace](TORCH_OVERLAP.md), restore 32 steps and add
`--spark-lib ~/dev/spark/native/libspark.so`, once per protocol. Both core
traces had 2,528 kernels and 128 copies with zero drops. In the pipeline,
all 31 eligible image uploads overlapped kernels of the preceding step,
covering 98.28% of eligible image-copy time. The first upload cannot overlap
prior compute. Synchronous uploads showed zero overlap. Mean image-copy
durations were 0.877 ms pinned and 1.209 ms pageable. These durations are
device activity measured within the step.

## Full training and resume

Run the [training commands](TRAINING.md) once with the default upload
path and once with `--pipeline`, using `--full --confirm-full --seed 42`,
fresh run directories and a synchronous `--evaluate-test` pass for each
epoch-25 checkpoint. Keep one-second [Spark telemetry](TORCH_PIPELINE.md)
in each training directory. Wall time includes setup and all 25 epochs,
excluding the separate held-out pass. Warm total includes validation and
checkpoint saves over epochs 2–25. Warm crops/s uses just the training
time for those epochs.

| Path | Setup s | Wall s | Warm total s | Warm train s | Warm crops/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy sync | 0.515 | 71.299 | 65.706 | 60.978 | 19,679 |
| Legacy private pipeline | 0.532 | 47.214 | 44.685 | 39.646 | 30,268 |
| Core sync | 0.491 | 68.221 | 64.758 | 60.113 | 19,962 |
| Core pipeline | 0.500 | 42.146 | 39.993 | 35.010 | 34,276 |

The core pipeline delivered 1.72× the warm training throughput of core sync.
Each full timing is a single run. Median SM clocks above
50% utilization were 2,835 MHz for both sync runs and 2,827 MHz for both
pipeline runs. Host staging in warm sync training took 8.729 s on the legacy
path and 8.946 s in core. The full runs occurred at different times and
showed more variation than the alternating controls. Use the controls to
assess the cost of the new API. The faster full run alone does not establish
a speedup from replacing the private bridge.

### Startup investigation

An intermediate version used MAX's pooled host allocator. It took 1.745 s
to start pipeline training and 48.036 s to complete. Four paired fresh-process
pilots (`--size 128 --limit 336 --pipeline`, ABBA then BAAB) reproduced the
setup penalty, 1.366 s median versus 0.450 s for the private bridge.
In a separate cProfile run, six calls to `ember._ext.pinned` took 1.221 s.
One 63 MiB allocation increased process RSS by about 1.28 GiB.

The final Linux CUDA path instead registers the dedicated host pages
for each buffer. A fresh 63 MiB allocation then took
27.8 ms and added 64.1 MiB to process RSS. Repeating the paired pilots
gave 0.455 s median core setup versus 0.464 s for the private bridge.

### Numerical checks

The training and test directories used prefixes `oi20-upload-ember`
with suffixes `20261216T160356Z` (legacy) and `20261216T164200Z` (core).
The intervening fields are `{sync,pipeline}-{train,test}`.
The [comparison validator](compare_uploads.py) checked matched settings,
manifests, telemetry and 9,775 updates. All four runs matched exactly in all
25 training and validation losses, accuracies, per-class scores and confusion
matrices, plus the test pass (51.58% accuracy). All ten parameter arrays were
bitwise identical. Cross-resuming the core checkpoints with
`--epochs 26 --resume PATH/last.npz` and the opposite upload mode gave
identical epoch-26 metrics and checkpoint payloads at step 10,166, including
the final batch of 80.

## Where the historical framework gap occurred

The [earlier paired traces](TORCH_OVERLAP.md) at `0708f0c` let us compare
Ember graph and PyTorch `reduce-overhead` channels-last with double buffering
on both. Each value sums durations on the main compute stream, averaged over
32 measured steps. Select the stream carrying the graph kernels, keeping
eager work on that stream. Its ordered kernel names matched all 32 repeats
of the 79-kernel Ember and 71-kernel Torch sequences checked against
`rgb-pool-graph-v3` and `profile-torch-cl-trace-v2` (omit the latter's first
input kernel). Positions below are zero-based **after** stream filtering.
The distinct Torch upload stream adds 0.151 ms of concurrent kernel activity
per step outside this table. See [convolution](CONVOLUTION.md) and
[pooling](POOLING.md) for the stage boundaries.

| Main-stream work | Ember positions | Torch positions | Ember ms | Torch ms |
| --- | --- | --- | ---: | ---: |
| Pool + ReLU backward, all stages | 40, 47, 54 | 37–39, 47–49, 57–59 | 0.704 | 3.743 |
| RGB forward through pool | 3–5 | 3–5 | 0.974 | 1.293 |
| RGB weight gradient and helpers | 55–56 | 62–67 | 0.297 | 1.284 |
| RGB bias gradient | 57–58 | 60–61 | 0.242 | 0.133 |
| Stage 2 forward through pool and convolution gradients | 8–10, 48–53 | 8–10, 50–55 | 1.167 | 1.370 |
| Stage 3 forward through pool and convolution gradients | 13–15, 41–46 | 13–15, 40–45 | 0.622 | 0.844 |
| Other main-stream kernels | remaining | remaining | 0.300 | 0.424 |
| Total | 0–78 | 0–70 | 4.305 | 9.091 |

Fused pool + ReLU backward accounts for 3.039 ms (63.5%) of the observed
4.786 ms difference. RGB weight gradient accounts for another 0.987 ms.
Torch ran the RGB bias gradient faster. These particular kernel groups
describe one model, GPU and implementation pair. Their sums exclude host
work, copies and gaps and cannot by themselves predict training speedup.
