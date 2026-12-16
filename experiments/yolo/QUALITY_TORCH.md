# Matched detector comparison

These are the original NumPy loader measurements. See the [loader
comparison](LOADER.md) for updated measurements with native CPU staging.

On this RTX 5060 Ti, Ember processed **6,781 training images/s** after
warmup, 2.19× the eager PyTorch rate and 4.1% above compiled PyTorch.
Compiled PyTorch led warm inference by 7.0%. The smaller differences
come from one run per backend, with no error bars.

| Metric | Ember | PyTorch eager | PyTorch compiled CL |
| --- | ---: | ---: | ---: |
| Setup through initial checkpoint (s) | 2.53 | 4.05 | 4.50 |
| First inference call (ms) | 4.73 | 576 | 5,915 |
| First training epoch (s) | 1.33 | 2.79 | 13.40 |
| Six training epochs (s) | 7.37 | 16.00 | 19.70 |
| Wall through final checkpoint (s) | 11.99 | 23.06 | 34.08 |
| Training, epochs 2–6 (images/s) | 6,781 | 3,102 | 6,511 |
| Warm inference (images/s) | 18,626 | 13,276 | 19,929 |
| Final validation mAP50 | 6.39% | 6.04% | 5.32% |
| Sampled peak device usage (MiB) | 4,705 | 4,481 | 4,206 |

Measured December 16, 2026 in WSL using Ember development 0.4.6 with
mutable Adam learning rate, Mojo 1.2.0 and PyTorch 2.15 CUDA 13.2.
Input size was 160×160, batch size 64. Spark sampled total GPU memory
every 250 ms, including other processes. The models were run sequentially
in table order. The eager first training step took 0.46 s and the compiled
one 11.65 s, including staging, Adam setup and synchronization. The
compiled run recorded 8.01 s in Dynamo callbacks, 3.75 s in lazy backward
and 0.28 s in CUDA graph recording. There were two Dynamo graphs, zero
breaks and zero CUDA graph skips. No compilation callbacks occurred during
epochs 2–6 or validation after epoch zero.

## Protocol

These fixed-resolution pilots compare the [Ember quality model](quality_model.py)
and its [PyTorch counterpart](quality_torch.py). Each backend trains on the same
8,192 images for six epochs and validates on 1,024 separate images. Epoch zero
measures the initial model. The six epochs stay at the initial Adam rate of
0.001, before the longer progressive run's first learning-rate drop. This
comparison does not measure the full 135-epoch run or evaluate the test split.

All three load or generate identical FP32 arrays including normalization
buffers. Training uses the same permutation, augmentation, geometric transforms,
cross-scale target assignment, residual block, feature pyramid and
[loss code](quality_loss.py). Both upload slots share a single model and
optimizer. Normalization uses trainable scale and shift, population variance
and a 10% moving average with unbiased running variance in both frameworks.
Ember reduces centered values on a BF16 tape and updates FP32 buffers.
PyTorch uses native batch normalization with FP32 statistics. Autocast,
rounding, reduction order and fusion can all change the learned weights.
On the [synthetic gradient check](test_quality_torch.py), contiguous
PyTorch and Ember gave losses 5.34375 and 5.375. Gradient cosine similarity
was 0.99909 with relative L2 difference 4.26%. In channels-last layout the
corresponding values were 0.99911 and 4.21%. These checks use eager PyTorch.

- Ember captures the training step including Adam. It captures a separate
  inference graph using pooling before ReLU.
- PyTorch eager uses NCHW tensors and native Adam.
- Compiled PyTorch copies the same NCHW host images into channels-last GPU
  storage. Inductor uses static full graphs in `reduce-overhead` mode for the
  forward pass with loss and its generated backward. Adam stays eager.
  Inference compiles separately with pooling before ReLU. New Inductor and
  Triton cache directories isolate the timed run.

Training throughput includes CPU gathering, pinned staging, GPU uploads,
optimization and reading each scalar loss and logits back to the CPU.
Inference timing is synchronous FP32 host images through FP32 host logits.
The validation wall time includes data preparation, box decoding, suppression
and metrics. Wall time through the final checkpoint includes framework setup,
dataset checks and initial validation. Compilation callbacks report time in
the compiler and graph recording hooks. They can overlap other reported
timers and do not capture every startup cost.

## Spark profiling

Each timed run streams metrics and device samples. Additional trace runs use
the same initial checkpoint and first-epoch permutation in separate processes.
The [profile helper](quality_profile.py) warms 16 updates, drains the pipeline,
then records 32 updates with CUPTI. A step scope includes the next batch's
upload when available. The first step also fills the first slot and the last
drains the sequence. PyTorch submits backward on the calling thread only in
these profile runs to keep Spark's thread-local step IDs intact. Timing runs
use the usual autograd worker policy.

A kernel or copy union counts overlapping time once across the trace.
Kernel/copy overlap is the intersection of those unions. These are GPU
activity measurements and omit CPU-only time. Generated kernels can fuse
operations, so symbol-level results cannot isolate every model layer.

| Mean per traced update | Ember | PyTorch eager | PyTorch compiled CL |
| --- | ---: | ---: | ---: |
| Kernels | 648 | 436 | 175 |
| Graph launches | 1 | 0 | 2 |
| Kernels in graphs | 648 | 0 | 162 |
| Timeline span (ms) | 9.862 | 20.518 | 9.992 |
| Kernel union (ms) | 5.575 | 9.985 | 7.023 |
| Copy union (ms) | 1.118 | 1.129 | 1.097 |
| Kernel/copy overlap (ms) | 0 | 0.116 | 0 |
| Uncovered time (ms) | 3.170 | 9.520 | 1.873 |
| Uncovered during input preparation (ms) | 2.609 | 2.610 | 1.042 |
| Uncovered between calls (ms) | 0.105 | 0.178 | 0.143 |

Every kernel and memory copy had a step ID and the collector reported zero
dropped records. The span runs from the first observed kernel or copy start
to the final end, divided by 32. Uncovered time contains neither a reported
kernel nor a copy. Other work can still occur there. Between-call intervals
include result checks, logging and profiling overhead.

The CPU prepared inputs for 77%, 39% and 70% of warm training time,
respectively, in the untraced runs. Much of this ran concurrently with the
GPU. In the traces, the next batch's fill ended after the last Adam update
kernel in 31, 26 and 31 of 31 transitions. The median time from that
kernel's end to the next image upload was 2.184, 1.566 and 0.891 ms.
From the end of the fill to upload it was only 0.096, 0.134 and 0.128 ms.
These measurements use CUPTI-clock timestamps around the dataset fill and
the last Ember Adam or PyTorch multi-tensor kernel in each step.

Input preparation appears to limit overlap, particularly for Ember. The
observed uncovered intervals are not estimates of guaranteed speedup.
In eager PyTorch most uncovered time occurred outside input preparation.

## Reproduce

Use the [quality guide](QUALITY_GUIDE.md) to prepare the image cache and
the host NMS library. Build Spark’s native collector for the optional
profiles. Use the same environment for every process, with Ember, CUDA
PyTorch 2.15 and the Spark dashboard available. From `experiments/yolo`,
choose an unused run prefix in the dashboard's run root.

```bash
export SPARK_ROOT="$HOME/dev/spark"
export OI_NMS_LIB="$HOME/dev/data/openimages/runtime/oi20-nms.so"
export OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=3
cache=$(mktemp -d)
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
r="$HOME/dev/data/openimages/runs/detector-match"
bash quality_run.sh "$r-ember" --stage iou --deeper --augment --multiscale \
  --assignment --pyramid --geometry --size 160 --batch 64 --count 8192 --epochs 6 --interval 2
for mode in torch-eager torch-compiled-cl; do
  bash quality_run.sh "$r-$mode" --torch --init "$r-ember/initial.npz" --mode "$mode"
done
python quality_compare.py "$r-ember" "$r-torch-eager" "$r-torch-compiled-cl"

for mode in ember torch-eager torch-compiled-cl; do
  bash quality_profile.sh "$r-profile-$mode" --init "$r-ember/initial.npz" --mode "$mode"
done
python quality_compare.py "$r-ember" "$r-torch-eager" "$r-torch-compiled-cl" \
  --profiles "$r-profile-ember" "$r-profile-torch-eager" "$r-profile-torch-compiled-cl"
```

The [comparison script](quality_compare.py) verifies the GPU, shared source
hashes, sample order, saved parameter digests and evaluation cadence. With
profiles supplied, it checks that every step has activity and that neither
CUPTI stream lost records. The shell wrappers put `gpu.jsonl` next to live
`metrics.jsonl`. Keep device telemetry private because it contains the GPU
UUID.
