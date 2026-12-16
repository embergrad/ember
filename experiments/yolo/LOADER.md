# CPU batch preparation and training throughput

On an RTX 5060 Ti under WSL2, native preparation with four workers
increased warm Ember training throughput by **30.6% at 160 px** and
**44.3% at 128 px**. At 160 px, the mean wall time through the final
checkpoint fell from 11.52 to 9.73 seconds (15.6%). Every Ember run
matched the corresponding NumPy run exactly on all six training losses,
every validation class AP and aggregate detection counts, and the hashes
of the initial, best and final model arrays including normalization state.

The [previous detector comparison](QUALITY_TORCH.md) found that preparing
the next batch often finished after the GPU completed the current update.
This experiment changes how the CPU fills the two existing pinned input
slots. See the [staging measurements](STAGING.md) for CPU-only timings
and Spark traces.

## What we measured

The primary comparison uses 160 px inputs, batch 64, 8,192 training
images and six epochs. The first epoch counts toward the total. Warm
throughput divides the 40,960 training images in epochs 2–6 by their
combined elapsed time. Each step includes CPU data staging, transfers,
BF16 forward and backward passes, Adam and synchronized loss and logits
readback. CPU staging overlaps device work, so its time cannot be added
to the step time or subtracted as a predicted saving.

We retained the [progressive model](HIRES.md) with its residual and
feature-pyramid branches, geometric augmentation and cross-scale targets.
The short runs start from seed 42, stay at one resolution and use constant
Adam LR 0.001. They measure throughput and numerical parity. They do not
reproduce the quality of the 135-epoch checkpoint or use test images.

The [report](loader_report.py) verifies permutations, epoch counts,
initial model state, settings, validation results, checkpoint hashes,
GPU identity and loader metadata. Spark shows the derivation of images/s
from sample counts and elapsed time. GPU telemetry covers the whole device.

An independent [batch parity check](loader_parity.py) compared every
pixel, target and weight in one shuffled 50,000-image epoch. All
20,360,000,000 bytes matched across 782 batches, including the final
16-image batch. This check compares CPU outputs without training a model.

## Ember results

| Resolution and loader | Warm images/s | Fill ms/batch | Fill share | Train s | Wall s |
|---|---:|---:|---:|---:|---:|
| [160 NumPy 1](http://127.0.0.1:8765/?run=yolo-loader-v1-160-numpy-1) | 6,770 | 7.235 | 76.5% | 7.29 | 11.68 |
| [160 native 1](http://127.0.0.1:8765/?run=yolo-loader-v1-160-native-1) | 8,913 | 0.948 | 13.2% | 5.52 | 9.73 |
| [160 native 2](http://127.0.0.1:8765/?run=yolo-loader-v1-160-native-2) | 8,916 | 0.944 | 13.1% | 5.53 | 9.72 |
| [160 NumPy 2](http://127.0.0.1:8765/?run=yolo-loader-v1-160-numpy-2) | 6,883 | 7.197 | 77.4% | 7.17 | 11.36 |
| [128 NumPy](http://127.0.0.1:8765/?run=yolo-loader-v1-128-numpy-1) | 9,459 | 5.204 | 76.9% | 5.25 | 9.03 |
| [128 native](http://127.0.0.1:8765/?run=yolo-loader-v1-128-native-1) | 13,652 | 0.650 | 13.9% | 3.60 | 6.99 |

Numbers after the loader names identify repeats. All native runs in
this table use four workers. We reversed the 160 px order for the second
pair and pooled equal image counts over the elapsed times, yielding
6,826 and 8,915 images/s. We ran only one pair at 128 px. These are local
measurements on a single machine. Host activity and GPU clocks can vary.

### Does adding workers help?

| Native workers at 160 px | Runs | Fill ms/batch | Warm images/s |
|---|---:|---:|---:|
| [1](http://127.0.0.1:8765/?run=yolo-loader-v1-160-workers-1) | 1 | 2.314 | 8,965 |
| 4 | 2 | 0.946 | 8,915 |
| [8](http://127.0.0.1:8765/?run=yolo-loader-v1-160-workers-8) | 1 | 1.011 | 8,127 |

One native worker already delivered the end-to-end gain here. Four cut
batch preparation time substantially, but training throughput differed by
only 0.6% from one worker. Eight workers had lower training throughput
in one run. These trials cannot establish an optimal thread count. Use
one worker to limit CPU demand or measure four when staging takes longer.
The optional native loader defaults to four workers including the caller.
NumPy remains the default unless the native library is explicitly enabled.

## Matched frameworks at 160 px

These [Spark metrics](http://127.0.0.1:8765/?run=yolo-loader-v1-160-native-2&tab=metrics)
use the second native Ember trial and fresh PyTorch 2.15 runs with the
same four-worker library. For comparison, the first column uses the
[previous matched NumPy controls](QUALITY_TORCH.md), one run per backend.
This explains the small difference from the pooled 160 px figures.

| Backend | Previous train images/s | Native train images/s | Change | Native inference images/s | Validation mAP50 |
|---|---:|---:|---:|---:|---:|
| [Ember graph](http://127.0.0.1:8765/?run=yolo-loader-v1-160-native-2&tab=metrics) | 6,781 | 8,916 | +31.5% | 17,462 | 6.39% |
| [PyTorch eager](http://127.0.0.1:8765/?run=yolo-loader-v1-torch-eager&tab=metrics) | 3,102 | 3,666 | +18.2% | 12,471 | 6.04% |
| [PyTorch compiled, channels last](http://127.0.0.1:8765/?run=yolo-loader-v1-torch-compiled-cl&tab=metrics) | 6,511 | 7,461 | +14.6% | 18,208 | 5.32% |

With native staging Ember trained 2.43× as fast as eager PyTorch and
19.5% faster than compiled PyTorch. Compiled PyTorch led warm inference
by 4.3%. Inference includes host FP32 images through host FP32 logits
after initial validation, excluding CPU preparation and NMS. The same
initial weights, input order and training protocol apply across frameworks.
Each backend reproduced its own historical losses, per-class validation
scores and weights exactly. The frameworks differ in rounding, reduction
order and kernel fusion, so their weights diverge during training.

| Seconds with native staging | Ember | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|
| Startup through initial checkpoint | 2.34 | 4.32 | 3.92 |
| First inference call | 0.0045 | 0.56 | 5.37 |
| First training epoch | 0.94 | 2.52 | 13.70 |
| All six training epochs | 5.53 | 13.69 | 19.19 |
| Wall through final checkpoint | 9.72 | 20.92 | 31.35 |

The compiled run used fresh Inductor and Triton caches, two Dynamo
graphs, zero graph breaks and zero reported CUDA graph skips. Compile
callbacks recorded 6.91 s in Dynamo, 3.94 s in lazy backward and 0.28 s
in CUDA graph recording. These intervals overlap the timers above.
All callbacks occurred during initial validation and the first epoch.
Ember captures the update including Adam. PyTorch compiles forward and
backward with eager Adam. See the [protocol](QUALITY_TORCH.md#protocol).

## Reproduce

From `experiments/yolo`, use the [dataset and CPU NMS setup](QUALITY_GUIDE.md)
and [native build instructions](QUALITY_GUIDE.md#optional-native-cpu-batch-preparation).
Use the same NMS library throughout. Start Spark on the runs folder to
see live throughput and telemetry. Use a fresh prefix on repeat runs.

```bash
set -euo pipefail
export SPARK_ROOT="$HOME/dev/spark" OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=3
: "${OI_NMS_LIB:?set OI_NMS_LIB first}"
unset OI_LOADER_LIB OI_LOADER_WORKERS
dir="$HOME/dev/data/openimages/runs"
prefix="$dir/yolo-loader-v1"
cache=$(mktemp -d)
ember_run() {
    bash quality_run.sh "$prefix-$1-$2" --stage iou --deeper --augment \
      --multiscale --assignment --pyramid --geometry --size "$1" \
      --batch 64 --count 8192 --epochs 6 --interval 2
}
ember_run 160 numpy-1
ember_run 128 numpy-1
export OI_LOADER_LIB OI_LOADER_WORKERS=4
OI_LOADER_LIB=$(bash build_loader.sh)
ember_run 160 native-1
ember_run 128 native-1
ember_run 160 native-2
(unset OI_LOADER_LIB OI_LOADER_WORKERS && ember_run 160 numpy-2)
OI_LOADER_WORKERS=1 ember_run 160 workers-1
OI_LOADER_WORKERS=8 ember_run 160 workers-8
for mode in torch-eager torch-compiled-cl; do
    export TORCHINDUCTOR_CACHE_DIR="$cache/$mode/inductor"
    export TRITON_CACHE_DIR="$cache/$mode/triton"
    bash quality_run.sh "$prefix-$mode" --torch \
      --init "$prefix-160-native-2/initial.npz" --mode "$mode"
done
python loader_report.py "$prefix"
```

Add `--previous "$dir/yolo-match-160-v1"` to the final command to verify
the original NumPy runs when available. Run metadata records the worker
count and SHA-256 digests of the native source and local binary. A locally
compiled binary may differ across CPUs and compilers.
