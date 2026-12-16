# OI-20 framework comparison

One local run per mode on a GeForce RTX 5060 Ti under WSL2, NVIDIA
driver 621.40. The experiment classifies supplied object crops. Results
describe this training loop, dataset and machine. The modes ran sequentially
across two sessions with one seed. Cache state and background work can vary.
A single run per mode cannot establish repeatability or equal model quality.

The timings below predate the RGB and pooling optimizations. See the
[matched upload comparison](TORCH_PIPELINE.md) for a fresh single-seed
test of synchronous and double-buffered training in both frameworks.
Use the paired measurements there when comparing upload protocols.

## Results

Ember graph finished in 96.0 seconds. The fastest original PyTorch run,
`reduce-overhead`, took 142.9 seconds. Ember took 32.8% less time
end to end and 27.7% less time over epochs 2–25. The two fastest
PyTorch totals differed by only 0.52 seconds. First-epoch loading
alone varied by more than that.

The first step of `max-autotune` took 26.4 seconds. Its warm epochs
were within one second in aggregate of `reduce-overhead`. All three
Inductor modes reported one Dynamo graph and zero breaks. The two
additional compiler modes reported zero CUDA graph skips. Their four
callback events each include graph recording. The default reported two.

All six modes exceeded 96% training accuracy while validation accuracy
peaked earlier and then fell. The highest final test score was 52.04%
with `max-autotune`, six more correct predictions out of 5,000 than
Ember's 51.92%. A separate byte comparison found identical values in all
ten final parameter arrays from eager PyTorch and explicit CUDA graphs.

See the [time breakdown and Spark traces](SPARK_PROFILE.md) for an
accounting of the 46.896 s gap. A separate exploratory channels-last run
took 129.9 s and narrowed the warm gap by 36.3%. The six original runs
below used contiguous NCHW inputs.

### Training time

| Mode | Total s | Total / Ember | Warm s | Warm / Ember | Warm train crops/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ember graph | 95.993 | 1.000 | 91.578 | 1.000 | 13,943 |
| PyTorch eager | 148.587 | 1.548 | 140.207 | 1.531 | 8,979 |
| PyTorch compiled | 145.688 | 1.518 | 129.045 | 1.409 | 9,785 |
| PyTorch cuda-graph | 143.409 | 1.494 | 132.940 | 1.452 | 9,487 |
| PyTorch reduce-overhead | 142.889 | 1.489 | 126.644 | 1.383 | 9,984 |
| PyTorch max-autotune | 161.435 | 1.682 | 127.563 | 1.393 | 9,920 |

### Setup and first epoch

| Mode | Startup s | Capture setup s | First step s | Epoch 1 s | Dynamo s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ember graph | 0.534 | — | — | 3.827 | — |
| PyTorch eager | 1.697 | — | 0.6867 | 6.613 | — |
| PyTorch compiled | 1.915 | — | 9.0457 | 14.668 | 5.745 |
| PyTorch cuda-graph | 2.368 | 0.732 | 0.0130 | 8.042 | — |
| PyTorch reduce-overhead | 1.906 | — | 8.6883 | 14.284 | 5.638 |
| PyTorch max-autotune | 1.850 | — | 26.3556 | 31.966 | 6.173 |

### Epochs 2–25

| Mode | Training s | Validation s | Saving s | Median epoch s |
| --- | ---: | ---: | ---: | ---: |
| Ember graph | 86.068 | 5.270 | 0.240 | 3.808 |
| PyTorch eager | 133.648 | 6.289 | 0.270 | 5.872 |
| PyTorch compiled | 122.640 | 6.180 | 0.225 | 5.389 |
| PyTorch cuda-graph | 126.487 | 6.191 | 0.261 | 5.534 |
| PyTorch reduce-overhead | 120.187 | 6.251 | 0.206 | 5.283 |
| PyTorch max-autotune | 120.965 | 6.388 | 0.211 | 5.292 |

### Accuracy and final test loss

| Mode | Final train | Best val | Best epoch | Final val | Final test | Test loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ember graph | 96.88% | 54.36% | 15 | 52.54% | 51.92% | 2.7028 |
| PyTorch eager | 96.60% | 53.80% | 13 | 51.50% | 50.92% | 2.6981 |
| PyTorch compiled | 96.80% | 54.08% | 17 | 51.00% | 50.88% | 2.8021 |
| PyTorch cuda-graph | 96.60% | 53.80% | 13 | 51.50% | 50.92% | 2.6981 |
| PyTorch reduce-overhead | 96.43% | 54.40% | 17 | 52.18% | 51.50% | 2.7441 |
| PyTorch max-autotune | 96.16% | 54.14% | 17 | 52.96% | 52.04% | 2.6166 |

## What the clocks include

- **End-to-end training** starts immediately before the framework import.
  It includes initialization, the 25 epochs, data loading, host transfers,
  GPU work, reading loss and logits on every batch, validation, logging
  and saving a checkpoint every epoch. It excludes process startup,
  dataset preparation, building the Ember extension, the separate export
  of PyTorch's initial weights and the separate final test process.
- **Warm time** sums measured training, validation and checkpoint durations
  for epochs 2–25. The median uses the same three phases per epoch.
  Small costs between phases, such as permutation generation and log writes,
  are included only in end-to-end time. Warm training throughput divides
  1,200,000 crops by training seconds for those 24 epochs.
- **Time / Ember** divides each mode's duration by Ember's duration.
  A ratio above one means that mode took longer. Metrics are computed from
  unrounded values.
- **Loading** measures host-side batch assembly inside training. The first
  epoch spent 2.818 seconds on that work in the PyTorch CUDA graph run,
  versus 0.484 seconds for eager PyTorch and 0.390 seconds for Ember.
  The raw totals retain this difference.
- **Dynamo callback time** sums the recorded compile intervals. These can
  overlap the first step, which also includes transfers and execution.
  Do not add them to the end-to-end time or treat them as all compilation
  overhead. A dash means unavailable or inapplicable.

## Controls and differences

Both trainers use [the same RGB CNN](TRAINING.md), 128 × 128 inputs,
seed 42, SGD at 0.01 and the same NumPy 2.3.4 permutation for each epoch.
Every epoch uses 50,000 training crops, 5,000 validation crops and 391
updates. The last 80-example training batch scales the learning rate by
80/128. Accuracy is sample weighted. Each final test uses all 5,000 held-out
examples with the epoch-25 checkpoint, regardless of which validation
epoch was strongest.

Ember 0.4.6 used Mojo 1.2.0 and the uninstrumented extension with SHA-256
prefix `0d1795a19a7e`. Ember captured the entire full-batch training step
in a CUDA graph. PyTorch 2.15.0+cu132 used CUDA 13.2 and cuDNN 92600.
The five PyTorch modes use the same trainer and data path.

- `eager` invokes ordinary PyTorch operations.
- `compiled`, `reduce-overhead` and `max-autotune` use Inductor with
  mode `default`, `reduce-overhead` and `max-autotune`, respectively.
  The compiled region is the fixed-shape forward pass and cross-entropy
  with a generated backward. The SGD optimizer stays eager. A Dynamo
  graph count alone does not establish whether CUDA graphs were replayed.
  In the `reduce-overhead` and `max-autotune` runs, Inductor logs show
  one forward recording and one backward recording each. The original
  default-mode run predates recording the Inductor skip count. Inductor
  reported too few streaming multiprocessors on this GPU to enable
  `max_autotune_gemm`. The `max-autotune` result includes the tuning
  supported here and cannot predict results on a larger GPU.
- `cuda-graph` explicitly captures the full-batch forward, loss, backward
  and SGD update. This most closely matches Ember's capture boundary.
  The setup timer includes three warmup updates, capture and restoring
  model weights. The restoration hash matched initialization. PyTorch
  replayed 390 full batches per epoch (9,750 total), with 25 additional
  eager partial batches. Setup is already included in startup and end-to-end time.

All modes run the partial batch and evaluation eagerly. Both frameworks
use BF16 mixed precision, but kernels, autocast choices and reductions
can differ.

The PyTorch runs loaded the same float32 parameters exported from Ember's
seeded model builder, digest
`86d73b10f70923c06a064ad4422e69f69779ff97e197ac40e8f016f228d8f82c`.
The original Ember log recorded the seed and extension hash without an
initial parameter digest, so its starting weights cannot be verified
byte for byte from the log alone.

## Repeat the workload

Follow [the data instructions](README.md) and [the Ember trainer instructions](TRAINING.md)
for full preparation, training and final evaluation. Run the following from
this directory with the matching Ember wheel and PyTorch installation.
The optional smoke test fits in OI-Small. The loop below explicitly starts
five full GPU runs and their final evaluations. Choose a fresh directory
for the initial export and caches. The measured runs also sampled the GPU
at one-second intervals using Spark's telemetry sampler, writing
`gpu.jsonl` in each run directory.

```sh
set -eu
runs=~/dev/data/openimages/runs
scratch=$(mktemp -d)
OI_TORCH_SMOKE=1 python -m unittest test_torch_train.Parity
python torch_train.py --export-init "$scratch/initial.npz"
export TORCHINDUCTOR_COMPILE_THREADS=3
for mode in eager compiled reduce-overhead max-autotune cuda-graph; do
    export TORCHINDUCTOR_CACHE_DIR="$scratch/$mode-inductor"
    export TRITON_CACHE_DIR="$scratch/$mode-triton"
    train="$runs/repeat-$mode-train"
    case "$mode" in
        reduce-overhead|max-autotune) export TORCH_LOGS=cudagraphs ;;
        *) unset TORCH_LOGS ;;
    esac
    python torch_train.py --init "$scratch/initial.npz" --mode "$mode" \
      --run-dir "$train" --full --confirm-full
    python torch_train.py --init "$scratch/initial.npz" --mode "$mode" \
      --run-dir "$runs/repeat-$mode-test" --full --confirm-full \
      --evaluate-test "$train/last.npz"
done
```

## Recompute from the local run logs

Run from `experiments/openimages` with Python 3.11 or newer. The summary
reads JSON Lines only and requires no GPU or framework imports.

```sh
runs=~/dev/data/openimages/runs
python compare.py \
  "$runs/oi20-train-20261215T235104Z" "$runs/oi20-test-20261215T235104Z" \
  --torch "$runs/oi20-torch-eager-train-20261215T235721Z" "$runs/oi20-torch-eager-test-20261215T235721Z" \
  --torch "$runs/oi20-torch-compiled-train-20261215T235721Z" "$runs/oi20-torch-compiled-test-20261215T235721Z" \
  --torch "$runs/oi20-torch-cuda-graph-train-20261216T143021Z" "$runs/oi20-torch-cuda-graph-test-20261216T143021Z" \
  --torch "$runs/oi20-torch-reduce-overhead-train-20261216T143021Z" "$runs/oi20-torch-reduce-overhead-test-20261216T143021Z" \
  --torch "$runs/oi20-torch-max-autotune-train-20261216T143021Z" "$runs/oi20-torch-max-autotune-test-20261216T143021Z"
```

Append `--json` for machine-readable results. The script checks training and
test configurations, split manifests, class order, sample and step counts,
checkpoint cadence, confusion matrices and logged graph counters. It checks
GPU identity when in-window telemetry provides a UUID. The logs do not
prove that the user-supplied test directory came from the exact checkpoint
file, so retain the original run pairs. Local logs and checkpoints are
excluded from version control.
