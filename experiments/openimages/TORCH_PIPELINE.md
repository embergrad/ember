# Matched OI-20 upload comparison

Double buffering reduced 25-epoch wall time by **33.8% for Ember**,
14.7% for PyTorch manual CUDA graphs and 21.1% for compiled PyTorch
with channels-last device tensors. With double buffering in both,
Ember took 47.214 seconds and the fastest PyTorch configuration took
100.906 seconds. The wall-time ratio was 2.14× and the warm ratio was
1.95×. Compiled PyTorch classified 25 more of the 5,000 test crops
correctly than Ember on this seed.

## Results

GeForce RTX 5060 Ti under WSL2. These are fresh runs of Ember kernels
from `7fc2778` with Mojo 1.2.0, and PyTorch 2.15.0+cu132 with cuDNN
92600. Each row covers 25 training epochs with validation, checkpointing,
and a separate held-out evaluation of the last checkpoint. The timer
excludes held-out evaluation. All six runs used seed 42.

| Runtime | Uploads | Wall (s) | First epoch (s) | Warm total (s) | Warm train (crops/s) | Warm validation (s) | Final test |
|---|---|---:|---:|---:|---:|---:|---:|
| Ember graph | Sync | 71.299 | 5.018 | 65.706 | 19,679 | 4.516 | 51.58% |
| Ember graph | Pipeline | 47.214 | 1.970 | 44.685 | 30,268 | 4.819 | 51.58% |
| PyTorch manual CUDA graph | Sync | 146.685 | 6.774 | 137.363 | 9,167 | 6.189 | 50.92% |
| PyTorch manual CUDA graph | Pipeline | 125.122 | 5.201 | 117.540 | 10,838 | 6.559 | 50.92% |
| PyTorch compiled channels last | Sync | 127.893 | 14.139 | 111.948 | 11,313 | 5.684 | 52.08% |
| PyTorch compiled channels last | Pipeline | 100.906 | 12.068 | 87.084 | 14,767 | 5.635 | 52.08% |

The wall clock covers setup, first-use overhead inside the trainer,
training, validation and checkpoint writes. Prebuilding Ember extensions
and exporting the initial arrays happened before timing. PyTorch
compilation occurs inside training with a new Inductor and Triton cache
per run. The warm window is epochs 2–25. Warm training throughput
divides 1,200,000 crops by training time alone in that window. Both
timing boundaries include host preparation and transfers. Subtracting
staging time would double-count the time saved by overlapping work.

Setup within the timer took 0.515 and 0.532 s for Ember, and 2.488
and 2.357 s for manual PyTorch, in sync and pipeline order. Manual CUDA
graph capture accounted for 0.787 s in each case. Compiled
PyTorch setup took 1.774 and 1.723 s. First training steps took 8.780
and 8.382 s. Four Dynamo callbacks accounted for 5.248 and 5.161 s.
Each run reported one Dynamo graph, zero graph breaks and zero CUDA graph
skips. The compiler callbacks include graph recording and cover only part
of the first-use cost. Spark sampled telemetry once per second throughout
training. We ran kernel traces separately.

Each configuration ran once, with synchronous uploads first within each
pair. This design leaves run-order and machine-load variation unresolved. For
multi-seed evidence on Ember see [seed parity](SEED_PARITY.md). The
earlier [comparison](COMPARISON.md) measured other PyTorch modes in
separate sessions.

## What was paired

Every build trained the same three-block BF16 classifier with plain SGD,
learning rate 0.01, batches of 128, and a proportional learning rate for
the final 80 examples. Each epoch processed 50,000 training and 5,000
validation images. The final evaluation used 5,000 held-out images.
All loaders used the same permutation and NCHW host inputs. The two
Ember builds exported identical seed-42 initial FP32 arrays. Their SHA-256
digest, `86d73b10f70923c06a064ad4422e69f69779ff97e197ac40e8f016f228d8f82c`,
matched the initialization supplied to PyTorch.

- Ember used the optimized default synchronous extension and a separate
  extension compiled with the [private upload bridge](PIPELINE.md).
- PyTorch manual CUDA graphs captured forward, backward and SGD. Each
  graph warmed up three times. The trainer restored the same initial
  parameters before training and recorded 9,750 full graph replays.
- PyTorch channels last used `torch.compile` in `reduce-overhead` mode
  on the fixed-shape forward and cross entropy. AOTAutograd supplied
  backward, with eager SGD. Both pipeline slots shared the compiled
  callable. Device inputs and convolution weights used channels-last
  storage. Input conversion was inside the measured path.

All pipelines used the [same two-slot loop](https://github.com/embergrad/ember/blob/0708f0c62c6a64348e3ce2be6a0224cb936b06f1/experiments/openimages/pipeline.py), including
per-batch synchronized loss and prediction reads. Each prepared the
next batch in pinned memory while the current update ran. The PyTorch
implementation used an additional CUDA stream and asynchronous transfers
followed by a stream wait before the next update. Ember used the private
bridge for the upload. PyTorch recorded 4,875 full updates per pipeline
slot and 25 eager tail updates. All validation and test passes were
synchronous. See [the trace study](TORCH_OVERLAP.md) for how much copy
activity overlapped computation.

The [validator](compare_uploads.py) checked all 25 training losses,
25 validation losses, held-out loss, accuracies, confusion matrices and
per-class accuracies. Each pipeline matched its own synchronous run
exactly. All ten FP32 parameter arrays and checkpoint metadata matched
byte for byte within each pair. The two frameworks use different kernels
and arithmetic. The observed accuracy differences on this seed do not
establish a quality ranking.

## Reproduction

Use the full dataset, Ember 0.4.6 environment and GPU setup in the
[training guide](TRAINING.md). Build the default and pipeline extensions
following the [extension commands](OPTIMIZATION_RESULTS.md#reproduce).
For this historical comparison use the original trainer and validator.
Run the following from the repository root with those two package
directories under `$scratch` and the Spark repository in `$SPARK_ROOT`.

```bash
set -e
mkdir "$scratch/matched"
git archive 0708f0c62c6a64348e3ce2be6a0224cb936b06f1 | tar -x -C "$scratch/matched"
cd "$scratch/matched/experiments/openimages"
out=$(mktemp -d)
suffix=$(date -u +%Y%m%dT%H%M%SZ)
export TORCHINDUCTOR_COMPILE_THREADS=3
for build in default pipeline; do
  PYTHONPATH="$scratch/$build" python torch_train.py --export-init "$out/$build.npz"
done
for mode in ember cuda-graph reduce-overhead-cl; do
  for protocol in sync pipeline; do
    key="oi20-upload-$mode-$protocol"
    train="$out/$key-train-$suffix"
    test="$out/$key-test-$suffix"
    flags=()
    if [[ $protocol == pipeline ]]; then flags+=(--pipeline); fi
    if [[ $mode == ember ]]; then
      build=default
      if [[ $protocol == pipeline ]]; then build=pipeline; fi
      export PYTHONPATH="$scratch/$build"
      cmd=(python train.py --seed 42)
    else
      unset PYTHONPATH
      export TORCHINDUCTOR_CACHE_DIR="$out/$key-inductor"
      export TRITON_CACHE_DIR="$out/$key-triton"
      cmd=(python torch_train.py --init "$out/default.npz" --mode "$mode")
    fi
    python "$SPARK_ROOT/telemetry/sample.py" --interval 1 --count 0 > "$out/$key.jsonl" &
    sampler=$!
    trap 'kill "$sampler" || true' EXIT
    "${cmd[@]}" --full --confirm-full --run-dir "$train" "${flags[@]}"
    kill "$sampler"
    trap - EXIT
    cp "$out/$key.jsonl" "$train/gpu.jsonl"
    "${cmd[@]}" --full --confirm-full --run-dir "$test" --evaluate-test "$train/last.npz"
  done
done
python compare_uploads.py "$out" "$suffix" --init "$out/default.npz" --pipeline-init "$out/pipeline.npz"
```

The [CPU validator](compare_uploads.py) checks matching settings, split
manifests, GPU telemetry, execution counters, parameter arrays and split
metrics. For the original logs use suffix `20261216T160356Z`. The two
Ember extension SHA-256 prefixes are `bdb4d9a154e2` and `8f577bc3d73b`.
The Ember and PyTorch trainer prefixes are `a4f4affaf451` and
`58d9254146ae`, respectively.
