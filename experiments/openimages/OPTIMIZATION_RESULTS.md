# OI-20 validation of the RGB and pooling changes

This comparison uses one GeForce RTX 5060 Ti under WSL2. All runs used
the same prepared OI-20 crops, seed 42, training permutation, BF16 model,
batch size 128, learning rate 0.01 and graph training. Each epoch processed
50,000 training and 5,000 validation crops. The last training batch contained
80 examples. We evaluated each final checkpoint separately on 5,000 test
crops. See the [experiment protocol](TRAINING.md), [kernel changes](OPTIMIZATIONS.md)
and [upload experiment](PIPELINE.md).
The [three-seed follow-up](SEED_PARITY.md) reuses the seed 42 runs and
checks the same configurations with seeds 43 and 44.

## Results

| Measurement | Stock | Optimized default | Experimental pipeline |
|---|---:|---:|---:|
| Trainer wall, seconds | 104.101 | 68.689 | 42.883 |
| Setup, seconds | 0.505 | 0.501 | 0.577 |
| First epoch, seconds | 4.463 | 2.922 | 1.686 |
| Warm training, seconds | 93.249 | 60.495 | 35.584 |
| Warm validation, seconds | 5.595 | 4.477 | 4.779 |
| Warm checkpoints, seconds | 0.233 | 0.234 | 0.228 |
| Warm total, seconds | 99.077 | 65.206 | 40.591 |
| Warm training crops/s | 12,869 | 19,836 | 33,723 |
| Best validation accuracy | 54.36% | 54.22% | 54.22% |
| Best epoch | 15 | 15 | 15 |
| Final validation accuracy | 52.54% | 52.10% | 52.10% |
| Final test accuracy | 51.92% | 51.58% | 51.58% |
| Final test loss | 2.7028 | 2.7343 | 2.7343 |
| GPU samples during logged training | 104 | 68 | 42 |

The optimized default took **35.411 seconds less** (34.0%) and classified
17 fewer test crops correctly. The validation score peaked at epoch 15 in
both runs. The test data was reserved for the final checkpoints.

The two synchronous runs used the same loader. Its warm training time
varied from 10.288 s on stock to 9.539 s on the optimized default.
That accounts for 0.750 s of the 32.754 s difference in warm training.
Warm validation loading accounted for another 0.081 s of the validation
difference. Median SM and memory clocks during both runs were 2,842 MHz
and 13,801 MHz respectively. Sampling at one-second intervals cannot
isolate the cause of host timing differences.

With the experimental upload pipeline, total training time fell a further
25.807 s. The default and pipeline runs produced identical losses and
confusion matrices on every split and epoch. All ten arrays and metadata
in their final checkpoints matched exactly. Warm validation was 0.302 s
slower in the pipeline run, even though validation used the same
synchronous path. This difference is one indication of timing variability.

### Numerical and fallback checks

To locate the first numerical difference, we initialized each build from
the same seed, then ran the first full batch and the epoch-one tail separately
from fresh models. Switching only the RGB forward path changed 18 of 2,560
logits on the full batch and 14 of 1,600 on the tail. The largest absolute
change was 0.0078125. Both losses were unchanged. Across ten parameter
gradients the largest relative L2 differences were 0.1092% and 0.0732%.
Enabling RGB weight gradients and then pooling fusion produced no further
changes in those two probes. The RGB weight-gradient change did produce a
different parameter hash after the 48-step warmup, so the first-step
comparison cannot attribute the full training difference to one kernel.

A separate unaffected shape used OI-Small at 64 px and batch 128.
We ran stock and optimized default in alternating order for three pairs
of 12 epochs. Within each process we averaged epochs 2–12. Training time
changed by −0.95%, +4.92% and −0.24%. Including validation and checkpoint
writes, the differences were −1.88%, +5.77% and +0.41%. Final parameter
hashes matched across all six runs. There was no consistent direction
in these timings.

### Local evidence

The local run group is `oi20-rgb-{stock,default,pipeline}-{train,test}-20261216T152815Z`.
The SHA-256 prefixes of the loaded extensions are `0d1795a19a7e`,
`bdb4d9a154e2` and `8f577bc3d73b`, respectively. All used trainer
`a4f4affaf451` and Mojo 1.2.0. See the [symbol comparison](SPARK_PROFILE.md#checking-the-unchanged-convolution-stages)
for the independent kernel measurements.

## Measurement boundaries

The three independent processes ran sequentially, with one run per build.
All used the same trainer and Mojo version. Extension compilation preceded
measurement. The trainer clock starts on entering `main` and includes setup,
all data loading, training, validation and checkpoint writes. It excludes
held-out evaluation. No kernel tracing or counter profiling was enabled.
Spark sampled GPU telemetry once per second. Warm totals cover epochs
2–25. Warm training throughput divides 1,200,000 examples by the measured
training time in those epochs, including data preparation. Overlapped
staging cannot be subtracted as a separate elapsed component.

The first run used stock Ember 0.4.6 at `396ef66`. The second used the
optimized default. The third used a separate extension with the same kernels
and the experimental upload bridge. These measurements describe this device
and build combination. They do not establish variability across seeds or
hardware. The earlier [PyTorch comparison](COMPARISON.md) used different
measurement sessions.

## Reproduce

From the repository root with the Ember 0.4.6 Python environment active,
prepare three extension roots outside the checkout. The following Bash
commands use a fresh temporary directory. They leave the source checkout
and installed package unchanged. Supply the Spark checkout path in
`SPARK_ROOT`. The private bridge shown here uses the WSL CUDA driver.
These are historical builds. Current [pipeline runs](PIPELINE.md) use
one standard wheel for both modes.

```bash
scratch=$(mktemp -d)
mkdir "$scratch/old" "$scratch/optimized"
git archive 396ef6630ca3a9af6cb339f0f1c7ea8049e9240f | tar -x -C "$scratch/old"
git archive 7fc277806d2783f3503ce6d9e46c516271eecca1 | tar -x -C "$scratch/optimized"
for name in stock default pipeline; do
  src=$scratch/optimized
  flags=()
  if [[ $name == stock ]]; then src=$scratch/old; fi
  if [[ $name == pipeline ]]; then
    flags=(-D EMBER_OI20_UPLOAD=1 -Xlinker /usr/lib/wsl/lib/libcuda.so.1)
  fi
  target=$scratch/$name
  mkdir "$target"
  cp -r "$src/ember" "$target/"
  cp -r "$src/python/ember/." "$target/ember/"
  mojo build "$target/ember/_ext.mojo" --emit shared-lib "${flags[@]}" \
    -o "$target/ember/_ext.so"
done
cd "$scratch/optimized/experiments/openimages"
PYTHONPATH="$scratch/pipeline" OI_UPLOAD=1 python -m unittest test_pipeline
```

Each command below starts a new 25-epoch run. Keep the GPU free of other
work and finish compiling before timing. Use the same extension for each
build's held-out evaluation. The pipeline flag only applies during training.

```bash
set -e
for name in stock default pipeline; do
  export PYTHONPATH="$scratch/$name"
  flags=()
  if [[ $name == pipeline ]]; then flags=(--pipeline); fi
  python "$SPARK_ROOT/telemetry/sample.py" --count 0 --interval 1 > "$scratch/telemetry-$name.jsonl" &
  sampler=$!
  trap 'kill "$sampler" || true' EXIT
  python train.py --full --confirm-full "${flags[@]}" --run-dir "$scratch/$name-train"
  kill "$sampler"
  trap - EXIT
  cp "$scratch/telemetry-$name.jsonl" "$scratch/$name-train/gpu.jsonl"
  python train.py --full --confirm-full --evaluate-test "$scratch/$name-train/last.npz" \
    --run-dir "$scratch/$name-test"
done
python compare_full_builds.py --stock "$scratch"/stock-{train,test} \
  --default "$scratch"/default-{train,test} --pipeline "$scratch"/pipeline-{train,test}
```

For the smaller fallback control, use the same scratch directory.

```bash
python compare_builds.py --baseline "$scratch/stock" --candidate "$scratch/default" \
  --cases small_image --pairs 3 --pilot-epochs 12 --out "$scratch/fallback"
```

The [validator](compare_full_builds.py) checks full split sizes, step counts,
checkpoint events, upload mode, telemetry device, data manifests, trainer
and extension hashes. Each training process and its test process must use
the same extension. The three extensions must have distinct hashes.
