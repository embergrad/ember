# OI-20 timing and checkpoint parity across seeds

The optimized default reduced mean trainer time by **31.9%** versus
stock. Overlapping the input uploads reduced it by **another 34.0%**
relative to that default. The optimized default and pipeline matched
exactly on all 153 logged split metrics records and all three pairs
of final checkpoints. This checks aggregate metrics and saved state.
The runs did not record every intermediate activation or update.

## What changed between runs

We [reused seed 42](OPTIMIZATION_RESULTS.md) and ran seeds 43 and 44
on the same GeForce RTX 5060 Ti under WSL2. Each seed changes parameter
initialization and training order. Within a seed, each build used the
same initialization protocol and permutations. Validation and test
crops stayed fixed.

The three builds were stock Ember 0.4.6 at `396ef66`, the [optimized
default](OPTIMIZATIONS.md) with RGB forward, weight gradient and fused
pooling with ReLU backward, and the same optimizations with the
[experimental pinned upload pipeline](PIPELINE.md). The optimized
extensions were built before the source was committed as
[`7fc2778`](https://github.com/nico-byte/ember/commit/7fc2778).
We checked the same per-build binary hashes across all three seeds.
The pipeline changes
training uploads only. Each row represents a fresh 25-epoch graph run
with BF16, plain SGD, learning rate 0.01 and batch size 128. Each epoch
has 50,000 training and 5,000 validation crops. The 5,000 held-out test
crops were evaluated separately on the final checkpoint.

| Seed | Execution order |
|---|---|
| 42 | Stock, default, pipeline |
| 43 | Default, pipeline, stock |
| 44 | Pipeline, stock, default |

## Timing and accuracy

Wall time includes setup, data loading, training, validation and
checkpoint writes. It excludes extension compilation and test evaluation.
Warm columns sum epochs 2–25, including CPU staging. Each delta subtracts
stock for the same seed. Test accuracy differences are percentage points.
Means weight the three seeds equally and use unrounded values.

| Seed | Build | Wall s | Δ wall s | Warm train s | Warm val s | Final val % | Test % | Δ test pp | Test loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | stock | 104.101 | +0.000 | 93.249 | 5.595 | 52.54 | 51.92 | +0.00 | 2.7028 |
| 42 | default | 68.689 | -35.411 | 60.495 | 4.477 | 52.10 | 51.58 | -0.34 | 2.7343 |
| 42 | pipeline | 42.883 | -61.218 | 35.584 | 4.779 | 52.10 | 51.58 | -0.34 | 2.7343 |
| 43 | stock | 98.819 | +0.000 | 88.776 | 5.131 | 51.14 | 51.02 | +0.00 | 2.9441 |
| 43 | default | 68.680 | -30.140 | 60.351 | 4.531 | 51.26 | 50.84 | -0.18 | 2.9973 |
| 43 | pipeline | 45.033 | -53.787 | 37.981 | 4.590 | 51.26 | 50.84 | -0.18 | 2.9973 |
| 44 | stock | 96.162 | +0.000 | 86.428 | 5.052 | 52.96 | 53.04 | +0.00 | 2.6076 |
| 44 | default | 66.311 | -29.851 | 58.576 | 4.238 | 52.78 | 53.12 | +0.08 | 2.5932 |
| 44 | pipeline | 46.560 | -49.602 | 39.286 | 4.597 | 52.78 | 53.12 | +0.08 | 2.5932 |
| Mean | stock | 99.694 | +0.000 | 89.484 | 5.259 | 52.21 | 51.99 | +0.00 | 2.7515 |
| Mean | default | 67.893 | -31.801 | 59.807 | 4.415 | 52.05 | 51.85 | -0.15 | 2.7749 |
| Mean | pipeline | 44.825 | -54.869 | 37.617 | 4.655 | 52.05 | 51.85 | -0.15 | 2.7749 |

Stock and the optimized builds followed different numerical trajectories.
On the same 5,000 test crops, the optimized default classified 17 fewer,
9 fewer and 4 more correctly across seeds 42, 43 and 44 respectively.
The mean paired difference was −0.15 percentage points. Three seeds on
one fixed test set cannot establish equivalent accuracy or a systematic
regression.

The pipeline saved 23.068 s on average relative to the optimized default.
Warm validation was consistently slower by 0.059–0.359 s in total across
24 epochs, even though its synchronous code path was unchanged.
Execution order rotated, but there was only one timing per seed and
build. These measurements cannot isolate the cause of the validation
cost or predict performance on other GPUs.

## Reproduce the checks

Follow the [build and run instructions](OPTIMIZATION_RESULTS.md) with
`--seed` set explicitly on both training and evaluation. Use separate
directories named `oi20-rgb-{stock,default,pipeline}-{train,test}-SUFFIX`
under one parent. Keep each training directory's telemetry and final
checkpoint. Return to the current checkout root for the validator.
The local run IDs for this report are below.

```bash
cd experiments/openimages
python -m unittest test_seed_parity
python seed_parity.py ~/dev/data/openimages/runs \
  --run 42 20261216T152815Z \
  --run 43 seed43-20261216T154629Z \
  --run 44 seed44-20261216T154629Z
```

The [checker](seed_parity.py) reuses the [full-run validator](compare_full_builds.py).
It requires the same hardware identity from telemetry, manifests, trainer
and per-build extension hashes across seed groups. For each seed it
compares the optimized default against the pipeline using all 50 training
and validation metric records plus final test evaluation. Comparisons
cover loss, aggregate and per-class accuracy and every confusion count.
The checkpoint check compares the loaded metadata and all ten FP32 array
payloads byte for byte, including signed zeros. It ignores ZIP headers.
The logs identify the evaluation configuration and step but do not
include a cryptographic digest of the checkpoint loaded for evaluation.
