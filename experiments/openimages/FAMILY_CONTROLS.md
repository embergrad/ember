# BF16 shape-family training checks

We compared two installed Ember wheels on one RTX 5060 Ti in WSL using
Mojo 1.2.0 and seed 42. The [previous build](CORE_TRANSFERS.md)
at `53545a0` used the original shape selection (extension SHA-256 prefix
`795042bd38eb`). The candidate used profile value 2 for RGB forward,
weight gradient and max-pooling with ReLU backward (`1e9a4d342e70`).
Runtime autotuning was off. The candidate matched all 98 packaged source
files. The installed GPU, namespace and pipeline checks passed with the GPU
visible and with `CUDA_VISIBLE_DEVICES=""` (17 passed, then 6 passed and
11 skipped).

## OI-Small shapes with new defaults

Run from this directory with the two package roots containing prebuilt
`ember/_ext.so` files. Each comparison uses fresh Python processes in
AB then BA order on the same pilot examples.

```bash
python compare_builds.py --baseline "$old" --candidate "$new" \
  --out "$out" --pairs 2 --pilot-epochs 3 --cases small_batch small_image
```

These are medians of the two runs per build. Each warm time averages
epochs 2 and 3. Epoch time includes validation and checkpointing.

| Batch × side | Warm training, old → new | Warm epoch, old → new | Final validation, old → new |
| --- | ---: | ---: | ---: |
| 64 × 128 | 351.5 → 245.2 ms | 384.2 → 274.7 ms | 19.6% → 20.0% |
| 128 × 64 | 87.9 → 63.7 ms | 99.7 → 77.5 ms | 11.0% → 10.6% |

Both orders showed lower training time. We also ran the first graph step
using `train.Batch`, SGD at 0.01 and the first shuffled batch of epoch one.
Initial parameter bytes and first losses matched exactly. Maximum absolute
logit changes were 0.0078125 and zero respectively. The largest relative
L2 changes among ten parameter gradients were 0.075% and 0.057%.
The changed BF16 reduction order can affect rounding. Final parameter hashes
repeated within each build and differed between builds. One short seed
cannot establish an accuracy change.

## Original OI-20 shapes

Following the [transfer protocol](CORE_TRANSFERS.md), we ran 48 warmup
steps then 256 measured steps in each fresh process. Four windows per build
in ABBA and BAAB order matched on inputs, losses, accuracies and final
parameter hashes. The median sync step went from 6.622 to 6.643 ms and
the median pipeline step from 3.675 to 3.713 ms. Mean step times changed
by −0.53% and +0.50% respectively. Separate 32-step Spark traces showed
2,528 kernels and 128 copies per trace without drops. In the new pipeline
all 31 eligible uploads overlapped kernels, covering 97.15% of eligible
copy time.

The [full training protocol](TRAINING.md) used 50,000 examples, batch
128 with a tail of 80, 25 epochs and one separate held-out evaluation.
Warm training throughput excludes validation and checkpointing. Warm total
includes both during epochs 2–25. The two builds ran at different times,
so use the alternating controls to assess small timing differences.

| Path | Wall s | Warm total s | Warm crops/s | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Previous sync | 68.221 | 64.758 | 19,962 | 51.58% |
| Candidate sync | 67.674 | 64.359 | 20,076 | 51.58% |
| Previous pipeline | 42.146 | 39.993 | 34,276 | 51.58% |
| Candidate pipeline | 41.758 | 39.565 | 34,415 | 51.58% |

The [pair validator](compare_uploads.py) checked each pair under
`oi20-upload-ember-{sync,pipeline}-{train,test}` with suffixes
`20261216T164200Z` and `family-seed42-1`. Median SM clocks above
50% utilization were 2,835 and 2,842 MHz for sync and 2,827 MHz for
both pipelines. All ten epoch-25 parameter arrays matched bitwise across
builds. All training losses, accuracy scores, confusion matrices and test
loss matched. Switching upload protocols on resume in both directions
reached step 10,166 after epoch 26 with identical metrics and checkpoints.

One validation loss differed between builds in both modes. At epoch 23 it
went from 2.1927625 to 2.192775, with unchanged accuracy of 53.32%.
The eight-image validation tail is newly eligible for the RGB kernel.
One BF16 loss difference of 0.0078125 on this tail would change the
5,000-image average by exactly 0.0000125. This is a possible explanation.
The trainer retained only epoch 25, so we could not isolate the affected
batch at epoch 23.

## Scope of the defaults

The [device profile](../../docs/performance/gpu-tuning.md) enables the
families only on this measured GPU. Independent [RGB probes](../../benchmarks/tuning/RGB.md)
and [pooling probes](../../benchmarks/tuning/pool_family.mojo) compare
both paths on shape boundaries and rectangular holdouts. The instrumented
suite 1.2 runner passed its sampled numerical checks at all three settings
for all nine added tuning cases. Those 27 checks exercise the runner.
They do not constitute a full benchmark sweep or evidence for another GPU.
