# OI-20 kernel experiments

The [baseline investigation](BOTTLENECKS.md) found substantial unused
arithmetic in the first convolution. We tested two independent changes
on the RTX 5060 Ti under WSL2 with stock Mojo 1.2.0. These measurements
use a development build based on [396ef66](https://github.com/nico-byte/ember/commit/396ef6630ca3a9af6cb339f0f1c7ea8049e9240f).
The [original training comparison](COMPARISON.md) used the earlier paths.
See the [full training comparison](OPTIMIZATION_RESULTS.md) for whole-run
measurements, including the later pooling change.

## 1. Forward

The [new kernel](../../ember/kernels/gpu/conv_tensor_core.mojo) handles
one 128-pixel output row per block. It gathers the three horizontal
offsets from overlapping input windows and forms a single shared tile.
Padding 27 RGB filter coefficients to 32 allows two BF16 MMA steps with
FP32 accumulation. The block computes exactly 16 channels. The previous
GEMM computed 32. Bias, when supplied, is added in FP32 before storing
BF16 pairs directly in NCHW order.

| Batch | Previous implicit GEMM | Existing BF16 gather | New single tile |
| ---: | ---: | ---: | ---: |
| 128 | 1,091.4 µs | 421.8 µs | 296.3 µs |
| 80 | 686.7 µs | 294.7 µs | 170.6 µs |

These are medians of 12 rounds, 50 launches per implementation per round,
after one untimed round. The [forward probe](../../benchmarks/tuning/rgb.mojo)
rotates which kernel goes first, reuses the same allocated buffers,
and synchronizes before and after each group. All outputs for small
signed integer inputs matched the original GEMM exactly. The public
convolution also passed 8,192 sampled FP32 reference checks per case on
fractional data, including all corners, with and without bias. The
tolerance was 0.004 times the absolute reference plus 0.00001.

## 2. Weight gradient

The previous direct kernel assigned one warp lane to each output channel.
Only half the lanes contributed. We reused the existing BF16 split-K
gather with three warps per block and a 16 × 48 output tile. The tile
covers all 16 filters and the smallest complete group of three-wide
stencil rows supported by that gather. The partial sums and fixed-order
reduction use FP32. An existing gradient, if supplied for accumulation,
is added before the final BF16 conversion.

| Batch | Previous direct kernel | Selected split-K path | K tile | Requested splits |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,547.0 µs | 284.9 µs | 128 | 288 |
| 80 | 957.1 µs | 163.4 µs | 64 | 144 |

The [gradient probe](../../benchmarks/tuning/rgb_wgrad.mojo) rotates nine
cases over nine measured rounds of 30 calls after one warmup round. The
table reports medians including partial allocation and reduction.
The sweep tested K tiles of 64 and 128 with 144, 288, 576 and 1,152
requested splits. Tile rounding can reduce the actual split count.
The fastest configuration varied between runs. The selected settings
consistently beat the direct kernel. Compare implementations within
each run since clock state and host load can change between runs.

All 432 gradient values matched the direct kernel for small integer
inputs in every configuration. The public API checks 27 coefficients
covering every input channel and spatial offset against FP64 sums of
fractional products. The tolerance was 0.004 times the absolute reference
plus 0.00005. It checks both overwrite and accumulation, identical
repeated overwrites and an exact cancellation case with a 1/256
residual in all 432 coefficients. Different FP32 reduction orders can
change BF16 rounding on general inputs.

### RGB dispatch and reproduction

The [dispatch](../../ember/kernels/gpu/conv.mojo) requires 128 × 128
BF16 images, 3 input and 16 output channels, a 3 × 3 kernel, stride
one, padding one and batch 128 or 80. The [device settings](../../docs/performance/gpu-tuning.md)
enable these paths only on the measured profile. Both need a 4-byte
aligned input. Forward needs 4-byte aligned output and the weight
gradient needs a 16-byte aligned incoming gradient. The probes check
the batch-64 fallback and alignment guards, including a real input view
offset by one BF16 element for forward.

From the Ember repository root with GPU-enabled Mojo 1.2.0, use the
following commands. They need no dataset. The first pair exercises the
public API with the local profile. The second pair checks the fallback
by disabling one setting at a time. Both pairs time all explicit kernel
variants independently of the public dispatch flags.

```bash
scratch=$(mktemp -d)
for kernel in rgb rgb_wgrad; do
  mojo build -I . "benchmarks/tuning/$kernel.mojo" -o "$scratch/$kernel"
  "$scratch/$kernel"
done
mojo build -I . -D EMBER_DISABLE_RGB3_FORWARD=1 benchmarks/tuning/rgb.mojo -o "$scratch/forward-off"
"$scratch/forward-off"
mojo build -I . -D EMBER_DISABLE_RGB3_WGRAD=1 benchmarks/tuning/rgb_wgrad.mojo -o "$scratch/wgrad-off"
"$scratch/wgrad-off"
```

These warm kernel measurements exclude loading, the rest of the model
and training setup. They cannot establish an end-to-end speedup.

### RGB training controls

The [comparison harness](compare_builds.py) alternated prebuilt packages
in fresh processes, first baseline then candidate and then in reverse.
Neither build used Spark instrumentation. The controls used the same
seed, initialization, batches, label order, metric reads and trainer.
Both comparisons used the same baseline binary. Reported times are
medians across the two runs of each build.

| Candidate | Measurement | Baseline | Candidate | Paired changes |
| --- | --- | ---: | ---: | ---: |
| Forward only | Full-batch call | 8.230 ms | 8.199 ms | −0.76%, −0.02% |
| Forward only | Pilot epoch | 441.36 ms | 406.92 ms | −7.26%, −8.39% |
| Both RGB paths | Full-batch call | 8.035 ms | 6.192 ms | −23.68%, −22.18% |
| Both RGB paths | Pilot epoch | 418.31 ms | 331.14 ms | −21.64%, −20.11% |

The full-batch result uses each run's median synchronized graph call
excluding loading, on 256 updates after 48 warmups from OI-20 epoch
one. The pilot uses each run's mean training, validation and checkpoint
time over epochs two and three on OI-Small, with 5,000 training and
500 validation samples at 128 pixels. The isolated forward gain barely
appeared in the first full-batch comparison. Enabling both paths reduced
both timing measures in both orders. These short controls do not replace
the 25-epoch benchmark.

Final pilot validation loss changed from 2.83613 to 2.84775 with both
paths, and accuracy from 15.2% to 15.8%. Parameter hashes were repeatable
within each build and differed between builds. This single seed and
small validation set do not establish a quality change.

The fallback pilots retained identical final parameters. With batch
64 and 128-pixel images, pilot epoch changes were −0.92% and −2.15%.
With batch 128 and 64-pixel images they were −1.34% and +6.67%. Four
more 64-pixel pairs ranged from −3.94% to +9.29%. That spread leaves
small timing effects on the fallback unresolved.

Separate CUPTI traces of the same binaries in both orders confirmed
dispatch. Median RGB forward kernel time fell from 908 to 222–227 µs.
The weight-gradient product fell from 1,261–1,262 to 207 µs, while its
final reduction grew from 1.25 to 14.5 µs. The median summed duration
of all other kernels changed from 4.23 to 4.27 ms in one order and
3.89 to 4.45 ms in the other. The traces establish the targeted changes
without ruling out regressions elsewhere.

### Repeat the matched runs

Use the prepared [dataset](README.md) and [training environment](TRAINING.md).
From the Ember root, prepare two isolated packages. The commands below
disable the later pool fusion for the RGB comparison. For a forward-only
comparison, also add `-D EMBER_DISABLE_RGB3_WGRAD=1` to the candidate
build. Use fresh directories for each comparison.

```bash
set -euo pipefail
d=$(mktemp -d)
mkdir "$d/baseline-source"
git archive 396ef6630ca3a9af6cb339f0f1c7ea8049e9240f | tar -x -C "$d/baseline-source"
uv build --wheel --out-dir "$d/base-wheel" "$d/baseline-source"
uv build --wheel --out-dir "$d/candidate-wheel" .
for variant in base candidate; do
  root="$d/$variant"
  python -m zipfile -e "$d/$variant-wheel/"*.whl "$root"
  flags=()
  if [[ "$variant" == candidate ]]; then flags=(-D EMBER_DISABLE_POOL2_RELU_BACKWARD=1); fi
  mojo build "${flags[@]}" "$root/ember/_ext.mojo" --emit shared-lib -o "$root/ember/_ext.so"
done
cd experiments/openimages
PYTHONPATH="$d/base" python torch_train.py --export-init "$d/initial.npz"
python compare_builds.py --baseline "$d/base" --candidate "$d/candidate" \
  --init "$d/initial.npz" --out "$d/results" --pairs 2 \
  --cases profile pilot small_batch small_image
python compare_builds.py --baseline "$d/base" --candidate "$d/candidate" \
  --out "$d/repeat" --pairs 4 --cases small_image
```

For separate kernel traces on these binaries, use the [Spark collection
instructions](SPARK_PROFILE.md#checking-the-unchanged-convolution-stages).

## 3. Input transfers

The [pipeline experiment](PIPELINE.md) measures whether preparing and
uploading the next batch during computation helps this model. The RGB
controls above keep the original synchronous uploads.

## 4. Pooling and ReLU backward

The [tape](../../ember/autograd/conv.mojo) can send the pool gradient
directly through the preceding built-in ReLU. The [GPU kernel](../../ember/kernels/gpu/pool.mojo)
finds the first winner of each disjoint 2 × 2 window and only passes
its gradient for a positive activation. It preserves row-major comparison
order. Four output values are written once. This saves an intermediate
gradient and a second pass over the activation.

Fusion requires adjacent tape nodes, a built-in ReLU marker, matching
value IDs and an unretained activation without another gradient
contribution. By the time the pool callback runs, all later consumers
have run. The ordinary backward path handles retained outputs, existing
gradients, intervening nodes and arbitrary callbacks named `relu`.
The [regression test](../../test/mojo/pool_relu_gpu_test.mojo) compares
to a retained tape, including branches, in-place and renamed activations,
a custom identity operation, ties, NaNs and pre-existing gradients.

The RTX 5060 Ti profile enables the specialization for the six BF16
shapes below with stride 2, contiguous input and 4-byte alignment.
Each measurement includes tape creation, ReLU and pooling forward and
backward with already-resident GPU tensors. Values are median µs over
five synchronized rounds of 20 calls after one warmup round. The two
comparisons reverse binary execution order.

| Batch | C × H × W | Off then on | On then off |
| ---: | --- | ---: | ---: |
| 128 | 16 × 128 × 128 | 1550 → 1007 | 1033 → 1641 |
| 128 | 32 × 64 × 64 | 788 → 496 | 536 → 884 |
| 128 | 64 × 32 × 32 | 357 → 199 | 179 → 314 |
| 80 | 16 × 128 × 128 | 1072 → 624 | 626 → 1109 |
| 80 | 32 × 64 × 64 | 410 → 251 | 251 → 441 |
| 80 | 64 × 32 × 32 | 142 → 120 | 117 → 171 |

The [Spark graph controls](SPARK_PROFILE.md#checking-the-unchanged-convolution-stages)
also confirmed fusion during training. The RGB-only trace
`rgb-both-graph-v2` had 82 kernels per step. The fused trace
`rgb-pool-graph-v3` had 79 across all 32 steps with no dropped records.
Each row below measures the median summed kernel time of the **backward
pair only** in a full batch. Indices start at zero. All three new
launches share the symbol suffix `92e650bb24825be8`.

| Block | Previous indices | Fused index | Previous µs | Fused µs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 56–57 | 54 | 988.9 | 330.7 |
| 2 | 48–49 | 47 | 441.1 | 164.6 |
| 3 | 40–41 | 40 | 179.8 | 66.7 |

The warm tape microbenchmarks include the unchanged forward work.
The [tuner](../../benchmarks/tuning/bench.mojo) checks 129 complete
windows against a CPU reference per case. From the repository root,
run the same cases with the tuner and the targeted regression suite.

```bash
(cd test && python run.py --filter pool_relu_gpu)
tmp=$(mktemp -d)
mojo build -I . benchmarks/tuning/bench.mojo -o "$tmp/on"
mojo build -I . -D EMBER_DISABLE_POOL2_RELU_BACKWARD=1 benchmarks/tuning/bench.mojo -o "$tmp/off"
for variant in off on on off; do
  for b in 128 80; do
    for c in 16 32 64; do
      echo "$variant batch=$b channels=$c"
      "$tmp/$variant" conv 5 20 "$b" "$c" "$((2048 / c))" "$c" 2 2 0 3
    done
  done
done
```

## 5. Remaining convolutions and bias reductions

The [matched graph traces](SPARK_PROFILE.md#checking-the-unchanged-convolution-stages)
showed unchanged kernel choices and similar medians for the six deeper
convolution products. Their input and weight gradients already use
tensor cores. After fusion the second block took 171.0, 229.8 and
156.2 µs for forward, input and weight gradient products respectively.
The third block took 112.3, 115.8 and 112.0 µs. The same trace measured
226.6 and 205.5 µs for the first block's RGB forward and weight-gradient
products.

The largest remaining bias reduction reads 64 MiB of
BF16 gradients. Its first pass took 158.7 and 158.4 µs in the two RGB
candidate traces, about 423 GB/s of logical input. The stock medians
were 150.5 and 148.0 µs. This is an effective rate that includes cache
effects. The fused trace confirmed 158.4, 56.1 and 20.2 µs at indices
57, 52 and 45 for the three blocks.

The [current reduction](../../ember/kernels/gpu/reduce.mojo) uses
compensated FP32 accumulation, FP64 block sums and deterministic final
addition. Even matching the faster stock RGB median would recover only
about 11 µs per step. Given the small difference and variability, we
kept the reduction and its precision unchanged. A future experiment
could avoid a separate read entirely if it also preserves the numerical
contract.
