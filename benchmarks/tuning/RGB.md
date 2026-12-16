# BF16 RGB convolution dispatch

These are local kernel-selection measurements on the NVIDIA GeForce RTX
5060 Ti (36 SMs), WSL2, Mojo 1.2.0, 2026-12-16. Training speed also depends
on the rest of the model, transfers and synchronization.

## Selection

The [dispatcher](../../ember/kernels/gpu/conv.mojo) handles each pass
independently. Both require contiguous NCHW BF16 inputs, three input
channels, 3×3 filters, stride 1, padding 1 and matching spatial output.
The image pointer must be 4-byte aligned. Forward requires a 4-byte
aligned output. Weight gradients require a 16-byte aligned upstream
gradient. Grayscale, two-channel images, unsupported alignments and other
filter geometries retain existing dispatch.

| Profile value | Behavior |
| --- | --- |
| 0 | Disable this specialization, including tuning. |
| 1 | Default to the original 128×128, 16-filter layer for batches 80 and 128. |
| 2 | Include that layer and the measured family below. |

For level 2, batch size is 1–128, height and width each 64–512, width a
multiple of 8, and output channels 16, 32 or 64. Require at most 2²⁵
output elements and at least 65,536 spatial positions across the batch.
For 32-channel weight gradients require **131,072** positions. For
example, batch 1 at 512×128 with 32 filters uses specialized forward
and generic weight gradients. At 32×32 both use the generic default.
These bounds interpolate between tested shapes. A profile for another
GPU needs measurements on that device.

Explicit tuning on an enabled profile may try additional shapes with
positive batch, height and width up to 4096 each, including 32×32.
The channel, geometry, multiple-of-eight, alignment and 2²⁵ element
limits still apply. Legacy OI-20 dispatch bypasses tuned choices. The
[forward kernel](../../ember/kernels/gpu/conv_tensor_core.mojo) covers
16 filters by 128 columns per block, clipping the last tile. It keeps
the original static 128×128 specialization. The split weight gradient
combines FP32 partials in fixed order before rounding to BF16. Changing
the split count can change rounding relative to direct reduction.

## Reproduce

From the repository root with Mojo and MAX available, run on an otherwise
idle GPU. Replace the build flags with `-I . -D EMBER_DISABLE_RGB3_FORWARD=1
-D EMBER_DISABLE_RGB3_WGRAD=1` to verify fallback dispatch. Forced timing
still executes both kernels independently of profile settings.

```bash
set -e
out=$(mktemp -d)
for name in rgb_family rgb rgb_wgrad; do
  mojo build -I . "benchmarks/tuning/$name.mojo" -o "$out/$name"
  "$out/$name" check
done
for run in 1 2; do
  "$out/rgb_family" > "$out/base-$run"
  "$out/rgb_family" edges > "$out/edges-$run"
  "$out/rgb_family" boundary > "$out/boundary-$run"
done
```

The [family harness](rgb_family.mojo) compares every output element on
aligned BF16 scratch tensors containing −1, 0 and 1. Forward uses the
same implicit im2col GEMM as the generic aligned path (27 coefficients,
vector output, with and without bias). Weight gradients use the direct
three-channel kernel with overwrite and accumulation. Each candidate
starts its comparison with identical contents. Timing excludes host
generation and validation. Each line contains N, H, W, output channels,
operation (0 forward, 1 weight gradient), flag (bias or accumulation),
round, generic µs and candidate µs. Discard one warm round, then alternate
order across four rounds of 20 calls each, synchronizing around each group.

## Observations

The table gives ranges of median paired ratios (generic time divided
by candidate time) across **both flags and two processes**, rounded
to two decimal places. Above 1 favors the candidate. These short probes
include launch overhead and reuse buffers. Individual rounds can vary.

| N × H × W × output channels | Forward | Weight gradient |
| --- | ---: | ---: |
| 1×32×32×16 | 0.94–1.20 | 0.86–1.23 |
| 32×64×64×32 | 1.94–2.08 | 2.17–2.39 |
| 16×64×64×64 | 1.99–2.33 | 2.19–3.07 |
| 13×97×136×32 | 1.99–2.22 | 2.32–3.25 |
| 32×128×128×16 | 5.80–6.23 | 5.44–5.79 |
| 80×128×128×16 | 3.72–3.85 | 5.50–5.59 |
| 128×128×128×16 | 3.79–3.89 | 5.43–5.71 |
| 5×129×248×64 | 3.68–3.84 | 4.17–4.43 |
| 7×224×224×64 | 2.67–2.89 | 3.60–3.73 |
| 1×256×256×16 | 2.38–3.41 | 1.38–3.06 |
| 2×512×64×64 | 1.83–2.34 | 2.75–3.02 |
| 1×512×128×32 | 2.01–2.87 | 0.95–1.89 |
| 1×512×256×32 | 2.67–3.02 | 2.51–2.96 |
| 4×512×512×32 | 1.96–2.19 | 4.15–4.63 |

The 32×32 workloads and short 32-filter reductions showed inconsistent
wins. The off-grid 97×136 and 129×248 probes exercise odd batches,
partial column tiles and multiple output-channel tiles. Independent
[forward](rgb.mojo) and [gradient](rgb_wgrad.mojo) checks cover fractional
data, FP64 reference gradient sums, repeated overwrite and cancellation.
