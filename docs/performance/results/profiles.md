# Historical BF16 convolution measurements

These are Ember kernel comparisons. The RTX test compared v0.3.6 with
the profile under development for v0.3.7. The A100 test used patched
v0.3.7. Neither test timed PyTorch. See [training results](../results.md)
for end-to-end comparisons.

## RTX 5060 Ti results

Thousands of GPU cycles per call for a batch of 64 images, 32 input channels,
14×14 pixels and 64 output channels. The forward pass includes bias. The 1×1
case has stride 1 and no padding. The 3×3 case has stride 2 and padding 1.

| BF16 operation | v0.3.6 | Device profile | Speedup |
| --- | ---: | ---: | ---: |
| 1×1 forward | 78.5 | 22.4 | 3.51× |
| 1×1 weight gradient | 139.4 | 44.7 | 3.11× |
| 3×3 stride-2 forward | 101.4 | 26.5 | 3.82× |
| 3×3 stride-2 weight gradient | 97.8 | 43.6 | 2.24× |

Measured under WSL 2 with Mojo 1.2.0, driver 621.40, compute capability 12.0
and 36 multiprocessors. Nsight Compute flushed caches before each kernel.
We ran each build first once and averaged the two measurements. For each run,
we summed `sm__cycles_elapsed.max` across kernels and divided by three calls.
These microbenchmarks exclude CPU launch overhead. Training speed also depends
on transfers, other kernels and the model. The [tensor core benchmarks](../gpu-tensor-cores.md)
cover additional shapes and comparisons.

## A100-SXM4-80GB results

The A100 requires two portability fixes before the v0.3.7 benchmark can
compile. Matrix products reserve dynamic shared memory when the tile needs
more than 48 KiB. The [small-channel weight gradient](../gpu-conv.md) reuses
storage within each warp. Both columns below include these fixes. The only
difference is the four BF16 convolution switches.

Median microseconds per call for the same 14 by 14 cases as above, measured
on Linux with 108 multiprocessors, compute capability 8.0, a 400 W power limit,
driver 595.91.07 and Mojo 1.2.0. The comparison ran twice in both orders,
with nine samples of 100 calls per process. These synchronized warm timings
include host overhead. The rental did not allow hardware counters.

| BF16 operation | General dispatch | A100 profile | Speedup |
| --- | ---: | ---: | ---: |
| 1 x 1 forward | 26.73 | 8.73 | 3.06x |
| 1 x 1 weight gradient | 55.52 | 19.27 | 2.88x |
| 3 x 3 stride-2 forward | 33.44 | 9.88 | 3.38x |
| 3 x 3 stride-2 weight gradient | 42.42 | 24.13 | 1.76x |

All four switches also helped on 28 by 28 and odd 11 by 11 inputs.
The profile keeps the original 5 x 5 tile height. A 64-row tile reduced
the time for one 28 by 28 input gradient by 19%, but increased it by 23%
on the 14 by 14 case. The split reduction settings also stay unchanged.
A smaller minimum split improved small batches and slowed a larger 3 x 3
weight gradient. These settings apply only to the exact 80 GB SXM4 model.
