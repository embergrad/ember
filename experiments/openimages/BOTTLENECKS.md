# OI-20 bottlenecks on the RTX 5060 Ti

This is the investigation before the [RGB kernel changes](OPTIMIZATIONS.md).
The hardware counters and dispatch descriptions below refer to that baseline.

**Start with Ember's first RGB convolution.** Ember was faster across
the [full training run](SPARK_PROFILE.md), yet its first forward block
took 0.603 ms longer per full batch than PyTorch channels last. Hardware
counters confirmed that the forward kernel executed 2.37 times the
logical multiply-add count. The RGB weight gradient also offers a
specific optimization opportunity, even though its time was similar
across frameworks.

These are diagnostics on one GPU under WSL2. The comparison uses Ember
graph and PyTorch 2.15.0 `reduce-overhead` with channels-last device
buffers and NCHW host batches. In epochs 2–25 PyTorch spent 16.763 s
more in training excluding loading, or 1.786 ms per update. That average
includes the 80-image tail each epoch. The traces below cover batches
of 128. Each investigation uses its own timing boundary.

## 1. Pooling and activation gradients

The [matched backward regions](POOLING.md) took 1.567 ms for Ember
and 3.351 ms for PyTorch, summed over three stages. Ember rescans each
disjoint 2 × 2 window and directly writes the four gradients, followed by
a separate ReLU gradient. Inductor clears FP32 scratch, scatters winners
with atomic adds and applies the activation mask and layout conversion.
The isolated direct-write probe tests a possible alternative. It omits
forward work and cannot establish training speedup.

## 2. Convolutions and the forward blocks

In the same 32 steps after 48 warmups, [forward through pooling plus
convolution gradients](CONVOLUTION.md) took **0.364 ms less** in
PyTorch. PyTorch minus Ember was −0.668 ms for the RGB stage, +0.244 ms
for stage two and +0.060 ms for stage three. The first forward block
alone took 1.540 ms in Ember and 0.937 ms in PyTorch. This boundary
includes bias, ReLU and pooling because bias fusion differs.

Together these disjoint regions account for +1.784 − 0.364 = **+1.420 ms**
of the **+1.590 ms** difference in summed kernel durations in the v2
traces. Adding transfers or gaps from a different run to that sum would
mix measurements.

## 3. Transfers

The separate v3 traces enabled CUPTI memcpy records for steps 49–80.
These means in ms partition the synchronized call excluding loading.
No recorded copies overlapped one another or kernels.

| Interval | Ember | PyTorch |
| --- | ---: | ---: |
| Kernel coverage | 6.0802 | 7.8810 |
| Host to device | 1.6184 | 1.6772 |
| Device to device | 0 | 0.1136 |
| Device to host | 0.0030 | 0.0029 |
| Gaps between device activities | 0.2286 | 0.5051 |
| Outside first to last device activity | 0.1757 | 0.2163 |
| **Synchronized call** | **8.1059** | **10.3961** |

Both backends uploaded a 24 MiB FP32 image batch and labels. PyTorch
also made four device copies totaling 25,171,972 bytes. Transfers
accounted for 0.172 ms of the 2.290 ms difference. All 128 Ember copies
and 192 of 256 PyTorch copies had explicit step IDs. The other 64 fell
unambiguously inside individual synchronized step windows. No records
were dropped. Device copy timing excludes host staging. The uncovered
intervals alone cannot identify CPU work or GPU idleness.

See the [Spark transfer protocol](https://github.com/embergrad/spark/blob/main/native/MEMCPY.md)
for collection and validation. Spark links require access to that repository.

## 4. CUDA graph boundaries

Only 16.0 µs per step fell uncovered by kernels between PyTorch's
forward and backward graphs in v2. A [controlled boundary test](GRAPHS.md)
rotated all six execution orders over 240 matched, untraced batches.
One graph including SGD reduced mean submission time to 0.045 ms from
0.180 ms for two graphs with eager SGD. Synchronized calls averaged
9.797 ms for one graph, 9.694 ms for two including SGD and 9.732 ms
for two with eager SGD. Paired differences spanned both signs.
Consolidation showed no clear end-to-end benefit.

## 5. What the RGB kernels execute

The [Spark Nsight Compute probe](https://github.com/embergrad/spark/blob/main/counters/OI20.md)
used stock Ember 0.4.6 in eager mode without Spark hooks. It selected
five exact kernel symbols from the training traces and profiled their
third invocation in each of two runs. The counts below are per launch.
Profiler replay changes execution conditions. Use the graph traces for
timing and these isolated counters to test the dispatch explanation.

| Counter | RGB forward | RGB weight gradient partials |
| --- | ---: | ---: |
| Blocks × threads per block | 16,384 × 128 | 36 × 256 |
| Registers per thread | 128 | 254 |
| Allocated shared bytes per block | 12,160 | 44,672 |
| Achieved occupancy | 29.24–29.26% | 16.67% |
| DRAM throughput relative to peak | 18.77–26.87% | 18.14–18.52% |
| Long scoreboard stalls per active warp | 18.33–18.35% | 58.61–58.89% |
| Executed thread FP32 fused multiply-adds | 2,147,483,648 | 1,811,939,328 |
| Tensor pipe instructions | 0 | 0 |

For comparison, tensor pipe activity reached 59.06–60.76% and
83.59–85.74% of peak sustained elapsed cycles on the second and third
forward convolutions. BF16 inputs alone do not ensure tensor core use.

### Forward

For 128 RGB images of side 128, the 3 × 3, stride-one, padding-one
convolution has 16 output channels, 2,097,152 output positions and 27
taps. The dense reference count including zero padding at the borders
is **905,969,664 multiply-adds** for either forward or weight gradient.

The [baseline convolution dispatch](https://github.com/embergrad/ember/blob/396ef6630ca3a9af6cb339f0f1c7ea8049e9240f/ember/kernels/gpu/conv.mojo) bypasses
the specialized 16-bit forward for this small channel count.
`_forward` presents the image as implicit `Im2col` columns, avoiding
a materialized matrix. This non-affine operand rules out the
[generic GEMM](../../ember/kernels/gpu/gemm.mojo) MMA path.
`STAGED_SKINNY` uses a 32 × 128 × 16 block tile with FP32 accumulation.
It computes 32 rows for 16 outputs and two 16-wide reduction tiles
for 27 taps. That gives 32 × 2,097,152 × 32 = **2,147,483,648**,
exactly the measured count. Only 42.19% of these slots correspond to
the logical dense operation. Guarding stores saves writes after the
arithmetic. The launch including bias took 0.922 ms in v2.

### Weight gradient

In the same convolution source, `_weight_grad_small` launches
`_weight_grad_direct_kernel` with eight warps per block. Each warp
handles one row at a time in four strips of 32 positions. Each lane
accumulates 27 FP32 taps for one output channel. Lanes 16–31 get zero
output gradients but still execute the arithmetic, explaining the
measured **2 × 905,969,664** instructions. The 16,384 image rows are
split across 36 blocks on 36 SMs. Both register and shared memory
limits independently cap residency at one block per SM. The high
long-scoreboard fraction indicates frequent waits for memory
dependencies. It does not identify a particular load or prove DRAM
saturation.

The 36 × 432 FP32 partials occupy only 60.75 KiB. Their final reduction
took about 0.001 ms, versus 1.295 ms for producing them. The comparable
PyTorch gradient region took 1.257 ms. Neither backend computes an
input gradient for the images.

## Ranked experiments for Ember

1. **Specialize RGB forward.** Compare a 16-row implicit gather with
   a BF16 tensor core variant padding 27 taps to 32. Preserve fused bias
   and NCHW output. Check border handling and use the full forward block
   time to account for any layout work.
2. **Use both half-warps for RGB weight gradients.** Test two spatial
   partitions per warp with 16 channels each. Sweep smaller row groups
   and measure registers, spills, shared memory and achieved occupancy.
   Keep a deterministic reduction and check rounding against the current
   FP32 accumulation. Optimize the partials first.
3. **Test pipelined input copies.** Compare pinned double buffering with
   the existing path at fixed sample order and metric cadence. Include
   staging costs and verify overlap in a new trace. Both runtimes pay
   substantial upload time, so this targets absolute throughput.
4. **Defer graph consolidation.** Revisit if a workload shows an exposed
   submission gap. Preserve the current disjoint pooling path and
   benchmark any activation fusion against it.

For each candidate, verify output and gradient accuracy on full and tail
batches, then compare alternating unprofiled warm runs and check the
unchanged fallback shapes. Instruction ratios are neither runtime ratios
nor promised speedups.
