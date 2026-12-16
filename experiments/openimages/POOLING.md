# OI-20 pooling and ReLU gradients

The [channels-last investigation](SPARK_PROFILE.md) identified pooling
symbols as a large part of PyTorch's GPU time. Matching the work across
kernel boundaries gives a more useful measurement. **Pooling backward plus
the ReLU gradient took 3.351 ms per full step in PyTorch and 1.567 ms in
Ember**, a difference of 1.784 ms. The first block contributed 1.047 ms
of that difference.

These are sums of device kernel durations from 32 steps on one RTX 5060 Ti.
They exclude transfers and host work. Other kernel families offset some of
this difference. The numerical similarity to the 1.786 ms difference in
warm training time excluding loading is insufficient to attribute that
whole difference to pooling.

## Match the work

The [model](train.py) has three convolution, in-place ReLU and max-pooling
blocks. Each pool uses a 2 × 2 window with stride 2, no padding, and even
spatial dimensions. All full batches contain 128 images. The table follows
forward block order even though gradients run in reverse. Each value is
the mean summed time in milliseconds per step.

| Input C × H × W | Ember pool backward | Ember ReLU gradient | PyTorch zero | PyTorch scatter | PyTorch threshold and reorder | Backward difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 128 × 128 | 0.402 | 0.519 | 0.360 | 1.015 | 0.593 | +1.047 |
| 32 × 64 × 64 | 0.205 | 0.257 | 0.124 | 0.536 | 0.309 | +0.506 |
| 64 × 32 × 32 | 0.098 | 0.086 | 0.081 | 0.180 | 0.154 | +0.231 |
| **Total** | **0.705** | **0.862** | **0.565** | **1.731** | **1.055** | **+1.784** |

Totals use unrounded observations. The 10th, 50th and 90th percentiles of
the combined backward region were 1.477, 1.531 and 1.731 ms for Ember,
and 3.201, 3.252 and 3.704 ms for PyTorch.

The original symbol groups count 1.160 ms of Ember pool kernels and 3.731 ms
of PyTorch kernels containing pooling work. Those totals include forward
pooling (0.455 and 0.380 ms). Only the PyTorch group includes the ReLU
gradient. For a backward comparison subtract each pool forward time and
add Ember's 0.862 ms ReLU gradient. Including the adjacent forward
activation kernels as well gives 2.537 ms for Ember and 4.422 ms for
PyTorch. That broader boundary includes bias addition in PyTorch's
activation kernel. Treat it as a diagnostic region, since bias handling
can fall inside the convolution in Ember.

## What the kernels do

For output position `(n, c, u, v)` the four input coordinates are
`(n, c, 2u + j // 2, 2v + j % 2)` for `j = 0, 1, 2, 3`. With finite
values, the first maximum wins a tie. Every input belongs to exactly one
window. For each input, the combined gradient is the upstream gradient
when its offset wins and the activation is positive, and zero otherwise.

### Ember

[The tape](../../ember/autograd/conv.mojo) keeps the ReLU output for
pooling backward. In [the GPU pool implementation](../../ember/kernels/gpu/pool.mojo),
`max_pool_backward` selects `_backward_windows_kernel` because stride equals
kernel size. These windows cover each plane completely, so the dispatcher
skips clearing the output. Each thread rescans its window with a strict
greater-than comparison, then writes all four BF16 gradients directly.
[ReLU backward](../../ember/autograd/relu.mojo) separately combines the
pooled gradient and retained activation using the GPU elementwise `_zip`
path. The observed graph therefore has two backward kernels per block.
The eager Ember trace had matching region symbols and final parameter hash,
which supports identifying these otherwise generic elementwise nodes.

### PyTorch 2.15.0+cu132 with Inductor reduce-overhead and channels-last GPU buffers

The generated forward kernels with suffixes `3/7/11` add bias, apply ReLU
and store a Boolean nonpositive mask. Kernels `4/8/12` compute the max
and save its **local offset as int8**. The first two pooled outputs are
channels last. The third is contiguous NCHW for flattening while the
winner tensor stays channels last.

For each block, the generated backward has three stages. Suffixes here
refer to the backward wrapper, listed in forward block order.

1. Kernels `17/11/5` zero a planar FP32 scratch tensor of shape
   `[N*C, H*W]`.
2. Kernels `18/12/6` load the winner and upstream gradient per pooled
   element. They perform a relaxed FP32 `tl.atomic_add` at the planar
   destination `(n*C+c)*H*W + (2*u+j//2)*W + 2*v+j%2`. Different windows
   have disjoint destinations. The emitted atomic operation alone does
   not establish contention.
3. Kernels `19/13/7` read the planar scratch values and the channels-last
   ReLU mask, zero nonpositive entries and store BF16 gradients in
   channels-last order.

Across blocks there are 58,720,256 input elements and 14,680,064 windows.
The saved masks and offset tensors therefore represent 56 MiB and 14 MiB.
The three FP32 scratch shapes represent 128, 64 and 32 MiB respectively.
These sizes describe logical buffers. Peak allocation and DRAM traffic
depend on lifetimes, reuse and caches.

### Generated source evidence

The following local cache entries contain the wrappers used to inspect
the traced symbols. The full-run wrappers contained identical bodies for
all six forward and nine backward Triton kernels examined. Paths and
SHA-256 prefixes identify the inspected files. Caches are machine-local
and regenerating them can change the filenames and code.

| Cache | Relative path | SHA-256 prefix |
| --- | --- | --- |
| Profile forward | `4b/c4bp7iomwxpyrmmwmdwahmej26mciwsjsg2pak4vqnhnbrtwynsm.py` | `f0bcfd1692387477` |
| Profile backward | `ba/cbaae3zd3jybfff4rhyykgzkybbw6updjwerg3lnfozswqpj6pvz.py` | `c268be0f46908211` |
| Full forward | `nz/cnzdppuzk7bxkafqd2sseei3fea2ewplbonsp5behll2syis3muo.py` | `fdc7d80a7ef1e111` |
| Full backward | `2q/c2qv3ieni4eemzbszzlrudfq67rr72ulfhn3exbgqx3yqlypflvp.py` | `f216ef31e6f43a45` |

The profile cache was the default TorchInductor temporary directory.
The full cache was under `runtime/extra-20261216T144541Z/reduce-overhead-cl-inductor`
in the experiment data root. For the first block, inspect the profile forward
wrapper at lines 190, 241 and 1126–1138, and the backward wrapper at lines
1044, 1096, 1149 and 1452–1461.

## Partial batches

The final 80 images per epoch use eager execution in both trainers.
[The separate probe](profile_pool.py) used 80 distinct batches of 80
drawn from the end of the shuffled epoch-one order. After 48 warmups it
measured the last 32. Only the final slice has the real epoch-one tail
indices. This recreates the shape and learning rate without reproducing
the preceding optimizer history.

| Eager region, batch 80 | Ember (ms) | PyTorch channels last (ms) |
| --- | ---: | ---: |
| Forward ReLU and pooling | 0.512 | 0.842 |
| Pooling backward and ReLU gradient | 0.882 | 1.597 |
| Combined | 1.395 | 2.438 |

The eager PyTorch kernels differ from the generated full-batch kernels.
The three-stage Inductor explanation applies only to the compiled full
batches. Of 2,432 eager PyTorch kernels, 1,344 had no caller-thread
step ID. The report assigns each by complete containment in exactly one
synchronized CUPTI step window. It rejects conflicting IDs or ambiguous
windows. A 50,000-image epoch contains 390 full updates and one tail
update, so full batches dominate this workload.

## Direct-write diagnostic

[The isolated Triton probe](pool_probe.py) tests the disjoint-window
formula with one output write per input element. It consumes precomputed
winner offsets, a nonpositive mask and BF16 upstream gradients, without
a planar scratch tensor. Random BF16 inputs at seed 42 matched PyTorch
eager gradients exactly on the three tested shapes. The first two
upstream gradients were channels last and the third was planar.

| C × H × W, batch 128 | Mean (ms) | Median (ms) |
| --- | ---: | ---: |
| 16 × 128 × 128 | 0.416 | 0.351 |
| 32 × 64 × 64 | 0.188 | 0.172 |
| 64 × 32 × 32 | 0.095 | 0.095 |

Each row uses 10 warmups and 32 CUDA event samples with repeated buffers.
This excludes forward and index construction. It tests a possible
specialization on these exact shapes. Its isolated timings cannot predict
an end-to-end speedup. Production training remained unchanged.

## Reproduce

From `experiments/openimages`, read existing traces using Python with NumPy.
[The report](pool_report.py) checks matching initializer and manifest
hashes, step boundaries, region signatures and Ember graph/eager agreement.

```bash
r="$HOME/dev/data/openimages"
python pool_report.py "$r"/runs/profile-{ember,torch-cl}-trace-v2 \
  "$r"/runtime/pool-{ember-128,ember-80,torch-80}
```

To collect fresh GPU data, first follow the [profile setup](SPARK_PROFILE.md#collect-new-diagnostic-runs)
to create the initial export, isolated Ember build and full-batch traces.
Continue in that shell with fresh output directories.

```bash
for variant in ember-128 ember-80 torch-80; do
  (
    unset PYTHONPATH
    if [[ "$variant" == ember-* ]]; then export PYTHONPATH="$scratch/ember"; fi
    python profile_pool.py --backend "${variant%-*}" --size "${variant#*-}" \
      --spark-lib "$spark/native/libspark.so" --init "$scratch/initial.npz" \
      --run-dir "$scratch/pool-$variant"
  )
done
python pool_report.py "$scratch"/profile-{ember,torch-cl}-trace-v2 \
  "$scratch"/pool-{ember-128,ember-80,torch-80}
python pool_probe.py
```
