# OI-20 convolution attribution

These measurements predate the [RGB optimizations](OPTIMIZATIONS.md).

The **first RGB convolution forward** is the clearest target for Ember
on this RTX 5060 Ti. Through the first ReLU and pooling output, Ember
took 1.540 ms and PyTorch channels last took 0.937 ms. The RGB weight
gradient also took substantial time in both implementations. Including
its helpers, the difference was only 0.039 ms.

These are means of summed Spark kernel durations over the same 32 full
training batches as the [profile](SPARK_PROFILE.md), after 48 warmups.
Each convolution is 3 × 3, stride one, padding one. Activations and
weights use BF16. Transfers, synchronization gaps, host work, parameter
casts outside the regions and the optimizer are excluded. This comparison
measures the two implementations with their respective layouts. It
cannot isolate layout alone.

## Full batches of 128

All columns use milliseconds per step. **Forward through pool includes
the preceding convolution column.** Ember adds bias inside the forward
kernel. Inductor adds bias with ReLU and the saved mask, so the complete
forward is the comparable boundary. The last three columns measure input,
weight and bias gradients, including the helpers described below.
Neither framework differentiates the input images.

| Input → output channels, side | Runtime | Conv launch | Forward through pool | Input grad | Weight grad | Bias grad |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 → 16, 128 | Ember graph | 0.922 | 1.540 | — | 1.296 | 0.154 |
| | PyTorch compiled CL | 0.256 | 0.937 | — | 1.257 | 0.129 |
| 16 → 32, 64 | Ember graph | 0.172 | 0.460 | 0.231 | 0.161 | 0.057 |
| | PyTorch compiled CL | 0.157 | 0.488 | 0.325 | 0.283 | 0.058 |
| 32 → 64, 32 | Ember graph | 0.113 | 0.176 | 0.124 | 0.114 | 0.021 |
| | PyTorch compiled CL | 0.128 | 0.189 | 0.135 | 0.153 | 0.019 |
| Total | Ember graph | 1.206 | 2.177 | 0.355 | 1.571 | 0.232 |
| Total | PyTorch compiled CL | 0.541 | 1.613 | 0.460 | 1.693 | 0.206 |

Using the complete forward and convolution gradients, PyTorch minus
Ember was −0.668, +0.244 and +0.060 ms by stage. The combined difference
was −0.364 ms. Pairing by batch across separate processes gave 10th,
50th and 90th percentiles of −0.592, −0.389 and −0.185 ms. Adding just
the [pool and ReLU backward](POOLING.md) difference of +1.784 ms accounts
for +1.420 ms of the +1.590 ms whole-step kernel difference. Wall-clock
effects require a separate training measurement.

## How kernels were assigned

The [report](conv_report.py) finds each activation and pooling region,
checks the adjacent launch sequence and compares the full Ember graph
kernel names with labeled eager `conv2d` and `conv2d_backward` kernels.
Graph and eager Ember also produced identical final parameter hashes.
Graph nodes themselves carry only the replay label. The table gives
zero-based positions in each recorded full step for auditing.

| Runtime and block | Conv | Input grad | Weight grad | Bias grad |
| --- | ---: | ---: | ---: | ---: |
| Ember 1 | 3 | — | 58–59 | 60–61 |
| Ember 2 | 8 | 50–51 | 52–53 | 54–55 |
| Ember 3 | 13 | 42–43 | 44–45 | 46–47 |
| PyTorch 1 | 4 | — | 63–68 | 61–62 |
| PyTorch 2 | 9 | 53 | 54–56 | 51–52 |
| PyTorch 3 | 14 | 43 | 44–46 | 41–42 |

- Ember's [baseline dispatch](https://github.com/nico-byte/ember/blob/396ef6630ca3a9af6cb339f0f1c7ea8049e9240f/ember/kernels/gpu/conv.mojo) bypasses
  `conv16.forward` for stride-one, three-wide filters with at most
  four input channels. The RGB patch has 27 entries. Its forward uses
  the generic GEMM with implicit image columns and bias in the output
  store. Its weight gradient uses `_weight_grad_small[3, ...]` and
  sums partials (1.295 and 0.001 ms).
- For stages 2 and 3, the [BF16 kernels](../../ember/kernels/gpu/conv_tensor_core.mojo)
  pack flipped, transposed weights for the input gradient, then launch
  the gathered product. The weight gradient includes split reduction.
  The [gradient caller](../../ember/ops/conv.mojo) queues channel
  reductions for bias last.
- PyTorch 2.15 generated Inductor wrappers call convolution backward with
  output masks `[True, True, False]` for blocks 3 and 2, then
  `[False, True, False]` for block 1. Each separately generated bias
  reduction includes its fused conversion. Separate subsequent gradient
  casts are excluded. The cuDNN symbols identify XMMA forward and input
  gradients and XMMA or CUTLASS products followed by reductions.
- The RGB weight-gradient region comprises two memory fills (0.070 ms
  combined), two NHWC padding-related launches (0.245 ms), the CUTLASS
  product (0.936 ms) and split reduction (0.006 ms). The helper grouping
  follows launch order within the weight-only backward call. Likewise
  the fills after the deeper input gradients count toward weight gradients
  (0.002 and 0.003 ms). The trace measures these durations directly.
  Assignment of individual workspace fills to a library suboperation
  is inferred.

## Tail of 80, both eager

The [tail probe](profile_pool.py) uses 80 distinct batches of 80,
ending with the actual epoch-one tail. It measures the last 32 after
48 warmups at the scaled learning rate. PyTorch now launches a separate
bias add, included in the forward through pool column. Each real epoch
has only one tail and 390 full batches.

| Block | Runtime | Forward through pool | Input grad | Weight grad | Bias grad |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Ember | 0.943 | — | 0.836 | 0.084 |
| 1 | PyTorch CL | 0.998 | — | 0.650 | 0.091 |
| 2 | Ember | 0.193 | 0.138 | 0.094 | 0.020 |
| 2 | PyTorch CL | 0.346 | 0.203 | 0.167 | 0.020 |
| 3 | Ember | 0.111 | 0.083 | 0.073 | 0.014 |
| 3 | PyTorch CL | 0.166 | 0.081 | 0.094 | 0.019 |

Across these columns PyTorch minus Ember averaged +0.245 ms per tail.
The eager comparison uses different kernel boundaries from compiled
full batches, so it cannot establish a batch-size effect in isolation.

## Reproduce

From this directory, reuse the five [pooling traces](POOLING.md#reproduce).
This command runs on CPU with NumPy. It rejects changed launch sequences,
missing steps, mismatched initial weights or manifests and differing
full-batch input order.

```bash
r="$HOME/dev/data/openimages"
python -m unittest test_pool_report
python conv_report.py "$r"/runs/profile-{ember,torch-cl}-trace-v2 \
  "$r"/runtime/pool-{ember-128,ember-80,torch-80}
```

For fresh traces from the pooling instructions, pass
`"$scratch"/profile-{ember,torch-cl}-trace-v2 "$scratch"/pool-{ember-128,ember-80,torch-80}`.
Different library versions or hardware may require a new mapping.
