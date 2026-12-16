# Optional BF16 kernel tuning

Ember normally uses the [compiled GPU profile](gpu-tuning.md). For an
eligible shape outside the original OI-20 cases, you can compare two
implementations on the current GPU. Run the comparison once during setup,
on one thread, before capture. Ordinary tensor calls never start trials.

## Tune one shape

```python
import ember

shape = (9, 3, 44, 64)
choice = ember.gpu.autotune("rgb3_forward", shape, out_channels=16, bias=True)
print(choice.source, choice.specialized, choice.generic_us, choice.specialized_us)
again = ember.gpu.autotune("rgb3_forward", shape, out_channels=16, bias=True)
print(again.source)
```

The same request in Mojo uses the same dispatch rules.

```mojo
from ember.gpu import autotune

def main() raises:
    var choice = autotune("rgb3_forward", [9, 3, 44, 64], out_channels=16, bias=True)
    print(choice.source, choice.specialized, choice.generic_us, choice.specialized_us)
```

Use the actual input shape in NCHW order. Pass `device="gpu:1"` in Python
or `device=Device.gpu(1)` in Mojo to select a second GPU. The flags below
are part of the key and default to false.

| Operation | Inputs and flags |
| --- | --- |
| `rgb3_forward` | 3 input channels, `out_channels` of 16, 32 or 64. Use `bias=True` for biased convolution. |
| `rgb3_wgrad` | Same geometry. Use `accumulate=True` when adding to an existing weight gradient. |
| `pool2_relu_backward` | Even height and width. Omit `out_channels`. The shape is the activation before max pooling. |

RGB requests are for BF16 3 × 3 filters, stride one and padding one. N, H
and W are positive and at most 4096. W must be divisible by 8. Both input
and output are limited to 2²⁵ elements. The input limit also applies to
pool tuning. The tuner compares contiguous aligned scratch inputs. It
does not bypass alignment, layout, dtype or operator checks on real tensors.
In particular, fused backward requires non-overlapping 2 × 2 windows and
an adjacent built-in ReLU whose gradient can be consumed immediately.
Retaining the ReLU output gradient or accumulating a separate contribution
uses the general backward path.

## Read the result

- `measured` means both paths ran and the decision was stored. `cached`
  returns the same choice and timings without launching a trial.
- `fixed` preserves the original OI-20 fast path. `disabled` preserves
  a profile value of zero or a compile-time disable. Neither runs a trial,
  and their timing fields are zero. Unrecognized GPUs keep generic code.
- `specialized` tells whether eligible calls use the specialized implementation.
  The two timing fields report median microseconds per synchronized call
  in this small probe. They cannot predict end-to-end training time.

The first comparison checks every output against the general implementation
using deterministic small integers with exact FP32 sums, including a nonzero
initial gradient for accumulation. It never uses model state or the training
random generator. It then measures four alternating pairs of eight calls,
synchronizing before and after each group. A change from the profile requires
at least three wins and a median below 95% of the alternative. Inconclusive
trials keep the profile choice. Invalid requests or failed checks raise an
error without inserting a decision.

Each process retains up to 64 decisions in insertion order. The key includes
GPU index, operation, input dimensions, output channels and the relevant
flag. No file is written. Call `ember.gpu.clear_autotune()` to forget one
GPU's decisions. Clearing and tuning are rejected inside capture. Existing
graphs retain their recorded launches, so recapture to use a changed choice.

## Pooling evidence

On the RTX 5060 Ti under WSL, the BF16 fused candidate produced identical
gradients on 13 screening and five reserved shapes. The profile's new
family covers even sides from 8 to 224 and 2¹⁶ through 2²⁵ input elements.
The five reserved cases below compare direct backward and complete
ReLU → pool → backward tapes, each with a fresh gradient. Ratios are
medians of paired specialized time divided by general time. Smaller is faster.

| N × C × H × W | Direct backward, 6 pairs | Tape, 12 pairs | Tape wins |
| --- | ---: | ---: | ---: |
| 7 × 11 × 224 × 224 | 0.404 | 0.707 | 11 |
| 13 × 17 × 50 × 82 | 0.490 | 0.758 | 11 |
| 1 × 63 × 32 × 34 | 0.530 | 0.734 | 11 |
| 31 × 64 × 96 × 72 | 0.450 | 0.636 | 12 |
| 3 × 19 × 128 × 64 | 0.480 | 0.751 | 12 |

Separate process measurements of short tapes varied substantially. These
paired timings alternate launch order in one process after warmup. The
tape control removes only the ReLU fusion marker, preserving ordinary
gradient lifetimes. To repeat with Mojo 1.2 and a family-enabled profile,
run from the repository root.

```bash
mojo build -I . benchmarks/tuning/pool_family.mojo -o /tmp/ember-pool-family
/tmp/ember-pool-family
/tmp/ember-pool-family holdout
/tmp/ember-pool-family tape
```

Each row prints N, C, H, W, pair number, general and specialized microseconds,
then membership in the measured family. These are local kernel checks. Use
the [GPU playbook](gpu-playbook.md) for whole-model comparisons.
