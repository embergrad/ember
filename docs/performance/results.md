# Benchmark results

Choose a GPU and a software pair to see training throughput, accuracy and
memory. Each report covers one machine. GPU profiles describe kernel
selection and have a separate [measurement history](results/profiles.md).

## GPU training

| GPU | Started (UTC) | Ember | PyTorch | Coverage |
| --- | --- | --- | --- | --- |
| [A100-SXM4-80GB](results/2026-12-14-nvidia-a100-sxm4-80gb-ember-0.3.9-pytorch-2.15.0-cu132/index.md) | 2026-12-14 | 0.3.9 | 2.15.0+cu132 | 84 of 84 cases |
| [GeForce RTX 5060 Ti, 16 GB](results/2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132/index.md) | 2026-12-13 | 0.3.8 | 2.15.0+cu132 | 84 of 84 cases |

Both reports cover MNIST and SD19 with MLP and CNN models in FP32, TF32
and BF16. The hosts, drivers and package versions differ. The timed loop
includes CPU work, so these results cannot isolate the effect of GPU hardware.

### Reading a comparison

The original RTX 5060 Ti report covers the training section of
[GPU benchmark suite 1.0](gpu-playbook.md#benchmark-inventory).
It predates the suite version field. Check the original epoch records locally
without modifying the report.

```bash
make benchmark-verify SECTION=training RESULTS=docs/performance/results/2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132
```

Start with the model and precision you intend to use. The primary metric is
**images per second** at the same batch size and accuracy threshold.
The comparison selects each framework's fastest qualifying mode independently.
Ember runs eager and CUDA graphs. PyTorch also runs `torch.compile` in
default, reduce-overhead and max-autotune modes. For short runs check first-step
and compile time in the individual mode results. For a fixed deployment mode
use the paired comparisons.

Treat each report as a snapshot. Changes in software, input sizes, host
transfers, clocks and run order can change the ranking. Reproduce close
results in both orders. The [GPU playbook](gpu-playbook.md) defines the
training protocol and how to add a report.

## Development builds

Reviewed [GPU contributions](gpu-contributions.md) can appear here while
a release rerun is pending. Each entry must identify the measured commit,
base version and any required patch.

## Historical measurements

These tests used different workloads and timing methods. Where the original
records lack a build ID, the measurements remain historical.

| Question | Evidence |
| --- | --- |
| How did CPU training compare? | [Ryzen 7 9850X3D, Ember 0.2.1 and PyTorch 2.15](results/cpu.md) |
| What did Python overhead cost? | [Python calls, formulas and runtime threads](results/python.md) |
| How fast were individual operations? | [CPU matrix products](benchmarks.md), [GPU kernels](gpu-speed.md) and [fused formulas](../experiments/fused.md) |
| What changed with a device profile? | [RTX 5060 Ti and A100 BF16 kernels](results/profiles.md) |
