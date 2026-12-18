# Benchmark results

Choose a GPU and a software pair to see training throughput, accuracy and
memory. Each report covers one machine. [GPU profiles](gpu-tuning.md) describe kernel selection.

## GPU training

| GPU | Started (UTC) | Ember | PyTorch | Coverage |
| --- | --- | --- | --- | --- |
| [GeForce RTX 5060 Ti, 16 GB](results/2026-12-18-nvidia-geforce-rtx-5060-ti-ember-0.5.0-pytorch-2.15.0-cu132/index.md) | 2026-12-18 | 0.5.0 | 2.15.0+cu132 | 84 of 84 cases, 3 epochs |
| [GeForce RTX 5060 Ti, 16 GB](results/2026-12-14-nvidia-geforce-rtx-5060-ti-ember-0.4.1-pytorch-2.15.0-cu132-10-epochs/index.md) | 2026-12-14 | 0.4.1 | 2.15.0+cu132 | 84 of 84 cases, 10 epochs |
| [GeForce RTX 5060 Ti, 16 GB](results/2026-12-14-nvidia-geforce-rtx-5060-ti-ember-0.4.0-pytorch-2.15.0-cu132/index.md) | 2026-12-14 | 0.4.0 | 2.15.0+cu132 | 84 of 84 cases |
| [A100-SXM4-80GB](results/2026-12-14-nvidia-a100-sxm4-80gb-ember-0.3.9-pytorch-2.15.0-cu132/index.md) | 2026-12-14 | 0.3.9 | 2.15.0+cu132 | 84 of 84 cases |
| [GeForce RTX 5060 Ti, 16 GB](results/2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132/index.md) | 2026-12-13 | 0.3.8 | 2.15.0+cu132 | 84 of 84 cases |

All reports cover MNIST and SD19 with MLP and CNN models in FP32, TF32
and BF16. The hosts, drivers and package versions differ. The timed loop
includes CPU work, so these results cannot isolate the effect of GPU hardware.

### Reading a comparison

The RTX 5060 Ti report for 0.4.1 uses ten epochs per mode. The other reports
use three. Compare the [two timing windows](results/2026-12-14-nvidia-geforce-rtx-5060-ti-ember-0.4.1-pytorch-2.15.0-cu132-10-epochs/index.md#what-changes-after-epoch-three)
within one run to see how the longer interval affects CNN throughput and accuracy.

The original RTX 5060 Ti report covers the training section of
[GPU benchmark suite 1.0](gpu-playbook.md#benchmark-inventory).
It predates the suite version field. Check the original epoch records locally
without modifying the report.

```bash
make benchmark-verify RESULTS=docs/performance/results/2026-12-18-nvidia-geforce-rtx-5060-ti-ember-0.5.0-pytorch-2.15.0-cu132
make benchmark-verify EPOCHS=10 RESULTS=docs/performance/results/2026-12-14-nvidia-geforce-rtx-5060-ti-ember-0.4.1-pytorch-2.15.0-cu132-10-epochs
make benchmark-verify RESULTS=docs/performance/results/2026-12-14-nvidia-geforce-rtx-5060-ti-ember-0.4.0-pytorch-2.15.0-cu132
make benchmark-verify SECTION=training RESULTS=docs/performance/results/2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132
make benchmark-verify RESULTS=docs/performance/results/2026-12-14-nvidia-a100-sxm4-80gb-ember-0.3.9-pytorch-2.15.0-cu132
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

## Publication criteria

Publish comparisons from a reproducible suite run. Record the Ember release
or reviewed commit, PyTorch build, suite version, GPU, driver, CUDA version,
workloads, precisions, execution modes and timing protocol. Keep the raw
measurements alongside the report. Link to the report from guides and
READMEs so each speed comparison stays tied to its evidence.
