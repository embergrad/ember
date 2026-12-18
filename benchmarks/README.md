# Benchmarks

## GPU benchmark suite 1.2

Run `make benchmark-list` to see the case IDs and
`make benchmark-verify RESULTS=build/results` to check a rental run.
Use `SECTION=training` for a standalone training report. These commands
need uv and NumPy and run without a GPU.

The [registry](benchmark_suite.py) uses the model specifications in
[train_gpu.py](train_gpu.py) and the [kernel cases](tuning/cases.py)
shared by the tuner and the comparison script. See the
[coverage checklist](../docs/performance/gpu-playbook.md#benchmark-inventory)
for expected files, optional tuning and how to extend the suite.

The [RGB family probes](tuning/RGB.md) and
[pooling probes](tuning/pool_family.mojo) also exercise rectangular inputs
and boundary sizes outside the square shapes in the tuning inventory.
See the [OI-20 controls](../experiments/openimages/FAMILY_CONTROLS.md) for
training with the broader defaults.

If the published wheel fails on a new GPU, follow the
[kernel fix and benchmark submission workflow](../docs/performance/gpu-contributions.md).

Use the [GPU rental playbook](../docs/performance/gpu-playbook.md) for paired
MNIST and SD19 training runs, fused benchmarks and results collection.
The GPU runner is [train_gpu.py](train_gpu.py), with [a Bash driver](run_gpu_training.sh) for the full matrix.
The [summary tool](summarize_gpu_training.py) compares the fastest eligible Ember
mode to the best of PyTorch eager, CUDA graphs and three `torch.compile` modes
(`default`, `reduce-overhead` and `max-autotune`). It records compiler time
separately and ranks steady training throughput at matched precision.

[Optimizer step comparisons](../docs/performance/optimizer-pairs.md) time SGD
and Adam steps of two Ember revisions in alternating order and write the runs
to Spark.

[GPU tuning](../docs/performance/gpu-tuning.md) compares kernel choices on one
NVIDIA device. Use it to measure a GPU and contribute settings.

## Local diagnostics

Run these from the repository root. They are separate from the versioned GPU
inventory and produce no published claims.

| Command | Workload |
| --- | --- |
| `make bench` | CPU matrix product sweep against NumPy and PyTorch |
| `make bench-gpu` | GPU matrix product sweep against PyTorch |
| `make bench-inference BATCH=64` | Per-layer and end-to-end CPU inference on MNIST and SD19 |

Charts go to `build/benchmarks/`. See [model experiments](../experiments/README.md)
for standalone trainers and dataset setup.

## Fused formulas

```sh
make fused                                             # all sizes, CPU and GPU
uv run mojo run -I . -D N=1048576 benchmarks/fused/fused.mojo
uv run python benchmarks/fused/fused_torch.py          # or with the element count
uv run python benchmarks/fused/fused_compile.py        # needs the installed package
```

A formula written with tensor operators runs one loop and writes one temporary tensor for
each operator. `map` compiles the formula into one loop, or one GPU kernel, and takes up to
eight tensors and run-time scalars. From Python, `ember.compile` turns a function of NumPy
operations into such a formula, with its derivative: `fused_compile.py` times four of them
against NumPy.

See [fused formulas](../docs/experiments/fused.md) for the workloads.
