# GPU tuning and profiles

Ember selects a kernel for each operation and shape. A device profile adjusts
those choices for a measured GPU. Applications need no configuration. Ordinary
training reads the compiled settings. [Runtime tuning](runtime-autotune.md)
is an explicit operation before graph capture.

## How selection works

When Ember creates a device context, it records the GPU name, compute capability,
multiprocessor count and shared memory limit. The compiled selector checks for
an exact name, compute capability and multiprocessor count first. A shared
profile can match compute capability and multiprocessor count, or just compute
capability. The RTX 5060 Ti and A100-SXM4-80GB entries require exact matches.
Unmatched devices keep
the general v0.3.6 rules. Shape, alignment and memory checks still apply.

| Operation | What the profile can change |
| --- | --- |
| FP32 matrix product | Minimum reduction length for ordered splits |
| TF32 matrix product | Block utilization threshold and projection split count |
| BF16 matrix product | Grid size relative to the multiprocessor count |
| BF16 3-wide and 5×5 convolution | Threshold for a wider tile and rows per 5×5 tile |
| BF16 weight gradient | Target blocks per multiprocessor and minimum tiles per split |
| BF16 1×1 and stride-2 3×3 | Separate forward and weight gradient switches for each |
| BF16 RGB 3×3 | `rgb3_forward` and `rgb3_wgrad` independently select kernels for 16, 32 or 64 output channels |
| BF16 max pooling after ReLU | `pool2_relu_backward` controls fusion of disjoint 2×2 pooling and ReLU gradients |

The three CNN settings use `0` for the general path, `1` for the original
OI-20 shapes and `2` for the measured families, including the original
shapes. Each setting is independent. A missing setting on an older version 1
card defaults to `0`. These choices still require safe shapes and layouts.

The original RGB specializations target 128 × 128 inputs, stride 1, padding 1,
16 output channels and batches of 128 or 80. The RTX 5060 Ti uses policy
`2` for both passes. Height and width can each range from 64 to 512,
with width a multiple of eight, batch size 1–128 and 16, 32 or 64 output
channels. The family requires at least 65,536 spatial positions across the
batch (131,072 for the 32-channel weight gradient) and at most 33,554,432
output elements. Both paths need 4-byte alignment on the input.
Forward requires 4-byte alignment on the output and the weight gradient
requires 16-byte alignment on the incoming gradient. Other alignments
use the generic path. To isolate the effect on a
training workload, build the same revision twice, once with
`-D EMBER_DISABLE_RGB3_FORWARD=1` or `-D EMBER_DISABLE_RGB3_WGRAD=1`
and once without that flag. Check
the eligible batches, rectangular inputs and an adjacent fallback before
enabling this setting on another GPU. See the [RGB family probes](https://github.com/nico-byte/ember/blob/master/benchmarks/tuning/RGB.md).

The original fused backward path targets stride 2 without padding, batches of
128 or 80 and input C × H × W of 16 × 128 × 128, 32 × 64 × 64 or
64 × 32 × 32. On the RTX 5060 Ti, policy `2` extends this to even input
heights and widths from 8 to 224, with 65,536 to 33,554,432 input
elements. Use `-D EMBER_DISABLE_POOL2_RELU_BACKWARD=1` for the
unfused control.

The full tuner checks the original batches, adjacent shapes and new
families. It reserves the last shape in each group for validation.
Quick mode cannot enable family policy `2` on an unmeasured GPU.

The source of truth for legal choices is
[profiles.py](https://github.com/nico-byte/ember/blob/master/benchmarks/tuning/profiles.py).
A profile chooses among compiled implementations. Exploiting an instruction or
memory layout that Ember does not implement requires kernel work and new tests.

See [training results](results.md) for versioned whole-model comparisons.

## Measure another GPU

For a rental, follow the [GPU rental playbook](gpu-playbook.md) to measure
training before tuning and repeat it before teardown.

Start with a clean checkout on Linux or WSL with the NVIDIA driver installed.
Use the same revision and an otherwise idle GPU for the comparison. On a
rented machine, record the instance type, GPU or MIG partition, driver, power
limit and clock settings. Save the JSON files before terminating the instance.

```sh
uv sync
nvidia-smi
uv run --no-sync python benchmarks/tuning/profiles.py --check
make test-benchmarks
uv run --no-sync python benchmarks/tuning/tune.py --device 0 --quick --export build/screen.json
```

The device index is relative to `CUDA_VISIBLE_DEVICES`. The tuner compiles
one temporary copy of Ember with a benchmark override, then runs each candidate
in a separate process. The first run includes compilation. Use a fresh output
name for every run. The tool refuses to overwrite results or directly edit
the checked-in profiles.

Use the full sweep for a proposed change. To limit the cost, select
`--operation matmul` or `--operation conv`. The default covers both.

```sh
uv run --no-sync python benchmarks/tuning/tune.py --device 0 --full --export build/card.json
```

With Nsight Compute on PATH and access to performance counters, add `--cold`
to compare flushed-cache cycles as well as warm timings. This takes longer.
If profiling is unavailable, state that in the report.

```sh
uv run --no-sync python benchmarks/tuning/tune.py --device 0 --full --cold --export build/card-cold.json
```

Each process checks 129 sampled output positions against a CPU calculation
using small signed integers. A mismatch stops the sweep. Warm runs measure
synchronized batches of calls in microseconds. The tuner compares both run
orders, varying one setting at a time. It requires a geometric mean time ratio
below 0.95 and no slower training case, then checks a separate shape. Finally
it retests the combined settings across all selected groups. It retains the
baseline if any final ratio exceeds 1.05 or the geometric mean fails to improve.
The search can miss combinations and timing noise can change the winner.
Repeat the sweep before proposing a profile.

## Submit a profile

1. Compare `build/card.json` with the current settings. Inspect the raw samples
   in `build/card.report.json`. If there is no repeatable gain, share the
   report in an issue and keep the existing dispatch.
2. Use the exact reported name, `sm` (major × 10 + minor) and `sms` (active
   multiprocessors). Replace the existing file when updating the same device.
   Reserve wildcard entries for evidence across multiple models.
3. Build the baseline first, then add the profile and regenerate the selector.
   Replace `my_gpu` with the card name. Run these commands from the repository root.

```sh
uv run --no-sync mojo build -I . benchmarks/tuning/bench.mojo -o build/baseline
cp build/card.json benchmarks/tuning/profiles/my_gpu.json
uv run --no-sync python benchmarks/tuning/profiles.py
uv run --no-sync python benchmarks/tuning/profiles.py --check
make test
make test-python
make docs
```

### Check for regressions

Rebuild with the profile. Compare the production binaries on the same GPU
using 18 cases in both orders. The command records raw measurements and
exits with a failure if any median rises by more than 5%. Repeat noisy
results with `--rounds 3`. With Nsight Compute, use `--mode cold` or
`--mode warm` for cycles with or without cache flushing. Use a fresh export
path for each comparison. Also verify a representative training workload.

```sh
uv run --no-sync mojo build -I . benchmarks/tuning/bench.mojo -o build/bench
uv run --no-sync python benchmarks/tuning/compare.py build/baseline build/bench --export build/comparison.json
```

The export also records each adjacent pair's candidate/baseline ratio
using process medians, plus their geometric mean. If that mean and the
pooled median ratio disagree, inspect the samples and repeat the run.
The 5% check still uses the pooled medians.

For noisy convolution weight gradients, build both revisions with the
same current `bench.mojo` and run this additional diagnostic.

```sh
python benchmarks/tuning/compare.py build/baseline build/bench --mode wgrad-graph \
    --rounds 3 --export build/wgrad-graph.json
```

Each replay overwrites one gradient buffer 100 times. The benchmark warms
up with ten replays, then times 30 samples of ten replays each. It reports
synchronized microseconds per operation, including graph launch overhead.
Compare this with ordinary timings to assess sensitivity to host dispatch.
Keep this export separate from the full 18-case suite.

To isolate the stride-2 forward case from the table, run the following.

```sh
build/bench device
build/bench conv 9 100 64 32 14 64 3 2 1 0
ncu --cache-control all --metrics sm__cycles_elapsed.max --csv build/bench conv 0 2 64 32 14 64 3 2 1 0
```

The first two numbers are sample count and calls per sample. Convolution then
takes batch, channels, square side, output channels, kernel width, stride,
padding and pass (0 forward, 1 input gradient, 2 weight gradient,
3 max pooling and ReLU backward with unchanged channels). Matrix
products take M, K, N and a transpose-right flag, as in
`build/bench bf16 9 100 256 784 512 1`.

### Pull request checklist

If the release fails to compile, hangs or returns incorrect results, start
with the [kernel fix workflow](gpu-contributions.md).

- Include the profile JSON and generated `ember/kernels/gpu/_profiles.mojo`.
- Attach the reports with hardware details, revision, test results, before/after
  timings and any regressions. Keep raw reports out of the profiles directory.
- Include correctness tests and a fallback for devices without measurements
  when adding a kernel.
