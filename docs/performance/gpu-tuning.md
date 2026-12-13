# GPU tuning and profiles

Ember selects a kernel for each operation and shape. A device profile adjusts
those choices for a measured GPU. Applications need no configuration. Training
never reads a JSON file, benchmarks alternatives or writes a tuning cache.

## How selection works

When Ember creates a device context, it records the GPU name, compute capability,
multiprocessor count and shared memory limit. The compiled selector checks for
an exact name, compute capability and multiprocessor count first. A shared
profile can match compute capability and multiprocessor count, or just compute
capability. Only the exact RTX 5060 Ti entry ships today. Unmatched devices keep
the general v0.3.6 rules. Shape, alignment and memory checks still apply.

| Operation | What the profile can change |
| --- | --- |
| FP32 matrix product | Minimum reduction length for ordered splits |
| TF32 matrix product | Block utilization threshold and projection split count |
| BF16 matrix product | Grid size relative to the multiprocessor count |
| BF16 3-wide and 5×5 convolution | Threshold for a wider tile and rows per 5×5 tile |
| BF16 weight gradient | Target blocks per multiprocessor and minimum tiles per split |
| BF16 1×1 and stride-2 3×3 | Separate forward and weight gradient switches for each |

The source of truth for legal choices is
[profiles.py](https://github.com/nico-byte/ember/blob/master/experiments/tuning/profiles.py).
A profile chooses among compiled implementations. Exploiting an instruction or
memory layout that Ember does not implement requires kernel work and new tests.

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
on transfers, other kernels and the model. The [tensor core benchmarks](gpu-tensor-cores.md)
cover additional shapes and comparisons.

## Measure another GPU

Start with a clean checkout on Linux or WSL with the NVIDIA driver installed.
Use the same revision and an otherwise idle GPU for the comparison. On a
rented machine, record the instance type, GPU or MIG partition, driver, power
limit and clock settings. Save the JSON files before terminating the instance.

```sh
uv sync
nvidia-smi
uv run --no-sync python experiments/tuning/profiles.py --check
uv run --no-sync python -m unittest discover -s experiments/tuning
uv run --no-sync python experiments/tuning/tune.py --device 0 --quick --export build/screen.json
```

The device index is relative to `CUDA_VISIBLE_DEVICES`. The tuner compiles
one temporary copy of Ember with a benchmark override, then runs each candidate
in a separate process. The first run includes compilation. Use a fresh output
name for every run. The tool refuses to overwrite results or directly edit
the checked-in profiles.

Use the full sweep for a proposed change. To limit the cost, select
`--operation matmul` or `--operation conv`. The default covers both.

```sh
uv run --no-sync python experiments/tuning/tune.py --device 0 --full --export build/card.json
```

With Nsight Compute on PATH and access to performance counters, add `--cold`
to compare flushed-cache cycles as well as warm timings. This takes longer.
If profiling is unavailable, state that in the report.

```sh
uv run --no-sync python experiments/tuning/tune.py --device 0 --full --cold --export build/card-cold.json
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
uv run --no-sync mojo build -I . experiments/tuning/bench.mojo -o build/baseline
cp build/card.json experiments/tuning/profiles/my_gpu.json
uv run --no-sync python experiments/tuning/profiles.py
uv run --no-sync python experiments/tuning/profiles.py --check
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
uv run --no-sync mojo build -I . experiments/tuning/bench.mojo -o build/bench
uv run --no-sync python experiments/tuning/compare.py build/baseline build/bench --export build/comparison.json
```

To isolate the stride-2 forward case from the table, run the following.

```sh
build/bench device
build/bench conv 9 100 64 32 14 64 3 2 1 0
ncu --cache-control all --metrics sm__cycles_elapsed.max --csv build/bench conv 0 2 64 32 14 64 3 2 1 0
```

The first two numbers are sample count and calls per sample. Convolution then
takes batch, channels, square side, output channels, kernel width, stride,
padding and pass (0 forward, 1 input gradient, 2 weight gradient). Matrix
products take M, K, N and a transpose-right flag, as in
`build/bench bf16 9 100 256 784 512 1`.

### Pull request checklist

- Include the profile JSON and generated `ember/kernels/gpu/_profiles.mojo`.
- Attach the reports with hardware details, revision, test results, before/after
  timings and any regressions. Keep raw reports out of the profiles directory.
- Include correctness tests and a fallback for devices without measurements
  when adding a kernel.
