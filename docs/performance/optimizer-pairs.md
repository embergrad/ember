# Optimizer step comparisons

`benchmarks/optim/pairs.py` compares GPU SGD and Adam steps between two
Ember revisions on one local NVIDIA GPU, such as a release and a candidate.
It writes [Spark](https://github.com/nico-byte/spark) runs in run schema v2.
The comparison follows the [GPU playbook](gpu-playbook.md): warm-up,
synchronized timing, rotating order, repeated trials, a same-build repeat
and exact numerical checks. Wall time and device time come from separate
processes and separate runs.

## Run a comparison

Use Linux or WSL with an idle GPU, a Spark checkout with
`native/libspark.so` built, and the Spark dashboard watching the runs root.
Run from the repository root. Each side is a Git revision or the path of an
Ember checkout, including uncommitted changes. Give the baseline first, then
one or more candidates, which are named `candidate1`, `candidate2` and so on
when there are several.

```bash
uv run python benchmarks/optim/pairs.py v0.5.2 HEAD --group optim-053-bfmix
uv run python benchmarks/optim/pairs.py v0.5.2 /path/to/ember --group optim-053-tail --preset tail --trials 2
uv run python benchmarks/optim/pairs.py --group optim-053-bfmix --summary
```

The script refuses an existing group. It copies each revision's `ember`
package to `build/optim/GROUP/` and builds two binaries per revision with
the Mojo compiler behind `mojo` on PATH. Set `--runs`, `--spark` (or
`SPARK_ROOT`), `--cuda-home` and `--dashboard` for other locations. Without
a dashboard the runs are still written and the script says it could not
check them.

## What each run measures

Every case trains one parameter with a gradient of one at learning rate
2⁻⁸, so each value after N steps is exactly −N/256. A process runs either
eager steps (`opt.step()`) or CUDA graph replays of one captured step.

| Preset | Cases | Warm-up | Updates × repetitions | Same-build repeat |
| --- | --- | ---: | ---: | --- |
| `pairs` | FP32 SGD and Adam at 4,099 and 1,048,576 values | 64 | 64 × 11 | no |
| `warm` | as `pairs` | 1,024 | 512 × 17 | yes |
| `vector` | `warm` plus SGD 65,536 and bf16 SGD 1,048,576 | 1,024 | 512 × 17 | yes |
| `bfmix` (default) | `vector` plus bf16 SGD 65,539 | 1,024 | 512 × 17 | yes |
| `step1` | SGD, bf16 SGD and Adam at 65,539 and 1,048,576 values | 1,024 | 512 × 17 | yes |
| `decay` | AdamW (decoupled weight decay 2⁻⁴) at 65,539 and 1,048,576 values | 1,024 | 512 × 17 | yes |
| `tail` | bf16 SGD 65,539 | 1,024 | 1,024 × 33 | yes |

Each trial runs every build once in rotating order, eager then graph. With
a same-build repeat, which runs the baseline binaries again, trials cycle
through the rotations of the builds and of their reverse. For a baseline,
one candidate and the repeat these are all six orders.

The `decay` preset builds `bench_decay.mojo`, which needs decoupled weight
decay, so both sides must be Ember 0.5.3 or later. Its values follow
p ← p·(1 − lr·wd) − lr, so the check requires every value to be equal and
within 10⁻² of that recurrence computed in float64. For each
build, trial and mode the script first runs the untraced binary, then the
traced one, and writes two runs:

- **The traced run** has role `baseline` or `candidate` and `traced: true`.
  Spark's CUPTI collector records 64 updates per case. Each `steady` point
  gives `device_sum_ns`, the summed kernel durations, and `kernels` for its
  `iterations`. Tracing adds overhead, so this run has no wall time. It keeps
  `trace.jsonl`, `trace.log` and its own `gpu.jsonl`.
- **The untraced run** is imported afterwards with role `control`,
  `traced: false`, `control_for` set to the traced run's ID and
  `source_sha256` of its raw `timing.log`. Each `steady` point is one
  repetition: `iterations` updates followed by a device synchronization,
  with `elapsed_ns`, the time Python received the line, `pair` and
  `position`.

Both runs end with a `check` point per case. The bench checks every
parameter, the bf16 master copy and the Adam step counter. FP32 SGD and
bf16 SGD must match exactly and Adam to 10⁻⁵. Every build and trial must
print identical values, or the script stops.

## Provenance and outcome

Each attempt is a fresh directory `GROUP/LABEL-UUID`, such as
`optim-053-bfmix/candidate-3-graph-…` and its control
`candidate-3-graph-wall-…`, and its `run_id` is that path. The `run`
header records:

- `repos`: the Ember commit built and the Spark commit, each with a dirty
  flag. The harness's own commit is `config.workload_source`.
- `framework`: Ember's package version at that revision and the mode.
- `compiler`: the `--version` output and SHA-256 of the actual compiler
  binary, not the `mojo` launcher. A plain `1.2.0` banner counts as verified
  only when the binary matches the digest recorded by the installed
  `mojo-compiler` wheel. A banner such as `1.2.0+ember.5` names its build.
  Otherwise `version` is `null` and `verified` is false.
- `hardware`: OS, kernel and WSL, the NVIDIA driver, the CUDA toolkit that
  built Spark's collector, the CPU and every GPU with UUID and memory.
  Mojo programs load no CUDA runtime, so `cuda_runtime` is `null`.
- `config`: preset, cases, learning rate, warm-up, updates, repetitions,
  synchronization, sampling interval, power limit, arm, pair, position and
  the hash of the binary that ran.

Every run ends with exactly one `end` event: `completed`, `failed` or
`interrupted`, with the elapsed time, the last step and cases completed,
and the exit code, signal or reason when known. A failed untraced process
also fails its traced run without starting it.

## Read the summary

The summary uses only completed traced runs that have a completed control.
It prints, per case and mode, the median wall time per update from the
controls and device time from the traced runs for each build. For the
candidate and the repeat it prints the median paired ratio to the baseline
of the same trial, with the range across trials. Treat the repeat's spread
as the noise floor: a candidate difference inside it is not a result. Rerun
differences above 5% with more trials. Small Adam cases are dominated by
launch overhead, so check device time before attributing a wall-time change
to a kernel.

`benchmarks/optim/spark_run.py` alone defines the run layout. Change only
that module to adopt a later Spark run schema.
