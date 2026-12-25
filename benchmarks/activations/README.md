# Activation checks

Use separate `ember-queue` jobs on the frozen candidate with `--release stable`
and `--toolchain stock-1.3.0`. Measurements need `--kind timed --gpu visible`,
an idle RTX 5060 Ti and the local Spark dashboard on port 8765. The runners
use the frozen Spark checkout and run root from `benchmarks/losses/gate.py`.
Each process gets its own Spark record. Readbacks and logging are outside
the timed windows. All files named below live under the job's output directory.

## Native Sequential comparison

The native `Layer` variant handles a 16 × 16 batch through Linear(16, 32),
ReLU and Linear(32, 8). Each step resets gradients, runs the taped model,
copies the output, backpropagates a fixed signed seed and resets the tape.
There is no parameter update. The runner compiles the same driver against
the release and candidate Git objects in separate directories. It checks
the bits of the output, input gradient, four parameters and their gradients
before timing and after each window. CPU and GPU have separate references;
GPU eager and replay must agree exactly.

First run these commands in order, each in its own job. `--control` uses the
same baseline binary in both positions. Repeat without `--control` on the frozen
candidate. The baseline is `BASE` in `sequential.py`, 0.5.7 for the 0.6.0
checks. Each session uses fresh processes and five alternating pairs, 64 warmup
steps and 1,024 timed steps. The final GPU wait counts toward time.

```sh
uv run python benchmarks/activations/sequential.py --control --session 1
uv run python benchmarks/activations/sequential.py --control --session 2
```

For each pair of sessions, pass the two output directories in session order
to a masked check job:

```sh
uv run python benchmarks/activations/sequential.py --compare \
  "$FIRST/session.json" "$SECOND/session.json"
```

`--mixed` runs the model on a bfloat16 tape. Both positions use one binary of
the candidate: the baseline adds the float32 parameters with `param_cast` and
calls the functions, and the candidate calls the `Sequential`. The bits must
agree here too. Pass it to all four jobs, also with `--control`.

`report.json` includes all pairs in ns/step, paired percentage changes,
session and pooled medians, ranges, IQRs and outlier indices. Compare the
two sessions with their same-build spread. Investigate consistent slowdowns;
repeat noisy results with longer windows (`--iterations` on all four jobs).
An unresolved result is inconclusive. No loss-specific threshold applies.

## Activation CUDA work

Freeze the wheel using the [loss runner's build steps](../losses/README.md#freeze-each-build-once),
adding `torch==2.15.0` to `uv pip install`. Use the same revision in the timed
job and set `BUILD` to that build's output directory. For a GELU-only pilot
append `gelu gelu_tanh` to the command. Leave off the names for all five.

```sh
uv run --no-project python benchmarks/activations/work.py "$BUILD"
```

The first process checks outputs and gradients against eager CUDA PyTorch.
The other two run untraced wall time and Nsight Systems separately, checking
the same bits. `work.json` reports per-step counts for float32 and bfloat16,
dense and sliced/permuted inputs, and eager and replay. `forward` includes
the signed objective; `backward` includes the entire step. The identity
control packs the view explicitly. Each activation gets the view directly.
Subtracting dense from strided forward isolates packing. Repeating this with
backward separates the inverse permutation and slice scatter. The extra work
over the matching control must be one map per pass and, for bfloat16 scalar
options, two forward and three backward casts. Reject incomplete traces,
host transfers, waits, recaptures and mismatched counts. These short windows
are diagnostics, not an activation speed comparison.
