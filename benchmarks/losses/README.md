# Default cross-entropy gate

Run each command below in its own `ember-queue` job with `--release stable`,
`--toolchain stock-1.3.0` and explicit `--after` dependencies. Use one local
RTX 5060 Ti, an installed Nsight Systems with CUDA graph-node support, and a
frozen Spark checkout. The runner starts the Spark dashboard on an ephemeral
loopback port and checks the recorded metrics and telemetry there. It does
not need the usual dashboard server to be running.

## Freeze each build once

Use `--gpu visible` at the exact revision: first `2262be5` and then the
cleared candidate. Use the resulting **out directory** as the argument
for that arm in both sessions. Keep the wheel, install and cache together.

```sh
set -eu
out=$EMBER_QUEUE_RESULTS
uv build --wheel --out-dir "$out"
sha256sum "$out"/*.whl
uv venv "$out/env"
uv pip install --python "$out/env/bin/python" "$out"/*.whl nvtx==0.2.17
printf '%s\n' "$MODULAR_CACHE_DIR" > "$out/cache"
git rev-parse HEAD > "$out/revision"
EMBER_MAP_BACKEND=generated "$out/env/bin/python" -I -c \
  'import ember, ember_backend; print(ember.__file__, ember._ext.__file__, ember.gpu_count(), ember_backend.select())'
```

## Alternate fresh processes in two sessions

Run the harness revision with `--kind timed --gpu visible`. Substitute the
build directories and session number in the job command. Check the desktop
load before each session. Start with two identical-build sessions (1 and 2),
then repeat with `--candidate "$CANDIDATE"` once the skeleton passes review.

```sh
uv run --no-project python benchmarks/losses/gate.py "$BASE" --session 1
```

Each arm checks the bytes of loss, gradient and one SGD update on the CPU,
GPU eager and graph replay before timing. Timed iterations do **not** update
the fixed inputs. They reset the tape and gradient, compute the default
mean and backpropagate a unit seed or a product with a device scalar.
The optimizer update and all readbacks follow the window. Wall measurements
include the final stream wait. Nsight counts API calls only inside the inner
range and follows their correlation IDs to the GPU, including asynchronous
graph nodes completing later. Device time sums kernels only. Check trace
diagnostics, correlations, node multiplicities and counts before using it.

## Compare matched sessions

Run on the harness revision with `--gpu masked`. First supply the two
control session files. For the two candidate sessions add `--control` with
the resulting control report. Keep reports and raw traces local.

```sh
uv run --no-project python benchmarks/losses/compare.py \
  "$FIRST/session.json" "$SECOND/session.json" --output "$EMBER_QUEUE_RESULTS/report.json"
```

Each case has five pairs per session with opposite starting arms. A control
must stay below 3% in absolute paired median in **both** sessions. Otherwise
device timing is inconclusive for that case. Investigate a regression above
3% in both resolved sessions. For a conflict or borderline result, repeat
once with longer windows (`--iterations 1024`) for controls and candidates.
Do not use wall time to decide a pass. Any bit change or added launches,
copies, memsets, waits or captures fails independently of timing.
