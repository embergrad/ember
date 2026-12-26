# Working on Ember

Start with the [roadmap](docs/roadmap.md#development-rules). Follow the requested
milestone in order and mark items complete after verification. Keep detector
experiments separate from changes to core defaults.

## Code and compatibility

- Use Linux or WSL for NVIDIA work. Run commands from the repository root with
  `uv`. Keep official Mojo 1.3.0 and MAX 26.8.0 working; Mojo 1.2.0 support
  ended with 0.5.3. The custom SDK is optional. Test it separately and
  preserve the stock generated map fallback.
- Implement native operations in `ember/`. Validate shapes, dtypes, devices and
  aliasing before writes or launches. Preserve view lifetimes, graph replay
  and asynchronous execution. Avoid hidden GPU synchronization or host copies.
- Wire public changes through `python/ember/_ext.mojo`, `python/ember/_api.py`,
  package exports and `python/bindings.toml` as applicable. Align Mojo and
  Python behavior with PyTorch and document intentional differences. Test
  earlier checkpoint loads and resumed steps when state changes.
- Edit generators for generated code. Keep public docstrings and guides current.
  `make docs` checks bindings, generated maps, tuning profiles and benchmark
  tooling, then builds the site in strict mode.

## Shared verification queue

The WSL machine has one RTX 5060 Ti shared by every thread and repository.
On it, run tests, `import ember`, `mojo run`, `make test*`, `make docs`,
examples, smoke checks, SDK checks, traces, pilots, benchmarks and any wrapper
that invokes them only as jobs in the queue. A build that executes code or
tests counts as verification. Orbs and hosted CI may test on their own CPUs.

`ember-queue` (source `scripts/verify_queue.py`, installed at
`~/.local/state/ember/bin/ember-queue`) holds `flock -n -x` on
`~/.local/state/ember/verify.lock` for each job. Timed jobs take verify
exclusive, then `build.lock` exclusive. Never use `flock -o`, delete the lock
files or bypass contention. Commit first: a job runs exactly `--rev` in a
frozen snapshot per repository, revision and toolchain, with its own
`MODULAR_CACHE_DIR`. Only the Integration owner runs the dispatcher.

```bash
ember-queue submit --by Port --title "ported 1.2 CPU native" \
  --worktree /mnt/c/dev/mojo-torch-mojo13-port --rev HEAD --toolchain stock-1.3.0 \
  --gpu masked -- 'cd test && uv run python run.py --filter optimizer_state'
ember-queue status            # queue, or `status ID` for one record
ember-queue log ID -n 80      # results in ~/.local/state/ember/results/ID/
ember-queue build -- make wheel   # compile-only work under the shared build lock
```

Use `--gpu visible` for GPU runs, `--kind timed` for measurements,
`--after ID` for dependencies, `--prepare CMD` to adapt a snapshot once, such
as switching pins for another compiler arm (use a new `--toolchain` label),
and `--link data` for untracked inputs. Commands write extra outputs to
`$EMBER_QUEUE_RESULTS`. A job fails if it changes tracked files or leaves
background processes. Print `ember.__file__`, `ember._ext.__file__`,
`ember.gpu_count()`, skips and Spark IDs so the record shows them. No parallel
test workers, parallel make targets or detached jobs.

## Verification

For patch work, run focused CPU and GPU regressions. Adapt this optimizer
example to the affected paths.

```bash
(cd test && uv run python run.py --filter optimizer_state)
make wheel
uv run --isolated --no-project --with "$(ls -t dist/*.whl | head -1)" \
  --with pytest --with torch==2.15.0 python -m pytest -q -rs test/python/test_optimizer_groups.py
```

The wheel merges native and Python sources. Test a fresh install outside the
source import path. Check `ember.__file__`, `ember._ext.__file__` and
`ember.gpu_count()` when diagnosing stale builds or skips. Use `make test` and
`make test-python` for the full suites.

A skip gate in `test/run.py` and `test/python/conftest.py` fails runs that
skip coverage they require. `EMBER_REQUIRE_GPU=1` fails on a missing GPU or a
GPU skip, `EMBER_REQUIRE_TORCH=1` on a missing torch, and `EMBER_OPTIM_TEST=1`
on a fault-injection skip; any other skip outside the reviewed list in
`conftest.py` always fails. Queue jobs set `EMBER_REQUIRE_GPU` from `--gpu`
and require torch unless `--env EMBER_REQUIRE_TORCH=0`. The stable gate also
runs the optimizer test build, `EMBER_OPTIM_TEST=1 make test` and
`make test-python-optim`, and the first-import check, `make test-install`.

- For hot paths, compare warmed, synchronized before/after runs on the RTX
  5060 Ti. Alternate order, avoid competing builds and GPU jobs, and check
  numerical parity before interpreting timings.
- Stream every training run, including pilots and comparisons, to Spark under
  a unique ID with configuration, training and validation metrics, throughput
  and GPU telemetry when applicable.
- For minor releases, follow the [GPU playbook](docs/performance/gpu-playbook.md).
  Use `make benchmark-list` and `make benchmark-verify RESULTS=build/results`.
  Tie published results to the tested release, hardware, toolchain and PyTorch.

## Releases

Preview with `make release VERSION=X.Y.Z DRY_RUN=1` using the proposed version.
Only release or push when requested. The real target updates version files and
the generated changelog, commits and creates an annotated tag locally. Push the
branch and tag atomically. A `v*` tag triggers package publication. Verify CI,
release assets and a clean PyPI install. Omit co-author trailers.
