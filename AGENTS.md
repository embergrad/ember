# Working on Ember

Start with the [roadmap](docs/roadmap.md#development-rules). Follow the requested
milestone in order and mark items complete after verification. Keep detector
experiments separate from changes to core defaults.

## Code and compatibility

- Use Linux or WSL for NVIDIA work. Run commands from the repository root with
  `uv`. Keep official Mojo 1.2.0 and MAX 26.7.0 working. The custom SDK is
  optional. Test it separately and preserve the stock generated map fallback.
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
`ember.gpu_count()` when diagnosing stale builds or skips. Report skipped GPU
coverage. Use `make test` and `make test-python` for the full suites.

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
