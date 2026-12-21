# Install

Ember is a Mojo package in the `ember/` folder of the repository. It has no build step:
your program imports it from the repository root with `-I .`.

## Requirements

- **Official Mojo 1.3.0 and MAX 26.8.0.** `pyproject.toml` pins both versions
  for development and releases. No experimental patches are required. Mojo
  1.2.0 is no longer supported; Ember 0.5.3 was its last release. See
  [Moving to 0.5.4](../project/moving-to-0.5.4.md).
- **Linux or macOS.** Mojo does not run directly on Windows. On Windows, use WSL 2 with
  Ubuntu.
- **[uv](https://docs.astral.sh/uv/)** to install Mojo and the Python packages.
- **Python packages:** NumPy for `ember.interop.from_numpy`, and PyTorch for the tests and for the
  comparison scripts. `uv sync` installs all of them.
- **For the GPU:** a GPU that Mojo supports, with its driver. We have tested the
  NVIDIA RTX 5060 Ti (Linux under WSL 2) and A100-SXM4-80GB (Linux). Ember compiles
  its GPU code only when Mojo finds a GPU, so it also builds on CPU-only machines.

To use Ember from Python you do not need the repository: `pip install ember-mojo` is
sufficient. See [Use Ember from Python](python.md).

## Steps

```sh
git clone https://github.com/nico-byte/ember.git
cd ember
uv sync          # Mojo, NumPy, PyTorch and the dev tools
make test        # compare Ember with PyTorch
```

`make test` must end with `ALL TEST FUNCTIONS PASSED`.

## Use Ember from your own program

Put your file in the repository, or give the path to the repository with `-I`:

```sh
uv run mojo run -I . my_program.mojo
uv run mojo run -I /path/to/ember my_program.mojo
```

### A program made with `mojo build`

In a program made with `mojo build`, `main` runs outside the Mojo runtime's
worker pool. To reduce the overhead of repeated parallel regions, run the
training loop inside one `parallelize` call.

```mojo
--8<-- "examples/built.mojo:main"
```

## Make targets

| Target            | What it does                                                    |
| ----------------- | --------------------------------------------------------------- |
| `make test`       | Run all Mojo tests. They compare results with PyTorch.          |
| `make list-tests` | List the test files.                                            |
| `make wheel`      | Build the `ember-mojo` wheel and sdist into `dist/`.            |
| `make test-python` | Build the wheel and test it in a new environment.              |
| `make run`        | Run the Mojo quickstart in examples/.            |
| `make bench`      | Run the GFLOP/s sweep and write `build/benchmarks/matmul_cpu.svg`.        |
| `make bench-gpu`  | Run the sweep on the GPU and write `build/benchmarks/matmul_gpu.svg`. |
| `make mnist-data` | Download MNIST (about 11 MB) into `data/mnist/`.                |
| `make mnist`      | Train the MNIST network.                                        |
| `make sd19-data`  | Download NIST SD19 (about 1 GB) and sample 128 x 128 digits.    |
| `make sd19`       | Train the SD19 network.                                         |
| `make fused`      | Time long formulas as operators and as one `map` call.          |
| `make format`     | Format the Mojo and Python files.                               |
| `make docs`       | Build this site into `site/`.                                   |
| `make docs-serve` | Serve this site at http://127.0.0.1:8000 and rebuild on change. |
| `make release`    | Make the commit and the tag of a release. It does not push.     |
| `make changelog`  | Write `CHANGELOG.md` again from the git history.                |
| `make hooks`      | Use the git hooks in `scripts/hooks` (checks before a push).    |
| `make bench-inference BATCH=64` | Measure CPU inference for both CNNs. |
| `make benchmark-list` | List GPU benchmark cases. |
| `make test-benchmarks` | Check benchmark coverage and report validation. |
| `make clean` | Clear caches, generated docs and local charts. Keep datasets, reports and environments. |
| `make clean-cache`, `make clean-docs`, `make clean-build` | Clean one group of outputs. |
