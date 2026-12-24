# GPU rental playbook

Use this checklist for every new NVIDIA GPU. A complete run includes the
four real training workloads, the fused formulas, and a kernel comparison.
If time is limited, run the training baseline before starting a long sweep.
Label incomplete runs and save what finished. If a release fails on your
GPU, follow [submitting a kernel fix](gpu-contributions.md) before tuning.

## Benchmark inventory

Run these commands from the repository root before renting a GPU. Listing
and coverage checks use Python and NumPy through uv and need no GPU.

```bash
make benchmark-list
make benchmark-list SECTION=kernels
```

The [GPU registry](https://github.com/embergrad/ember/blob/master/benchmarks/benchmark_suite.py)
defines suite **1.2**. Its version is independent of Ember and PyTorch.
Version 1.1 added RGB forward, weight gradient and fused pooling with
ReLU backward tuning groups. Version 1.2 screens additional batch sizes,
channel counts and spatial dimensions in these groups. Verification uses
the saved report version to retain the original 1.0 and 1.1 coverage.
The training, fused and kernel cases are unchanged from 1.0.
Case IDs identify individual measurements across machines.

| Section | Suite 1.2 coverage | Evidence under `build/results/` |
| --- | --- | --- |
| Training | 84 cases across four models, three precisions and seven execution modes | `baseline/` or `candidate/` |
| Fused formulas | 54 GPU rows across nine formulas, three sizes and two frameworks | `fused-baseline/` or `fused-candidate/` with both logs |
| Kernels | 18 paired matrix and convolution shapes | `comparison.json` |
| Tuning, optional | 15 dispatch settings with their screening shapes | `card.report.json` from the full sweep |

For example, `training.sd19-mlp-fp32-ember-graph` identifies one training
case. Kernel IDs follow the argument order in the [profile guide](gpu-tuning.md).
The tuning check excludes the final validation shape in each group because
the tuner only tests it when it finds a promising setting. A quick sweep
cannot satisfy the full tuning check.

For a release-only rental, collect the training and fused sections. A full
kernel comparison requires two builds. If you have no candidate, record that
the comparison was omitted. A complete training report can stand on its own.

## 1. Choose the host and record the hardware

Use one full, idle GPU on a verified on-demand Linux host. For an A100,
prefer the SXM4 80 GB at similar prices. Record the exact SKU, memory,
power limit, driver, instance type and price. Avoid a MIG partition when
measuring a full card. A practical starting point is eight CPU cores,
32 GB RAM and 50 GB disk. Choose a CUDA development image with SSH, Git,
Make, Bash and uv. Keep GitHub and PyPI credentials off the rental.

```bash
nvidia-smi -L
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,compute_cap --format=csv
command -v git make uv
command -v ncu || echo "Warm timings only"
```

Check billing and remaining disk space periodically. Agree on a budget
before starting. Compilation, dataset downloads and the full training
matrix can take longer than the tuning sweep.

## 2. Pin the source and build the baseline

Work from the repository root in one Bash session. Use a revision that
contains this playbook, the GPU runner and the target's portability fixes.
The original v0.3.7 tag cannot assemble all A100 kernels. For an unpublished
change, transfer the reviewed source files into the checkout first. Save
the patch and any new files alongside the results.

```bash
set -euo pipefail
git clone https://github.com/embergrad/ember.git ember-gpu
cd ember-gpu
git switch --detach "$(git rev-parse HEAD)"
test -f benchmarks/train_gpu.py
test -f benchmarks/run_gpu_training.sh
export CUDA_VISIBLE_DEVICES=0
uv sync --locked --python 3.12
source .venv/bin/activate
mkdir -p build
mkdir build/results
git rev-parse HEAD > build/results/revision.txt
git status --short > build/results/status.txt
git diff HEAD > build/results/source.patch
nvidia-smi > build/results/gpu.txt
mojo --version > build/results/mojo.txt
uv pip freeze > build/results/packages.txt
python benchmarks/tuning/profiles.py --check
make test-benchmarks
mojo build -I . benchmarks/tuning/bench.mojo -o build/baseline
build/baseline device | tee build/results/device.txt
build/baseline conv 9 100 64 32 14 64 3 2 1 0
```

Check the device name, compute capability and SM count. An existing profile
is part of this baseline. To measure its effect, prepare a separate baseline
without that exact profile and regenerate the selector before building.
Keep all portability fixes identical across both builds.

If Nsight Compute is installed, check counter access separately. If the
host returns `ERR_NVGPUCTRPERM`, record that and continue with warm timings.

```bash
if command -v ncu >/dev/null; then
    ncu --cache-control all --metrics sm__cycles_elapsed.max --csv \
        build/baseline conv 0 2 64 32 14 64 3 2 1 0 \
        > build/results/ncu.log 2>&1 || cat build/results/ncu.log
fi
```

## 3. Run real training before tuning

The original individual MNIST and SD19 trainers default to CPU. Use the
paired GPU runner below. Start with the published wheel. Use `python` from
the activated environment after installation. Keep the current benchmark
tools in the checkout even when measuring an older release.

```bash
make mnist-data
make sd19-data
sha256sum data/{mnist,sd19}/*.npy > build/results/datasets.sha256

export EMBER_BENCH_BASE=0.3.9
use_wheel() {
    export EMBER_BENCH_WHEEL="$1"
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --reinstall "$1"
}
install_ember_wheel() {
    local wheel_dir
    wheel_dir=$(mktemp -d build/wheel.XXXXXX)
    uv build --wheel --out-dir "$wheel_dir"
    use_wheel "$wheel_dir"/*.whl
}
mkdir -p build/release
curl -fL "https://github.com/embergrad/ember/releases/download/v$EMBER_BENCH_BASE/ember_mojo-$EMBER_BENCH_BASE-py3-none-any.whl" \
    -o "build/release/ember_mojo-$EMBER_BENCH_BASE-py3-none-any.whl"
use_wheel "build/release/ember_mojo-$EMBER_BENCH_BASE-py3-none-any.whl"
PRECISIONS=bf16 MODES="eager graph" bash benchmarks/run_gpu_training.sh build/results/smoke --smoke
bash benchmarks/run_gpu_training.sh build/results/baseline --epochs 3
```

The smoke pass trains on two batches and evaluates one. Use it to catch
setup failures. Only full epochs count toward the performance comparison.
The default matrix runs 84 cases sequentially, each in a fresh process.

| Workload | Batch | SGD learning rate |
| --- | ---: | ---: |
| MNIST MLP | 64 | 0.1 |
| MNIST CNN | 64 | 0.05 |
| SD19 MLP | 128 | 0.01 |
| SD19 CNN | 128 | 0.02 |

- Run FP32, TF32 allowed and BF16 mixed precision. Compare eager with
  eager and CUDA graph replay with replay. For each dataset, model and
  precision, run two Ember modes and five PyTorch modes. The three
  compiled cases pass `default`, `reduce-overhead` and `max-autotune` to
  `torch.compile`. The runner calls the default mode `compile` for
  compatibility. The model is compiled and SGD stays eager. Inspect stderr
  for backend limitations, including skipped GEMM autotuning.
- Both frameworks use the same initial arrays, seed 42, batch order and
  normalization. Training drops the partial batch. Evaluation includes
  all test examples. Training time includes batch preparation, upload,
  forward, backward, SGD and a loss read per step. It excludes evaluation,
  epoch shuffling and graph setup. The first epoch includes lazy compilation.
  Each case records setup, first synchronized step and cumulative PyTorch
  compiler callback time in seconds. These intervals can overlap. Compiler
  time measures Dynamo events and may include cache hits or miss work
  outside those events. Keep cache conditions consistent across builds.
- Each JSONL row contains loss, test accuracy, seconds, milliseconds per
  step and images per second. Keep epoch one separate. Compare the median
  of subsequent epochs without compilation events. Check for non-finite loss, spikes and accuracy
  divergence before interpreting speed. Repeat close results with
  `BACKENDS="torch ember"` and a fresh output directory.
- Report the maximum sampled device memory in MiB from column three of
  each memory CSV. Samples are device-wide every 200 ms, include framework
  caches and may miss short peaks. Keep the card idle otherwise.
- On a limited budget, prioritize all four models with
  `PRECISIONS=bf16 MODES="eager graph"`. Record omitted cases. Restrict
  `DATASETS`, `MODELS`, `PRECISIONS` or `MODES` to repeat failed cases.
  Existing output directories are protected. Inspect each case's stderr
  if the script stops. For long unattended runs, prefix the command with
  `CASE_TIMEOUT=600 KEEP_GOING=1` to allow ten minutes per process and
  continue after failures. The script records exit codes in `failed.txt`
  and exits unsuccessfully if any case failed.

## 4. Run fused formulas separately

This experiment measures elementwise operations and fusion. Keep it
separate from training throughput. Verify that both logs include GPU rows.
PyTorch also benchmarks built-ins and compiled formulas.

```bash
run_fused() {
    local dest=$1
    mkdir "$dest"
    mojo run -I . benchmarks/fused/fused.mojo 2>&1 | tee "$dest/ember.log"
    python benchmarks/fused/fused_torch.py 2>&1 | tee "$dest/torch.log"
}
run_fused build/results/fused-baseline
```

## 5. Tune, rebuild and repeat

Follow the [profile guide](gpu-tuning.md) for selection rules and the
[GPU training guide](gpu-training.md) for capture behavior. Run one
benchmark at a time. Add `--cold` only with working counter access.

```bash
python benchmarks/tuning/tune.py --quick --export build/results/screen.json
python benchmarks/tuning/tune.py --full --export build/results/card.json
```

Inspect the raw report. Repeat with a new filename to confirm any wins.
If nothing changes, retain the baseline and skip the candidate run.
Otherwise copy the reviewed settings to the matching file under
`benchmarks/tuning/profiles/`. Replace an existing entry for that device.
Record exactly which JSON was used, including any manual changes. Commit
the profile and generated selector together after checking them and before
building the candidate wheel. Keep the portability fix in a separate commit.

```bash
python benchmarks/tuning/profiles.py
python benchmarks/tuning/profiles.py --check
git add benchmarks/tuning/profiles/ ember/kernels/gpu/_profiles.mojo
git commit -m "Add measured GPU profile"
cp -r benchmarks/tuning/profiles build/results/candidate-profiles
mojo build -I . benchmarks/tuning/bench.mojo -o build/candidate
python benchmarks/tuning/compare.py build/baseline build/candidate --rounds 3 \
    --export build/results/comparison.json
make test 2>&1 | tee build/results/native-tests.log
make test-python 2>&1 | tee build/results/python-tests.log
install_ember_wheel
BACKENDS="torch ember" bash benchmarks/run_gpu_training.sh build/results/candidate --epochs 3
run_fused build/results/fused-candidate
```

Investigate any slowdown above 5%, rerun noisy cases and check neighboring
shapes. Compare training loss and accuracy across all epochs. A faster
microbenchmark alone cannot establish a training speedup.

## 6. Verify results before teardown

Check the sections you measured before releasing the machine. The default
check expects training, fused formulas and kernel comparisons. A nonzero
exit lists missing or invalid IDs. To check a candidate, add `RUN=candidate`.
Use `EPOCHS=N` if you trained for more than three epochs.

```bash
make benchmark-verify RESULTS=build/results
make benchmark-verify SECTION=tuning

# For a release-only run
make benchmark-verify SECTION=training
make benchmark-verify SECTION=fused
```

The training check also accepts a directory containing a published
`epochs.jsonl` and `metadata.json`. Coverage checks detect gaps. For
publication, also verify the raw submission, inspect accuracy and account
for warnings and regressions as described below.

Run the summary for each completed matrix. Pass the same epoch count as
the training run. For a smaller comparison, select one workload with
`--dataset mnist --model mlp --precision fp32`. Each selected workload
requires all seven modes. Summarize smoke tests and incomplete matrices
separately as diagnostics.

```bash
python benchmarks/summarize_gpu_training.py build/results/baseline --epochs 3
# If a candidate was tested, summarize its directory too.
if test -d build/results/candidate; then
    python benchmarks/summarize_gpu_training.py build/results/candidate --epochs 3
fi
```

Use **fastest eligible Ember versus fastest eligible PyTorch** as the
primary comparison within each workload. The summary rejects smoke data,
incomplete runs, invalid metrics and mismatched step counts. A mode must
finish within one percentage point of PyTorch eager accuracy or better
to qualify by default. Choose `--max-accuracy-drop` in percentage points
before benchmarking to change this threshold. Review the loss curves
even if all modes qualify.

- `summary.csv` lists individual timings, accuracy, loss, sampled peak
  memory and eligibility. Epoch one and epochs with new compilation
  events are excluded from steady throughput. Increase the epoch count
  if no steady epoch remains.
- `comparisons.csv` reports best versus best, eager versus eager, graph
  versus graph and Ember graph versus the best compiled PyTorch model.
  Ratios above 1 favor Ember. Blank ratios mean no eligible pair.
  Review close results with the run order reversed before drawing conclusions.

- [ ] Record hardware, driver, revision, dependencies, dataset hashes and profiles.
- [ ] Verify MNIST and SD19 MLP and CNN logs for both frameworks. Count
  completed epochs, check metrics and retain memory CSVs. A complete
  default run has 84 JSONL files with three rows each per build.
- [ ] Save fused GPU results, tests, tuning reports and regression checks.
- [ ] List failures, omitted cases and next investigations. Include any
  source changes or new files needed to reproduce the measurements.
- [ ] Copy the archive to the local machine and verify its checksum and contents.

```bash
tar -C build -czf build/gpu-results.tar.gz results
(cd build && sha256sum gpu-results.tar.gz > gpu-results.tar.gz.sha256)
```

Use the provider's SSH connection details to copy both files. Run
`sha256sum -c gpu-results.tar.gz.sha256` in the local download directory
and inspect `tar -tzf gpu-results.tar.gz`. Once the owner has confirmed the
results are safe and no more runs are needed, destroy the instance.
[Stopped Vast.ai instances still incur storage charges](https://docs.vast.ai/guides/instances/manage-instances).

## Publishing results

Use Python 3.12 and the locked PyTorch 2.15.0 environment for the reference
suite. Python 3.10 retains a separate development dependency for compatibility.
The runner checks PyTorch 2.15.x and writes the actual installed versions,
CUDA build, GPU, driver, start time, checkout and source hashes to `metadata.json`.
Use a fresh directory per build and keep the environment fixed throughout.
With `EMBER_BENCH_WHEEL` set, the runner collects the wheel digest,
resolved profile, patch, dataset hashes, GPU test results and measurement
checksums. The runner saves the GPU test file with the run. Verified 0.3.8
and 0.3.9 releases use their tagged tests because their Python imports differ.
Other builds use the checkout's tests. Without the wheel, runs remain
available for local diagnostics only.
See [build classification and review](gpu-contributions.md).

After accounting for all 84 cases, generate a new report from the repository root.
The optional `--build` adds context about the host or timing conditions.
The validator determines the build class independently.

```bash
python benchmarks/summarize_gpu_training.py build/results/baseline --verify
python benchmarks/summarize_gpu_training.py build/results/baseline --epochs 3 \
    --publish docs/performance/results
```

If a case repeatedly fails, record its full case name and reason in a JSON
object such as `{"sd19-mlp-fp32-ember-graph": "Timed out before epoch one."}`.
Use `KEEP_GOING=1` for the run and pass `--failures failures.json` with
`--publish build/diagnostics` to keep incomplete reports outside the site.
The report lists each failure,
retains successful measurements and excludes the entire affected workload
and precision from rankings. Undeclared missing cases stop publication.

The report directory includes the UTC start date, device and both versions.
The command refuses an existing directory. For a second run of the same pair
on one day, use a distinct parent for staging and give the report a unique
sibling name before linking it. Review warnings, accuracy exclusions and
possible contention. Add the page to [benchmark results](results.md) and
`mkdocs.yml`. Preserve previous runs. Keep full device logs and dataset hashes
with the run archive. Review files for host identifiers before committing.
