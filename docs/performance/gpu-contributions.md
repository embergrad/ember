# Submitting GPU results with a kernel fix

You can contribute a fix and measurements during one rental. Keep the
original failure, measure a committed fix and submit the raw evidence for
review. A maintainer can verify the next release on the same GPU model later.

| What ran | How it is identified | Where the result belongs |
| --- | --- | --- |
| Official release | Published wheel, matching installed sources and reference training script | [GPU training](results.md#gpu-training) |
| Development build | Local wheel matching a committed source tree | [Development builds](results.md#development-builds) after review |
| Community patch | Contributor build with a PR number | PR attachment, then a clearly labeled development report after review |

## 1. Preserve the failure

Follow the [GPU playbook](gpu-playbook.md) through the release smoke test.
Use a full Git checkout with the base release and candidate commits, Python
3.12 and the locked dependencies. Save the first failing command, stderr,
GPU name, driver, precision, shapes and execution mode. For incorrect
results include an expected value and tolerance. For a stall include the
timeout and last completed step. A failure during import can be reported
with just the logs and hardware details.

## 2. Measure the fix separately

Add a regression test and commit the smallest portability change first.
Keep tuning and new dispatch profiles for a second commit. Use the same
dataset, batch sizes and precision settings as the release. When the release
cannot run, use the fixed build with general dispatch as the tuning baseline.
Never calculate a speedup against a failed run.

In the playbook shell, rebuild the wheel after committing. Set
`EMBER_BENCH_PR` if a PR exists. Without one the report identifies the
development commit and you can attach it to a new PR later.

```bash
export EMBER_BENCH_BASE=0.3.9
export EMBER_BENCH_PR=42  # replace with your PR number or omit this line
install_ember_wheel
run=build/results/portability
CASE_TIMEOUT=600 KEEP_GOING=1 bash benchmarks/run_gpu_training.sh "$run" --epochs 3
python benchmarks/summarize_gpu_training.py "$run" --verify
python benchmarks/summarize_gpu_training.py "$run" --publish build/review
```

The runner checks the installed Python and Mojo sources against the supplied
wheel. A local build must match the checkout commit. An edited kernel with
an unchanged version string still counts as a patch. Rebuild stale wheels.
The runner records the profile selected by name, compute capability and SM
count. It runs the Python GPU tests before the matrix. A skip, failure or
missing long-K replay test blocks submission. The full suite needs three
or more epochs for each of 84 cases. Add `--epochs N` to both summary
commands if you increased the count.

Repeat with a fresh directory after tuning. Keep each wheel, test receipt,
source patch and run intact. Review logs for private paths and host identifiers
before sharing. The verifier checks the original files, so use a private
handoff for sensitive logs. Attach the failure description, regression test,
commit IDs and the following archive or a download link to the PR.

```bash
(cd "$run" && tar -czf ../../portability.tar.gz metadata.json source.patch \
    gpu-tests.xml measurements.json *.jsonl *.memory.csv *.stderr)
```

## 3. Review without renting a second GPU

Use a trusted checkout of the tools with the contributor's commits available
locally. Run the following on the unpacked raw directory. Validation reads Git
objects and artifacts without importing the submitted package or applying
the patch.

```bash
python benchmarks/summarize_gpu_training.py build/incoming --verify
python benchmarks/summarize_gpu_training.py build/incoming --publish build/review
```

Check the commit against the PR, inspect `source.patch`, review the regression
test and check for contention, accuracy loss and compiler warnings. The
validator recomputes the build class, profile, patch digest, epoch timings
and rankings. Checksums detect changes to recorded files. They cannot prove
that a contributor ran the hardware or supplied honest logs.

Keep pending reports outside the docs. After review, copy the generated
report directory into `docs/performance/development/` and link it under
**Development builds** and in `mkdocs.yml`. Preserve the measured commit in
repository history so CI can reproduce the diff. If a squash merge would
lose the measured commit, keep the evidence on the PR. A verified release
rerun gets a separate report under `docs/performance/results/`.

## Registering a new release

Maintainers add a version entry to `benchmarks/gpu_releases.json` after
checking the tag commit and comparing the wheel SHA-256 on GitHub and PyPI.
Record the installed release's `ember_source_sha256` and the tagged
`benchmarks/train_gpu.py` SHA-256 as `source` and `runner`. Review changes
to the registry independently of contributor submissions. For a runner that
only adapts import paths, verify the workload, seeds and timing protocol are
unchanged before listing its SHA-256 under `compatible_runners`. The validator
checks the runner against the actual file at the measured commit, including
the original `experiments/train_gpu.py` path for older releases. It
also checks the reference dataset hashes. Investigate differences before
changing that baseline. Run `python benchmarks/gpu_submission.py --check-site`
before adding a report to the site.
