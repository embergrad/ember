# 0.5.0 release checklist

Use this checklist on a clean candidate. Record the commit, toolchain,
device, test counts, skips and failures. The [roadmap](roadmap.md#050-stable-training-core)
tracks progress. The release step updates the package version and lockfile.

## Supported scope

- Python modules expose dotted names, tied parameters, persistent buffers,
  recursive modes and CPU or GPU moves. Construct optimizers after moving.
  Master weights are float32. BF16 is a tape computation option.
- SGD and Adam expose restorable state. Python
  [training checkpoints](guide/save-load.md#resume-python-training) also
  include step, model, modes, trainability and Ember host randomness.
  Rebuild application-specific input, sampler and scheduler state.
  Recapture graphs after restoring.
- Mojo callers can manage optimizer and RNG snapshots directly. The
  integrated NPZ format is a Python API. The
  [binding inventory](python-bindings.md) records intentional differences.

## Candidate checks

1. Use the official Mojo 1.3.0 and MAX 26.8.0 toolchain. Check the
   operation manifest and gradient coverage with
   `uv run python test/check_operations.py`.
   Inspect missing and skipped cases alongside the passing tests.
2. Run `make test` and `make test-python`. Repeat the installed-wheel
   checkpoint and module tests with a visible GPU and with
   `CUDA_VISIBLE_DEVICES=""`. Check CPU behavior independently of GPU skips.
3. Exercise a fresh-process resume with a frozen parameter and mixed
   module modes. Verify the next random draw, Adam moments and updates
   against an uninterrupted run. Check invalid archive rejection before
   mutation and load a legacy positional model.
4. Run `make docs` for generated references, binding coverage, profiles,
   report checks, benchmark tests and the strict site. Inspect the wheel
   and source distribution for all expected modules. Confirm clean Git
   status and review the changelog with
   `make release VERSION=0.5.0 DRY_RUN=1`.
5. Preflight with `make benchmark-list` and `make benchmark-list SECTION=kernels`.
   Reserve an idle device, confirm data access and pin the PyTorch build.
   Keep the registry's suite version separate from the package version.

## Candidate evidence

The local candidate passed 358 installed-wheel tests with the GPU visible.
With CUDA masked, the module, optimizer and checkpoint subset passed 14
tests and skipped five GPU cases. The native run passed 3,322 of 3,323
checks before the strided transfer expectation was corrected. The updated
device suite passed all 361 checks. Counting that rerun in place of its
original suite gives 3,327 passing checks across 17 test functions.

The strict site build, operation inventory, benchmark registry tests and
isolated release preview passed. The preview used a synthetic local commit
for pending changes.

## Tagged release evidence

The [0.5.0 release](https://github.com/embergrad/ember/releases/tag/v0.5.0)
points to `a0359c25e845762cb239a6fc89aa2e77c9735ef5`. The wheel and source
distribution each matched byte for byte between GitHub and PyPI. The check
covered all 100 shared source files and a fresh installation. The
[RTX 5060 Ti report](performance/results/2026-12-18-nvidia-geforce-rtx-5060-ti-ember-0.5.0-pytorch-2.15.0-cu132/index.md)
records 39 GPU tests and suite 1.2 coverage across training, fused formulas
and paired kernels. The optional profile sweep was omitted.

### CPU reproducibility

The first native CI run failed three long FP32 reductions and passed on
an unchanged rerun. On the tagged sources with stock Mojo 1.2.0, forcing a
reduction block width of 76 with `-D EMBER_KC=76` reproduced the failures
in `check_long_sums` in `test/mojo/matmul_test.mojo`. The matrix product
at K = 65,536, accumulated product at K = 20,000 and matrix-vector product
at K = 100,000 exceeded the 1e-6 tolerance. With `-D EMBER_KC=128` all
seven checks passed. The block width changes the FP32 summation order.
The published 0.5.0 artifacts retain this sensitivity.

### CPU regression check in 0.5.1

The CPU kernel now merges groups of eight FP32 panel sums into FP64
totals for reductions longer than 32 panels. The original tolerances
are unchanged. Run `cd test && uv run python run.py --filter matmul`
from the repository root. The suite forces a width of 76 in one test
regardless of the host cache, compares an accumulated K = 20,003 product
with a float64 reference, and checks a serial product spanning multiple
scratch tiles.

On WSL, all 88 CPU matmul checks passed with official Mojo 1.2.0.
All nine long-sum checks passed at each forced width (76 and 128)
with both official Mojo and the optional 1.2.0+ember.5 SDK. At width
76 on official Mojo, relative errors for the three cases above fell
from 3.62e-6, 3.91e-6 and 4.91e-6 to 0, 0 and 5.40e-8, respectively.

## Release and performance publication

After approval, follow the [release procedure](contributing.md). Run
`make release VERSION=0.5.0`, inspect the changelog, package version and
lockfile, then push with `git push --atomic origin master v0.5.0`. Confirm
the remote tag resolves to that commit. Check the package workflow tests,
PyPI version, GitHub release notes and both wheel and source assets.
Verify that a fresh installation reports the tagged version.

Use the [GPU playbook](performance/gpu-playbook.md) for training,
fused formulas, kernel comparisons and tuning. Verify coverage with
`make benchmark-verify RESULTS=build/results` or name the completed
sections individually. Record any omissions. Keep failures in diagnostics.
Verify the raw training report before generating a dated report under
`docs/performance/results`. Check device, exact Ember and PyTorch versions,
accuracy and timing methodology. Rerun `make docs` and review the results
diff separately. Preserve prior reports and link new claims to the
[measured release](performance/results.md).
