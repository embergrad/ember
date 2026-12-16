# Where detector training waits for data

The four-worker loader prepared 64 training examples in **0.744 ms** on
this host, down from 6.824 ms with NumPy. In the Ember training trace,
the next image transfer started a median 4.609 ms before the previous
Adam update finished. It previously started 1.326 ms after that update.
See [training controls](LOADER.md) for synchronized end-to-end throughput.

## Preparing inputs on the CPU

These are the final guarded loader runs `yolo-loader-cpu-{reference,1,2,4,8}-v2`.
The earlier CPU v1 sweep preceded the additional wrapper checks. Each
process warmed eight batches and filled two alternating NumPy slots for
three epochs of 8,192 shuffled images, with 160 px geometry augmentation
and two output grids. The timer includes writing the FP32 images, targets
and weights. It excludes allocation, shuffling, checksums and GPU training.
The last two batches of every epoch matched byte for byte across all five
runs. This sample check supplements the loader correctness tests.

| Backend | Mean ms per 64 images | Images/s |
| --- | ---: | ---: |
| NumPy | 6.824 | 9,379 |
| Native, 1 worker | 1.945 | 32,901 |
| Native, 2 workers | 1.145 | 55,871 |
| Native, 4 workers | 0.744 | 85,968 |
| Native, 8 workers | 0.694 | 92,161 |

The separate 32-batch instrumented NumPy pass spent 2.300 ms gathering
pixels with `take`, 1.876 ms on remaining geometric transforms, 0.229 ms
on sparse labels, 0.682 ms on multiplication, 1.190 ms on minimum and
0.601 ms elsewhere per batch. These timings include instrumentation.
Pixel preparation dominated. Doubling the native worker count from four
to eight saved only 0.050 ms in isolation, so the main training comparison
uses four workers.

## What overlaps in a training step

Each Spark capture follows [the matched detector protocol](QUALITY_TORCH.md).
The first 16 updates warm the model, then the pipeline drains and 32 more
updates are traced, including pipeline startup and drain. The training
pipeline fills pinned memory. The isolated CPU experiment uses ordinary
NumPy memory. Torch profiles keep autograd on the calling thread for step
attribution. Timed training controls run separately.

All times below are milliseconds per step. The span runs from the first
observed GPU activity start to the last finish, divided by 32. Kernel and
copy columns measure unions of time intervals. Overlap is their intersection.
Uncovered time is the rest of the span, including gaps during host staging.
The staging column counts **only uncovered time** within measured fill
windows. These intervals can include scheduling and other unobserved work.

| Mode | Span | Kernel | Copy | Overlap | Uncovered | During staging |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ember NumPy | 10.768 | 7.052 | 1.119 | 0.109 | 2.707 | 1.882 |
| Ember native | 7.581 | 6.087 | 1.140 | 0.586 | 0.940 | 0.191 |
| PyTorch eager native | 15.464 | 9.807 | 1.179 | 0.780 | 5.259 | 0.186 |
| PyTorch compiled channels-last native | 8.679 | 7.484 | 1.223 | 0.868 | 0.840 | 0.029 |

For 31 handoffs, we pair each new 19,660,800-byte image upload with
the preceding step's last recognized Adam kernel. The first upload has
no predecessor. In Ember, fills ending after that update fell from 26/31
to 0/31. Both native PyTorch profiles also had zero late fills.
Ember still had 0.116 ms per step uncovered between host calls and
0.633 ms outside both staging and between-call intervals. Resolving that
remainder would require finer host and runtime instrumentation.

The Ember kernel union changed by 0.964 ms across captures even though
both recorded 648 kernels per graph replay. Device performance can vary
between runs. The span change alone cannot establish the loader speedup.
In the native profiles, compiled PyTorch launched fewer kernels (175)
than Ember, yet covered 1.397 ms more kernel time per step. Its greater
copy overlap and shorter uncovered intervals narrowed the observed gap.
The eager trace had 436 kernels per step and 5.259 ms uncovered, very
little of it during staging. More loader workers offer little leverage
over those remaining gaps.

## Reproduce in Spark

From `experiments/yolo`, use the environment and 160 px starting checkpoint
from [the matched comparison](QUALITY_TORCH.md). Set `SPARK_ROOT` to the
built Spark checkout. The dashboard should watch `$r`. Choose a fresh
prefix for each rerun.

```bash
set -eu
r=$HOME/dev/data/openimages/runs
init=$r/yolo-match-160-v1-ember/initial.npz
prefix=$r/yolo-loader-$(date +%s)
export OPENBLAS_NUM_THREADS=1
unset OI_LOADER_LIB OI_LOADER_WORKERS
python quality_staging.py --init "$init" --run-dir "$prefix-cpu-reference"
bash quality_profile.sh "$prefix-profile-reference" --init "$init" --mode ember
OI_LOADER_LIB=$(bash build_loader.sh)
export OI_LOADER_LIB
for w in 1 2 4 8; do
  OI_LOADER_WORKERS=$w python quality_staging.py --init "$init" --run-dir "$prefix-cpu-$w"
done
export OI_LOADER_WORKERS=4
for mode in ember torch-eager torch-compiled-cl; do
  bash quality_profile.sh "$prefix-profile-$mode" --init "$init" --mode "$mode"
done
python staging_report.py --cpu "$prefix"-cpu-* --profiles "$prefix"-profile-* --export-diagnostics
```

The recorded GPU runs use `yolo-loader-profile-{reference,ember,torch-eager,torch-compiled-cl}-v1`.
All four captured 160 copies with full step attribution and zero reported
drops. Spark's **Metrics** tab exposes CPU `images_s` and the NumPy
`breakdown` group. In GPU runs, select **Diagnostics** for the measured
intervals and **Kernels** for symbols and durations. The standard extension
provides step scopes only. Raw transfer events stay in `memcpy.jsonl`.
Omit `--export-diagnostics` to read existing runs again without writing.
