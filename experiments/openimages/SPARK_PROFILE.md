# Where the OI-20 training time went

On the RTX 5060 Ti under WSL2, Ember graph took **95.993 s** and PyTorch
2.15.0 `reduce-overhead` took **142.889 s** for 25 epochs. The largest
part of the **46.896 s** difference was sustained training after subtracting
the loader (**34.411 s**, 73.4%). We used separate Spark traces to investigate
that part. The [full comparison](COMPARISON.md) covers quality, hardware,
software, the other modes and how to reproduce the training runs.
The [five follow-up investigations](BOTTLENECKS.md) compare matched
operations, measure transfers, test graph boundaries and use hardware
counters to prioritize Ember optimizations.

## Replaying the historical traces

The historical reports validate a particular launch order. For an exact
source baseline, export Ember `396ef6630ca3a9af6cb339f0f1c7ea8049e9240f`
into a new directory and use that copy for the build and the experiment
commands. This keeps the current checkout untouched.

```bash
historical=$(mktemp -d)
git -C "$EMBER_ROOT" archive 396ef6630ca3a9af6cb339f0f1c7ea8049e9240f | tar -x -C "$historical"
export EMBER_ROOT="$historical"
cd "$EMBER_ROOT/experiments/openimages"
```

On newer source, the compile-time switches
`-D EMBER_DISABLE_RGB3_FORWARD=1`, `-D EMBER_DISABLE_RGB3_WGRAD=1`
and `-D EMBER_DISABLE_POOL2_RELU_BACKWARD=1` select the earlier paths
for targeted controls. Pass them to the actual Mojo extension build,
alongside any instrumentation flags. They are not runtime environment
settings. Other changes can still affect symbol names or launch order.

- [conv_report.py](conv_report.py) expects the generic RGB GEMM and
  two direct weight-gradient kernels.
- [pool_report.py](pool_report.py) checks for separate activation and
  pooling gradients. The convolution report uses these boundaries too.
- [graph_report.py](graph_report.py) checks for an 82-kernel Ember
  graph. A fused graph can have a different count.

Keep the sequence checks intact. For a new uninstrumented build use
[compare_build_trace.py](compare_build_trace.py) with
`--spark /path/to/spark --run-dir /path/to/new-run`, then use Spark's
`native/compare_traces.py` on two such directories. This comparison
labels steps externally. Historical operation labels require an
instrumented extension.

### Checking the unchanged convolution stages

After enabling the two RGB specializations, we traced the exact uninstrumented
extensions using the same OI-20 schedule. The local runs
`rgb-stock-graph-v2` and `rgb-both-graph-v2` cover steps 49–80. This
comparison predates subsequent activation or pooling experiments. The
following medians in µs use zero-based launch indices in the 82-kernel
graph. Each deeper product retained the same symbol in both builds.

| Stage and product | Index | Symbol suffix | Stock | RGB changes |
|---|---:|---|---:|---:|
| 16 → 32 forward | 8 | `5cea290c0d8c5703` | 171.1 | 172.3 |
| 16 → 32 input gradient | 51 | `ff82e80c6efaac9e` | 229.7 | 230.5 |
| 16 → 32 weight gradient | 52 | `4248b650ef9306e6` | 159.3 | 159.7 |
| 32 → 64 forward | 13 | `9f348cdd05cc255c` | 112.5 | 112.7 |
| 32 → 64 input gradient | 43 | `0ced340215c089d1` | 121.0 | 121.5 |
| 32 → 64 weight gradient | 44 | `d0c22cd69994f5f5` | 112.1 | 112.3 |

The largest remaining channel reduction was the first layer's bias
gradient at index 60 (148.0 → 158.4 µs). Stages 2 and 3 took
55.4 → 55.3 and 20.3 → 20.3 µs at indices 54 and 46. These three
calls share suffix `d72601309ef798bd`. Final reduction passes added
1.0–1.3 µs apiece. Timings vary with scheduling and clocks. We observed
2,842 MHz on the stock run and 2,775–2,842 MHz on the RGB build. These
short traces establish the remaining work, not a regression threshold.

## Accounting for the original runs

All values below are seconds. Positive differences mean PyTorch took longer.
The wall clock runs from the trainer's entry into `main` through the final
checkpoint and reporting. Separate test-set evaluation is excluded.

| Component | Ember | PyTorch | PyTorch − Ember |
| --- | ---: | ---: | ---: |
| Startup | 0.533742 | 1.906324 | +1.372582 |
| First epoch above warm baseline | 0.010850 | 9.007066 | +8.996216 |
| Training, loader | 9.346505 | 10.476276 | +1.129771 |
| Training, excluding loader | 80.307402 | 114.718462 | +34.411060 |
| Validation, loader | 1.220124 | 1.023199 | −0.196925 |
| Validation, excluding loader | 4.269957 | 5.488488 | +1.218531 |
| Checkpoints | 0.249597 | 0.214567 | −0.035030 |
| Remaining wall time | 0.055078 | 0.054513 | −0.000565 |
| **Total** | **95.993254** | **142.888894** | **+46.895640** |

For training, validation and checkpoints we multiply the mean of epochs 2–25
by 25. Adding the first epoch's difference from that mean recovers the actual
25-epoch total without counting the first epoch twice. Remaining time includes
work outside split and checkpoint timers, such as shuffling and logging.
The loader timer covers selecting memory-mapped crops and preparing arrays.
Transfers to and from the GPU, forward and backward passes, optimizer work,
synchronization and host metrics all contribute to the other training time.

**First epoch.** PyTorch's first epoch took 14.284 s against a warm mean of
5.277 s. Ember took 3.827 s against 3.816 s. Of the 8.996 s difference in
first-epoch excess, training excluding loading contributed 8.838 s, training
loading 0.129 s, validation including loading 0.028 s and checkpointing 0.001 s.
PyTorch's first synchronized batch call alone took 8.688 s, about 8.677 s
above its warm mean per update. The warm figure also includes the caller's
metric bookkeeping. Dynamo callbacks totaled 5.638 s across the run and
include recording CUDA graphs. They overlap the measured training time.
The logs cannot isolate pure compiler cost from all first-use costs.

**Variability.** Each entry is a mean ± sample standard deviation over
24 warm epochs. The per-update values divide each epoch's training times by
391, including one partial batch. These describe variation within a single
run of each framework. The two runs occurred in different sessions.

| Warm measurement | Ember | PyTorch |
| --- | ---: | ---: |
| Training + validation + checkpoint (s per epoch) | 3.816 ± 0.121 | 5.277 ± 0.071 |
| Training loader (ms per update) | 0.956 ± 0.071 | 1.072 ± 0.064 |
| Other training (ms per update) | 8.216 ± 0.201 | 11.736 ± 0.145 |

## What Spark captured

We replayed the same shuffled prefix of epoch 1 in fresh processes, using
the same initial weights, 128 RGB crops per batch at 128 × 128, mixed BF16
and SGD. Each process trained for 48 warmup steps. Controls measured steps
49–304 without tracing. Separate traces captured steps 49–80. Within each
framework, the control and trace matched on the parameter hash after warmup
and on the predictions hash for the 32 shared steps.

The batch timer starts after loading and ends after reading the loss and
scores, checking finiteness and computing predictions on the CPU. The
original trainer also updates its confusion matrix outside this batch call.
The controls provide an independent check on the **3.520 ms** warm difference
in the original runs. A short trace cannot partition the original run exactly.

| Mean per full step (ms) | Ember | PyTorch | Difference |
| --- | ---: | ---: | ---: |
| Control call, 256 steps | 8.019 | 11.724 | +3.706 |
| Control call, matched 32 steps | 8.122 | 11.995 | +3.873 |
| Traced call, 32 steps | 7.937 | 11.736 | +3.799 |
| ↳ Covered by at least one kernel | 6.128 | 9.493 | +3.365 |
| ↳ Gaps between kernels | 0.015 | 0.132 | +0.117 |
| ↳ Before the first or after the last kernel | 1.794 | 2.112 | +0.317 |

We merged overlapping CUPTI timestamp intervals before computing coverage.
The gaps and outside time can include transfers, synchronization and host work.
No copy-engine activity was measured separately. Both traced calls were
slightly faster than their control counterparts, illustrating run-to-run
variation. These measurements cannot establish the profiler's overhead.

All 2,624 Ember and 2,880 PyTorch kernels fell within their assigned step
windows, with zero drops. Ember replayed one 82-kernel graph per step.
PyTorch replayed two graphs with 87 kernels combined and launched three
kernels directly. Spark also scoped replay on PyTorch's autograd worker
because external correlation IDs are thread-local. Each batch synchronized
before the next one began. PyTorch had step attribution only. Ember's
operation label covered the whole graph replay.

**Layout and fusion.** The 14 cuDNN NCHW-to-NHWC kernels per PyTorch call
summed to 1.750 ms and seven reverse conversions to 0.317 ms. Kernel names
containing pooling accounted for 3.192 ms in PyTorch versus 1.160 ms in
Ember. Some PyTorch kernels fuse pooling with activation gradients and
index handling. Ember launches separate elementwise work. These symbol
groups have different boundaries, and their summed durations include
small overlaps. They guide experiments, but cannot establish how much
time any single operation could save.

## Changing PyTorch's memory layout

We kept the NumPy loader's NCHW host data unchanged. The additional
`reduce-overhead-cl` experiment uses channels-last GPU input buffers and
convolution weights, retaining logical NCHW indexing. Both GPU strides and
initial weight values were checked. The CPU-to-GPU copy and any associated
reordering remain inside the measured batch call. Changing strides can also
change kernel selection, fusion, rounding and the optimization trajectory.

| PyTorch measurement (mean per step) | Original | Channels last |
| --- | ---: | ---: |
| Control call, 256 steps | 11.724 ms | 10.070 ms |
| Control load + call, 256 steps | 13.323 ms | 11.830 ms |
| Traced call, 32 steps | 11.736 ms | 10.547 ms |
| Time covered by kernels | 9.493 ms | 7.715 ms |
| Time outside kernel coverage | 2.244 ms | 2.832 ms |
| Named cuDNN layout conversions | 21 | 0 |
| All kernels | 90 | 72 |

The explicit cuDNN conversion symbols disappeared. The average untraced
call fell by **1.654 ms**, less than the original conversions' 2.068 ms sum.
Convolution symbols fell by 0.584 ms, pooling symbols rose by 0.539 ms,
and new padding and direct copy kernels took 0.354 ms. During the traced window
kernel coverage fell by 1.778 ms while time outside coverage grew by 0.588 ms.
This supports layout as one contributor to the observed gap. It does not
isolate the cost of a single implementation choice.

We also tried repacking each batch on the CPU before transfer. With that
work charged to the loader, the 256-step mean load + call rose to 16.261 ms
(5.967 ms loading and 10.294 ms in the call). The full channels-last
experiment kept the original host loader.

### Exploratory full run

A separate 25-epoch PyTorch run used channels-last GPU storage throughout,
including partial batches and evaluation. It used the same exported parameters,
optimizer, batch order and dataset manifests as the original PyTorch run.
Both reported one Dynamo graph, zero graph breaks and zero CUDA graph skips.

| Measurement | Ember graph | PyTorch original | PyTorch channels last |
| --- | ---: | ---: | ---: |
| Training wall time including startup (s) | 95.993 | 142.889 | 129.861 |
| Epochs 2–25 including validation and checkpoints (s) | 91.578 | 126.644 | 113.920 |
| Warm difference from Ember (s) | — | +35.066 | +22.342 |
| Final test accuracy | 51.92% | 51.50% | 52.08% |

The warm gap narrowed by **12.724 s (36.3%)**. Including startup and the
first epoch, the gap narrowed by **13.028 s (27.8%)**. Across epochs 2–25,
training excluding the loader fell by 16.272 s, while measured training
loader time rose by 3.786 s despite the same host data path. These were
sequential experiments, one run per configuration. Timing variation and
the changed kernel mix limit causal attribution. The layout experiment was
chosen after inspecting the original results. Its test score is descriptive
and does not establish a quality improvement.

### What remains after the layout change

Of the **22.342 s** warm difference from Ember, training excluding the
loader accounts for **16.763 s** (1.786 ms per update), training loading
for 4.870 s and validation including loading for 0.750 s. Checkpoints
offset 0.040 s. Values are rounded independently. These are measured
epochs 2–25. The 25-epoch baseline used in the accounting table would
assign 17.461 s to training excluding the loader.

In the 32-step traces, PyTorch channels last still averaged 10.547 ms per
call against Ember's 7.937 ms. Kernel coverage differed by 1.587 ms and
time outside coverage by 1.023 ms. PyTorch issued two graph launches
covering 68 kernels plus four direct kernels. Ember used one launch for
82 kernels. The PyTorch pooling family summed to 3.731 ms against
1.160 ms for Ember. That difference alone exceeds the kernel coverage
gap because the grouping includes fused work and other kernel families
offset it. Kernel counts and names cannot establish the remaining cause.

With Spark serving the original logs locally on port 8765, inspect
[Ember graph](http://127.0.0.1:8765/?run=profile-ember-trace-v2&tab=kernels),
[PyTorch NCHW](http://127.0.0.1:8765/?run=profile-torch-trace-v2&tab=kernels),
[PyTorch channels last](http://127.0.0.1:8765/?run=profile-torch-cl-trace-v2&tab=kernels)
and [CPU repacking](http://127.0.0.1:8765/?run=profile-torch-packed-trace-v2&tab=kernels).

## Reproduce the analysis

From this directory, the original training and trace **logs alone** suffice
for the following CPU checks. Use Python 3.11+ and a Spark checkout containing
`native/compare_traces.py`. Paths below identify the local measurements.
No data or GPU work is started by these checks.

```bash
runs=~/dev/data/openimages/runs
spark=~/dev/spark
ember="$runs/oi20-train-20261215T235104Z"
python time_budget.py "$ember" "$runs/oi20-torch-reduce-overhead-train-20261216T143021Z"
python time_budget.py "$ember" "$runs/oi20-torch-reduce-overhead-cl-train-20261216T144541Z"
python -m unittest test_time_budget
python "$spark/native/compare_traces.py" "$runs"/profile-{ember,torch}-trace-v2 \
  --controls "$runs"/profile-{ember,torch}-control-v2
python "$spark/native/compare_traces.py" "$runs"/profile-{torch,torch-cl}-trace-v2 \
  --controls "$runs"/profile-{torch,torch-cl}-control-v2
```

### Collect new diagnostic runs

These commands run GPU training on the prepared OI-20 shards. They require
the same environment as the [comparison](COMPARISON.md#repeat-the-workload)
and a Spark checkout. The build writes a separate instrumented Ember package.
Use a fresh scratch directory. The PyTorch runs use the normal environment.

```bash
spark=~/dev/spark
scratch=$(mktemp -d)
export TORCHINDUCTOR_COMPILE_THREADS=3
python torch_train.py --export-init "$scratch/initial.npz"
EMBER_ROOT="$(cd ../.. && pwd)" "$spark/native/build_python.sh" "$scratch/ember"
for variant in ember torch torch-cl torch-packed; do
  for kind in control trace; do
    (
      unset PYTHONPATH
      backend=torch
      layout=nchw
      case "$variant" in
        ember) backend=ember; export PYTHONPATH="$scratch/ember" ;;
        torch-cl) layout=cl ;;
        torch-packed) layout=packed ;;
      esac
      if [[ "$backend" == torch ]]; then export TORCH_LOGS=cudagraphs; fi
      options=()
      if [[ "$kind" == trace ]]; then options=(--spark-lib "$spark/native/libspark.so"); fi
      python profile_steps.py --backend "$backend" --layout "$layout" \
        --init "$scratch/initial.npz" --run-dir "$scratch/profile-$variant-$kind-v2" \
        "${options[@]}"
    )
  done
done
```

Use `runs="$scratch"` for the trace comparisons above. For the separate
25-epoch layout experiment, follow the full PyTorch training and evaluation
commands in [the comparison](COMPARISON.md#repeat-the-workload), using
`reduce-overhead-cl` with its own caches and fresh run directories. The
short trace windows cannot substitute for that training run.
