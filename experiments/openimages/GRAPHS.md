# OI-20 CUDA graph boundaries

Combining the PyTorch forward, backward and SGD update into one CUDA
graph saved host submission time. **We measured no corresponding
improvement in synchronized training time** on this RTX 5060 Ti.

## What the real training traces show

The [existing profile](SPARK_PROFILE.md) covers 32 full batches after
48 warmups. Spark found one Ember replay with 82 kernels in each batch.
PyTorch 2.15 in channels-last `reduce-overhead` mode replayed two graphs
with 25 and 43 kernels. Four additional kernels ran outside them.

Within the first-to-last kernel span, the mean time uncovered by any
kernel was 15.4 µs for Ember and 486.6 µs for PyTorch. The calculation
merges overlapping intervals. In PyTorch, 339.4 µs fell between the first
copy-related kernel and the forward graph, and 114.5 µs between SGD and
the final score conversion. Only **16.0 µs** fell between the end of the
forward graph and the beginning of the backward graph after excluding
the intervening kernel. Uncovered intervals may contain memory copies,
host-side synchronization or other activity. Kernel timestamps alone
cannot identify idle hardware or charge these intervals to CUDA graph
launches.

## Change the boundary while keeping the work fixed

[The diagnostic](profile_graphs.py) compiles the BF16 model and loss
with Inductor and AOTAutograd, disabling Inductor's own graph capture.
Manual CUDA graphs then control the placement of boundaries. Each mode
uses its own model and buffers with the same exported Ember parameters,
channels-last device strides, NCHW host batches, cross entropy and SGD.
After five setup calls and capture, each copy restores the original
parameters. This model has no stateful buffers or optimizer momentum.

All three modes consume the same epoch-one data in lockstep. Each batch
is loaded once outside timing. The execution order cycles through all
six permutations. After 48 warmups, each mode ran 240 untraced batches,
40 in each order. Times below are means in milliseconds.

| Placement | Host submission | Synchronized call | Paired call difference from single, p10 / p50 / p90 |
| --- | ---: | ---: | ---: |
| One graph including SGD | 0.045 | 9.797 | — |
| Forward graph, backward with SGD graph | 0.053 | 9.694 | −0.964 / −0.066 / +0.668 |
| Forward graph, backward graph, eager SGD | 0.180 | 9.732 | −0.969 / −0.009 / +0.752 |

Submission measures the host time spent replaying the graph or graphs
and submitting any eager update. It can overlap device work. The
synchronized call also includes host input copies, loss readback, score
conversion and readback, finite checks and argmax. The paired differences
span both signs. The small differences in means provide little evidence
for prioritizing graph consolidation. This test excludes startup, capture,
loading and tail batches.

## Verify the controls

A separate process repeated 48 warmups and traced 32 batches in each
mode. All 7,008 kernel records matched step scopes and synchronized
windows with zero drops. The three capture patterns contained 71, 25 + 46,
and 25 + 45 graph kernels per step, respectively. All modes ran the same
73 kernel names in the same order. The sequence matched the original
72-kernel compiled channels-last run except for one additional
`memset32` at zero-based position 27. The two split controls had 5.9
and 5.7 µs of uncovered time between graphs. Manual replay also bypasses
some automatic capture and autograd dispatch, so this experiment
isolates the boundary within those controls.

The modes matched every loss and predicted class, including during
warmup. Their parameter hashes agreed after warmup and at the end of
each run, and changed across both intervals. The traced warmup and final
hashes matched the original compiled channels-last run.

## Reproduce

Run these checks with NumPy from `experiments/openimages` on existing logs.

```bash
r="$HOME/dev/data/openimages"
python -m unittest test_graph_report
python graph_report.py "$r"/runtime/graph-{control,trace} \
  "$r"/runs/profile-{ember,torch-cl}-trace-v2
```

For fresh GPU measurements follow the [profile setup](SPARK_PROFILE.md#collect-new-diagnostic-runs)
for the initializer and original traces. Continue in that shell with
PyTorch 2.15, without the Ember-specific Python path.

```bash
python profile_graphs.py --init "$scratch/initial.npz" --run-dir "$scratch/graph-control"
python profile_graphs.py --init "$scratch/initial.npz" --run-dir "$scratch/graph-trace" \
  --spark-lib "$spark/native/libspark.so"
python graph_report.py "$scratch"/graph-{control,trace} \
  "$scratch"/profile-{ember,torch-cl}-trace-v2
```

The [report](graph_report.py) checks this particular kernel sequence.
A different software stack or GPU may require revisiting it. Spark step
IDs in the controls encode the batch number times ten plus 1, 2 or 3
in table order.
