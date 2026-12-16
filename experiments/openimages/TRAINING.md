# Training the OI-20 classifier

Run from this directory after [preparing OI-Small](README.md). Use a Python
environment with a GPU-capable Ember wheel built from this checkout. The first
import compiles the extension. The ordinary training commands require no Spark
installation. Use a fresh run directory for each command.
Pass [`--pipeline`](PIPELINE.md) to overlap pinned training uploads with
graph execution using the same wheel. The default remains synchronous.

```sh
python -m unittest test_train
OI_SMOKE=1 python -m unittest test_train.Training
python train.py --limit 136 --run-dir ~/dev/data/openimages/runs/smoke
```

The opt-in test uses five real training and five validation images at 64 px,
with batches of four and one. It compares all parameters after two graph
epochs with eager execution and with a separate process resumed after epoch
one. It also checks that the optimizer changed the parameters.

## Workload

The three blocks each use a 3 × 3 convolution with padding 1, in-place ReLU
and 2 × 2 max pooling. They produce 16, 32 and 64 channels. A flattened input
feeds a 128-unit linear layer, ReLU and 20 logits. Cross-entropy trains this
model with plain SGD at learning rate 0.01. The tape uses BF16 with FP32
parameters. Labels stay int32. Inputs are RGB in [0, 1] with no augmentation.

The default is one OI-Small epoch at 64 px, seed 42 and batch size 128.
The loader uses the same permutation for the same seed and one-based epoch.
Each full training batch replays the graph. Final partial batches and
validation always run eagerly. Mean cross-entropy divides by the actual
sample count. To keep the SGD weight per example constant, multiply the
learning rate for a partial batch by `actual_count / batch_size`. The last
8 pilot examples use 0.000625 and the last 80 OI-20 examples use 0.00625.
Use the same rule in matched PyTorch runs. Use `--mode eager` for direct training.
Each batch copies its mean loss and logits back after GPU submission, so
reported wall time includes waiting for the GPU, loading and host transfers.
Train accuracy uses pre-update predictions. Validation uses the updated model.

## Run files and continuation

The default output is a new UTC-stamped directory under `<root>/runs`.
`metrics.jsonl` contains a run configuration, train and validation summaries,
checkpoint timings and the final elapsed time. Epoch losses weight each batch
by its sample count. Confusion rows are actual class IDs and columns are
predicted IDs. Per-class accuracy is null if a class has no examples.

Each completed epoch replaces `last.npz` atomically. It contains FP32 parameter
arrays and JSON metadata with the configuration, manifest hashes, epoch and
completed update count. Plain SGD has no momentum buffers. The seed and epoch
determine the next shuffle. Resume into a new directory with matching settings.
`--epochs` specifies the total epoch count, including completed epochs.

```sh
python train.py --limit 136 --resume ~/dev/data/openimages/runs/smoke/last.npz --epochs 2
```

## Estimate before full training

```sh
python train.py --size 64 --epochs 1
python train.py --size 128 --epochs 5 --estimate-full
```

Both use only the OI-Small shards. The second command reports startup, the
first epoch, then median times for training, validation and checkpointing
across the remaining epochs. It scales training and validation by the
10× sample ratio, counts one checkpoint per epoch and adds startup and any
positive first-epoch excess once. It reports 25-epoch totals with and without
one optional final test pass, priced like validation. Each range spans the
projections from the individual steady epochs. It measures observed variation
across the pilot. Test data stays unopened.
The estimate assumes similar throughput at the larger working set. Cache
behavior, final partial batches and CPU contention may change it.

Stop and review the estimate. The command cannot start OI-20 training.
Only after that review and preparation of the full subset, the explicit
training and separate final evaluation commands are

```sh
python train.py --full --confirm-full --run-dir ~/dev/data/openimages/runs/oi20
python train.py --full --confirm-full --evaluate-test ~/dev/data/openimages/runs/oi20/last.npz
```

Full mode defaults to 25 epochs at 128 px. Test evaluation requires a matching
epoch-25 checkpoint and performs no updates. Keep the test split out of tuning.

## Pilot results

The local runs `oi-small-64-20261215T231115Z` and
`oi-small-128-20261215T231115Z` used an RTX 5060 Ti under WSL2, NVIDIA
driver 621.40, Mojo 1.2.0, NumPy 2.3.4 and a development build of Ember
based on `48ca627` with the convolution and pooling hooks compiled out.
The extension and trainer SHA-256 prefixes were `0d1795a19a7e` and
`6cffdd468703`. Each epoch covered all 5,000 training and 500 validation
crops, with 40 updates. The commands above used the default graph mode and
seed 42. The one-second telemetry interval yielded only one and three GPU
samples respectively, too few to establish peak memory or utilization.

| Input | Epoch | Train accuracy | Validation accuracy | Validation loss | Train time | Validation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 px | 1 | 7.72% | 9.0% | 2.930 | 0.096 s | 0.009 s |
| 128 px | 1 | 6.06% | 6.4% | 2.973 | 0.379 s | 0.027 s |
| 128 px | 2 | 8.68% | 7.2% | 2.918 | 0.346 s | 0.028 s |
| 128 px | 3 | 11.08% | 15.2% | 2.836 | 0.358 s | 0.022 s |
| 128 px | 4 | 15.24% | 20.6% | 2.738 | 0.345 s | 0.022 s |
| 128 px | 5 | 19.06% | 18.8% | 2.667 | 0.344 s | 0.023 s |

The 64 px run took 0.511 s. The 128 px run took 2.371 s, including 0.422 s
startup and 0.415 s for epoch one with checkpointing. Median times for
epochs two through five were 0.345 s training (about 14,478 crops/s),
0.023 s validation and 0.009 s checkpointing.

**Review before expanding OI-Small.** The projection for 25 OI-20 epochs
is 92.65 s (observed pilot spread 92.34–95.50 s) or 92.88 s with an optional
final test pass (92.57–95.72 s). These projections exclude image downloads,
shard preparation and first-time extension compilation. Only the pilot ran.

### Why scale the last update?

In the original 128 px run (`oi-small-128-20261215T230917Z`), applying
the full learning rate to just eight examples gave each one 16 times the
usual weight. In a replay of epoch five, validation accuracy was 18.0%
before the last update. A full-rate update dropped it to 5.8% and classified
463 of 500 crops as Flower. From the same weights and the same eight samples,
scaling only that update retained 17.0%. The table above uses proportional
updates throughout. Checkpoints identify this policy so older runs cannot
silently resume with different training behavior.

## Optional Spark trace

Use an isolated Ember Python extension compiled with `-D EMBER_SPARK=1`
and linked to the same absolute `libspark.so` supplied below. From this
directory, with Spark checked out under `~/dev/spark`, use a fresh target.

```sh
target=~/dev/data/openimages/runtime/spark-oi20
EMBER_ROOT="$(cd ../.. && pwd)" ~/dev/spark/native/build_python.sh "$target"
PYTHONPATH="$target" python train.py --mode eager --batch-size 4 --limit 12 \
  --spark-lib ~/dev/spark/native/libspark.so --trace-start 2 --trace-steps 2
```

This writes `trace.jsonl` next to the metrics. The window uses one-based global
training step IDs and must fit within one remaining epoch, up to 32 steps.
The CLI rejects tracing during estimation. In graph mode the replay label
applies to the whole graph. Eager mode exposes individual instrumented
operations. Kernels outside those operations can still carry their step ID.
