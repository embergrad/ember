# Overlapping training uploads with CUDA graphs

The [trainer](train.py) defaults to synchronous input copies. The
`--pipeline` experiment keeps two captured training graphs and two
page-locked image and label slots. It requires a separate build, extra
GPU memory and about 48 MiB of pinned memory at batch 128 and side 128.
The host must support CUDA host memory registration. These costs and the
single-device evidence are why this remains opt-in.

## What overlaps

1. Prepare and upload the first batch before replay. Both graphs use
   the same model parameters and plain SGD. Each has its own inputs,
   loss, scores and capture allocations.
2. Launch one update and gather the next batch from the same permutation.
   The [staging code](pipeline.py) normalizes uint8 images directly into
   the alternate FP32 slot. It copies int32 labels in the same order.
3. The [private bridge](../../python/ember/_ext.mojo) issues both copies
   on a separate nonblocking stream. It synchronizes and destroys that
   stream before returning, including when a copy fails. This host wait
   can overlap the current graph. Stream setup and teardown are included
   in training time. No device addresses cross the Python boundary.
4. Read the current loss and scores, check finiteness and update metrics
   before launching the next optimizer step. A partial batch uses the
   original eager step and proportional learning rate. Validation and
   held-out evaluation use the synchronous path.

The trainer registers dedicated host memory outside capture and releases
it on exit. Checkpoints contain the same model and epoch state. The run
event records `upload_protocol=pinned-double-buffer`. Training `load_s`
measures CPU staging that can overlap device work. Use the complete
`elapsed_s` for throughput. The synchronous comparison and time-budget
tools reject these runs because subtracting staging would count the
overlap incorrectly. The standard `--spark-lib` per-step trace also
requires synchronous uploads.

## Reproduce the pilot

Use the prepared OI-Small shards, the matching installed Ember dependencies
and stock Mojo 1.2.0. In WSL from the repository root, build a separate
extension in a fresh directory. Adjust the CUDA driver path for other
installations. The ordinary extension omits the experiment.

```bash
target=$(mktemp -d)
cp -r python/ember "$target/"
mojo build -I . "$target/ember/_ext.mojo" --emit shared-lib \
  -D EMBER_OI20_UPLOAD=1 -Xlinker /usr/lib/wsl/lib/libcuda.so.1 \
  -o "$target/ember/_ext.so"
export PYTHONPATH="$target"
cd experiments/openimages
OI_UPLOAD=1 python -m unittest test_pipeline
out=$(mktemp -d)
for run in sync1 pipeline1 pipeline2 sync2; do
  flags=()
  if [[ $run == pipeline* ]]; then flags+=(--pipeline); fi
  python train.py --size 128 --epochs 5 "${flags[@]}" --run-dir "$out/$run"
done
python train.py --size 128 --epochs 6 --resume "$out/sync1/last.npz" \
  --pipeline --run-dir "$out/pipeline6"
python train.py --size 128 --epochs 6 --resume "$out/pipeline1/last.npz" \
  --run-dir "$out/sync6"
```

## Local results

On 2026-12-16 on a GeForce RTX 5060 Ti under WSL2, we ran the four
fresh processes above on one development build with both [RGB kernel
changes](OPTIMIZATIONS.md), before pooling fusion and additional bridge
argument checks. Extension SHA-256 was
`141abffc627b46f2c7f82d006dfe7e27cf0c3bf02924c385b14c47eae6a8a01d`.
Each epoch used 5,000 training and 500 validation images, including tails
of 8 and 116. Warm columns are means for epochs 2–5. Trainer wall includes
startup, five epochs, validation and checkpoints through the final event.

| Run | Startup (ms) | Warm training (ms) | Warm validation (ms) | Trainer wall (s) |
| --- | ---: | ---: | ---: | ---: |
| Synchronous 1 | 467 | 324.07 | 23.13 | 2.299 |
| Pipeline 1 | 493 | 213.94 | 22.56 | 1.763 |
| Pipeline 2 | 491 | 213.38 | 25.24 | 1.757 |
| Synchronous 2 | 444 | 313.37 | 21.34 | 2.199 |

Mean warm training fell from 318.72 to 213.66 ms per epoch, **1.49×
throughput**. Validation averaged 22.24 versus 23.90 ms on unchanged
code. Two pairs on this short pilot cannot resolve that difference.
Losses and confusion matrices matched exactly on every split and epoch.
Each final checkpoint array, including metadata, matched byte for byte
after loading the NPZ. Resuming in the opposite mode produced matching
epoch-six checkpoints. A separate 336-image smoke run covered a tail of
80 images.

### Transfer evidence

In a separate diagnostic, enable `SPARK_MEMCPY=1` and set `SPARK_TRACE`
to a fresh file for [Spark](https://github.com/nico-byte/spark/blob/main/native/MEMCPY.md)
with memcpy support. Run `--pipeline --size 128 --epochs 2 --limit 4096`.
Bracket the second training split alone with `spark_start` and
`spark_stop`, using one external step scope for the entire split. This
avoids assigning a prefetched transfer to the optimizer step in flight.

The trace contained 2,624 kernels from two alternating graphs and 128
copies, with zero dropped records. All 32 image transfers were 24 MiB.
The initial upload preceded compute. **All 31 remaining uploads overlapped
device kernels**, covering 97.52% of those transfers' combined duration.
We intersected the H2D intervals with the union of kernel intervals.
Average image transfer duration was 0.883 ms. This diagnostic demonstrates
overlap. The untraced controls above measure the combined effect of
pinning, staging, overlap and the extra graph.
