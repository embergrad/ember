# Detector quality and speed

For the subsequent residual model and 50-epoch comparison see
[deeper detector and longer training](DEPTH.md).

The **128 px single-head model** reached **14.13% test mAP50**, up from
2.68% for the [original Ember Adam run](RESULTS.md#adam-follow-up).
It took 56.70 s to train and validate for 20 epochs on 50,000 images.
The comparison combines changes to training data, model, loss, batch size,
checkpoint selection and update count. The improvement cannot be
attributed to any one change.

These are Ember-only experiments on one NVIDIA GeForce RTX 5060 Ti in
WSL2, 2026-12-16. The [original PyTorch comparison](RESULTS.md) uses the
earlier single-scale model and synchronous uploads. The new runs do not
measure PyTorch. See the [experiment guide](QUALITY_GUIDE.md) for
architecture, preprocessing and scoring.

## What changed

We kept the same seed (42), original 12 parameter arrays, BF16 tape,
FP32 master weights, Adam at 0.001 and 1,024 validation images throughout.
For each trial we selected the highest validation mAP50 among trained
checkpoints, keeping the earliest tie. Training restarted from initialization
for every row. Each 8,192-image pilot covered 25 epochs. We evaluated at
initialization, epoch 1 and every fifth epoch.

- **Uploads.** `sync` reran the original training code. `base` used two
  pinned input slots, each with a captured graph, sharing one model and
  one optimizer. All 25 training losses, every validation class AP and
  all 12 final parameter arrays matched exactly. Warm training throughput
  rose 64% and wall time fell from 13.64 to 9.76 seconds. The input
  staging code and checkpoint cadence also changed.
- **Objective.** `bn` added normalization after pools three and four
  and before the last hidden ReLU. `bce` switched objectness and class
  terms to weighted binary cross-entropy, which lowered the best score.
  `iou` kept those terms and added a distance-IoU penalty to coordinate
  loss, yielding the strongest result among these three trials.
- **Resolution and augmentation.** The above trials used 128 px, batch
  128. `smallbatch` changed to batch 64. `scale` kept that batch and
  increased resolution to 160. `aug` added horizontal flips and brightness
  changes at 160. `aug64` and `fastaug` used the same augmentation at
  128 px with batches 64 and 128 respectively. Smaller batches also double
  the number of optimizer updates per pilot epoch.
- **Two heads.** `multi` added a stride-8 small-object branch to `aug`.
  The best validation result was 0.10 percentage point below the single
  head, with lower throughput. The gap is too small to rank the designs
  confidently. We retained the faster single head for the larger dataset.

| Pilot | Best val mAP50 | Epoch | Final val mAP50 | Train images/s | Inference images/s | Wall s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sync | 4.260% | 20 | 3.993% | 17,918 | 34,440 | 13.64 | 3,782 |
| base | 4.260% | 20 | 3.993% | 29,372 | 30,519 | 9.76 | 4,223 |
| bn | 4.661% | 15 | 3.554% | 21,878 | 29,024 | 11.84 | 4,223 |
| bce | 3.900% | 15 | 2.478% | 21,144 | 28,628 | 12.13 | 4,227 |
| iou | 5.137% | 15 | 4.210% | 20,651 | 31,791 | 12.23 | 4,277 |
| smallbatch | 4.936% | 15 | 3.807% | 18,701 | 29,770 | 13.31 | 3,781 |
| scale | 3.667% | 25 | 3.667% | 12,396 | 19,897 | 21.85 | 4,021 |
| aug | 6.775% | 20 | 5.511% | 12,655 | 19,440 | 21.13 | 3,964 |
| aug64 | 8.486% | 20 | 5.302% | 18,982 | 30,512 | 14.57 | 3,798 |
| fastaug | 5.085% | 20 | 4.065% | 20,642 | 30,847 | 13.44 | 4,219 |
| multi | 6.675% | 25 | 6.675% | 10,762 | 17,537 | 27.54 | 3,966 |

## Full training and selection

Both finalists used the 50,000 cached training images, augmentation, one
stride-16 head, normalization, BCE and distance-IoU. Each epoch processed
781 full batches of 64 plus 16 remaining examples. All three graph slots
shared Adam moments, step count and normalization statistics. The runs
covered 15,640 updates over 20 epochs. We evaluated validation at
initialization, epoch 1 and every even epoch, and reserved the test split
for one evaluation of the selected model in this experiment.

| Input | Best val mAP50 | Epoch | Final val mAP50 | Train images/s | Inference images/s | Wall s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 px | 14.947% | 18 | 14.329% | 19,264 | 30,169 | 56.70 | 3,782 |
| 160 px | 13.857% | 14 | 12.162% | 12,571 | 19,615 | 86.53 | 4,670 |

We would prefer a faster 128 px model within 0.25 percentage point of
the highest validation score. Here it led by 1.09 points outright.
Reloading the selected checkpoint reproduced its validation score exactly.
Only that checkpoint was then scored on the 1,024 held-out images.
This split was also used for the earlier baseline study.

Test precision was **3.17%** and recall **34.02%** at score 0.1. Of
28,962 predictions, 919 matched one of 2,701 annotated boxes. The detector
still returns many false positives. AP50 varied widely, from 48.78% for
cats to below 1% for chairs, footwear and windows. This positive-image
subset has incomplete annotations and custom scoring rules.

For a more selective preview, try **`--score 0.79`**. This maximized
micro F1 on the 1,024 validation images over thresholds from 0 to 1
in increments of 0.01, after the same class-aware NMS and IoU matching.
It yielded 426 correct predictions out of 1,714, or **24.85% validation
precision**, 15.58% recall and 19.15% F1 against 2,734 boxes. This
operating point trades recall for fewer false positives. We have no
test-set performance estimate at that threshold.

The [matched inference check](quality_inference.py) compared both models
at 128 px and batch 128 on the same host input arrays. The original
averaged 34,248 images/s and the selected detector averaged 31,083
images/s, **9.2% lower**. We alternated order over 12 timed passes of
the validation split after two warm passes. The original synchronous
model remains available for speed comparisons.
See the [separate inference optimization](QUALITY_FAST.md) for a faster
evaluation path and its matched controls.

## Measurement boundaries

Warm training uses every epoch after the first, including gathering,
augmentation, uploads, forward, backward, updates, synchronized loss
and logits, finiteness checks and final queue drain. Staging overlaps
computation, so subtracting its duration would overstate speed. Warm
inference uses all validation batches after initialization, from host
FP32 input through host FP32 logits, excluding data preparation, loss
and postprocessing. These are batch throughput measurements.

Wall time includes loader checks, initialization, graph capture, training,
validation with postprocessing and checkpoint writes. It excludes
interpreter startup, offline dataset preparation and the final test.
Spark sampled total device VRAM at a requested 250 ms cadence. Other
processes and allocations between samples can affect observed peaks.
There was one run per configuration. Early pilot controls overlapped
CPU dataset preparation, and the BN inference implementation switched to
equivalent direct NCHW evaluation from the IoU trial onward. Compare
small timing differences cautiously.

## Reproduce the trials

Use the [prepared data](QUALITY_GUIDE.md) and a fresh directory, from
`experiments/yolo`. The measured runs used Ember's development 0.4.6 wheel
with GPU sources from `fa6d9f2`, Mojo 1.2.0, MAX 26.7.0 and NumPy 2.3.4.
The [source comparison](RESULTS.md#provenance) records the same extension
and initialization hashes. Source hashes are stored per run. Some harness
and model features were added between trials.

```bash
set -e
export SPARK_ROOT="$HOME/dev/spark"
r=$(mktemp -d)
python train.py --export-init "$r/initial.npz"
python "$SPARK_ROOT/telemetry/sample.py" --count 0 --interval 0.25 > "$r/sync.gpu" &
sampler=$!
trap 'kill "$sampler" || true' EXIT
python train.py --mode ember --init "$r/initial.npz" --optimizer Adam \
  --epochs 25 --run-dir "$r/sync"
kill "$sampler"
trap - EXIT
mv "$r/sync.gpu" "$r/sync/gpu.jsonl"

for stage in base bn bce iou; do
  bash quality_run.sh "$r/$stage" --original-inference --stage "$stage"
done
opts=(--original-inference --stage iou)
bash quality_run.sh "$r/smallbatch" "${opts[@]}" --batch 64
bash quality_run.sh "$r/scale" "${opts[@]}" --size 160 --batch 64
bash quality_run.sh "$r/aug" "${opts[@]}" --size 160 --batch 64 --augment
bash quality_run.sh "$r/aug64" "${opts[@]}" --batch 64 --augment
bash quality_run.sh "$r/fastaug" "${opts[@]}" --augment
bash quality_run.sh "$r/multi" "${opts[@]}" --size 160 --batch 64 --augment --multiscale

for size in 128 160; do
  bash quality_run.sh "$r/full$size" "${opts[@]}" --size "$size" --batch 64 \
    --augment --count 50000 --epochs 20 --interval 2
done
python quality_report.py "$r" sync base bn bce iou smallbatch scale aug aug64 \
  fastaug multi full128 full160 > "$r/report.json"
winner=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$r/report.json")
python quality_threshold.py "$r/$winner"
bash quality_run.sh "$r/test" --test-checkpoint "$r/$winner/best.npz"
python quality_inference.py "$r/sync/final.npz" "$r/full128/best.npz"
```

The [validator](quality_report.py) checks run identity, permutations,
step counts, manifests, checkpoint hashes and baseline parity. The selected
NPZ stores parameters and running statistics for inference. It omits Adam
momentum and cannot resume training exactly.
