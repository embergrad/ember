# Deeper detector and longer training

The selected 50-epoch model reached **25.09% validation mAP50** and
**23.62% test mAP50**. The previous checkpoint reached 14.13% on the
same test split. Small objects remain difficult.

These are validation ablations for the [Ember quality detector](QUALITY.md)
on one RTX 5060 Ti under WSL2. Each row starts from seed 42, uses the same
50,000 training images at 128 px, augmentation, BF16 tape, FP32 master
weights, DIoU objective and overlapping uploads. Each epoch consumes 781
batches of 64 images plus 16 remaining images. We used one shared Adam
optimizer for all three graphs, including the tail. The original 12 parameter
arrays match across models. Adding the second head also changes the random
draws used for the residual branch, which is constructed last.

## Validation

We evaluated on 1,024 images at initialization, epoch one and every second
epoch. Each trial retained the trained checkpoint with the highest mAP50,
preferring earlier ties. Across trials we considered models within 0.25
percentage points of the top validation mAP50, preferring fewer false
positives at 15% recall, then higher small-object recall at a budget of
one false positive per image. Comparisons use global score thresholds,
keeping score ties together. Small boxes occupy less than 4% of an image.
The [metric definitions](QUALITY_GUIDE.md#cross-scale-assignment-and-diagnostics)
explain how the 1,260 small annotations are scored.

| Trial | Best epoch | Best mAP50 | Final mAP50 | Small mAP50 | FP/image at 15% recall | Small recall at 1 FP/image |
|---|---:|---:|---:|---:|---:|---:|
| Previous 128 px | 18 | 14.95% | 14.33% | 0.249% | 1.115 | 1.27% |
| Deeper | 16 | 21.89% | 21.37% | 0.293% | 0.490 | 1.83% |
| + Two heads | 16 | 23.24% | 23.16% | 0.378% | 0.576 | 1.27% |
| + Assignment rescue | 20 | 24.37% | 24.37% | 0.451% | 0.443 | 2.22% |
| + LR schedule | 20 | 24.76% | 24.76% | 0.415% | 0.481 | 2.22% |
| + 50 epochs with stretched schedule | 50 | 25.09% | 25.09% | 0.393% | 0.417 | 1.90% |

The largest improvement came from a residual 96-channel 3×3 convolution
at stride 16 with batch normalization initialized at scale 0.1. Adding a
stride-8 sibling head improved overall AP but increased false positives.
Moving collisions to a free cell on the other scale and weighting competing
background cells more heavily improved both. The 20-epoch rate schedule
increased overall AP again, with slightly worse small-box AP and FP rate.
This is one seed and repeated selection on the same validation split.

The extra 30 epochs and later drops improved validation AP by 0.33 points
and reduced false positives at matched recall. The 20-epoch scheduled
alternative found 28 small boxes versus 24 for the longer run under the
same false-positive budget. We retained both checkpoints, evaluating only
the 50-epoch selection on the held-out images for this experiment.

### Frozen operating point

On validation, the best micro F1 among thresholds in increments of 0.01
was 25.47% at **0.94**. We froze that cutoff before testing. On the 1,024
test images it gave 569 true positives and 1,040 false positives for
35.36% precision, 21.07% recall and 26.40% F1. The test annotations include
1,245 small boxes among 2,701 total. Small mAP50 reached just 0.50%.
At a budget of one false positive per image, small recall reached 1.77%.
At matched 15% overall recall, the model produced 0.410 false positives
per image versus 1.075 for the earlier model. Those last two comparisons
use points on the stored prediction curves. The deployment cutoff stays
fixed at 0.94.

## Throughput and resource use

| Trial | Warm train images/s | Inference images/s | Wall s | Sampled peak MiB |
|---|---:|---:|---:|---:|
| Previous 128 px | 19,264 | 30,169 | 56.70 | 3,782 |
| Deeper | 17,419 | 32,517 | 63.06 | 4,156 |
| + Two heads | 14,428 | 27,235 | 79.14 | 4,421 |
| + Assignment rescue | 13,204 | 26,100 | 86.06 | 4,561 |
| + LR schedule | 15,446 | 30,300 | 73.67 | 4,418 |
| + 50 epochs with stretched schedule | 15,304 | 28,821 | 179.68 | 4,198 |

Warm training includes input preparation, transfer and readback after
epoch one. Synchronized validation inference runs from prepared host FP32
batches through host logits, excluding NMS and the initial validation.
The prior row uses the original ReLU order. New runs use the
[pool-first inference order](QUALITY_FAST.md). Wall time includes startup,
graph capture and recapture, training, validation, postprocessing and saves.
Spark sampled whole-device memory at roughly 250 ms intervals. CPU build
activity overlapped some runs, particularly assignment. These single-run
times do not isolate the cost of the different training policies.

## Reproduce

Use the [prepared dataset](QUALITY_GUIDE.md) and an Ember build with a
writable Adam learning rate. Run from `experiments/yolo`, using the prior
`full128` run from the [quality trial commands](QUALITY.md#reproduce-the-trials).
Use fresh paths. Point Spark's local dashboard at the same run root.

```bash
set -e
export SPARK_ROOT="$HOME/dev/spark" OPENBLAS_NUM_THREADS=1
root="$HOME/dev/data/openimages/runs"
d="$root/yolo-depth-v1"
live="$root/yolo-depth-50-live"
opts=(--stage iou --deeper --batch 64 --augment --count 50000 --interval 2)
bash quality_run.sh "$d/deep" "${opts[@]}" --epochs 20
opts+=(--multiscale)
bash quality_run.sh "$d/dual" "${opts[@]}" --epochs 20
opts+=(--assignment)
bash quality_run.sh "$d/assign" "${opts[@]}" --epochs 20
opts+=(--schedule)
bash quality_run.sh "$d/schedule" "${opts[@]}" --epochs 20
bash quality_run.sh "$live" "${opts[@]}" --epochs 50
python depth_report.py "$r/full128" "$d/deep" "$d/dual" "$d/assign" "$d/schedule" "$live" > "$d/report.json"
cat "$d/report.json"
```

The learning rate starts at 0.001 and falls to 0.0003 and 0.0001 at
epochs 13 and 18, or 31 and 44 in the 50-epoch run. Each drop drains and
rebuilds the input pipeline with the same model, optimizer and moments.
Existing graph replays retain the old scalar. During this experiment the
scheduled runs used a new extension with the Adam setter. The
[report](depth_report.py) verifies matching sample orders, manifests,
checkpoint hashes, logged loss and per-class validation AP before the
first change over all shared epochs. The 20-epoch schedule exactly matched
the assignment run through epoch 12. The longer run matched it through
epoch 20, including the checkpoint parameter and running-statistics hash.

After confirming the validation winner and its cutoff, score the selected
model once. The second command reads the saved logits. The prediction
example uses the same fixed threshold.

```bash
bash quality_run.sh "$d/test" --test-checkpoint "$live/best.npz"
python quality_diagnostics.py "$live" --held-out "$d/test"
python predict_quality.py "$live/best.npz" image.jpg --score 0.94
```
