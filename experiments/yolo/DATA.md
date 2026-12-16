# Whole-image OI-20 detection

This small detection experiment uses the [OI-20 source cache](../openimages/README.md)
and its 20 classes in the same order. It loads the original JPEGs. The
classification crops have already discarded the background and cannot
serve as detection input.

## Prepare and verify offline

Run from `experiments/yolo` with Python 3.11+, Pillow and NumPy.

```bash
python data.py --workers 8
OI_DETECTION_DATA=1 python -m unittest test_detection_data
```

The cache defaults to `~/dev/data/openimages`. The output is in its
`yolo` subdirectory. To use different locations pass `--source` and
`--root`. The optional local-cache test uses the default paths.
The script checks the pinned OI-20 manifests, metadata checksums and
cached JPEG digests. It makes no network requests. Completed split
directories are reused, with IDs, classes and image shard checksums
verified. Use a fresh output directory to rebuild. Keep images and
previews local. See [source credits](../openimages/README.md) for
Open Images and the original image licenses.

We take the first IDs from the existing deterministic, class-balanced
selection in each official split. No image ID occurs twice. At least
one sizable eligible object was required to enter the original selection.
Class frequencies among **all** boxes can be very different.

| Split | Images | Images with multiple boxes | Retained boxes | Occupied target cells |
| --- | ---: | ---: | ---: | ---: |
| Train | 8,192 | 4,341 | 27,061 | 23,654 |
| Validation | 1,024 | 450 | 2,734 | 2,401 |
| Test | 1,024 | 462 | 2,701 | 2,413 |

The official V6 train and V5 validation/test box files provide every
matching class annotation for those IDs. We require confidence 1,
normalized coordinates within the image, and each side at least two
pixels after resizing. Group, depiction and inside flags must all be
zero. We keep occlusions and truncations, and remove exact duplicates.
Full frames are converted to RGB and bilinearly resized to 128 × 128
without padding. The aspect ratio can change. Normalized coordinates
remain the same. The image shards store NCHW uint8. Batch inputs use
float32 in [0, 1].

## Target and loss

Each 8 × 8 grid cell can predict one box. The center selects the cell.
The largest-area box wins a collision, with ties broken by class index
then normalized xyxy coordinates. All retained boxes stay in evaluation.
The 25-channel NCHW target holds objectness, two center offsets in the
cell, square roots of image-relative width and height, and 20 one-hot
class channels. Other entries are zero.

The objective sums weighted squared errors after sigmoid. With P occupied
and M unoccupied cells in an image, the positive object weight is 1/P,
each positive box channel gets 5/P and each positive class channel gets
1/P. Background objectness gets 1/M. Empty cells have no box or class
loss. Denominators are at least one. Batch weights divide again by the
actual image count.

## Scoring and review

```bash
python evaluate.py "$run/val_logits.npy" --split validation
python evaluate.py "$run/logits.npy" --split test
python preview.py "$group/ember" "$group/torch-eager" "$group/torch-compiled-cl" \
    --out "$group/detections.html"
```

Use a fresh output filename for each group. The HTML embeds the first six
test images in fixed order with SVG overlays. The tool checks the classes,
test manifest and logged mAP50 against the logits. Switch runs and move the
confidence slider to inspect up to five boxes at a time. The three strongest
scores stay visible even when there are no detections above the cutoff.
For additional images see [prediction](PREDICT.md).

Decode sigmoid offsets and squared extents, clip boxes to image bounds
and discard zero-area predictions. Each cell proposes its highest-scoring
class, ranked by objectness times class probability. Greedy class-aware
NMS suppresses later boxes with IoU above 0.5. Confidence ties preserve
row-major cell order. Each prediction matches at most one unused box of
the same class in that image, choosing the largest IoU at or above 0.5.

AP50 uses the precision envelope at **all** score ranks. We average over
classes with ground truth. Reported precision and recall pool all classes
at score ≥ 0.1. The display threshold does not alter AP. As a round-trip
check, converting encoded validation targets to logits recovered 2,389
of 2,734 boxes after NMS at that threshold (precision 1, recall 0.874,
mAP50 0.936). This checks the encoding and scoring code and illustrates
collision and suppression losses. It is not a trained model result.

This is a custom positive-image subset metric. Open Images can lack
annotations for visible objects. We have no exhaustive per-image class
verification here, so predictions for unlabeled objects can count as
false positives. No group or class hierarchy scoring is applied. These
figures should not be compared to official Open Images or COCO metrics.
