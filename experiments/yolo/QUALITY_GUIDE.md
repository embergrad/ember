# Improving the OI-20 detector

Use this Ember experiment to compare normalization, loss functions, data
augmentation and prediction scales. [Measured results](QUALITY.md) track
validation separately from the single held-out evaluation. For the original
matched PyTorch experiment see the [single-scale control](README.md).

## Prepare the cached frames

From `experiments/yolo`, use the Python environment for this Ember
checkout, NumPy and Pillow. Training requires an NVIDIA GPU. The following
commands read only the [existing Open Images cache](DATA.md).

```bash
python data.py
python quality_data.py --workers 6
OI_DETECTION_DATA=1 python -m unittest test_detection_data test_quality_data
python -m pytest -q test_predict.py test_predict_quality.py
```

The expanded on-disk cache occupies about 6.2 GiB under
`~/dev/data/openimages/yolo-family`. Keep both sets of shards. The
original single-scale 8,192-image runs without augmentation read the
original shards. The expanded loader uses memory-mapped RGB bytes, stores
box assignments sparsely and fills float32 batch buffers on demand.
It does not load the full dataset onto the GPU.

We keep all 50,000 training IDs in their original deterministic order,
including the first 8,192 pilot images. There are 165,030 eligible
training boxes. We retain the exact 1,024 validation and 1,024 test frames
and their boxes. For both resolutions, the minimum normalized side
length stays at 2/128. We resize each original JPEG directly to 128 or
160 pixels using bilinear interpolation. At 128 pixels the pilot images,
targets and weights match the originals byte for byte with augmentation
disabled. The loader verifies pinned annotation and image checksums.

`--augment` applies a horizontal flip with probability 0.5 and multiplies
all three channels by a shared brightness factor sampled uniformly from
0.8 to 1.2, clipped to [0, 1]. Both choices are deterministic for the
seed, epoch and image index, independent of the order batches arrive.
A flip recomputes the center as `1 − x` before assigning grid cells.
Validation, testing and epoch-zero checks never use augmentation.

## Architecture and loss

The [quality model](quality_model.py) starts with the same twelve parameter
arrays as the [single-scale control](ember_model.py). A seed sets their
initial values before any extra layers are built. Input resolution changes
the number of cells without changing the backbone's parameter count.

| Stage | Change from the previous stage |
| --- | --- |
| `base` | Original stride-16 detector and weighted sigmoid squared error |
| `bn` | Add three channel-wise batch normalization layers |
| `bce` | Use binary cross-entropy on objectness and class logits |
| `iou` | Add a distance-IoU penalty to positive cells |

Batch normalization follows the third and fourth max pools and precedes
the last hidden ReLU. Each post-pool layer operates on a quarter of the
pre-pool pixels and keeps ReLU adjacent to pooling for fused backward
execution. During training, the implementation reshapes the channels-last
activations into a contiguous matrix with one row per pixel. This allows
Ember's parallel column sums to compute channel means and centered second
moments. The BF16 tape uses population variance, epsilon `1e-5`, trainable
scale and shift. Each training replay updates FP32 running statistics with
10% of the current mean and sample variance, including the `n/(n−1)`
correction for variance. Both upload slots share these buffers and Adam
state. Checkpoints include the running statistics. Inference reads them in
NCHW layout with no updates.

The [objectives](quality_loss.py) keep the same box targets and background
mask. For logit `z` and binary target `t`, cross-entropy uses
`max(z, 0) − z·t + log(1 + exp(−|z|))`. The implementation expresses the
maximum as `(z + |z|)/2` so its derivative at zero is 0.5. At an occupied
cell the target class has weight 1 and each of the 19 other classes has
weight 0.1. Background cells contribute only objectness.

The IoU stage keeps the weighted squared error on center offsets and
square-root dimensions. Each positive cell adds twice
`1 − IoU + squared center distance / squared enclosing diagonal` before
positive-count and batch normalization. Offsets in the same cell share
an origin, so their difference divided by the head's grid width gives the
normalized center displacement. Squaring the dimension predictions recovers
relative width and height. Union area and squared diagonal have a floor of
`1e-6` to keep empty cells finite before masking.

With `--deeper`, the normalized backbone adds a residual block just before
the stride-16 projection. A bias-free 96-channel 3×3 convolution and batch
normalization feed a skip addition followed by ReLU. The new normalization
scale starts at 0.1. The block adds 83,136 trainable parameters and runs on
the smallest feature map, 8×8 at 128 px. Older checkpoints omit this block.

With `--multiscale`, a second branch takes the stride-8 features after the
third pool and normalization. A 64-channel 3×3 convolution and ReLU feed
a 1×1 projection to 25 logits. The original stride-16 branch stays intact.
Outputs concatenate the fine grid first and the coarse grid second in
`[batch, 25, 1, cells]` order. At 128 px the two grids contribute 256 and 64
cells. At 160 px they contribute 400 and 100. The loss scales center
displacements separately for the two grids.

In two-head mode a normalized box area below 0.04 selects the fine grid.
All other boxes go to the coarse grid. We resolve same-cell collisions by
area within each head and normalize the [target weights](DATA.md) across
both heads. Evaluation ranks every valid cell across heads, applies one
class-aware NMS per image and scores every eligible ground-truth box.
A score threshold only affects displayed detections and precision/recall.
It never truncates the AP ranking.

## Run and compare validation trials

Use fresh output directories. With a local Spark checkout the wrapper
collects device telemetry every quarter second. Run one job at a time.
The example below includes two larger 20-epoch runs. For a smoke test
run only the base trial with `--epochs 2`.

```bash
export SPARK_ROOT="$HOME/dev/spark"
out=$(mktemp -d)
bash quality_run.sh "$out/base" --stage base
opts=(--stage iou --count 50000 --augment --batch 64 --epochs 20 --interval 2)
bash quality_run.sh "$out/full128" "${opts[@]}" --size 128
bash quality_run.sh "$out/full160" "${opts[@]}" --size 160
python quality_report.py "$out" base full128 full160
python quality_evaluate.py "$out/full160/best_logits.npy" --split validation --size 160
```

Use `--sync` for the synchronous upload control, or add `--multiscale`
to a normalized model to compare both heads. Pass the same size and
`--multiscale` to `quality_evaluate.py` when scoring that trial.
Training validates at
initialization, epoch one, each interval (default five) and the last
epoch. It saves the best post-training validation checkpoint in
`best.npz` and the last in `final.npz`. Only full training runs enter
selection. A faster 128px run within 0.25 AP percentage points of the
best validation result may be preferred. Use the report's selected
directory name as `winner` below.

## Score once and inspect predictions

Freeze the checkpoint choice before using the test split. Supply the
baseline Ember Adam run from the [original experiment](README.md) to
compare against the selected checkpoint on identical test images.

```bash
python quality_threshold.py "$out/$winner"
python quality_train.py --test-checkpoint "$out/$winner/best.npz" --run-dir "$out/test"
python preview_quality.py "$baseline_adam/ember" "$out/test" --out "$out/preview.html" --score 0.79
python predict_quality.py "$out/$winner/best.npz" photo.jpg --score 0.79
```

The example uses the **0.79** cutoff that maximized micro F1 on the
selected 128px model's validation grid. For another checkpoint use its
own validation result. The preview applies the same slider to both models.
The cutoff has no effect on mAP50, which uses the full ranking.

The local HTML compares the first six test frames in fixed order. It
checks both logged mAP50 values against the saved logits. Switching the
run or moving the confidence slider changes the displayed predictions.
The page embeds the original photos and should remain local.

Prediction reads the architecture, input resolution, class order and
running statistics from the checkpoint. It defaults to CPU. Add
`--device gpu` for GPU inference. Supply multiple image paths for one
JSON line per image with scores and `[left, top, right, bottom]` in
original raster pixel coordinates. Match training by using unrotated
raster data without EXIF auto-rotation. These are experimental predictions
on a partially annotated subset. Inspect false positives and missed boxes
alongside the aggregate score.

## Cross-scale assignment and diagnostics

The [depth comparison](DEPTH.md) uses `--deeper` for added capacity.
Use `--multiscale --assignment` to opt into collision rescue. Both heads
first reserve their usual cells, largest area first within each scale.
For each displaced object, try the other head at the same normalized
center, recomputing the center offsets. An occupied cell is never
replaced. Of 165,030 training boxes at 128px before flips, the original
two-head assignment retains 158,226. Rescue adds 5,726 and leaves 1,078
unrepresented. Evaluation still uses all eligible annotations.

An alternate center that remains background receives four times a
regular negative's objectness weight, once per cell, to discourage
duplicates. Negative weights still sum to one per image before batch
averaging. The decoder and checkpoint format are unchanged.

Run `python quality_diagnostics.py "$previous/full128" "$out/$winner"`
on training directories to compare validation predictions. Small means
less than 4% of normalized image area. Match predictions to all annotations
once at IoU 0.5. Small-object AP ignores correct larger-object matches,
retains all false positives and averages over classes with small targets.
This is a dataset-specific measure, distinct from COCO AP.

The comparison reports false positives at the first score cutoff to
reach 15% overall recall, and small-object recall at the most inclusive
cutoff allowing at most one false positive per image on average. Equal
scores stay together. The validation micro F1 grid prefers higher cutoffs
on ties. After freezing the winner and scoring once, apply that cutoff
to saved held-out predictions with
`python quality_diagnostics.py "$out/$winner" --held-out "$out/test"`.
To compare two frozen runs visually, pass their test directories to
`preview_quality.py` and set `--score` to the new validation cutoff.
Add `--baseline-score` for the previous model's validation cutoff.
Switching checkpoints or selecting **Reset score** then restores each
model's own display cutoff. The matched metrics above the photos use
all 1,024 held-out frames and stay fixed as the slider moves.

For progressive runs, audit validation predictions separately. The low
phase reads `low_best.npz` and `low_best_logits.npy` at 128px. The high
phase reads `best.npz` and `best_logits.npy` at the final resolution.
Both verify the checkpoint's own validation manifest and class order.

```bash
python quality_diagnostics.py "$run" --low
python quality_diagnostics.py "$run"
```

Select using validation before scoring held-out images. Add `--held-out
"$test_run"` to the corresponding command above to audit saved test logits.
The preview gets the resolution from each test run independently and
requires exact agreement on ordered IDs and ground truth.

For live monitoring use a fresh output directory directly inside Spark's
watched folder. From the Spark checkout run
`python3 dashboard/serve.py --runs ~/dev/data/openimages/runs`.
Start training via `quality_run.sh` as above and open
[Spark](http://127.0.0.1:8765/). Training logs update each epoch, and
the GPU tab shows telemetry sampled every quarter second. The precision
and recall in this live view use the logged score threshold (0.1),
which differs from the later validation-selected operating point.

## Higher resolutions and crop augmentation

After running `quality_data.py`, use the existing JPEG cache and
annotation manifests to prepare larger frames. Each resolution uses
a separate checksummed uint8 array. Preparing the full training split
leaves the pilot arrays unchanged. These commands require no downloads.

```bash
python prepare_hires.py --sizes 256 320 448
python prepare_hires.py --full --sizes 256
# Only for final held-out evaluation at the selected resolution
python prepare_hires.py --test --sizes 256
```

By default the first command uses the same 8,192 training IDs as the
original pilot and the same 1,024 validation IDs. The second uses all
50,000 training IDs. Each image is resized directly from its verified
original JPEG, without upsampling the 128px inputs. Allow about 10 GiB
for these pilots and another 9.2 GiB for full 256px training.

Add `--geometry` alongside `--augment` for deterministic training-only
crop jitter. After the optional flip, each image takes a square crop
with integer side sampled uniformly from 81.25% to 100% of the frame,
translated by up to 1/16 of the frame in each direction. Output pixel
centers use nearest-neighbor sampling with RGB 114 padding before the
brightness adjustment. Boxes follow the same flip and crop, are clipped
to the new frame and retained when at least half the area remains.
If none survive, use the unwarped frame and original targets. Recompute
scale and cell assignment after these transforms. Epoch zero, validation
and test use unaugmented inputs.

### Optional CPU NMS

To accelerate class-aware suppression, compile the local helper with
floating-point contraction disabled. Use the same setting throughout a
timed comparison, including PyTorch runs.

```bash
libdir=$(mktemp -d)
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared nms.cpp -o "$libdir/oi20-nms.so"
export OI_NMS_LIB="$libdir/oi20-nms.so"
python -m pytest -q test_quality_data.py
```

Only set this variable to a trusted library you built. Unset it for the
NumPy implementation. Both implementations keep the full ranking and
use stable score order across the two heads. The NumPy fallback processes
at most 256 candidate rows at a time for each class. Larger frame sizes
decode in chunks of at most 32 images.

### Optional native CPU batch preparation

The expanded detector dataset uses NumPy by default. From
`experiments/yolo`, build the [native loader](loader.cpp) with a C++17
compiler and opt in before starting the training process.

```bash
export OI_LOADER_LIB
OI_LOADER_LIB=$(bash build_loader.sh)
export OI_LOADER_WORKERS=4
python -m pytest -q test_quality_loader.py
```

The script prints the absolute path of a fresh shared library optimized
for this CPU. Build again on another machine. Only load a library you
trust. Both Ember and PyTorch trainers use these settings, independently
of the CPU NMS helper. An unavailable or incompatible library fails
explicitly. Run `unset OI_LOADER_LIB OI_LOADER_WORKERS` to restore NumPy.
The original v1 dataset keeps its precomputed data path.

The worker count ranges from 1 to 16, including the calling thread.
Each dataset lazily starts up to that many workers minus one, and
`dataset.close()` joins them. Every call finishes before handing the
buffers back for upload. The loader keeps NumPy's seeded random draws,
then writes pixels, targets and weights directly to the existing
contiguous float32 buffers. It fuses crop sampling, flipping, padding,
brightness and clipping, and applies the same assignment and weighting
rules to the transformed boxes. Keep one caller per dataset.

To check a complete shuffled 50,000-image epoch and its final 16-image
batch without training, run the following with a fresh directory.

```bash
export SPARK_ROOT="$HOME/dev/spark"
python loader_parity.py --run-dir "$HOME/dev/data/openimages/runs/yolo-loader-parity-50k"
```

The [verification script](loader_parity.py) compares every output bit
and records SHA-256 digests, the order hash, build identifiers, CPU fill
times and GPU telemetry in Spark. Per-batch throughput excludes the
comparison and hashing work. Use the [training comparison](LOADER.md)
for end-to-end throughput.
