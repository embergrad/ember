# OI-20 crop classification

See [training, checkpoints and runtime estimates](TRAINING.md) after preparing the pilot.
The [framework comparison](COMPARISON.md) covers Ember graph mode, PyTorch eager
and compiled PyTorch on the full subset.

This experiment classifies a supplied object crop. It does not evaluate detection
or multilabel prediction on whole images. The 20 output classes in index order
are Dog, Cat, Horse, Bird, Dessert, Car, Bicycle, Truck, Motorcycle,
Fixed-wing aircraft, Chair, Bottle, Footwear, Table, Dress, Flower, Tree,
Building, Boat and Window.

## Prepare the pilot

Run inside this directory using Python 3.11+, NumPy, Pillow, requests and curl.
Data defaults to `~/dev/data/openimages` on WSL ext4. Pass `--root PATH` on
each command to change it.

```sh
python prepare.py manifest
python prepare.py pilot
python prepare.py verify-pilot
python -m unittest test_data
```

The first command downloads only the class map and box CSVs (about 2.4 GB),
checks their published MD5 values and pins each manifest with SHA-256.
The second fetches only the 5,000 training and 500 validation JPEGs in
the pilot. Rerun the same command after interruption. Downloads use up to
24 threads by default (`--workers N`). Valid cached JPEGs are reused by
SHA-256 and shards are rebuilt. Verification needs no network.

After reviewing the training estimate, `python prepare.py full` expands
the same selection to 50,000 train, 5,000 validation and 5,000 test crops.
This fetches up to 54,500 more JPEGs. Use `python prepare.py verify-full`
to recheck. Keep test images out of tuning and model selection.

## Sampling and layout

Use the official splits. Require confidence 1, normalized valid bounds,
each side at least 8% of its image dimension and area at least 2% of the
image. Reject groups, depictions and inside views. Keep the largest
eligible box per class and image. Occlusions and truncated objects remain
eligible. Crops may include other objects.

Within each class sort by SHA-256 of `oi20-42:` followed by the image ID.
In each round take one unused image per class, starting with the scarcest
classes. Skip exhausted classes. Check that all 60,000 IDs are distinct.
The resulting training and test sets have 2,500 and 250 examples per
class respectively. Validation has 141–268 per class. The pilot takes
the first 250 training and 25 validation samples per class.

Each split JSON records classes, counts and ordered source IDs with
normalized boxes in left, top, right, bottom order. Round coordinates to
pixels, crop, convert to RGB and resize directly to 128 × 128 with bilinear
interpolation. The pilot's 64 × 64 inputs come from those same pixels.
The `pilot/` and `full/` directories store memory-mapped NumPy shards per
split and size. `loader.Dataset.batch(indices)` gathers contiguous NCHW
float32 images scaled to [0, 1] and int32 class indices. The manifest
digest identifies the ordered selection independently of resolution.
Record the resolution separately when saving training state.

## Sources and credits

The [Open Images download page](https://storage.googleapis.com/openimages/web/download_v7.html)
links the V7 boxable-class map, V6 train boxes, V5 validation/test boxes
and the [selective CVDF download method](https://github.com/openimages/dataset/blob/master/downloader.py).
Use the original [Open Images credits and licensing information](https://storage.googleapis.com/openimages/web/factsfigures.html)
and individual image metadata when sharing images. Keep cached sources,
manifests and derived crops outside the repository.
