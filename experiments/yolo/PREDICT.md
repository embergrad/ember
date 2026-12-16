# Predict on your own images

From `experiments/yolo`, use the same Python environment as training, with Ember,
NumPy and Pillow. No dataset or PyTorch installation is required for prediction.

```bash
python predict.py /path/to/final.npz photo.jpg other.jpg
python predict.py /path/to/final.npz photo.jpg --device gpu --score 0.05
```

The CPU is the default. Both modes use Ember BF16 inference and accept a trained
`yolo-grid8` checkpoint in the shared NPZ format. Each output line is a JSON object
with `image`, `width`, `height` and `detections`. A detection contains `class`, `score`
and `xyxy` (left, top, right, bottom in the original image's pixel coordinates).
Boxes have floating-point edges. Images are read as stored, without EXIF rotation,
converted to RGB, resized directly to 128 × 128 with bilinear interpolation and
scaled to [0, 1].

Each grid cell contributes its best class. Score is sigmoid objectness multiplied
by that class's sigmoid output. The default cutoff is 0.1. Same-class boxes with
IoU above 0.5 are suppressed in descending score order. Lowering the cutoff shows
more low-confidence candidates. A score of zero as the cutoff retains the
evaluation candidates after suppression. This experimental detector can miss
objects and return false positives. Treat scores as ranking signals.
