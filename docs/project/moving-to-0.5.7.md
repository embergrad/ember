# Moving to 0.5.7

Ember 0.5.7 adds [grouped transfers](../guide/grouped.md) for GPU training and
[ONNX export and import](../guide/onnx.md). Both are optional Python features. Existing training
code and defaults stay as they are.

```sh
pip install ember-mojo==0.5.7
```

The toolchain stays at `mojo==1.3.0` and `max==26.8.0`. If you come from 0.5.5 or earlier,
read [Moving to 0.5.6](moving-to-0.5.6.md) first.

## What is new

- `ember.data.GroupedStep` uploads several mini-batches together and reads their losses once.
  Every mini-batch still gets its own update.
- `ember.onnx.export` and `ember.onnx.load` exchange `Sequential` models with a fixed
  input shape. Install them with `pip install "ember-mojo[onnx]"`.
- The guides show how to [resume across a learning-rate change](../guide/save-load.md#resume-a-schedule)
  and train [shared and detached branches](../guide/training.md#share-a-value-between-branches).

## If you have checkpoints from 0.5.6

The file formats are the same. Load the model and optimizer with `ember.checkpoint.load`, then
the schedule, as before. Build a new `GroupedStep` or captured step after you restore the
optimizer.

## If you use ONNX

An ONNX file holds the layers and weights only. Keep using
[checkpoints](../guide/save-load.md) to continue a training run.

See the [changelog](../changelog.md) for every change.
