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

## If your program starts other Python processes

`import ember` no longer changes `PYTHONEXECUTABLE`, `PYTHONPATH` or `MOJO_PYTHON_LIBRARY`
for the processes you start. In 0.5.6, a process could run with the wrong Python's packages:

- If you had not activated your environment, it could fail with errors such as "No module
  named 'numpy'".
- If you had, starting a different Python still used the packages of your environment.

You can remove workarounds that reset these variables after the import.

`import ember` also works now when `PATH` contains no `python3` or `python`, as in some
containers. In 0.5.6, it ended the whole program. The first import still needs a C compiler,
such as GCC, on `PATH`, because Mojo uses it to link Ember.

## If you have checkpoints from 0.5.6

The file formats are the same. Load the model and optimizer with `ember.checkpoint.load`, then
the schedule, as before. Build a new `GroupedStep` or captured step after you restore the
optimizer.

## If you use ONNX

An ONNX file holds the layers and weights only. Keep using
[checkpoints](../guide/save-load.md) to continue a training run.

See the [changelog](../changelog.md) for every change.
