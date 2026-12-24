# Exchange models with ONNX

Export a trained Ember model to an ONNX file, or load an ONNX file as an Ember model that you
can run and train. Both directions work from Python with **`Sequential` models built
from Ember's own layers**. Mojo has no ONNX functions.

```sh
pip install "ember-mojo[onnx]"
```

You need Ember 0.5.7 or later. The code comes from
[`examples/onnx_models.py`](https://github.com/nico-byte/ember/blob/master/examples/onnx_models.py).

## Check that your model is supported

| | Export | Load |
| --- | --- | --- |
| Model | An `nn.Sequential`, also with `Sequential`s inside | One chain of layers with one input and one output |
| Layers | `Linear`, `Conv2d`, `MaxPool2d`, `Flatten` and all eight activations | The same |
| Data type | float32, or [float16, bfloat16 or float64](#choose-the-data-type-of-the-file) | float32, or [the others converted to float32](#from-other-data-types) |
| ONNX version | Opset 20, or 22 for bfloat16 | Opsets 18 to 22, IR 8 to 10 |
| Input shape | Fixed, including the batch size | Fixed, including the batch size |
| File size | Up to the ONNX limit of 2 GB | Up to 64 MiB, with the weights inside the file |

The eight activations are ReLU, GELU, SiLU, LeakyReLU, ELU, Softplus, Sigmoid and Tanh.

These models are **not supported** and raise an error:

- Models with your own `forward`, residual connections or several inputs or outputs.
- Files with other operators, such as batch normalization, attention or recurrent layers.
- Convolutions with groups, dilation, or a kernel, stride or padding that differs between
  height and width. Pooling with padding.
- Files with a variable batch size, quantized weights, mixed data types or weights in a separate
  file.

## Export a model

Switch to evaluation mode and pass the full input shape, with the batch size first:

```python
--8<-- "examples/onnx_models.py:export"
```

The file accepts only this batch size. Export one file per batch size that you need. A model
larger than 64 MiB still exports, but Ember cannot load it again.

Export the model outside a captured GPU step. A model on the GPU works too: Ember copies its
weights to the host. After [bfloat16 training](training.md#in-bfloat16) the model still
has float32 weights, and the file is made from them, so its results can differ slightly from a bfloat16 tape.

If a weight is NaN or infinite, `export` raises a `ValueError` that names it and writes no file.

The input of the graph is named `input` and the output `output`. For example, run the file in
ONNX Runtime, which you install separately:

```python
--8<-- "examples/onnx_models.py:runtime"
```

Other runtimes use their own kernels. Compare the outputs within a tolerance, not bit for bit.

### Choose the data type of the file

Pass `dtype` to convert the float32 model during export. The input, the output and all weights
of the file then have this type:

```python
ember.onnx.export(model, (8, 1, 28, 28), "digits-half.onnx", dtype="float16")
```

| `dtype` | ONNX version | Effect on the weights |
| --- | --- | --- |
| `"float32"`, the default | Opset 20, IR 9 | Unchanged |
| `"float16"` | Opset 20, IR 9 | Rounded. Values beyond about 65,500 raise an error. |
| `"bfloat16"` | Opset 22, IR 10 | Rounded to fewer digits than float16 |
| `"float64"` | Opset 20, IR 9 | Same values, with no added precision |

**Check that your runtime can run the type before you choose it.** ONNX Runtime 1.32 ran the
float32 and float16 files on the CPU in our tests. It lacks some bfloat16 and float64
operations there, so we checked those files with the reference evaluator of ONNX 1.24.
On ARM Linux, ONNX Runtime 1.32 computes float16 GELU less precisely than on x86. In our tests
its outputs were off by up to 0.0016.

The type changes only the file. Ember still computes in float32, or in bfloat16 on a
[bfloat16 tape](training.md#in-bfloat16). A float16 or bfloat16 file also rounds inside each
layer, so its outputs differ from Ember's. For example, Softplus compares the rounded input
with its `threshold`. Near a small threshold, the file can return the input itself where
Ember returns the curve, or the other way round.

## Load a model

`load` builds the layers from the file and returns an `nn.Sequential` on the CPU in evaluation
mode:

```python
--8<-- "examples/onnx_models.py:load"
```

If the file has something Ember does not support, `load` raises a `ValueError` that names the
part of the file and the reason. It never skips an operator or replaces it with a similar one.

### From PyTorch

The PyTorch model must consist of the same layers. Export it in evaluation mode with a fixed
example input, and keep the weights inside the file with `external_data=False`:

```python
model.eval()
example = torch.zeros(8, 1, 28, 28)
torch.onnx.export(model, (example,), "digits.onnx", external_data=False)
```

We tested this with float32 models from PyTorch 2.15.0. Export a bfloat16 model from PyTorch as
float32 instead: its bfloat16 files can be invalid or mix data types.

### From other data types

By default, `load` accepts only float32 files and raises an error for the others. If the whole
file uses float16, bfloat16 or float64, ask for the conversion:

```python
model = ember.onnx.load("digits-half.onnx", dtype="float32")
```

`"float32"` is the only type you can pass. The model then computes in float32, so **its outputs
can differ from those of the original**. float64 weights are rounded. A weight that is too large
for float32, NaN or infinite raises an error.

## Continue training

The loaded weights are ordinary Ember parameters. Move the model to the GPU before you create
the optimizer, and switch to training mode:

```python
--8<-- "examples/onnx_models.py:tune"
```

Weights that several layers share in the file stay shared.

An ONNX file holds the layers and weights only. It has no optimizer state, schedule, random
state or training step, so a loaded model starts a **new** training run. To continue a run
exactly, use a [checkpoint](save-load.md#resume-a-schedule).
