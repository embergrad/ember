# Exchange models with ONNX

Export a trained Ember model to an ONNX file, or load an ONNX file as an Ember model that you
can run and train. Both directions work from Python with **float32 `Sequential` models built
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
| Data type | float32 | float32. Converts float16, bfloat16 or float64 on request |
| Input shape | Fixed, including the batch size | Fixed, including the batch size |
| ONNX version | Writes opset 20, IR 9 | Reads opsets 18 to 22, IR 8 to 10 |
| File size | Up to the ONNX limit of 2 GB | Up to 64 MiB, with the weights inside the file |

The eight activations are ReLU, GELU, SiLU, LeakyReLU, ELU, Softplus, Sigmoid and Tanh.

These models are **not supported** and raise an error:

- Models with your own `forward`, residual connections or several inputs or outputs.
- Files with other operators, such as batch normalization, attention or recurrent layers.
- Convolutions with groups, dilation, or a kernel, stride or padding that differs between
  height and width. Pooling with padding.
- Files with a variable batch size, quantized weights, mixed data types or weights in
  a separate file.

## Export a model

Switch to evaluation mode and pass the full input shape, with the batch size first:

```python
--8<-- "examples/onnx_models.py:export"
```

The file accepts only this batch size. Export one file per batch size that you need. A model
larger than 64 MiB still exports, but Ember cannot load it again.

Export the model outside a captured GPU step. A model on the GPU works too: Ember copies its
weights to the host. After [bfloat16 training](training.md#in-bfloat16) the file contains the
float32 weights, so its results can differ slightly from a bfloat16 tape.

The input of the graph is named `input` and the output `output`. For example, run the file in
ONNX Runtime, which you install separately:

```python
--8<-- "examples/onnx_models.py:runtime"
```

Other runtimes use their own kernels. Compare the outputs within a tolerance, not bit for bit.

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

### From other data types

By default, `load` accepts only float32 and never converts silently. If the whole file uses
float16, bfloat16 or float64, ask for the conversion:

```python
model = ember.onnx.load("half.onnx", dtype="float32")
```

**The outputs can then differ from the original model.** float64 weights are rounded, and all
calculations run in float32. A value too large for float32 raises an error. To train a loaded
model in bfloat16, use a [bfloat16 tape](training.md#in-bfloat16) with these float32 weights.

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
