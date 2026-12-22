# Activations

Use this page to choose an activation, set its options and apply it to a part of a tensor.
The code comes from
[`examples/activations.py`](https://github.com/nico-byte/ember/blob/master/examples/activations.py)
and [`examples/activations.mojo`](https://github.com/nico-byte/ember/blob/master/examples/activations.mojo).

Both languages use `import ember.nn.functional as F`. In Mojo, pass the tape first.

| Function | Layer | Use it |
| --- | --- | --- |
| `F.relu` | `nn.ReLU` | As a first choice. Negative inputs give 0 and get no gradient. |
| `F.gelu` ([Mojo](../reference/autograd/gelu.md), [Python](../reference/autograd/gelu.md#python)) | [`nn.GELU`](../reference/nn/gelu.md) | In transformer blocks, or for a smooth curve that keeps a small gradient below 0. |

`F.gelu` and `nn.GELU` need Ember 0.5.6 or later.

## Use a function or a layer

The function and the layer give the same result. A layer stores its options, has no
parameters and fits into `Sequential`:

=== "Python"

    ```python
    --8<-- "examples/activations.py:layer"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/activations.mojo:layer"
    ```

Pass the options by keyword. An invalid option raises an error when you create the layer.

In Python, a function on an array returns a float32 array. On a tape it returns a `Value` on
the device of its input. An `ember.Tensor` needs a tape, so pass it to `tape.input` first. In
Mojo, use the functions of [`ember.ops`](../reference/ops.md) for tensors without a tape.

`F.gelu` does not work inside an `ember.compile` formula and raises an error there.

## Choose exact or tanh GELU

`approximate="none"` is the default and gives exact GELU, the input times its normal
cumulative probability. `approximate="tanh"` gives the tanh approximation.

```python
--8<-- "examples/activations.py:gelu"
```

The two forms differ by less than 0.0005. **Use the form that the weights were trained
with.** BERT uses the exact form and GPT-2 uses tanh. For a new model, keep the default.

## Apply it to slices and transposed inputs

On a tape, the input can be a slice, a permuted view or both. The gradient goes back to the
original tensor. Every element outside the slice gets a gradient of exactly 0.

=== "Python"

    ```python
    --8<-- "examples/activations.py:view"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/activations.mojo:view"
    ```

In the Python code, `gelu_slope` is the derivative in double precision.

If the elements of the input are not next to each other in memory, Ember first copies them
into a packed tensor on the same device. It does not copy a contiguous input.

GELU reads its input again in the backward pass. Do not overwrite the input before
`backward`. The [rules for losses](losses.md#keep-the-operands-unchanged-until-backward) apply
here too, also the one for NumPy arrays that the tape uses without a copy.

## Keep very small values

For negative inputs, GELU gets close to 0. Ember keeps the small values and their gradients
instead of rounding them to 0 early:

```python
--8<-- "examples/activations.py:tail"
```

In this range the two GELU forms differ by a large factor, although both values are tiny.
At -20 and below, both give exactly 0.

On a `"bfloat16"` tape, Ember calculates the activation in float32 and rounds the result once.

## Capture an activation

In a [captured GPU step](training.md#capturing-the-step), overwrite the input tensor before
each replay. Each replay calculates the outputs and gradients again.

=== "Python"

    ```python
    --8<-- "examples/activations.py:capture"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/activations.mojo:capture"
    ```

The options and the shapes stay as they were at capture. Capture the step again to change them.

## Differences from PyTorch

The results follow PyTorch 2.15.0, with these intentional differences:

| Topic | Ember | PyTorch |
| --- | --- | --- |
| Exact GELU at plus infinity | Plus infinity on every device | NaN on the CPU, plus infinity on the GPU |
| GELU at -6 | -5.9e-9 (exact), -8.4e-11 (tanh) | 0 in both forms |
| Gradient of tanh GELU at very large finite inputs, such as 1e20 and -1e20 | 1 and 0 | NaN |
| Options of the layers | Keyword only | Can be positional |

The first row is about the exact form only. Tanh GELU gives plus infinity in both libraries.
