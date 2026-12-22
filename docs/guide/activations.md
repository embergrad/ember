# Activations

Use this page to choose an activation, set its options and apply it to a part of a tensor.
The code comes from
[`examples/activations.py`](https://github.com/nico-byte/ember/blob/master/examples/activations.py)
and [`examples/activations.mojo`](https://github.com/nico-byte/ember/blob/master/examples/activations.mojo).

Both languages use `import ember.nn.functional as F`. In Mojo, pass the tape first.

| Function and layer | Use it |
| --- | --- |
| `F.relu`<br>`nn.ReLU` | As a first choice. Negative inputs give 0 and get no gradient. |
| `F.gelu` ([Mojo](../reference/autograd/gelu.md), [Python](../reference/autograd/gelu.md#python))<br>[`nn.GELU`](../reference/nn/gelu.md) | In transformer blocks, or for a smooth curve that keeps a small gradient below 0. |
| `F.silu` ([Mojo](../reference/autograd/silu.md), [Python](../reference/autograd/silu.md#python))<br>[`nn.SiLU`](../reference/nn/silu.md) | In convolutional networks and gated feed-forward blocks. Its curve is close to GELU, and it has no options. |
| `F.leaky_relu`{ style="white-space: nowrap" } ([Mojo](../reference/autograd/leaky_relu.md), [Python](../reference/autograd/leaky_relu.md#python))<br>[`nn.LeakyReLU`{ style="white-space: nowrap" }](../reference/nn/leakyrelu.md) | If ReLU units stop learning. Negative inputs keep a constant slope. |
| `F.elu` ([Mojo](../reference/autograd/elu.md), [Python](../reference/autograd/elu.md#python))<br>[`nn.ELU`](../reference/nn/elu.md) | For outputs with a mean near 0. Negative outputs level off at `-alpha`. |
| `F.softplus` ([Mojo](../reference/autograd/softplus.md), [Python](../reference/autograd/softplus.md#python))<br>[`nn.Softplus`](../reference/nn/softplus.md) | For outputs that must be positive, such as a variance. |

All of them except ReLU need Ember 0.5.6 or later.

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

**Pass the options by keyword.** In Python, `nn.LeakyReLU(0.2)` and `F.leaky_relu(x, 0.2)`
raise a `TypeError`, although PyTorch accepts both. Write `negative_slope=0.2` instead. An
invalid option raises an error when you create the layer.

In Python, a function on an array returns a float32 array. On a tape it returns a `Value` on
the device of its input. An `ember.Tensor` needs a tape, so pass it to `tape.input` first. In
Mojo, use the functions of [`ember.ops`](../reference/ops.md) for tensors without a tape.

Except for `F.relu`, these functions do not work inside an `ember.compile` formula and raise
an error there.

## Choose exact or tanh GELU

`approximate="none"` is the default and gives exact GELU, the input times its normal
cumulative probability. `approximate="tanh"` gives the tanh approximation.

```python
--8<-- "examples/activations.py:gelu"
```

The two forms differ by less than 0.0005. **Use the form that the weights were trained
with.** BERT uses the exact form and GPT-2 uses tanh. For a new model, keep the default.

## Use SiLU as a smooth curve without options

SiLU multiplies the input by its sigmoid. Like GELU, it dips below 0 for negative inputs. Its
lowest value is about -0.28, near -1.28.

```python
--8<-- "examples/activations.py:silu"
```

## Set the slope of LeakyReLU

LeakyReLU returns positive inputs unchanged and multiplies the others by `negative_slope`. The
default is 0.01. YOLOv1 uses 0.1.

=== "Python"

    ```python
    --8<-- "examples/activations.py:leaky_relu"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/activations.mojo:leaky_relu"
    ```

The gradient at 0 is `negative_slope`. The slope must be finite as a float32 number, so `1e39`
raises an error.

## Limit negative outputs with ELU

ELU returns positive inputs unchanged. For the others it gives `alpha * (exp(x) - 1)`, which
never goes below `-alpha` if `alpha` is positive. The default is 1.

```python
--8<-- "examples/activations.py:elu"
```

The gradient at 0 is `alpha`, and it is 1 for every positive input. The curve is thus smooth
at 0 only if `alpha` is 1. At -20 the output rounds to `-alpha`, but the gradient stays above 0.

Pass `alpha` by keyword. `nn.ELU(2.0)` and `F.elu(x, 2.0)` raise a `TypeError` in Python,
although PyTorch accepts both.

## Get positive outputs from Softplus

Softplus is a smooth form of ReLU: `log(1 + exp(beta * x)) / beta`. A larger `beta` brings it
closer to ReLU. If `beta * x` is larger than `threshold`, Softplus returns the input itself,
with a gradient of 1.

=== "Python"

    ```python
    --8<-- "examples/activations.py:softplus"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/activations.mojo:softplus"
    ```

The defaults are 1 for `beta` and 20 for `threshold`. At an input of 1, `beta * x` is 2. That
is not larger than the threshold of 2, so the result is still on the curve.

`alpha`, `beta` and `threshold` must be finite as float32 numbers, and `beta` must be positive.

Pass `beta` and `threshold` by keyword. `nn.Softplus(2.0)` and `F.softplus(x, 2.0)` raise a
`TypeError` in Python, although PyTorch accepts both.

## Apply it to slices and transposed inputs

On a tape, the input of each activation can be a slice, a permuted view or both. The
gradient goes back to the original tensor. Every element outside the slice gets a gradient
of exactly 0.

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

All activations on this page except ReLU read their input again in the backward pass. Do
not overwrite the input before `backward`. The
[rules for losses](losses.md#keep-the-operands-unchanged-until-backward) apply here too, also
the one for NumPy arrays that the tape uses without a copy. The exception is an input that
Ember packed, as described above: the activation keeps the packed copy, so `backward` succeeds
and uses the original values.

## Keep very small values

For negative inputs, GELU, SiLU and Softplus get close to 0. Ember keeps the small
values and their gradients instead of rounding them to 0 early:

```python
--8<-- "examples/activations.py:tail"
```

In this range the two GELU forms differ by a large factor, although both values are tiny.
At -20 and below, both give exactly 0. SiLU and Softplus fall more slowly:

```python
--8<-- "examples/activations.py:silu_tail"
```

On a `"bfloat16"` tape, Ember calculates the activation in float32 and rounds the result once.
The options also stay in float32.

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
| SiLU at -90 | -7.4e-38 | 0 |
| Softplus at 100 with `threshold=100` | 100, with a gradient of 1 | Infinity, with a gradient of NaN |
| Softplus with a `beta` of 0 or less | Raises an error | No error |
| Options that are not finite, such as `threshold=float("inf")` | Raise an error | No error |
| Gradient of ELU at a NaN input | NaN | 1 on the GPU, NaN or 1 on the CPU |
| Gradient of tanh GELU at very large finite inputs, such as 1e20 and -1e20 | 1 and 0 | NaN |
| Options | Keyword only | Some can be positional |
| `inplace` | `nn.ReLU` only | Also for SiLU, LeakyReLU and ELU |

The first row is about the exact form only. Tanh GELU gives plus infinity in both libraries.
