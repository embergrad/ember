# Losses

Use this page to choose a loss, leave padding out of it and weight its classes.
The code comes from
[`examples/losses.py`](https://github.com/nico-byte/ember/blob/master/examples/losses.py)
and [`examples/losses.mojo`](https://github.com/nico-byte/ember/blob/master/examples/losses.mojo).

Both languages use `import ember.nn.functional as F`. In Mojo, pass the tape first.

| Loss | Input | Target |
| --- | --- | --- |
| `F.cross_entropy` ([Mojo](../reference/autograd/cross_entropy.md), [Python](../reference/nn/cross_entropy.md#python)) | Raw scores `[batch, classes]` | One class index per row |
| `F.mse_loss` | Any shape | Same shape as the input |

The options on this page need Ember 0.5.5 or later. `F.mse_loss` always returns the mean.

## Choose a reduction

| `reduction` | Result |
| --- | --- |
| `"mean"` (default) | One number. Class weights change the divisor, as shown below. |
| `"sum"` | One number, with no division. |
| `"none"` | One loss per row for `cross_entropy`. |

In Python, a loss on arrays returns a float, or a float32 array for `"none"`. A loss on a
tape returns a `Value` on the device of its input. Reading a GPU loss with `item()` waits
for the GPU.

## Leave padding out

Give padded rows a label that is not a class, then pass that label as `ignore_index`.
An ignored row adds no loss and no gradient. The mean does not count it.

```python
--8<-- "examples/losses.py:padding"
```

**Ember ignores no label by default.** PyTorch ignores -100 unless you choose another
value. Pass `ignore_index=-100` when you move such a loop to Ember.

The index can be any int64 value, including a real class. If every row is ignored, the sum
is 0, the mean is NaN and all gradients are 0.

## Weight the classes

Pass one float32 weight per class. The mean divides by the **sum of the weights of the
target classes**, not by the number of rows.

=== "Python"

    ```python
    --8<-- "examples/losses.py:weights"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:weights"
    ```

Rows 0 and 2 have the classes 2 and 0, with the weights 4 and 1. The divisor is thus 5.

`label_smoothing` moves that share of each target evenly over all classes. Each class keeps
its own weight. Smoothing does not change the divisor.

On a tape, the weights must be a float32 `Tensor` on the device of the scores. This is also
true for a bfloat16 tape. Weights get no gradient. In Mojo, pass `weight.view()` to avoid a
copy.

!!! warning "Weights that sum to zero"
    If the target weights sum to zero, the mean divides by zero. The loss is then NaN or
    infinite, as in PyTorch, and NaN gradients reach the model. Use `reduction="sum"` if a
    batch can contain only classes with weight 0.

## Backward through unreduced losses

With `reduction="none"` you can scale each row before the backward pass, for example to
weight samples. Every class gradient of a row is multiplied by the factor of that row.

=== "Python"

    ```python
    --8<-- "examples/losses.py:rows"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:rows"
    ```

Python's `backward` needs one element, so multiply and sum first. In Mojo, pass the
factors to `tape.backward`. The ignored rows keep a gradient of exactly 0, although their
factors are -3 and 7.

To get the mean over the rows that count, divide the sum by their number or by their
summed weights. `rows.mean()` also counts the ignored rows.

## Use raw scores, also when they are large

Do not apply a softmax first. `cross_entropy` subtracts the largest score of each row before
it takes exponentials, so large scores do not overflow.

```python
--8<-- "examples/losses.py:extreme"
```

The second row is almost certainly correct. Its loss is about 2.06e-9, and Ember keeps that
small value. A float32 softmax rounds the probability to 1 and the loss to 0.

## Capture a loss

In a [captured GPU step](training.md#capturing-the-step), keep the labels and weights in
tensors on the GPU. Overwrite them before each replay.

=== "Python"

    ```python
    --8<-- "examples/losses.py:capture"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:capture"
    ```

Each replay reads the labels and weights again and calculates a new divisor. These settings
stay as they were at capture:

- The shapes and the reduction.
- `label_smoothing` and `ignore_index`.
- Whether the loss has weights.

Labels in a list or a NumPy array raise an error during capture, because they need a copy
from the host.

!!! warning "Check labels before you copy them to the GPU"
    A label outside the classes raises an error on the CPU. On the GPU it gives an infinite
    loss, because an error would have to wait for the GPU. Do not train on such a batch.

Python integer tensors default to int32. Use `dtype="int64"` when you create a tensor for
labels that need more than 32 bits. The loss cannot restore bits that the tensor lost.

## Differences from PyTorch

The results follow PyTorch 2.15.0, with these intentional differences:

| Topic | Ember | PyTorch |
| --- | --- | --- |
| Ignored label | None by default | -100 by default |
| Options | Keyword only | Some can be positional |
| Names | `cross_entropy(logits, labels)` | `cross_entropy(input, target)` |
| Targets of `cross_entropy` | Class indices for `[batch, classes]` | Also class probabilities and spatial targets |
| Label out of range on the GPU | Infinite loss | Device assertion |
| Tiny losses of a correct class | Kept | Can round to 0 |
| bfloat16 | Adds rows and divides in float32, then rounds | Can round earlier |

The deprecated `size_average` and `reduce` arguments do not exist. The scores must be
contiguous and must contain at least one row.
