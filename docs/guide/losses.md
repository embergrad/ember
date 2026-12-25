# Losses

Use this page to choose a loss, leave padding out of it and weight its classes.
The code comes from
[`examples/losses.py`](https://github.com/embergrad/ember/blob/master/examples/losses.py)
and [`examples/losses.mojo`](https://github.com/embergrad/ember/blob/master/examples/losses.mojo).

Both languages use `import ember.nn.functional as F`. In Mojo, pass the tape first.

| Loss | Input | Target |
| --- | --- | --- |
| `F.cross_entropy`, `nn.CrossEntropyLoss` ([Mojo](../reference/autograd/cross_entropy.md), [Python](../reference/nn/cross_entropy.md#python)) | Raw scores `[batch, classes]` | One class index per row |
| `F.nll_loss`, `nn.NLLLoss` | Log-probabilities `[batch, classes]` | One class index per row |
| `F.binary_cross_entropy_with_logits`, `nn.BCEWithLogitsLoss` | Raw scores of any shape | Probabilities from 0 to 1 in the same shape |
| `F.l1_loss`, `nn.L1Loss`, `F.huber_loss`, `nn.HuberLoss` | Any shape | Same shape as the input |
| `F.kl_div`, `nn.KLDivLoss` | Log-probabilities of any shape | Probabilities, or their logarithms with `log_target=True` |
| `F.mse_loss`, `nn.MSELoss` | Any shape | Same shape as the input |

The options on this page need Ember 0.5.5 or later. The `reduction` of `F.mse_loss` and the loss
classes other than `nn.NLLLoss` need 0.6.0.

## Choose a reduction

| `reduction` | Result |
| --- | --- |
| `"mean"` (default) | One number. Class weights change the divisor, as shown below. |
| `"batchmean"` | The sum divided by the size of the first dimension. For `kl_div` only. |
| `"sum"` | One number, with no division. |
| `"none"` | One loss per row for `cross_entropy` and `nll_loss`, one per element for the other losses. |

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
    infinite, as in PyTorch, and NaN or infinite gradients reach the model. If all target
    weights are 0, `cross_entropy` gives NaN gradients for every class of each row that is
    not ignored. `nll_loss` gives NaN only at the target entries, and the other gradients
    stay 0. Weights can also cancel, such as `[1, -1]` with one row of each class.
    `nll_loss` then gives infinite gradients at the target entries. `cross_entropy` gives
    both NaN and infinite gradients, or only NaN with `label_smoothing`. Use
    `reduction="sum"` if the target weights of a batch can sum to zero.

## Set the options once

Each function has a class in `ember.nn` that keeps its options, so a training loop passes only
the scores and the targets. The classes check their options when you create them. The options
are keyword-only and have the same defaults as the functions.

=== "Python"

    ```python
    --8<-- "examples/losses.py:criterion"
    ```

    **Keep the criterion beside the model, as here.** If you store it in the model or append it
    to a `Sequential`, its class weights become part of the model's saved state. A checkpoint
    from before that change then no longer loads.

    `CrossEntropyLoss` and `NLLLoss` take class weights as a float32 `Tensor`, also if you call
    them on arrays. The weights are a buffer without a gradient. They share the memory of the
    tensor you pass, so the next call sees a change you make with `copy_from`.
    `criterion.to("gpu")` copies weights from the CPU, so later changes to your tensor no longer
    reach the criterion. Move it before you capture a step.

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:criterion"
    ```

    Pass the tape first. The same criterion works on float32 and bfloat16 tapes. It has no
    trainable parameters, so create it beside the model.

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

**Read the losses of the rows before `backward`**, for example to log them. If you reduce
`rows` to a scalar first, the backward pass frees `rows`:

- In Python, `rows.numpy()` then raises an error that tells you to call `retain()`.
- In Mojo, `tape[rows]` does not raise. It is an empty tensor, and **a sum over it is 0**, so
  check your code for such reads.

The same applies to a one-element loss that you add to another before `backward`.

To read them afterwards, call `rows.retain()` in Python or `tape.retain(rows)` in Mojo before
`backward`. In Mojo, `tape.backward(rows, factors)` keeps `rows`, because it starts there.

## Keep the operands unchanged until backward

Losses that compare elements, such as `binary_cross_entropy_with_logits` and `mse_loss`,
read their input and target again in the backward pass. Do not overwrite either one between
the loss and `backward`. On a float32 tape on the CPU, the result depends on the operand:

| Operand that you overwrite | Result |
| --- | --- |
| `Tensor` | `backward` raises an error before it writes a gradient. |
| float32 C-contiguous NumPy array | **The gradient is wrong, without an error.** The tape uses the array without a copy. |
| Any other array or a list | No effect. The tape has its own copy. |

To reuse a NumPy buffer, pass `array.copy()` or wait until after `backward`. A bfloat16 tape
converts each operand to a copy, so later changes have no effect.

`cross_entropy` and `nll_loss` save their gradient in the forward pass. You can overwrite
their labels and weights before `backward`.

## Use raw scores, also when they are large

Do not apply a softmax first. `cross_entropy` subtracts the largest score of each row before
it takes exponentials, so large scores do not overflow.

```python
--8<-- "examples/losses.py:extreme"
```

The second row is almost certainly correct. Its loss is about 2.06e-9, and Ember keeps that
small value. A float32 softmax rounds the probability to 1 and the loss to 0.

For independent yes or no answers, use `binary_cross_entropy_with_logits`. Do not apply a
sigmoid first. Do not clamp the probabilities either: a clamp limits the loss of a very
wrong score and removes its gradient.

```python
--8<-- "examples/losses.py:binary"
```

A score of 1000 with the target 0 costs 1000 and keeps the full gradient of 1. Targets can
be fractions. A target on the tape also gets a gradient, which is minus the score.

Ember has no `weight` or `pos_weight` for this loss. Use `reduction="none"` and multiply each
element by its factor. For targets of 0 and 1, the factor `1 + (pos_weight - 1) * target`
gives the result of `pos_weight`.

## Start from log-probabilities

`F.nll_loss` takes log-probabilities and does not normalize them. Ember 0.5.5 has no public
`log_softmax`, so build one from tape operations:

=== "Python"

    ```python
    --8<-- "examples/losses.py:log_softmax"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:log_softmax"
    ```

The first line subtracts the largest score, so `exp` cannot overflow. `x.exp()` without it
overflows float32 near 89.

The result then matches `cross_entropy` in value and in gradient, also for scores near 1000:

```python
--8<-- "examples/losses.py:nll"
```

**If you have raw scores, use `cross_entropy`.** The recipe rounds the loss of an almost
certain class to 0, which `cross_entropy` keeps. Use the recipe if you need the
log-probabilities themselves, for example for `nll_loss` or `kl_div`.

`nll_loss` takes `weight`, `ignore_index` and `reduction` with the rules above. It has no
`label_smoothing`. `nn.NLLLoss` stores these options:

=== "Python"

    ```python
    --8<-- "examples/losses.py:nllloss"
    ```

=== "Mojo"

    ```mojo
    --8<-- "examples/losses.mojo:nllloss"
    ```

In Mojo, `weight.view()` shares the weights with the criterion. If you overwrite them, the
next call uses the new values.

## Limit the effect of outliers

`l1_loss` is the absolute error. Its gradient is 1, -1, or 0 where the values are equal.
`huber_loss` is quadratic up to `delta` and linear after it, so no element has a gradient
larger than `delta`. The default `delta` is 1. It must be finite and positive as a float32
number, so `1e-50` and `1e39` raise an error.

```python
--8<-- "examples/losses.py:huber"
```

## Compare distributions

`kl_div(input, target)` is the divergence of `input` from `target`. The input is the
**logarithm** of the model's probabilities. The target is a probability.

**Use `reduction="batchmean"` for the mean divergence per row.** The default `"mean"` divides
by the number of elements, so it is smaller by the number of classes.

```python
--8<-- "examples/losses.py:kl"
```

For targets that are already logarithms, pass `log_target=True`. Zero probabilities need
care, as in PyTorch:

| Target, with a finite input | Loss | Gradient of the input | Gradient of the target |
| --- | --- | --- | --- |
| Probability 0 | 0 | 0 | NaN |
| Logarithm `-inf` | NaN | 0 | NaN |

A target without a gradient can thus contain probabilities of 0. With `log_target=True`, keep
all values finite. For a tensor without dimensions, `"batchmean"` gives the sum.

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
- `label_smoothing`, `ignore_index`, `delta` and `log_target`.
- Whether the loss has weights.

Labels in a list or a NumPy array raise an error during capture, because they need a copy
from the host.

!!! warning "Check labels before you copy them to the GPU"
    A label outside the classes raises an error on the CPU. On the GPU it gives an infinite
    loss, because an error would have to wait for the GPU. Do not train on such a batch.

Python integer tensors default to int32. Use `dtype="int64"` when you create a tensor for
labels that need more than 32 bits. A label that does not fit raises an `OverflowError` when
you create the tensor or call `copy_from`, and the old labels stay in place.

## Differences from PyTorch

The results follow PyTorch 2.15.0, with these intentional differences:

| Topic | Ember | PyTorch |
| --- | --- | --- |
| Ignored label | None by default, also for `nll_loss` | -100 by default |
| Options | Keyword only | Some can be positional |
| Names | `cross_entropy(logits, labels)` | `cross_entropy(input, target)` |
| Loss classes | One for each loss on this page, with keyword-only options | More losses, and some positional options |
| Targets of `cross_entropy` | Class indices for `[batch, classes]` | Also class probabilities and spatial targets |
| `binary_cross_entropy_with_logits` | No `weight` or `pos_weight` | Both |
| Shapes of input and target | Must be equal | Some losses broadcast |
| Label out of range on the GPU | Infinite loss | Device assertion |
| Tiny losses of a correct class | Kept | Can round to 0 |
| bfloat16 | Adds rows and divides in float32, then rounds | Can round earlier |

The deprecated `size_average` and `reduce` arguments do not exist. The scores must be
contiguous and must contain at least one row.
