# Moving to 0.5.5

Ember 0.5.5 adds [five losses and new options for cross-entropy](../guide/losses.md) in Mojo
and Python. **You do not have to change a training loop.** `F.cross_entropy(logits, labels)`
and `F.mse_loss` keep their results. Checkpoints and optimizer states keep their formats.

```sh
pip install ember-mojo==0.5.5
```

The toolchain stays at `mojo==1.3.0` and `max==26.8.0`. If you come from 0.5.3 or earlier,
read [Moving to 0.5.4](moving-to-0.5.4.md) first.

## What is new

- `F.cross_entropy` takes `weight`, `ignore_index`, `reduction` and `label_smoothing`.
- `F.nll_loss`, `F.binary_cross_entropy_with_logits`, `F.l1_loss`, `F.huber_loss` and
  `F.kl_div` are new. Each takes a `reduction`.
- `nn.NLLLoss` stores the options of `F.nll_loss`.

## If you bring a loss from PyTorch

- **Pass `ignore_index=-100` if your labels contain padding.** Ember ignores no label by
  default.
- Pass the options by keyword.
- Replace a class such as `nn.HuberLoss(delta=2.0)` with a call such as
  `F.huber_loss(input, target, delta=2.0)`. Only `nn.NLLLoss` exists as a class.
- Replace `log_softmax` with [two lines of tape operations](../guide/losses.md#start-from-log-probabilities),
  or pass raw scores to `F.cross_entropy`.

See [all differences from PyTorch](../guide/losses.md#differences-from-pytorch) and the
[changelog](../changelog.md).
