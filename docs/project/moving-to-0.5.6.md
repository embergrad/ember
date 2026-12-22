# Moving to 0.5.6

Ember 0.5.6 adds [five activations](../guide/activations.md) in Mojo and Python: GELU, SiLU,
LeakyReLU, ELU and Softplus. Each one is a function and a layer.

```sh
pip install ember-mojo==0.5.6
```

The toolchain stays at `mojo==1.3.0` and `max==26.8.0`. If you come from 0.5.4 or earlier,
read [Moving to 0.5.5](moving-to-0.5.5.md) first.

We compared a small Mojo `Sequential` of `Linear`, `ReLU` and `Linear` with 0.5.5. Its outputs
and gradients are bit-identical on the CPU, on an RTX 5060 Ti and in graph replay.

## What is new

- `F.gelu`, `F.silu`, `F.leaky_relu`, `F.elu` and `F.softplus` work on arrays and on a tape.
- `nn.GELU`, `nn.SiLU`, `nn.LeakyReLU`, `nn.ELU` and `nn.Softplus` store the options and fit
  into `Sequential`.
- On a tape, all five accept [slices and transposed views](../guide/activations.md#apply-it-to-slices-and-transposed-inputs).

## If you wrote GELU yourself

The `gelu` formula in the [Python guide](../getting-started/python.md#your-own-formulas) is the
tanh form. **Replace it with `F.gelu(x, approximate="tanh")`.** A bare `F.gelu(x)` gives the
exact form, which differs by up to 0.0005. The tanh results can also differ slightly from your
formula, most of all for inputs near -5 and below, where `F.gelu` keeps small values.

Keep your own formula if you use it inside another `ember.compile` formula. The five new
functions raise an error there.

## If you bring a model from PyTorch

- Use the GELU form that the weights were trained with.
- **Pass the options by keyword.** Write `nn.LeakyReLU(negative_slope=0.1)` instead of
  `nn.LeakyReLU(0.1)`.
- Remove `inplace=True` from SiLU, LeakyReLU and ELU. Only `nn.ReLU` has this option.

See [all differences from PyTorch](../guide/activations.md#differences-from-pytorch) and the
[changelog](../changelog.md).
