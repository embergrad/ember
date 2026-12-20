# Moving to 0.5.3

0.5.3 completes Ember's optimizers. SGD gains momentum and weight decay,
Adam gains weight decay and torch's rounding, and AdamW, RMSprop and
Adagrad are new. Most code runs unchanged. This page covers what changes
when you resume 0.5.2 training, compare results with PyTorch bit for bit,
or use Mojo's `OptimizerState` directly. The [changelog](../changelog.md)
lists every commit.

## Adam results change in the last bits

Adam now rounds each operation as `torch.optim.Adam` does on the CPU. It
computes `1 - beta1`, `1 - beta2`, the bias corrections, the step size
and the decoupled decay factor in double from each group's settings as
given, and the CPU and the GPU give the same bits. 0.5.2 fused some of
these roundings, so Adam's results differ from 0.5.2's in the last bits.

Each parameter now counts its own steps, and only steps in which it had
a gradient count toward its bias correction, as in PyTorch. 0.5.2 shared
one step count across all parameters.

0.5.2 Adam states and checkpoints load exactly: the moments, the steps
and the settings they record. Training then continues with 0.5.3's
rounding, not bit for bit as 0.5.2 would have continued. SGD states from
0.5.2 continue bit for bit.

## Differences from PyTorch 2.15

Ember matches torch's CPU rounding except where it rounds correctly and
torch does not. Each difference is at most one step in the last bit and
rare. The CPU and the GPU always agree with each other.

| Optimizer | Ember | torch |
| --- | --- | --- |
| Adam, AdamW, Adagrad | Correctly rounded float32 square root | On the CPU, sometimes one float32 step off |
| Adam, AdamW | Correctly rounded `beta**step` | The C library's `pow`, one double step off in rare cases |
| Adam, AdamW | Correctly rounded square root of `1 - beta2**step` | `pow(x, 0.5)`, which can move a float32 update by one float32 step |
| Adam, AdamW, Adagrad | Counts steps exactly; states load with counts below 2**53 | A float32 counter that stops at 2**24, so its bias corrections or `lr_decay` rate stop there too |
| RMSprop | torch's CPU rounding on every device | On CUDA, results a few hundred ulps from Ember's |
| Adagrad | Equal to torch's default CUDA implementation | `foreach=False` rounds differently |

With `lr=1`, `betas=(0.0, 5.960464399823451e-08)`, a parameter of 0 and
a gradient of 0.75, Adam's first step gives -1.0 in Ember and
-1.0000001192092896 in torch, from the square root of the second bias
correction.

Ember's `beta**step` is correctly rounded except, in theory, within a
factor of 1 + 2**-1993 of a rounding midpoint. There it rounds down, one
double step low, the same way on every device. No such power is known.

Some behaviour differs from torch by design:

- Structural settings select the kernel or decide which buffers exist:
  SGD's `nesterov` and whether its momentum is 0, Adam's
  `decoupled_weight_decay`, RMSprop's `centered` and whether its momentum
  is 0, and Adagrad's `initial_accumulator_value`. They can change until
  the first step, a graph capture or a loaded state, and are fixed after
  it. torch reads them at every step.
- Adagrad fills each group's sums with that group's
  `initial_accumulator_value`. torch uses the optimizer's for every group.

## Invalid settings raise earlier

Adam and AdamW raise `ValueError` as soon as they get settings whose
step size `lr / (1 - beta1)` or decoupled factor `1 - lr * weight_decay`
would not be finite in float32. This covers construction, group
changes, learning-rate changes and loaded states. A rejected call keeps
the old settings. torch raises at the step instead, and lets the decay
factor become `-inf`.

Ember accepts a step size that rounds to the largest float32, below
2**128 - 2**103. torch raises for any step size above the largest
float32, 3.4028234663852886e38.

In Mojo, a direct write to `opt.lr` is checked by the next step or by
`state_dict()`, which raise if it is invalid. `set_lr` and
`set_group_lr` check at once.

## AdamW is a class

`ember.optim.AdamW` follows `torch.optim.AdamW`:

- `weight_decay` defaults to 0.01.
- The constructor takes no `decoupled_weight_decay`. A group can still
  set `"decoupled_weight_decay": False`.
- Every load sets `decoupled_weight_decay` to `True` in all groups, also
  from Adam states and 0.5.2 files.

It saves states and checkpoints with the Adam kind, so Adam and AdamW
read each other's. An Adam keeps the loaded flags. If 0.5.2 code defined
its own AdamW as Adam with decoupled weight decay, replace it with
`ember.optim.AdamW`.

In Mojo, `AdamW[dtype](params, ...)` returns an `Adam` with decoupled
weight decay and the AdamW defaults. Because the result is a plain Adam,
it keeps each loaded state's flags.

## New optimizers and settings

| Optimizer | New in 0.5.3 |
| --- | --- |
| `SGD` | `momentum`, `dampening`, `weight_decay` and `nesterov` |
| `Adam` | `weight_decay` and `decoupled_weight_decay`, per group |
| `AdamW` | New |
| `RMSprop` | New: `alpha`, `eps`, `weight_decay`, `momentum` and `centered` |
| `Adagrad` | New: `lr_decay`, `weight_decay`, `eps` and `initial_accumulator_value` |

Each optimizer takes these settings per group, from Python dicts or the
Mojo group types `SGDGroup`, `AdamGroup`, `RMSpropGroup` and
`AdagradGroup`. Settings other than structural ones can change between
steps and between graph replays. Spark traces label the new steps
`RMSPROP_STEP` (operation 15) and `ADAGRAD_STEP` (operation 16).

## Optimizer state format version 3

`opt.state_dict()` and checkpoints now write
[format version 3](../guide/save-load.md#optimizer-state-format). It
records every group setting, the step count of each parameter and
torch's buffer names. The compatibility rules:

- 0.5.3 loads versions 1 and 2 from 0.5.2. They record only the learning
  rates and Adam's shared betas, epsilon and step count, so each group
  keeps its other current settings. Every Adam parameter gets the shared
  step count. SGD momentum starts fresh, with zero buffers.
- 0.5.2 cannot load version 3. Keep a 0.5.2 copy of any state you still
  need to load with 0.5.2.
- RMSprop and Adagrad states exist only in version 3.
- Checkpoints name the optimizer by its kind: `"SGD"`, `"Adam"`,
  `"RMSprop"` or `"Adagrad"`. AdamW uses `"Adam"`.
- A state loads only into an optimizer of the same kind with the same
  group sizes and parameter shapes, and only with step counts below
  2**53.
- A parameter has exactly the buffers its group's structural settings
  call for. Loading rejects missing or extra buffers before it changes
  anything.

## Mojo API changes

`OptimizerState` now describes every kind:

| 0.5.2 | 0.5.3 |
| --- | --- |
| `adam: Bool` | `kind: Int`, one of `OptimizerState.SGD`, `ADAM`, `RMSPROP`, `ADAGRAD` |
| `lr`, `group_lrs`, `beta1`, `beta2`, `eps` | Group settings, read with `adam_group(i)`, `sgd_group(i)`, `rmsprop_group(i)` or `adagrad_group(i)` |
| `steps: Int` | `steps: List[Int]`, one count per parameter |
| `m`, `v` | `buffer(name, i)`, `has_buffer(name, i)` and `set_buffer`, with torch's names such as `"exp_avg"` |

Every optimizer has `group(i)` and `set_group(i, group)` for its
settings. `set_groups`, `group_lr`, `set_group_lr` and `set_lr` work as
in 0.5.2.
