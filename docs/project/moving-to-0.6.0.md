# Moving to 0.6.0

Ember 0.6.0 adds a class for every loss function, learning-rate scaling across parameter
groups, and checkpoints that include the scheduler. Silent mistakes now raise an
error: in Python, integers that do not fit a tensor and reading `opt.lr` when groups have
different rates, and in both languages, reading a value that the backward pass freed.

**If you wrote your own Mojo `Module`, change the signature of its `__call__`**, as shown below.

```sh
pip install ember-mojo==0.6.0
```

The toolchain stays at `mojo==1.3.0` and `max==26.8.0`. If you come from 0.5.6 or earlier,
read [Moving to 0.5.7](moving-to-0.5.7.md) first.

## If you create integer tensors in Python

Creating or filling an integer tensor with a value that does not fit now raises
`OverflowError`. Before, 4294967297 became 1 in an int32 tensor, which is a valid class.
Integer arrays still default to int32. Use `dtype="int64"` for wider labels.

NaN, infinity, out-of-range floats and strings that hold an out-of-range integer also raise
when they go into an integer tensor. An object array of integers now becomes int32 instead of
float32.

This covers `Tensor(...)`, `copy_from`, `full` and `arange`. `cast` does not check the range.
Neither does NumPy when you write into the arrays of a `BatchPipeline` or `PinnedBuffer`.

## If your parameter groups have different learning rates

In Python, reading `opt.lr` raises `RuntimeError` when parameter groups have different rates.
Before, it returned the first group's rate, so `opt.lr *= 0.5` set every group to half of
that rate. Scale all groups instead, or read one rate:

```python
opt.scale_lr(0.5)
rate = opt.param_groups[0]["lr"]
```

`hasattr(opt, "lr")` and `getattr(opt, "lr", None)` raise the same error. Assigning `opt.lr`
still sets every group, and Mojo's `opt.lr` field still mirrors the first group.

`scale_lr` also exists in Mojo. It changes the
current rates only, so a scheduler that computes its rates from its base rates replaces them
at its next step.

## If you read a loss after backward

Reading a value that the backward pass freed now always raises an error. Before, `tape[value]` in
Mojo gave an empty tensor, so a sum over it was 0, and `numpy()` in Python gave an empty array for
a one-element value. This happens to a loss that you combine with others:

```python
ce = F.cross_entropy(logits, labels)
ce.retain()  # keeps ce readable after backward
(ce + penalty).backward()
print(ce.item())
```

In Mojo, call `tape.retain(ce)`. The value you call `backward` on always stays readable. The same
error appears if you read the input of `relu_`, which overwrites it: use the result instead.

## If you wrote your own Mojo module

Mojo modules now run on float32 and bfloat16 tapes with one `__call__`, so every custom `Module`
needs a new signature. Without it, your code no longer compiles. Before:

```mojo
def __call__(self, mut tape: Tape[Self.dtype], x: Value) raises -> Value:
```

Now:

```mojo
def __call__[d: DType, //](self, mut tape: Tape[d], x: Value) raises -> Value:
```

Calls stay the same. If the module adds its own float32 `Parameter`, use `tape.param_cast` instead
of `tape.param`. To train in bfloat16, pass a `Tape[DType.bfloat16]` and cast the input. The
parameters, their gradients and the optimizer stay float32. See
[In bfloat16](../guide/training.md#in-bfloat16).

`param_cast` takes float32 parameters only. **If your module holds a parameter of another type**,
such as float64, add it inside a check of the tape's type:

```mojo
comptime if d == Self.dtype:
    var w = tape.param(rebind[ParamRef[d]](ParamRef(self.weight)))
    return ag.mul(tape, x, w)
else:
    raise Error("Scale needs a ", Self.dtype, " tape")
```

## If a compiled formula failed on the GPU

0.6.0 fixes a cache error in `ember.compile` that 0.5.7.post1 and earlier versions have. If a formula
was first compiled where Mojo found no GPU, for example in a container started without it, later GPU
runs of it raised `Ember was compiled without GPU support`. Ember now caches the two builds separately, and
you need no change after the upgrade.

If you stay on an earlier version, delete the cache once. Then give every environment without a GPU its
own cache, or the error can return with the next formula:

```sh
rm -r "${EMBER_COMPILE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/ember-mojo/compiled}"
EMBER_COMPILE_CACHE="$HOME/.cache/ember-mojo/compiled-cpu" python script.py
```

## If Ember ignored your GPU

Earlier versions also kept the main package without GPU code if Mojo found no GPU at the first
`import ember`. `ember.gpu_count()` then returned 0 in every later process. 0.6.0 compiles the package
again when a GPU becomes visible. If you stay on an earlier version, delete the compiled file and
import Ember with the GPU visible:

```sh
rm "$(python -c 'import ember; print(ember._ext.__file__)')"
python -c 'import ember; print(ember.gpu_count())'
```

## What is new

- `ember.nn` has a class for every loss function, in Python and Mojo. Its options are
  keyword-only and checked when you create it. See
  [Set the options once](../guide/losses.md#set-the-options-once).
- `F.mse_loss` takes `reduction="mean"`, `"sum"` or `"none"`.
- `ember.checkpoint.save` and `load` accept `scheduler=` and keep the learning-rate
  scheduler in the same file.
- `ember.checkpoint.load(path, model)` loads only the weights, for
  [evaluation](../guide/save-load.md#evaluate-a-checkpoint). It needs no optimizer or scheduler.
- In Python, calling a `Module` passes all positional and keyword arguments to `forward`. You can
  delete `__call__` overrides that only added arguments.
- `ember.zeros(shape, device=..., dtype=...)` creates zeros like `ember.ones`.

## If you have checkpoints from 0.5.7

Your checkpoints and separate scheduler files still load. Files saved without a scheduler
keep their layout. Ember 0.5.7 cannot read a file that contains a scheduler.

If anything in a file does not match, `load` raises a `ValueError` before it changes the
model, optimizer, scheduler or random state. Ember does not save `LambdaLR` functions and
cannot detect that one changed. See [Resume a schedule](../guide/save-load.md#resume-a-schedule).

The [release notes](release-0.6.0.md) list the timings and the checks that are still undecided.
See the [changelog](../changelog.md) for every change.
