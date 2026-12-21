# Moving to 0.5.4

Ember 0.5.4 adds [ten learning-rate schedulers](../guide/training.md#choose-a-schedule)
in Mojo and Python. If you use a fixed rate, keep your training loop.
Your 0.5.3 checkpoints still load. If you installed 0.5.4-alpha.1
(`0.5.4a1` on PyPI), you already have the new toolchain. Upgrade to the
stable package for the schedulers.

## Upgrade to Mojo 1.3.0 and MAX 26.8.0

Install the Python package in a fresh environment:

```sh
pip install ember-mojo==0.5.4
```

For a [source checkout](../getting-started/install.md), run `uv sync` at
`v0.5.4` and rebuild native programs. Both installations pin `mojo==1.3.0`
and `max==26.8.0`. **Support for Mojo 1.2.0 ended with Ember 0.5.3.** To
go back, install `ember-mojo==0.5.3` with Mojo 1.2.0 and MAX 26.7.0 in
another environment.

By default, Ember uses official Mojo 1.3.0 and generated `map` overloads.
For generic maps in Python or `ember-build`, [activate the optional SDK](../mojo-limitations.md#select-a-map-implementation)
at exactly `1.3.0+ember.1`. Installing it alone leaves the default unchanged.
With any other driver, Ember uses generated overloads and
`EMBER_MAP_BACKEND=generic` raises an error. The old Mojo 1.2.0 SDK
(`1.2.0+ember.5`) is unsupported.

## Add a scheduler to an existing loop

Build the scheduler after setting up parameter groups and before capture.
For example, `schedule = StepLR(opt, step_size=3, gamma=0.5)` in Python
halves each group's rate every three calls. Import `StepLR` from
`ember.optim.lr_scheduler` in Python or `ember.optim` in Mojo. After the
optimizer update or graph replay, call `schedule.step()` in Python or
`schedule.step(opt)` in Mojo.
For an epoch schedule, make that call once at the end of the epoch.

The classes follow their PyTorch 2.15.0 names. Ember requires fixed groups,
finite nonnegative rates and host inputs. Only warm restarts take an
explicit epoch. `OneCycleLR` runs on its own and keeps the last valid
settings if the final call would produce an invalid rate or momentum.
See [scheduling and exact Mojo rates](../guide/training.md#learning-rate-schedulers)
and the [Python training loop](../getting-started/python.md#schedule-the-learning-rate).

## Casting NaN to bool gives True

Converting floating-point values to `bool` now follows PyTorch on every
device: NaN and both infinities give True, and only positive and negative
zero give False. Under Mojo 1.2.0, Ember 0.5.3 turned NaN into False.

## Known issue: native Mojo programs that load triton crash

Under Mojo 1.3.0, a Mojo program crashes when Python interop loads
triton, which torch 2.15 ships. `mojo run` aborts with:

```text
: CommandLine Error: Option 'combined-index-memprof-context' registered more than once!
LLVM ERROR: inconsistency in registered CommandLine options
```

A binary from `mojo build` stops with a segmentation fault instead.

This affects Mojo code that reaches triton through `Python.import_module`,
for example a torch optimizer's `step()`, `torch._dynamo`,
`torch.compile` or `import triton`. Importing torch alone and using
tensors works. Python programs that use the `ember-mojo` wheel are not
affected: Ember, torch, triton, torch optimizers and `torch.compile` work
together in one Python process, in either import order. Mojo 1.2.0 did
not have this problem.

Mojo 1.3.0 loads its own LLVM libraries into Mojo programs, and triton
carries another copy of LLVM, so the same option is registered twice.
Why triton's registration reaches Mojo's copy is a hypothesis: Mojo's
LLVM libraries export symbols that triton's references can bind to.

For native Mojo tests and benchmarks that use torch through Python interop,
block triton **before the first torch import** in each process. This lets
torch run without triton:

```mojo
from std.python import Python

def main() raises:
    var builtins = Python.import_module("builtins")
    _ = builtins.exec("import sys; sys.modules['triton'] = None", builtins.dict())
    var torch = Python.import_module("torch")
```

If the comparison needs triton, run the torch side in a separate Python
process. Leave triton enabled in Python programs using the Ember wheel.

## Resume an existing run

The training archive stays at `ember.training.v1`, optimizer state at
version 3 and the random stream at `mojo-1.2.0-philox4x32-10-v1`.
0.5.3 and alpha files need no conversion. Ember also reads the
[older SGD and Adam states](../guide/save-load.md#optimizer-state-format)
from 0.5.2.

To add a new schedule to an old run, restore the optimizer first. To
**continue** an existing schedule, [save and load its separate v1 state](../guide/save-load.md#resume-a-schedule)
at the same completed update count. Build the scheduler first, load the
checkpoint, then load the scheduler state without stepping. Even without a
scheduler, a graph that recorded an optimizer step now refuses to replay
after you load that optimizer. Recapture it before continuing. Graphs that
never recorded the optimizer step can still replay.

See the [changelog](../changelog.md) for the release history.
