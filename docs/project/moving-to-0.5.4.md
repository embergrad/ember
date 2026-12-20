# Moving to 0.5.4

0.5.4-alpha.1 moves Ember to Mojo 1.3.0 and MAX 26.8.0. It adds no new
features: learning-rate schedulers follow in 0.5.4. Install the alpha by
its exact version, since plain `pip install ember-mojo` still selects
0.5.3:

```sh
pip install ember-mojo==0.5.4a1
```

Use a fresh environment. The package pins `mojo==1.3.0` and
`max==26.8.0` exactly, and Mojo 1.2.0 is no longer supported. To go back,
install `ember-mojo==0.5.3` with Mojo 1.2.0 and MAX 26.7.0 in a new
environment. The [changelog](../changelog.md) lists every commit.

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

To avoid the crash, block triton before the program first imports torch.
torch then runs without triton:

```mojo
from std.python import Python

def main() raises:
    var builtins = Python.import_module("builtins")
    _ = builtins.exec("import sys; sys.modules['triton'] = None", builtins.dict())
    var torch = Python.import_module("torch")
```

## Saved files are unchanged

0.5.4-alpha.1 reads and writes the same checkpoint, optimizer state and
random-number formats as 0.5.3, and the random stream keeps its
identifier `mojo-1.2.0-philox4x32-10-v1`.
