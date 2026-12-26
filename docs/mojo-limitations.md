# Mojo limitations encountered in Ember

This register records development observations through Ember 0.4.5 on Mojo
1.2.0 (`2016d0cd`) and MAX 26.7.0. GPU observations primarily concern the
RTX 5060 Ti under WSL 2. Numbers identify findings, including related symptoms
and constraints. They do not count independent compiler defects. For selected
rechecks, see the [local toolchain investigation](#local-toolchain-investigation).

## Numerical behavior

The [activation notes](performance/gpu-elementwise.md#tanh) describe the
historical accuracy tests. ULP measures error in units of the spacing between
neighboring representable numbers. The [logarithm change](https://github.com/embergrad/ember/commit/bf27062)
documents the earlier investigation. The 0.4.5 general operators bypassed
some of the more accurate formulas used elsewhere.

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 1 | CPU vector `exp` returned finite values for NaN and both infinities. | Preserve NaN and handle the full exponential range. |
| 2 | GPU float32 sigmoid using library `exp` reached 60 ULP error. | Use split range reduction. |
| 3 | Float64 sigmoid using library `exp` reached millions of ULP at large negative inputs. | Ember uses a degree-13 polynomial. |
| 4 | GPU float32 `log` lost precision near one. | Reuse Ember's range-reduced logarithm. |
| 5 | CPU float32 and BF16 `tanh` could exceed one. | Use bounded activation formulas. |
| 6 | CPU `tanh` turned NaN into a finite value. | Restore NaNs explicitly. |
| 7 | GPU float32 `tanh` reached 128 ULP error. | Ember supplies its own formula. |
| 8 | GPU float64 `tanh` showed roughly float32 precision. | Keep double-precision intermediates. |
| 9 | SIMD `ne` is ordered, so NaN compared unequal to itself returned false. | Invert equality for Python-compatible inequality. This is a semantics choice. |
| 10 | CPU and GPU library powers differed by up to 38 ULP in prior samples. | Specialize squares and square roots where applicable. |
| 11 | CPU vector logarithm scaled poorly across threads in the original experiments. | Ember has a separate SIMD polynomial. |
| 60 | Mojo 1.3.0 evaluates four rational divisions per float32 `erfc` input on SM 120. | Exact GELU selects the numerator and denominator before dividing and uses the private `std.math.math` helpers `_erfc_exp` and `_scale_pow2`. On every Mojo upgrade, compare `_gelu_erfc` with the new `_erfc_f32` and check FP32 and BF16 output and gradient bits against stock `erfc` on both sides of every range boundary. |

During the 0.4.6 checks on x86, converting the float32 result of
`exp(-92)` to BF16 produced zero on CPU. The nearest BF16 value is the
smallest positive subnormal, about 9.18e-41. Ember's CPU exponential now
rounds the float32 bits to nearest even and keeps that subnormal. This
observation concerns the tested conversion path on this host.

For a small regression case, evaluate float32 vectors containing NaN, both
infinities and the float immediately above one. On 0.4.5, GPU `log` of that
last input gave about 1.936e-7 versus 1.192e-7 expected. Include both full
vectors and tails. A small absolute tolerance alone can hide this error.

## GPU compilation

See the [original optimization log](https://github.com/embergrad/ember/blob/v0.3.9/docs/performance/gpu-dead-ends.md)
and [memory access notes](performance/gpu-dead-ends.md). Check generated PTX
and assembler diagnostics separately from the performance of a tile.

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 12 | Scalar float32 read-only loads emitted PTX rejected by the assembler. | Removed the hint. |
| 13 | Read-only vector loads became ordinary global loads. | Check actual instructions before assuming cache behavior. |
| 14 | An L1-bypassing scalar load hint also yielded invalid PTX. | Inline PTX was used in the experiment. |
| 15 | Some launch metadata experiments, including minimum blocks per SM, crashed compilation. | Isolate each metadata form before reporting. |
| 16 | A register cap passed through link options appeared ineffective. | Maximum threads per block metadata did affect allocation. Spills can still outweigh the benefit. |
| 17 | Dependent shifts scheduled immediately after loads exposed memory latency. | Restructure the convolution loop and inspect instructions per target. |
| 18 | Insufficient alignment information split a 16-byte access into four loads. | Supply proven alignment and keep an unaligned fallback. |
| 19 | A seven-line standalone GPU boolean fill and a CPU-only bitcast of SIMD bool to uint8 both reproduce a compiler pass failure on Mojo 1.2.0. | Ember 0.4.5 fills the one-byte mask storage through a uint8 view. A possible shared root cause is under investigation. |
| 20 | The compiler reported only a pass manager failure for that case. | Reduce bindings until one failing instantiation remains. |
| 21 | A GPU kernel parameter declared as plain `Int` failed in the initial port. | Use fixed-width integer arguments at launch boundaries. |
| 22 | Ember's `has_accelerator()` guards omit GPU paths on CPU-only build hosts. | Test GPU compilation separately. This is a build choice. |

## GPU runtime and graph capture

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 23 | A captured owning buffer filled with zero, read and overwritten with 77 gave zero on the first replay and 77 later. A non-owning view reset correctly. | Use an explicit reset kernel for ordered slice locks. Recheck the capture contract upstream. |
| 24 | Compiled kernels have different `DeviceFunction` types. | A single typed list cannot hold all specializations. |
| 25 | The capturing function requirement of `compile_function` propagated to the cache initializer. | The private global initializer rejected it. |
| 26 | The inferred kernel argument type list could not be matched by the generic wrapper. | No safe generic handle cache was found. |
| 27 | GPU contexts need persistent shared state. | The registry relies on private `std.ffi._Global`. |
| 28 | Captured addresses outlive some original tensor handles. | Retain referenced allocations for the graph lifetime. |
| 29 | Launching small kernels still incurs host lookup overhead. | Use step capture where appropriate. The context already caches compiled code. |

See [compiled handles](performance/gpu-kernels.md#why-the-compiled-kernels-are-not-cached-by-ember),
[ordered slices](performance/gpu-matmul.md#ordered-slices) and
[graph lifetimes](performance/gpu-training.md#step-capture).

## Random state

Mojo 1.2.0 exposes seeding but lacks a public snapshot of the shared
Philox generator. Ember isolates its dependency on the private
`std.random._rng._get_global_random_state` in `ember/nn/init.mojo`.
The checkpoint stores the two key words, four counter words, four cached
lanes and next lane index individually. Saving just the seed or counter
loses the position after an odd number of float draws. When upgrading
Mojo, check the seeded sequence and partial-block restore tests in
`test/python/test_checkpoint.py`. Change the checkpoint RNG identifier
if the algorithm or state representation changes.

## CPU runtime

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 30 | Nested parallel regions scaled poorly. | Use one level of GEMM parallelism. |
| 31 | Workers started progressively in short regions. | Investigate wake-up latency across core counts. |
| 32 | Region setup dominated some small layers. | Batch work and use size thresholds. |
| 33 | A compiled program's main thread runs outside the worker pool. | Enter a runtime worker for a whole loop. |
| 34 | Python calls also arrive outside the pool. | Use `ember.run` or group sufficiently large steps. |
| 35 | The tested public API lacked the low-level thread controls needed by the prototype. | A native thread experiment could start workers. |
| 36 | The prototype could not pass a capturing closure as a runtime function pointer. | Investigate explicit task payloads and the existing scheduler first. |

See [compiled programs](getting-started/install.md#a-program-made-with-mojo-build)
and [the Python handoff change](https://github.com/embergrad/ember/commit/8999ecc).

## Language and type system

These include intentional safety rules and language design tradeoffs.
See [autograd design](autograd/design.md#how-mojo-affects-the-design) and
[formula dispatch](performance/gpu-elementwise.md).

| ID | Constraint | Ember design |
| --- | --- | --- |
| 37 | No trait objects in the tested version. | Concrete models, layer variants and thin backward functions. |
| 38 | Capturing closures could not be stored as arbitrary runtime callbacks. | Limits the proposed dynamic hook API. |
| 39 | Formula types depending on inferred variadic pack length failed to match. | Generate overloads for input and output counts. See [formula packs](#formula-packs). |
| 40 | A variadic type pack could not precede the required `//` separator. | Keep explicit signatures. See [formula packs](#formula-packs). |
| 41 | Same-name overloads from separate modules did not merge as required. | Keep generated overloads together. |
| 42 | First use checked many overload candidates. | Compiled Python formulas emit the body directly. |
| 43 | Ordinary mutable module state was unavailable for this design. | Precision settings also use private globals. |
| 44 | Copy constructors cannot raise. | Use `clone()` for recoverable allocation errors. |
| 45 | Borrowing a node while mutating its tape can conflict. | Copy IDs before mutation. |
| 46 | A borrow lasting until a future tape reset was difficult to express. | Use handles and reference-counted storage. |
| 47 | Destruction occurs after last use. | Preserve pointer origins and explicitly retain asynchronous resources. |
| 48 | SIMD widths are powers of two. | Pad argument storage. The public arity limits are Ember choices. |
| 49 | Ember cannot inspect arbitrary compiled function bodies for differentiation. | Supply derivatives or trace Python expressions. |
| 61 | A constructor can destroy a field before its first assignment. | Set fields after nested loops from local variables. See [the example](#a-constructor-can-destroy-a-field-it-has-not-set). |

### A constructor can destroy a field it has not set

Mojo 1.3.0 (`421b1046`) compiles a wrong constructor when the inner of two
nested loops uses `self` and a later statement sets another field for the
first time. The program destroys that field before the assignment. If the
field owns memory, the program can crash or free memory it does not own.
The compiler reports nothing.

```mojo
struct Noisy(Movable):
    var magic: Int

    def __init__(out self) raises:
        self.magic = 42

    def __deinit__(deinit self):
        if self.magic != 42:
            print("destroyed a field that was never set")


struct Holder(Movable):
    var items: List[Int]
    var noisy: Noisy

    def __init__(out self) raises:
        self.items = [1, 2]
        var n = 0
        for _ in range(2):
            for b in range(len(self.items)):
                n += b
        self.noisy = Noisy()  # prints the message
```

It happens with `-O0` and `-O3`, with `for` and `while`, and in constructors
that do not raise. A single loop, or nested loops where only the outer loop
or neither uses `self`, compiled correctly. An `Adam` field set after such a
loop crashed a training program at start.

Build the parts in local variables and set the fields after the loops. Moving
only the affected field into a local variable does not help. No constructor
in Ember 0.6.0 has this form. `OptimizerState` and `OneCycleLR` set fields
after nested loops, so do not use `self` in their inner loops.

## Python and development tools

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 50 | No native Windows distribution in the tested setup. | Develop under WSL 2. |
| 51 | Python imports compile the extension on a cold cache. | Reuse cached builds. |
| 52 | Compiling many specializations concurrently exhausted WSL memory. | Serialize large builds. The subsequent systemd shutdown loop was a host problem. |
| 53 | Explicit Python binding registration and conversions require substantial code. | Maintain a binding inventory and check exports. |
| 54 | Python and runtime workers need coordinated GIL ownership. | Release and reacquire it around handoffs. |
| 55 | Direct CPython thread symbol linkage failed on macOS. | Resolve symbols through the hosting interpreter. |
| 56 | The binding API could not set `__module__` on extension types. | Suppress the specific import warning. |
| 57 | `mojo doc` produces JSON for our documentation workflow. | Generate Markdown and binding coverage from it. |
| 58 | `mojo format` rejected valid calls and imports of `where`. | Check compiler acceptance separately from formatting. |
| 59 | The 1.2 migration changed syntax, pointers, ownership and package paths. | Pin the supported versions and test upgrades separately. |

## Local toolchain investigation

**Development and release baseline.** From Ember 0.5.4-alpha.1, use
official Mojo 1.3.0 and MAX 26.8.0 for development, CI, release builds and
published benchmarks. Ember 0.5.3 was the last release for Mojo 1.2.0 and
MAX 26.7.0. No custom compiler or library is required. The experiments
below used the 1.2.0 toolchain.

**Stable-source experiments.** The [public 1.2.0 tag](https://github.com/modular/modular/tree/527d069ee11a41ac5320af1f9402db0a66b2b868)
yielded a CPU-only compiler in our build. The [six patches on the fork](https://github.com/embergrad/modular/tree/0d89f5ee9ba97db9f101825f61e8910805f71a15)
cover the boolean bitcast diagnostic, GPU fills, graph resets, optional
math, random state and PTX loads. They do not include an NVIDIA backend.
To test library changes alone, load the rebuilt standard library and MAX
Mojo packages with the official compiler in an isolated environment.
That configuration retains the official compiler's diagnostics.

**Local NVIDIA port.** The experimental `1.2.0+ember.3` build adds
NVPTX support to those sources with the tag's LLVM revision. It uses
the CUDA driver and the official MAX 26.7.0 SDK's `libNVPTX.so` and
`libAsyncRTMojoBindings.so`. The unmodified Ember 0.4.6 wheel compiled
and ran on the RTX 5060 Ti. The verifier diagnosed invalid boolean
bitcasts without relaxing width checks. The graph builder, fill, load,
random-state and math regression tests passed.

**Other revisions are for reference only.** With local build patches,
both the built-in NVIDIA backend on the October snapshot
[e6f980e1](https://github.com/modular/modular/tree/e6f980e12a8f9f559245fa17329115f85d038100)
and the Mojo 1.4 compiler plugin on
[8d17e033](https://github.com/modular/modular/tree/8d17e033b5870ec6576bbc3ef15152f601c6a96f)
compiled and ran CUDA kernels on the RTX 5060 Ti. The built-in backend
used the official SDK's `libNVPTX.so`. These experimental builds differ
from the official distribution even when base versions match.

**Compatibility warning.** The October and Mojo 1.4 snapshots removed
`@__parameter` closures and rejected the unmodified Ember 0.4.6 wheel.
The comparisons used a temporary nine-file migration with explicit
captures and other API updates, applied to identical local copies for
each compiler. We did not isolate the minimum changes for each revision.
The migration is outside the shipped Ember sources.

**Graph replay.** Reset an externally owned buffer through the recording
context with `rec.enqueue_memset(buffer, value)`. Calling
`buffer.enqueue_fill(value)` can use its backing context instead.
The stable port passed three reset replays. A separate programmatic
dependent launch (PDL) test from October timed out waiting for kernel
overlap on the official 1.2.0 SDK, the stable port and e6f980e1. All
three returned the expected value. The overlap check passed with PDL
enabled on 8d17e033. Ember does not explicitly request PDL.

**Local library experiments.** A MAX patch converts booleans to bytes
for fills and graph memset nodes. Other experiments fixed the
scalar PTX load operand and propagated read-only hints. Optional
`-D EMBER_ACCURATE_MATH=1` improved sampled exp, log and tanh results
at extra compute cost. Experimental `std.random` snapshots round-tripped
all 11 host Philox words with Ember's [adapter](#random-state).

**Launches.** Official Mojo can retain a fixed tuple of differently typed
handles returned by `type_of(ctx.compile_function[kernel]())` helpers
for one context. A dynamic heterogeneous cache remains open. On the
plugin build, `nvvm.maxnreg` metadata with `SIMDLength(64)` enforced a
register limit that `link_options` did not. The limit caused spills.
Independent aligned loads could issue before their dependent shifts.

**Language and CPU runtime.** The original 1.2 probes accepted an
inferred capturing callable. A `thin` callback cannot carry captured
state. The probes also rejected trait objects in lists, pack separators,
cross-module overloads and a callback width derived from `len(Ts)` where
the fixed-width control passed. Keep the generated formula overloads.
Capping CPU workers can move a single task onto the caller.

### Formula packs

The official 1.2.0 compiler and the local `1.2.0+ember.3` build both
reproduced findings 39 and 40. For 39, a callback accepting
`Array[Int, 2]` failed to match `def(Array[Int, len(Ts)]) thin -> Int`
when the first argument inferred `Ts` from `Tuple[Int, Int]`. For 40,
`def width[*Ts: Movable, //, offset: Int](values: Tuple[*Ts]) -> Int`
failed at the separator. Use the `Movable` bound required by `Tuple` to
isolate that diagnostic.

The experimental [`1.2.0+ember.4` compiler](https://github.com/embergrad/modular/releases/tag/mojo/v1.2.0%2Bember.4)
folded the known pack length
and accepted `//` immediately after the named pack. It also accepted a
pack passed by keyword and rejected extra positional parameters. These
fixes are optional for Ember.

An independent prototype on official Mojo infers the input and output
counts directly from a callback of type
`def[w: Int](Array[SIMD[d, w], n]) thin -> Array[SIMD[d, w], m]`.
It checks the argument count separately at compile time. Ember's kernel
already accepts this representation. A generated Python formula can use
it internally without changing the user's Python tuple or `out=` call.
The prototype still needs one address slot per input and per newly
allocated output, up to 16 slots total. It does not expand the public
arity limits.

To reproduce the inference on official Mojo 1.2.0, save this example as
`formula_packs.mojo` and run `mojo run formula_packs.mojo`. It prints
`3.0 6.0` without specifying either count at the call site.

```mojo
comptime F = DType.float32


def pair[w: Int](v: Array[SIMD[F, w], 3]) -> Array[SIMD[F, w], 2]:
    return [v[0] + v[1], v[1] * v[2]]


def apply[
    n: Int,
    m: Int,
    //,
    f: def[w: Int](Array[SIMD[F, w], n]) thin -> Array[SIMD[F, w], m],
](values: Array[Float32, n]) -> Array[Float32, m]:
    return f[1](values)


def main():
    var result = apply[pair]([1.0, 2.0, 3.0])
    print(result[0], result[1])
```

**Decision.** Ember keeps its generated Mojo overloads because existing
callbacks take separate SIMD arguments and return a tuple. The Python
generator also keeps using those overloads. The array prototype emitted
more source and did not meet the performance criteria for adoption.

#### Separate callback specialization crash

Expanding a width-dependent SIMD parameter through `TypeList.splat` in
a thin callback crashes both official 1.2.0 and the experimental
`1.2.0+ember.4` compiler. This reduced case fails during compilation at
`invoke[op]()`, even with an empty body.

```mojo
comptime Callback = def[w: Int](
    *v: *TypeList.splat[Trait=Movable, 1, SIMD[DType.float32, w]]()
) thin -> NoneType

def op[w: Int](x: SIMD[DType.float32, w]):
    pass

def invoke[f: Callback]():
    pass

def main():
    invoke[op]()
```

Official 1.2.0 segfaulted in `CallParamInf::inferForCall`. The local
assertion build stopped in `inferBindParamsResultType` with
`Failed to specialize generator`. A fixed `Int` callback with a splat
and a width-dependent SIMD callback without a splat both compiled.

The local `1.2.0+ember.5.dev1` compiler passed this case. The variadic
signature adds an implicit origin after the SIMD width. The conversion
thunk previously forwarded the last parameter as the width. The fix
forwards the parameters selected by the function type matcher.

With explicit input and output counts, a 12-input, 4-output callback
produced the expected values in every lane at widths 1, 4 and 8. The
compiler rejected mismatched arity, dtype, width and output count.
Inferring both counts from `TypeList.splat` alone still failed on dev1.

#### Inferring both callback counts

The local `1.2.0+ember.5.dev2` compiler also infers the input count
`n` and output count `m` from a fixed-arity callback. This example
prints `3 2` without any runtime arguments.

```mojo
comptime F = DType.float32
comptime Fn[d: DType, n: Int, m: Int] = def[w: Int](
    *v: *TypeList.splat[Trait=Movable, n, SIMD[d, w]]()
) thin -> Tuple[*TypeList.splat[Trait=Movable, m, SIMD[d, w]]()]

def op[w: Int](x: SIMD[F, w], y: SIMD[F, w], z: SIMD[F, w]) -> Tuple[SIMD[F, w], SIMD[F, w]]:
    return x + y, y * z

def invoke[n: Int, m: Int, //, f: Fn[F, n, m]]():
    print(n, m)

def main():
    invoke[op]()
```

In 26 focused checks, 10 inferred cases and 4 explicit controls passed.
The compiler rejected 12 invalid cases, including conflicting counts,
heterogeneous SIMD types and an ambiguous count expression. The matcher
uses the concrete list length for a direct outer count parameter, then
checks each generated type. A variadic adapter forwarded 12 inputs and
returned four correct outputs in every lane at widths 1, 4 and 8.
Ember retains its overloads for official Mojo.

### Select a map implementation

The [1.3.0+ember.1 SDK](https://github.com/embergrad/modular/releases/tag/mojo/v1.3.0%2Bember.1)
includes both callback fixes for Mojo 1.3.0. The default `ember-build` and
Python paths use generated overloads on official Mojo 1.3.0. Activating the
SDK for a command selects the generic implementation. Installing the SDK
alone leaves the default unchanged. Ember selects generic maps only with
exactly `1.3.0+ember.1`. Every other driver, including the Mojo 1.2.0 SDK
`1.2.0+ember.5` that served Ember 0.5.3, uses generated overloads, and
`EMBER_MAP_BACKEND=generic` then fails. Before creating a new generic
source tree, Ember checks the active driver version and runs the
two-count inference example above.

Install the SDK into a dedicated Python 3.12 environment from the
release's hash-pinned requirements file:

```bash
B=https://github.com/embergrad/modular/releases/download/mojo/v1.3.0%2Bember.1
curl -fsSLO "$B/requirements-linux-x86_64-py312.txt"
uv venv --python 3.12 sdk
uv pip install --python sdk/bin/python --link-mode copy --no-build \
  --require-hashes -r requirements-linux-x86_64-py312.txt
sdk/bin/ember-sdk exec mojo --version  # Mojo 1.3.0+ember.1 (10bc34d0)
```

With an Ember wheel containing `ember-build`, run these commands from a
directory without a neighboring `ember/` package. Mojo can resolve that
package before an explicit include path. The original source files
always contain the stock overloads, so using plain `mojo run -I .` in
the repository bypasses selection.

```bash
ember-build include
ember-build run example.mojo
ember-sdk exec ember-build include
ember-sdk exec ember-build build example.mojo -o example
ember-sdk exec ./example
EMBER_MAP_BACKEND=generated ember-sdk exec ember-build run example.mojo
```

In a checkout, replace `ember-build` with `python python/ember_build.py`.
Use `EMBER_MAP_BACKEND=generic` to require support explicitly. A missing
or unsupported SDK then fails before compilation. Start a new Python
process when changing SDKs or overrides.

For source-level regression tests, run the following from the repository
root with the test dependencies and a matching Ember wheel installed.
The optional staging command exports sources for native experiments.
It refuses existing paths and paths in this checkout. Run Python tests
against the installed wheel with no source overrides.

```bash
# Start with official Mojo 1.3.0 to check stock calls and refusal to stage.
python test/check_map.py

repo=$PWD
work=$(mktemp -d)
ember-sdk exec python test/check_map.py --generic --matrix
ember-sdk exec python scripts/stage_generic_map.py --output "$work/pkg"
cd "$work"
unset PYTHONPATH
export EMBER_COMPILE_CACHE="$work/compiled"
ember-sdk exec python -c "import ember; print(ember.__file__)"
ember-sdk exec python -m pytest -q "$repo"/test/python/{test_compile,test_compile_multi,test_grad_tensor}.py
```

Keep the SDK active for the lifetime of this copy. For a native program,
put the entry point outside the checkout and use
`ember-sdk exec mojo run -I "$work/pkg" example.mojo` from the scratch
directory. The optional
`--matrix` flag exercises all 66 supported input and output combinations
on the CPU and also works on the stock path. In Python,
check `ember.__file__` to confirm that the installed wheel was imported.
Return to a fresh shell for work with the official wheel.

The experiment covers positional `map[f](...)` and `map_[f](...)` calls
with two to four results and up to twelve inputs. The first result slots
of `map_` must be distinct mutable tensors. The variadic tail does not
preserve the generated parameter names for keyword calls. Single-result
overloads are unchanged. The installed Python tuple compiler selects the
same generic adapter for caller-provided NumPy outputs. This path uses
private Mojo pack and lifetime helpers and remains specific to this SDK.

## Upstream work

Accept a local fix only after reproducing the issue on the pinned SDK,
adding a standalone regression and checking the affected Ember paths on
both stock and patched builds. For GPU changes, check device results and
graph replay where applicable. For performance-sensitive code, compare
matched warm runs on the same GPU and investigate regressions before
adoption. Keep the unpatched SDK working without source changes.

Recheck each reproducer against current upstream before submitting a patch. Prioritize
the boolean fills, verifier diagnostic and PTX loads. Discuss variadics,
closures and trait objects with maintainers before changing language semantics.

For each experimental patch, record the target, compiler revision, expected
and actual behavior, a standalone regression, the upstream issue and the
condition for dropping the patch. Measure performance changes separately
from correctness. Follow the [build guide](https://github.com/modular/modular/blob/main/bazel/docs/usage.md)
and [contribution guide](https://github.com/modular/modular/blob/main/Mojo/CONTRIBUTING.md).
Review the licenses of the components being distributed before publishing a
custom toolchain. Ember releases must remain usable without it.
